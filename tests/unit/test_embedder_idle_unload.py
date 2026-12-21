"""Tests for releasing the local embedding model while it is idle."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from unittest.mock import MagicMock, patch

import pytest

from stropha.adapters.embedder.local import LocalEmbedder, LocalEmbedderConfig


def _fake_model(**_: object) -> MagicMock:
    model = MagicMock()
    model.embed.side_effect = lambda texts: iter([[0.0, 1.0] for _ in texts])
    model.query_embed.side_effect = lambda texts: iter([[0.0, 1.0] for _ in texts])
    return model


@pytest.fixture
def ctor() -> Iterator[MagicMock]:
    with patch("fastembed.TextEmbedding", side_effect=_fake_model) as mock:
        yield mock


def _loaded(embedder: LocalEmbedder) -> bool:
    return embedder.health().detail["loaded"] == "true"


def _wait(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def test_model_unloads_when_idle_and_reloads_on_demand(ctor: MagicMock) -> None:
    embedder = LocalEmbedder(LocalEmbedderConfig(idle_unload_s=0.05))
    assert _wait(lambda: not _loaded(embedder))
    assert embedder.dim == 2

    assert embedder.embed_query("q") == [0.0, 1.0]
    assert ctor.call_count == 2
    assert _wait(lambda: not _loaded(embedder))


def test_model_stays_loaded_by_default(ctor: MagicMock) -> None:
    embedder = LocalEmbedder(LocalEmbedderConfig())
    time.sleep(0.1)
    embedder.embed_query("q")
    assert _loaded(embedder)
    assert ctor.call_count == 1


def test_model_is_not_unloaded_during_a_long_call(ctor: MagicMock) -> None:
    embedder = LocalEmbedder(LocalEmbedderConfig(idle_unload_s=0.05))
    assert _wait(lambda: not _loaded(embedder))

    started, release = threading.Event(), threading.Event()

    def slow_model(**_: object) -> MagicMock:
        model = _fake_model()

        def embed(texts: list[str]) -> Iterator[list[float]]:
            started.set()
            release.wait(5)
            return iter([[0.0, 1.0] for _ in texts])

        model.embed.side_effect = embed
        return model

    ctor.side_effect = slow_model
    worker = threading.Thread(target=embedder.embed_documents, args=(["a"],))
    worker.start()
    assert started.wait(5)
    # A second call finishes meanwhile and arms the idle timer.
    embedder.embed_query("q")
    time.sleep(0.2)
    assert _loaded(embedder)
    release.set()
    worker.join(5)
    assert _wait(lambda: not _loaded(embedder))


def test_memory_options_do_not_change_adapter_identity(ctor: MagicMock) -> None:
    tuned = LocalEmbedder(LocalEmbedderConfig(memory_arena=False, idle_unload_s=60))
    assert ctor.call_args.kwargs["enable_cpu_mem_arena"] is False
    assert tuned.adapter_id == LocalEmbedder(LocalEmbedderConfig()).adapter_id


def test_idle_unload_must_be_positive() -> None:
    with pytest.raises(ValueError):
        LocalEmbedderConfig(idle_unload_s=0)
