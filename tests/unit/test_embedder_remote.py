"""Tests for the remote embedder adapter."""

from __future__ import annotations

import base64
import json
import struct
from collections.abc import Callable
from unittest.mock import MagicMock, patch

import httpx
import pytest

from stropha.adapters.embedder import remote as remote_mod
from stropha.adapters.embedder.remote import RemoteEmbedder, RemoteEmbedderConfig
from stropha.errors import EmbeddingError

DIM = 768


def _vector(first: float) -> list[float]:
    return [first] + [0.0] * (DIM - 1)


def _ok(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    rows = [
        {
            "index": i,
            "embedding": base64.b64encode(struct.pack(f"<{DIM}f", *_vector(len(t)))).decode(),
        }
        for i, t in enumerate(texts)
    ]
    return httpx.Response(200, json={"data": rows[::-1]})


def _embedder(
    handler: Callable[[httpx.Request], httpx.Response], **config: object
) -> RemoteEmbedder:
    return RemoteEmbedder(
        RemoteEmbedderConfig(url="http://gpu:9742", **config),  # type: ignore[arg-type]
        transport=httpx.MockTransport(handler),
    )


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def test_vectors_keep_input_order() -> None:
    embedder = _embedder(_ok)
    assert [v[0] for v in embedder.embed_documents(["a", "bbb"])] == [1.0, 3.0]
    assert embedder.embed_query("bb") == _vector(2.0)
    assert embedder.adapter_id == "remote:jinaai/jina-embeddings-v2-base-code-fp32:768"


def test_unreachable_server_uses_same_model_locally_then_recovers() -> None:
    calls: list[int] = []
    up = False

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return _ok(request) if up else _refuse(request)

    local = MagicMock()
    local.embed_documents.return_value = [_vector(9.0)]
    with (
        patch.object(remote_mod, "FastEmbedEngine", return_value=local) as engine,
        patch.object(remote_mod.time, "monotonic", return_value=1000.0) as clock,
    ):
        embedder = _embedder(handler)
        assert embedder.embed_query("a")[0] == 9.0
        assert embedder.embed_query("a")[0] == 9.0
        assert len(calls) == 1  # no reconnect attempt on every query
        assert engine.call_args.args[0] == embedder.model_name
        assert engine.call_count == 1
        up = True
        clock.return_value = 1031.0
        assert embedder.embed_query("a")[0] == 1.0


def test_unreachable_server_without_fallback_raises() -> None:
    with pytest.raises(EmbeddingError, match="unreachable"):
        _embedder(_refuse, fallback_local=False).embed_query("a")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(409, json={"error": "this server runs another model"}),
        httpx.Response(200, json={"data": []}),
        httpx.Response(200, json={"data": [{"index": 0, "embedding": "AAAA"}]}),
        httpx.Response(200, text="not json"),
    ],
)
def test_bad_answers_raise_instead_of_mixing_vectors(response: httpx.Response) -> None:
    with (
        patch.object(remote_mod, "FastEmbedEngine") as engine,
        pytest.raises(EmbeddingError),
    ):
        _embedder(lambda _request: response).embed_query("a")
    engine.assert_not_called()


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        RemoteEmbedderConfig(url="http://gpu:9742", model="other")
