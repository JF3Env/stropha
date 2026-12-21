"""Memory tools: short receipts, searchable recall, and no unexplained silence."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from stropha.ingest.git_meta import RepoIdentity
from stropha.server_memory_tools import RECALL_CHARS, recall_episodes_impl, recall_impl
from stropha.server_models import RecallResponse, RememberResponse
from stropha.server_payload import compact_output
from stropha.storage import Storage


@pytest.fixture
def app(tmp_path: Path) -> Iterator[Any]:
    with Storage(tmp_path / "m.db", embedding_dim=4) as storage:
        repo_id = storage.register_repo(
            RepoIdentity(
                normalized_key="github.com/a/b",
                remote_url=None,
                root_path=tmp_path,
                default_branch=None,
                head_commit=None,
            )
        )
        yield SimpleNamespace(storage=storage, repo_id=repo_id)


def _recall(app: Any, **filters: Any) -> RecallResponse:
    options = {"kind": None, "key": None, "limit": 50, "include_expired": False} | filters
    return recall_impl(app, resolve_target_repo_id_fn=lambda *_, **__: app.repo_id, **options)


def _episodes(app: Any, query: str | None) -> Any:
    return recall_episodes_impl(
        app,
        query=query,
        limit=10,
        since=None,
        resolve_target_repo_id_fn=lambda *_, **__: app.repo_id,
    )


def test_recall_by_words_puts_the_matching_note_first(app: Any) -> None:
    for key, value in [
        ("java-tests", "Run the tests with gradlew"),
        ("gpu", "The server has one GPU"),
        ("deploy", "The server restarts with a script"),
    ]:
        app.storage.remember(repo_id=app.repo_id, kind="runbook", key=key, value=value)
    assert [e.key for e in _recall(app, query="how to run java tests").entries] == ["java-tests"]
    assert _recall(app, query="GPU server").entries[0].key == "gpu"


def test_recall_shortens_long_values_but_a_key_returns_everything(app: Any) -> None:
    for number in range(4):
        app.storage.remember(
            repo_id=app.repo_id, kind="fact", key=f"k{number}", value="x" * (RECALL_CHARS // 2)
        )
    listed = _recall(app)
    assert len(listed.entries) == 4
    assert sum(len(e.value) for e in listed.entries) <= RECALL_CHARS + 1_000
    assert listed.note and "key=" in listed.note
    one = _recall(app, key="k0")
    assert len(one.entries[0].value) == RECALL_CHARS // 2 and one.note is None


def test_a_single_huge_note_is_never_cut(app: Any) -> None:
    app.storage.remember(repo_id=app.repo_id, kind="f", key="k", value="x" * RECALL_CHARS * 2)
    assert len(_recall(app).entries[0].value) == RECALL_CHARS * 2


def test_empty_answers_say_why(app: Any) -> None:
    assert "no memory yet" in (_recall(app).note or "")
    app.storage.remember(repo_id=app.repo_id, kind="decision", key="k", value="v")
    assert "decision (1)" in (_recall(app, kind="runbook").note or "")
    assert "0 recorded" in _episodes(app, "x").note
    app.repo_id = None
    assert "not in the index" in (_recall(app).note or "")
    assert "not in the index" in _episodes(app, None).note


def test_episodes_match_the_phrase_first_and_then_the_words(app: Any) -> None:
    for title in ("Created the epic in Jira", "Fixed the login page", "Jira login"):
        app.storage.record_episode(repo_id=app.repo_id, session_id=None, title=title, summary="")
    assert [e.title for e in _episodes(app, "the login").entries] == ["Fixed the login page"]
    assert {e.title for e in _episodes(app, "acli jira").entries} == {
        "Created the epic in Jira",
        "Jira login",
    }


def test_receipts_do_not_repeat_the_saved_text() -> None:
    entry = {"kind": "fact", "key": "k", "value": "long text", "created_at": "2026-01-01T00:00"}
    _, sent = compact_output(
        ([], {"ok": True, "entry": entry, "error": None}),
        RememberResponse.model_json_schema(),
        "remember",
    )
    assert sent == {"ok": True, "entry": {"kind": "fact", "key": "k"}}
    _, listed = compact_output(
        ([], {"entries": [{**entry, "updated_at": "2026-01-02T10:00:00"}], "repo": "r"}),
        RecallResponse.model_json_schema(),
        "recall",
    )
    assert listed["entries"] == [
        {"kind": "fact", "key": "k", "value": "long text", "updated_at": "2026-01-02"}
    ]
