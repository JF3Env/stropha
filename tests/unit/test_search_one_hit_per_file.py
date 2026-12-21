"""search_code shows the best hit of each file before repeating a file."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from stropha.errors import StrophaError
from stropha.models import SearchHit
from stropha.server import _to_slim_result
from stropha.server_search import apply_filters, search_code_impl


def _hit(rank: int, path: str) -> SearchHit:
    return SearchHit(
        rank=rank, score=1.0 / rank, rel_path=path, language="python", kind="function",
        symbol=f"s{rank}", start_line=rank, end_line=rank, snippet="x", chunk_id=f"c{rank}",
    )


def _served(paths: list[str], top_k: int, **filters: Any) -> list[str]:
    hits = [_hit(i, path) for i, path in enumerate(paths, 1)]
    engine = SimpleNamespace(search=lambda query, *, top_k, **_: hits[:top_k])
    app = SimpleNamespace(
        search_engine=engine, storage=MagicMock(), recent_queries=[],
        pinned_chunk_ids=set(), seen_chunk_ids=set(),
    )
    app.storage.get_chunk_by_id.return_value = {"repo_id": 1}
    options: dict[str, Any] = {
        "language": None, "path_prefix": None, "kind": None, "exclude_tests": False,
        "include_facets": False, "recursive": False, "repo_url": None,
        "include_other_repos": False, "refresh": False, "context_budget": None,
        "compress": False, "card_level": "full", "relevance_decay": False,
        "dedup": False, "conversation_aware": False, **filters,
    }
    response = search_code_impl(
        "q", top_k, app=app, **options,
        to_result=_to_slim_result,
        persist_session_state=MagicMock(),
        track_search_savings_fn=MagicMock(),
        is_git_url_fn=lambda _: False, search_git_url_fn=MagicMock(),
        apply_filters_fn=apply_filters, resolve_target_repo_id_fn=lambda *_a, **_k: 1,
        stropha_error_cls=StrophaError, log=MagicMock(),
    )
    return [result.chunk_id for result in response.results]


def test_repeated_files_make_room_for_other_files() -> None:
    assert _served(["a.py", "a.py", "a.py", "b.py", "c.py"], 3) == ["c1", "c4", "c5"]


def test_search_narrowed_to_one_file_still_returns_its_other_hits() -> None:
    paths = ["a.py", "b.py", "a.py", "a.py"]
    assert _served(paths, 3, path_prefix="a.py") == ["c1", "c3", "c4"]
