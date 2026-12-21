"""Snippets of long chunks show the lines that match the query."""

from __future__ import annotations

from typing import Any

import pytest

from stropha.models import SearchHit
from stropha.retrieval.snippets import SNIPPET_CHARS, focus, focus_snippets

FILLER = [f"    step_{i} = prepare(value_{i})" for i in range(40)]
CODE = "\n".join(
    ["def handle(request):", *FILLER, "    if retryLimit > 3:", "        raise TooManyAttempts()"]
)


def _hit(snippet: str) -> SearchHit:
    return SearchHit(
        chunk_id="c1",
        rank=1,
        score=1.0,
        rel_path="a.py",
        language="python",
        kind="function",
        symbol="handle",
        start_line=100,
        end_line=142,
        snippet=snippet,
    )


class _Store:
    def __init__(self, row: Any) -> None:
        self._row = row

    def get_chunk_by_id(self, chunk_id: str) -> Any:
        if isinstance(self._row, Exception):
            raise self._row
        return self._row


def test_focus_keeps_the_signature_and_shows_the_matching_lines() -> None:
    text = focus(CODE, "where is the retry limit checked", 100)
    assert text is not None and len(text) <= SNIPPET_CHARS
    first, marker, *body = text.splitlines()
    assert first == "def handle(request):"
    assert "    if retryLimit > 3:" in body
    # The marker names the file line of the first line shown.
    line = int(marker.removeprefix("… line ").removesuffix(":"))
    assert CODE.splitlines()[line - 100] == body[0]


@pytest.mark.parametrize("query", ["handle request", "nothing matches this", ""])
def test_focus_keeps_the_default_when_the_start_is_best(query: str) -> None:
    assert focus(CODE, query, 100) is None


def test_only_cut_snippets_change_and_failures_keep_the_original() -> None:
    query = "retry limit"
    cut, whole = _hit("def handle(request):…"), _hit("def handle(request): pass")
    changed, same = focus_snippets(_Store({"content": CODE}), [cut, whole], query)
    assert "retryLimit" in (changed.snippet or "") and same is whole
    for row in (None, {"content": ""}, RuntimeError("offline")):
        assert focus_snippets(_Store(row), [cut], query) == [cut]
