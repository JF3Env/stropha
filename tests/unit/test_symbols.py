"""get_symbol also finds names that are not chunk symbols."""

from __future__ import annotations

import pytest

from stropha.models import Chunk
from stropha.retrieval.symbols import _Declaration, _qualified, find_symbol
from stropha.storage import Storage


@pytest.mark.parametrize(
    ("line", "declares"),
    [
        ("LIMIT = 3", True),
        ("LIMIT: int = 3", True),
        ("    LIMIT: str", True),
        ("  self.LIMIT = 3", True),
        ("export const LIMIT: number = 3;", True),
        ("export type LIMIT = string | null;", True),
        ("  private static final Map<String, Integer> LIMIT = new HashMap<>();", True),
        ("  private Long LIMIT;", True),
        ("#define LIMIT 3", True),
        ("pub const LIMIT: usize = 3;", True),
        ("enum LIMIT {", True),
        ("Foo.prototype.LIMIT = function (a, b) {", True),
        ("  LIMIT: function (a, b) {", True),
        ("  'LIMIT': async (a) => a,", True),
        ("from a import LIMIT", False),
        ("import { LIMIT } from './a';", False),
        ("const { LIMIT } = require('./a');", False),
        ("const x = LIMIT;", False),
        ("return LIMIT;", False),
        ("if LIMIT == 3:", False),
        ("    LIMIT=3,", False),
        ("x = foo(LIMIT)", False),
        ("MY_LIMIT = 3", False),
    ],
)
def test_declaration_lines(line: str, declares: bool) -> None:
    assert _Declaration("LIMIT")(line) is declares


@pytest.mark.parametrize(
    ("symbol", "parts"),
    [
        ("Foo", ("", "Foo")),
        ("a.b.Foo", ("b", "Foo")),
        ("Foo::bar()", ("Foo", "bar")),
        ("Foo#bar(int, String)", ("Foo", "bar")),
        ("", ("", "")),
    ],
)
def test_qualified_names(symbol: str, parts: tuple[str, str]) -> None:
    assert _qualified(symbol) == parts


def _add(storage: Storage, path: str, symbol: str | None, content: str, start: int = 1) -> None:
    storage.upsert_chunk(
        Chunk(
            chunk_id=f"{path}:{start}",
            rel_path=path,
            language="python",
            kind="function" if symbol else "code",
            symbol=symbol,
            parent_chunk_id=None,
            start_line=start,
            end_line=start + content.count("\n"),
            content=content,
            content_hash=f"{path}:{start}",
        ),
        [0.0] * 4,
        embedding_model="t",
        embedding_dim=4,
    )
    storage.commit()


def test_find_symbol_prefers_names_then_declarations_then_usages(tmp_path) -> None:
    with Storage(tmp_path / "i.db", embedding_dim=4) as storage:
        _add(storage, "a.py", None, "import os\n\nMAX_TRIES = 3\nOTHER = 1", 5)
        _add(storage, "b.py", "retry", "def retry():\n    return MAX_TRIES + Library()")
        _add(storage, "c.py", "check_max_tries", "def check_max_tries():\n    pass")
        first, second = find_symbol(storage, "MAX_TRIES", limit=5)
        assert (first.rel_path, first.start_line, first.kind) == ("a.py", 7, "declaration")
        assert first.snippet.startswith("MAX_TRIES = 3")
        assert second.symbol == "check_max_tries"

        assert [h.symbol for h in find_symbol(storage, "module.retry()", limit=5)] == ["retry"]

        (usage,) = find_symbol(storage, "Library", limit=5)
        assert (usage.kind, usage.symbol, usage.start_line) == ("usage", "retry", 2)
        assert find_symbol(storage, "Library", limit=5, usages=False) == []
        assert find_symbol(storage, "Nowhere", limit=5) == []
