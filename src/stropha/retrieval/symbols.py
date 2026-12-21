"""Find a symbol by name, including names that have no chunk of their own.

Only functions and classes are chunk symbols. Constants, fields, type aliases
and classes from libraries appear just as text, so an answer built from chunk
symbols alone tells the agent that they do not exist.
"""

from __future__ import annotations

import re
from typing import Any

from ..models import SearchHit
from .graph import _NOT_CODE, _like

SNIPPET_LINES = 6
_NAME = re.compile(r"[\w$]{2,}")
_IMPORT = re.compile(
    r"^\s*(?:(?:import|from|use|using|package|require)\b|#include|export\s*(?:\{|\*))"
)
_KEYWORD = (
    r"\b(?:const|let|var|val|static|final|type|typedef|using|enum|struct|trait|interface|class"
    r"|object|record|union|module|namespace|def|fn|func|function|fun|message|define)\b"
)
_NOT_A_TYPE = frozenset(
    ["return", "new", "await", "throw", "yield", "else", "case", "in", "of", "and", "or", "not", "if", "del", "delete", "assert", "raise", "global", "nonlocal", "goto", "typeof"]
)


def _qualified(symbol: str) -> tuple[str, str]:
    """Split ``pkg::Class#name()`` into its qualifier and its last name."""
    text = re.sub(r"\(.*\)$", "", symbol.strip())
    parts = [part for part in re.split(r"::|->|[.#/]", text) if part]
    return (parts[-2] if len(parts) > 1 else "", parts[-1] if parts else "")


class _Declaration:
    """Recognise the line that gives a name its value or type."""

    def __init__(self, name: str) -> None:
        word = rf"(?<![\w$]){re.escape(name)}(?![\w$])"
        self.word = re.compile(word)
        self._after_keyword = re.compile(rf"{_KEYWORD}[^=({{;]*?{word}(?!\s*[.,)])")
        self._assigned = re.compile(
            rf"^\s*(?:(?:self|this|exports|module\.exports)\.)?{word}\s*(?::[^=]+)?=(?![=>])"
        )
        self._typed = re.compile(rf"^\s*(?:\w+\s+)*{word}[?!]?\s*:\s*[^\s,{{][^,]*;?$")
        # "obj.name = function (", "name: async (a) =>"
        self._function = re.compile(
            rf"""^\s*(?:[\w$]+\.)*["']?{word}["']?\s*[:=]\s*(?:async\s*)?(?:function\b|\([^()]*\)\s*=>)"""
        )
        self._after_type = re.compile(
            rf"^\s*(?:@\w+\s+)*([\w.]+)[\w.<>\[\],&*? ]*\s[*&]*{word}\s*(?:=(?!=)|;)"
        )

    def __call__(self, line: str) -> bool:
        if not self.word.search(line) or _IMPORT.match(line):
            return False
        if self._after_keyword.search(line) or self._function.match(line):
            return True
        if line.rstrip().endswith(","):
            return False
        if self._assigned.match(line) or self._typed.match(line):
            return True
        typed = self._after_type.match(line)
        return typed is not None and typed[1] not in _NOT_A_TYPE


def _in_text(
    storage: Any, symbol: str, limit: int, repo_id: int | None, *, usages: bool
) -> list[SearchHit]:
    qualifier, name = _qualified(symbol)
    if not _NAME.fullmatch(name):
        return []
    scope = " AND repo_id = ?" if repo_id is not None else ""
    rows = storage._conn.execute(
        "SELECT chunk_id, rel_path, symbol, start_line, end_line, content FROM chunks "
        f"WHERE content LIKE ? ESCAPE '\\'{scope} "
        f"AND language NOT IN ({','.join('?' * len(_NOT_CODE))}) "
        "ORDER BY rel_path, end_line - start_line LIMIT 2000",
        (f"%{_like(name)}%", *(() if repo_id is None else (repo_id,)), *_NOT_CODE),
    ).fetchall()
    declares = _Declaration(name)
    found: dict[tuple[str, int], tuple[tuple[Any, ...], Any, int, bool]] = {}
    for row in rows:
        lines = row["content"].splitlines()
        # The class around a member names the same qualifier the caller used.
        unrelated = bool(qualifier) and qualifier not in f"{row['symbol']} {row['content']}"
        for offset, line in enumerate(lines):
            if not declares.word.search(line) or _IMPORT.match(line):
                continue
            declared = declares(line)
            if not declared and not usages:
                continue
            path, number = row["rel_path"], int(row["start_line"]) + offset
            indent = len(line) - len(line.lstrip())
            order = (not declared, unrelated, "test" in path.lower(), indent, path, number)
            # Rows come smallest chunk first, which is the closest container.
            found.setdefault((path, number), (order, row, offset, declared))
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for order, row, offset, declared in sorted(found.values(), key=lambda item: item[0]):
        if order[0] and hits and hits[0].kind == "declaration":
            break
        if row["rel_path"] in seen:
            continue
        hit = storage.lookup_by_chunk_id(row["chunk_id"])
        if hit is None:
            continue
        seen.add(row["rel_path"])
        lines = row["content"].splitlines()[offset : offset + SNIPPET_LINES]
        start = int(row["start_line"]) + offset
        hits.append(
            hit.model_copy(
                update={
                    "rank": len(hits) + 1,
                    "score": 1.0 if declared else 0.5,
                    "kind": "declaration" if declared else "usage",
                    "symbol": name if declared else row["symbol"],
                    "start_line": start,
                    "end_line": start + len(lines) - 1,
                    "snippet": "\n".join(line[:160] for line in lines),
                }
            )
        )
        if len(hits) >= limit:
            break
    return hits


def find_symbol(
    storage: Any, symbol: str, *, limit: int, repo_id: int | None = None, usages: bool = True
) -> list[SearchHit]:
    """Chunks named ``symbol``, else where the text declares it, else where it is used.

    ``kind`` is ``declaration`` or ``usage`` for hits that come from the text.
    """
    scope: dict[str, Any] = {} if repo_id is None else {"repo_id": repo_id}
    partial: list[SearchHit] = storage.lookup_by_symbol(symbol, limit=limit, **scope)
    qualifier, name = _qualified(symbol)
    for query in dict.fromkeys((symbol, f"{qualifier}.{name}" if qualifier else name, name)):
        hits = partial if query == symbol else storage.lookup_by_symbol(query, limit=limit, **scope)
        if any(f".{hit.symbol}".lower().endswith(f".{query}".lower()) for hit in hits):
            return list(hits)
    found = _in_text(storage, symbol, limit, repo_id, usages=usages)
    if partial and found and found[0].kind == "usage":
        found = []
    merged = [*found, *partial][:limit]
    return [hit.model_copy(update={"rank": rank}) for rank, hit in enumerate(merged, start=1)]
