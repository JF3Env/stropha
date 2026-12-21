"""Show the part of a long chunk that answers the query.

Storage cuts snippets at the first 480 characters, which for a long function is
the signature and the docstring. This keeps the first line, so the reader knows
what the code is, and spends the rest on the lines that match the query.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from ..logging import get_logger
from ..models import SearchHit

log = get_logger(__name__)

SNIPPET_CHARS = 480
_WORD = re.compile(r"[^\W_]{3,}")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _terms(text: str) -> set[str]:
    """Lower-case words, with identifiers split and plural endings dropped."""
    return {word.lower().rstrip("s") for word in _WORD.findall(_CAMEL.sub(" ", text))}


def rank_by_words(query: str, texts: Sequence[str]) -> list[int]:
    """Positions of the texts that share words with the query, best first.

    Rare words count more, and texts far behind the best one are left out.
    """
    wanted = _terms(query)
    found = [wanted & _terms(text) for text in texts]
    counts = Counter(term for terms in found for term in terms)
    scores = [sum(1 / counts[term] ** 0.5 for term in terms) for terms in found]
    least = max(scores, default=0) * 0.4
    order = sorted(range(len(texts)), key=lambda i: -scores[i])
    return [i for i in order if scores[i] > 0 and scores[i] >= least]


def focus(content: str, query: str, start_line: int, limit: int = SNIPPET_CHARS) -> str | None:
    """Return a snippet around the best lines, or ``None`` to keep the default."""
    lines = content.splitlines()
    wanted = _terms(query)
    matches = [wanted & _terms(line) for line in lines]
    counts: dict[str, int] = {}
    for found in matches:
        for term in found:
            counts[term] = counts.get(term, 0) + 1

    def score(first: int, last: int) -> float:
        # A word on every line says little about any of them.
        return sum(1 / counts[term] ** 0.5 for term in set().union(*matches[first:last]))

    def window(first: int, room: int) -> int:
        last = first
        while last < len(lines) and room >= len(lines[last]) + 1:
            room -= len(lines[last]) + 1
            last += 1
        return last

    head_end = window(0, limit)
    best_score, best = score(0, head_end), 0
    room = limit - len(lines[0]) - 20
    for first in range(1, len(lines)):
        if not matches[first]:
            continue
        value = score(0, 1) + score(first, window(first, room))
        if value > best_score * 1.2:
            best_score, best = value, first
    if best == 0:
        return None
    # Two lines of lead-in read better than starting on the match itself.
    lead = best
    while lead > max(1, best - 2) and window(lead - 1, room) > best:
        lead -= 1
    if score(lead, window(lead, room)) < score(best, window(best, room)):
        lead = best
    body = "\n".join(lines[lead : window(lead, room)])
    return f"{lines[0]}\n… line {start_line + lead}:\n{body}…"


def focus_snippets(storage: Any, hits: Sequence[SearchHit], query: str) -> list[SearchHit]:
    """Refocus the snippets that storage had to cut."""
    focused: list[SearchHit] = []
    for hit in hits:
        snippet = None
        if hit.snippet and hit.snippet.endswith("…"):
            try:
                row = storage.get_chunk_by_id(hit.chunk_id)
                content = row.get("content") if isinstance(row, dict) else None
                if isinstance(content, str) and content.strip():
                    snippet = focus(content, query, hit.start_line)
            except Exception as exc:
                log.warning("snippets.focus_failed", chunk_id=hit.chunk_id, error=str(exc))
        focused.append(hit.model_copy(update={"snippet": snippet}) if snippet else hit)
    return focused
