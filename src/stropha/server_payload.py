"""Keep tool answers small: agents pay for every byte in their context.

Claude Code and OpenCode both show the model the structured content, so that
is what gets trimmed. Dropped fields are nulls and per-hit provenance that
``expand_chunk`` still returns in full.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import jsonschema  # type: ignore[import-untyped]
from mcp.types import ContentBlock, TextContent

from .server_models import RepoInfo, SearchResult

ToolOutput = Sequence[ContentBlock] | dict[str, Any]


def slim_hit(hit: SearchResult) -> SearchResult:
    """Keep what an agent needs to pick a hit and open it."""
    repo = hit.repo
    return hit.model_copy(
        update={
            "score": round(hit.score, 4),
            "source": None,
            "streams": None,
            "repo": repo
            and RepoInfo(normalized_key=repo.normalized_key, local_path=repo.local_path),
        }
    )


def _without_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


def compact_output(output: Any, schema: dict[str, Any] | None) -> Any:
    """Drop nulls and indentation from a FastMCP ``(content, structured)`` pair."""
    if not (isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict)):
        return output
    structured = _without_nulls(output[1])
    if schema is not None:
        try:
            jsonschema.validate(structured, schema)
        except jsonschema.ValidationError:
            structured = output[1]  # a required field is null here: keep them all
    text = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
    return [TextContent(type="text", text=text)], structured
