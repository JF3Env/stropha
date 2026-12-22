"""Keep tool answers small: agents pay for every byte in their context.

Claude Code and OpenCode both show the model the structured content, so that
is what gets trimmed. Dropped fields are nulls and per-hit provenance that
``expand_chunk`` still returns in full.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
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


def _slim_node(node: dict[str, Any], *, show_repo: bool) -> dict[str, Any]:
    """One line of code instead of the first 400 characters of the function."""
    chunk = node.get("chunk")
    if node.get("file_type") != "code" or not isinstance(chunk, dict):
        return node  # the text of a doc or comment node is its answer
    first_line = next((x.strip() for x in (chunk["snippet"] or "").splitlines() if x.strip()), "")
    slim = {
        "label": node["label"],
        "source_file": node["source_file"],
        "source_location": node["source_location"],
        "repo_id": node.get("repo_id") if show_repo else None,
        "lines": f"{chunk['start_line']}-{chunk['end_line']}",
        "code": first_line[:160],
        "community": node.get("community"),
        "edge": node.get("edge"),
        "via": node.get("via"),
    }
    if chunk["rel_path"] != node["source_file"]:
        slim["chunk_path"] = chunk["rel_path"]
    return slim


def slim_graph(payload: dict[str, Any]) -> dict[str, Any]:
    """Shorten graph answers; edges name symbols and the line of the call."""
    slim = dict(payload)
    labels: dict[str, str] = {}
    node_keys = ("callers", "related", "tests", "members")
    repos = {n.get("repo_id") for key in node_keys for n in payload.get(key) or []}
    for key in node_keys:
        nodes = payload.get(key)
        if isinstance(nodes, list):
            labels.update({n["node_id"]: n["label"] for n in nodes if "node_id" in n})
            slim[key] = [_slim_node(n, show_repo=len(repos) > 1) for n in nodes]
    if "members" in slim:  # the group is already named at the top
        slim["members"] = [
            {k: v for k, v in n.items() if k != "community"} for n in slim["members"]
        ]
    if payload.get("resolved_node") and payload.get("symbol"):
        labels[payload["resolved_node"]] = payload["symbol"]
    if isinstance(payload.get("edges"), list):
        slim["edges"] = [
            {
                "source": labels.get(e["source"], e["source"]),
                "relation": e["relation"],
                "target": labels.get(e["target"], e["target"]),
                "at": f"{e['source_file']}:{(e['source_location'] or '').removeprefix('L')}",
                "confidence": None if e["confidence"] == "EXTRACTED" else e["confidence"],
            }
            for e in payload["edges"]
        ]
    return slim


def slim_context(payload: dict[str, Any]) -> dict[str, Any]:
    """Send evidence once: ``bundle`` already holds every section and source."""
    if not payload.get("bundle"):
        return payload
    slim = dict(payload)
    if "sections" in slim:
        slim["sections"] = []
    if isinstance(slim.get("retrieval"), dict):
        slim["retrieval"] = {**slim["retrieval"], "sections": [], "bundle": ""}
    if isinstance(slim.get("instructions"), dict):
        slim["instructions"] = {**slim["instructions"], "sources": []}
    return slim


def _pick(entry: dict[str, Any], *keys: str) -> dict[str, Any]:
    slim = {key: entry[key] for key in keys if entry.get(key)}
    for key in ("created_at", "updated_at"):
        if key in slim:
            slim[key] = slim[key][:10]  # the day is enough
    return slim


def slim_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    """Confirm a write without repeating the text the agent has just sent."""
    entry = payload.get("entry")
    return {**payload, "entry": entry and _pick(entry, "id", "title", "kind", "key", "expires_at")}


def slim_memories(payload: dict[str, Any]) -> dict[str, Any]:
    keys = ("kind", "key", "value", "updated_at", "expires_at")
    return {**payload, "entries": [_pick(e, *keys) for e in payload["entries"]]}


def slim_episodes(payload: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "title", "summary", "touched_files", "touched_symbols", "created_at")
    return {**payload, "entries": [_pick(e, *keys) for e in payload["entries"]]}


def slim_outline(payload: dict[str, Any]) -> dict[str, Any]:
    """Agents read the lines next; nobody expanded an outline's chunk ids."""
    entries = payload.get("result")
    if not isinstance(entries, list):
        return payload
    return {**payload, "result": [{k: v for k, v in e.items() if k != "chunk_id"} for e in entries]}


_SLIMMERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "find_callers": slim_graph,
    "find_related": slim_graph,
    "find_tests_for": slim_graph,
    "get_community": slim_graph,
    "blast_radius_tool": slim_graph,
    "assemble_context": slim_context,
    "assemble_agent_context": slim_context,
    "execute_investigation": slim_context,
    "get_file_outline": slim_outline,
    "remember": slim_receipt,
    "record_episode": slim_receipt,
    "recall": slim_memories,
    "recall_episodes": slim_episodes,
}


# Tools that take the ids a search answer carries. With none of them visible
# (the core profile), the ids are 64-character noise in the agent's context.
CHUNK_ID_TOOLS = frozenset({"expand_chunk", "expand_chunks", "pin_chunks", "unpin_chunks"})
TRACE_ID_TOOLS = frozenset({"report_bad_result"})
_QUIET_SEARCH_DEFAULTS = {"spilled_count": 0, "truncated_oversize": False, "redacted_count": 0}


def _without_chunk_id(hit: Any) -> Any:
    return {k: v for k, v in hit.items() if k != "chunk_id"} if isinstance(hit, dict) else hit


def slim_search(payload: dict[str, Any], visible: frozenset[str]) -> dict[str, Any]:
    """Drop ids no visible tool can use and counters that report nothing happened.

    Agent ABBA, 90 tasks: answers 0.704 -> 0.776, prompt tokens -18%.
    """
    out = {k: v for k, v in payload.items() if _QUIET_SEARCH_DEFAULTS.get(k, ...) != v}
    if not visible & CHUNK_ID_TOOLS:
        out.pop("diversity_deferred_chunk_ids", None)
        out["results"] = [_without_chunk_id(hit) for hit in out.get("results") or []]
    if not visible & TRACE_ID_TOOLS:
        out.pop("trace_id", None)
    return out


def _without_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


def compact_output(
    output: Any,
    schema: dict[str, Any] | None,
    tool: str = "",
    visible: frozenset[str] | None = None,
) -> Any:
    """Slim one tool's answer, then drop nulls and indentation from a FastMCP ``(content, structured)`` pair.

    ``visible`` names the tools of the active profile; ``None`` means all of them.
    """
    if not (isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict)):
        return output
    full = _SLIMMERS[tool](output[1]) if tool in _SLIMMERS else output[1]
    if tool == "search_code" and visible is not None:
        full = slim_search(full, visible)
    elif tool == "get_symbol" and visible is not None and not visible & CHUNK_ID_TOOLS:
        # ABBA, 90 tasks: same answers (0.889 vs 0.884), prompt tokens -5%.
        full = {**full, "result": [_without_chunk_id(hit) for hit in full.get("result") or []]}
    structured = _without_nulls(full)
    if schema is not None:
        try:
            jsonschema.validate(structured, schema)
        except jsonschema.ValidationError:
            structured = full  # a required field is null here: keep them all
    text = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
    return [TextContent(type="text", text=text)], structured
