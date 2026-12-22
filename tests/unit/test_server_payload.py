"""Tool answers carry no nulls, indentation, or repeated provenance."""

from __future__ import annotations

import json

import pytest

from stropha.server_models import RepoInfo, SearchResult
from stropha.server_payload import compact_output, slim_hit


def test_slim_hit_keeps_what_opens_the_file() -> None:
    hit = SearchResult(
        rank=1,
        score=0.02773664727657324,
        path="a.py",
        start_line=1,
        end_line=2,
        language="python",
        kind="function",
        symbol="f",
        snippet="def f(): ...",
        chunk_id="sha256:x",
        repo=RepoInfo(normalized_key="k", url="https://x", local_path="/k", head_commit="abc"),
        streams={"dense": 0.1},
    )
    slim = slim_hit(hit).model_dump(exclude_none=True)
    assert slim["score"] == 0.0277
    assert slim["repo"] == {"normalized_key": "k", "local_path": "/k"}
    assert "streams" not in slim and slim["snippet"] == hit.snippet
    assert hit.streams  # the original stays intact


def test_compact_output_drops_nulls_everywhere() -> None:
    structured = {"a": None, "b": [{"c": None, "d": 0, "e": "é"}], "f": []}
    content, compact = compact_output((["old"], structured), {"type": "object"})
    assert compact == {"b": [{"d": 0, "e": "é"}], "f": []}
    assert content[0].text == '{"b":[{"d":0,"e":"é"}],"f":[]}'
    assert json.loads(content[0].text) == compact


def test_compact_output_keeps_nulls_the_schema_requires() -> None:
    schema = {"type": "object", "required": ["a"]}
    structured = {"a": None, "b": None}
    assert compact_output(([], structured), schema)[1] == structured


@pytest.mark.parametrize("output", [["text"], {"a": None}])
def test_compact_output_passes_other_shapes_through(output: object) -> None:
    assert compact_output(output, None) is output


def _node(name: str, *, repo_id: int = 1, file_type: str = "code") -> dict:
    return {
        "node_id": f"1:{name}",
        "label": f"{name}()",
        "file_type": file_type,
        "source_file": "src/a.py",
        "source_location": "L3",
        "repo_id": repo_id,
        "chunk": {
            "rel_path": "src/a.py",
            "start_line": 3,
            "end_line": 90,
            "snippet": f"\ndef {name}(x):\n    return 1",
        },
    }


def _slim(tool: str, structured: dict) -> dict:
    return compact_output(([], structured), None, tool)[1]


def test_graph_answers_name_symbols_and_show_one_line_of_code() -> None:
    edge = {
        "source": "1:save",
        "target": "1:commit",
        "relation": "calls",
        "confidence": "EXTRACTED",
        "source_file": "src/a.py",
        "source_location": "L40",
    }
    full = {
        "symbol": "commit",
        "resolved_node": "1:commit",
        "callers": [_node("save")],
        "edges": [edge, {**edge, "confidence": "INFERRED"}],
    }
    slim = _slim("find_callers", full)
    assert slim["callers"] == [
        {
            "label": "save()",
            "source_file": "src/a.py",
            "source_location": "L3",
            "lines": "3-90",
            "code": "def save(x):",
        }
    ]
    call = {"source": "save()", "relation": "calls", "target": "commit", "at": "src/a.py:40"}
    assert slim["edges"] == [call, {**call, "confidence": "INFERRED"}]
    assert "node_id" in full["callers"][0]  # the original stays intact


def test_graph_answers_keep_prose_and_tell_repositories_apart() -> None:
    doc = _node("why", file_type="rationale")
    slim = _slim("find_related", {"related": [doc, _node("f", repo_id=2)]})
    assert slim["related"][0] == doc
    assert slim["related"][1]["repo_id"] == 2


def test_context_answers_carry_the_evidence_once() -> None:
    inner = {"bundle": "text", "sections": [{"hits": [1]}], "total_tokens": 9}
    full = {"bundle": "all", "retrieval": inner, "instructions": {"sources": [1], "n": 2}}
    assert _slim("assemble_agent_context", full) == {
        "bundle": "all",
        "retrieval": {"bundle": "", "sections": [], "total_tokens": 9},
        "instructions": {"sources": [], "n": 2},
    }
    assert _slim("assemble_context", inner)["sections"] == []
    empty = {"bundle": "", "sections": [{"hits": [1]}]}
    assert _slim("assemble_context", empty) == empty


def test_outlines_leave_out_chunk_ids() -> None:
    from stropha.server_models import OutlineEntry

    entry = {"chunk_id": "sha256:" + "a" * 64, "kind": "method", "symbol": "A.b"}
    entry |= {"start_line": 3, "end_line": 9}
    schema = {
        "type": "object",
        "properties": {"result": {"type": "array", "items": OutlineEntry.model_json_schema()}},
    }
    _, sent = compact_output(([], {"result": [entry]}), schema, "get_file_outline")
    assert sent == {"result": [{"kind": "method", "symbol": "A.b", "start_line": 3, "end_line": 9}]}


def _search_answer() -> dict[str, object]:
    hit = {"rank": 1, "path": "a.py", "snippet": "def a(): ...", "chunk_id": "sha256:" + "0" * 64}
    return {
        "results": [hit],
        "total_candidates": 1,
        "query": "a",
        "spilled_count": 0,
        "truncated_oversize": False,
        "redacted_count": 2,
        "diversity_deferred_chunk_ids": [],
        "trace_id": "t1",
    }


def test_search_drops_ids_no_visible_tool_can_use() -> None:
    _, out = compact_output(([], _search_answer()), None, "search_code", visible=frozenset())
    assert "chunk_id" not in out["results"][0] and "trace_id" not in out
    assert "diversity_deferred_chunk_ids" not in out
    # Counters at their quiet default say nothing; a real count stays.
    assert "spilled_count" not in out and "truncated_oversize" not in out
    assert out["redacted_count"] == 2


def test_search_keeps_ids_when_a_tool_takes_them() -> None:
    visible = frozenset({"expand_chunk", "report_bad_result"})
    _, out = compact_output(([], _search_answer()), None, "search_code", visible=visible)
    assert out["results"][0]["chunk_id"].startswith("sha256:") and out["trace_id"] == "t1"
    _, unscoped = compact_output(([], _search_answer()), None, "search_code")
    assert unscoped["results"][0]["chunk_id"] and unscoped["spilled_count"] == 0


def test_symbol_hits_drop_chunk_ids_only_without_a_tool_for_them() -> None:
    answer = {"result": [{"path": "a.py", "symbol": "a", "chunk_id": "sha256:1"}]}
    _, out = compact_output(([], answer), None, "get_symbol", visible=frozenset())
    assert out["result"] == [{"path": "a.py", "symbol": "a"}]
    shown = frozenset({"expand_chunk"})
    _, kept = compact_output(([], answer), None, "get_symbol", visible=shown)
    assert kept["result"][0]["chunk_id"] == "sha256:1"
