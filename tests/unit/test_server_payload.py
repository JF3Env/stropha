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
