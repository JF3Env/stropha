"""Unit tests for ``stropha.retrieval.graph`` — find_callers / find_related /
get_community / find_rationale.

Per RFC §9 Fase 1.5b critério de saída: ``find_callers("StudyService.submitAnswer")``
returns ≥1 caller correctly. We replicate the structure with a synthetic graph
seeded directly into the SQLite mirror (no graphify CLI required for tests).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stropha.ingest.git_meta import RepoIdentity
from stropha.ingest.graphify_loader import GraphifyLoader
from stropha.models import Chunk
from stropha.retrieval.graph import (
    find_callers,
    find_rationale,
    find_related,
    get_community,
    graph_loaded,
    has_rationale_edges,
    resolve_symbol_to_node,
)
from stropha.storage import Storage

# --------------------------------------------------------------------------- helpers


def _seed_graph(storage: Storage, graph_path: Path,
                nodes: list[dict], edges: list[dict],
                communities: dict | None = None,
                community_labels: dict | None = None,
                repo_id: int | None = None) -> None:
    """Write a graph file and load it into the storage mirror."""
    payload: dict = {"nodes": nodes, "links": edges}
    if communities is not None:
        payload["communities"] = communities
    if community_labels is not None:
        payload["community_labels"] = community_labels
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_text(json.dumps(payload), encoding="utf-8")
    GraphifyLoader(storage, graph_path.parent.parent, repo_id=repo_id).load()


def _repo(storage: Storage, root: Path, key: str) -> int:
    return storage.register_repo(
        RepoIdentity(
            normalized_key=key,
            remote_url=None,
            root_path=root,
            default_branch="main",
            head_commit="abc",
        )
    )


def _symbol_chunk(storage: Storage, repo_id: int, chunk_id: str, symbol: str) -> None:
    storage.upsert_chunk(
        Chunk(
            chunk_id=chunk_id,
            rel_path="src/shared.py",
            language="python",
            kind="function",
            symbol=symbol,
            parent_chunk_id=None,
            start_line=1,
            end_line=2,
            content=f"def {chunk_id.replace('-', '_')}(): pass",
            content_hash=f"hash-{chunk_id}",
        ),
        [0.0] * 4,
        "stub",
        4,
        repo_id=repo_id,
    )


@pytest.fixture
def storage(tmp_path: Path) -> Storage:
    s = Storage(tmp_path / "idx.db", embedding_dim=4)
    yield s
    s.close()


# --------------------------------------------------------------------------- gating


def test_graph_loaded_false_initially(storage: Storage) -> None:
    assert graph_loaded(storage) is False


def test_graph_loaded_true_after_load(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "a", "label": "A"}], edges=[],
    )
    assert graph_loaded(storage) is True


def test_graph_loaded_is_repository_scoped(tmp_path: Path, storage: Storage) -> None:
    repo_a = _repo(storage, tmp_path / "a", "local:a")
    repo_b = _repo(storage, tmp_path / "b", "local:b")
    _seed_graph(
        storage,
        tmp_path / "a" / "graphify-out" / "graph.json",
        nodes=[{"id": "a", "label": "A"}],
        edges=[],
        repo_id=repo_a,
    )
    assert graph_loaded(storage, repo_id=repo_a) is True
    assert graph_loaded(storage, repo_id=repo_b) is False


def test_has_rationale_edges_false_when_none(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "a", "label": "A"}, {"id": "b", "label": "B"}],
        edges=[
            {"source": "a", "target": "b", "relation": "calls", "confidence": "EXTRACTED"}
        ],
    )
    assert has_rationale_edges(storage) is False


def test_has_rationale_edges_true_when_present(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "doc", "label": "ADR-001"}, {"id": "code", "label": "MyClass"}],
        edges=[
            {"source": "doc", "target": "code", "relation": "rationale_for", "confidence": "EXTRACTED"}
        ],
    )
    assert has_rationale_edges(storage) is True


# --------------------------------------------------------------------------- symbol resolution


def test_resolve_returns_none_when_not_loaded(storage: Storage) -> None:
    assert resolve_symbol_to_node(storage, "anything") is None


def test_resolve_exact_match(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "n1", "label": "FsrsCalculator"}],
        edges=[],
    )
    assert resolve_symbol_to_node(storage, "FsrsCalculator") == "n1"


def test_resolve_dotted_suffix(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "n1", "label": "stropha.fsrs.FsrsCalculator"}],
        edges=[],
    )
    assert resolve_symbol_to_node(storage, "FsrsCalculator") == "n1"


def test_resolve_substring_fallback(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "n1", "label": "OldFsrsCalculatorImpl"}],
        edges=[],
    )
    assert resolve_symbol_to_node(storage, "Fsrs") == "n1"


def test_resolve_returns_none_when_no_match(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "n1", "label": "Foo"}], edges=[],
    )
    assert resolve_symbol_to_node(storage, "Bar") is None


def test_exact_symbol_resolution_scopes_before_limit(tmp_path: Path, storage: Storage) -> None:
    repo_a = _repo(storage, tmp_path / "a", "local:a")
    repo_b = _repo(storage, tmp_path / "b", "local:b")
    for repo_id, name in ((repo_b, "foreign"), (repo_a, "local")):
        _seed_graph(
            storage,
            tmp_path / name / "graphify-out" / "graph.json",
            nodes=[{"id": "target", "label": "Shared"}],
            edges=[],
            repo_id=repo_id,
        )
    assert resolve_symbol_to_node(storage, "Shared", repo_id=repo_a) == f"{repo_a}:target"


def test_smart_graph_and_symbol_routes_scope_duplicate_names(
    tmp_path: Path, storage: Storage,
) -> None:
    from unittest.mock import MagicMock

    from stropha.retrieval.query_router import QueryIntent, RoutedQuery
    from stropha.retrieval.smart_search import smart_search

    repo_a = _repo(storage, tmp_path / "a", "local:a")
    repo_b = _repo(storage, tmp_path / "b", "local:b")
    for repo_id, name in ((repo_b, "foreign"), (repo_a, "local")):
        _seed_graph(
            storage,
            tmp_path / name / "graphify-out" / "graph.json",
            nodes=[
                {"id": "target", "label": "Shared", "source_file": "src/shared.py"},
                {"id": "caller", "label": f"{name}_caller", "source_file": "src/shared.py"},
            ],
            edges=[
                {
                    "source": "caller",
                    "target": "target",
                    "relation": "calls",
                    "confidence": "EXTRACTED",
                }
            ],
            repo_id=repo_id,
        )
        _symbol_chunk(storage, repo_id, f"{name}-chunk", "Shared")
    storage.commit()

    router = MagicMock()
    router.route.return_value = RoutedQuery(
        intent=QueryIntent.FIND_CALLERS,
        symbol="Shared",
        original_query="what calls Shared",
        confidence=1.0,
        reason="test",
    )
    graph_result = smart_search(
        "what calls Shared",
        storage,
        MagicMock(),
        router=router,
        repo_id=repo_a,
    )
    assert [node["label"] for node in graph_result.graph_result["callers"]] == [
        "local_caller"
    ]

    router.route.return_value = RoutedQuery(
        intent=QueryIntent.GET_SYMBOL,
        symbol="Shared",
        original_query="Shared",
        confidence=1.0,
        reason="test",
    )
    symbol_result = smart_search(
        "Shared",
        storage,
        MagicMock(),
        router=router,
        top_k=1,
        repo_id=repo_a,
    )
    assert [hit.chunk_id for hit in symbol_result.hits] == ["local-chunk"]


# --------------------------------------------------------------------------- find_callers


def test_find_callers_returns_empty_when_unknown(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "x", "label": "Existing"}], edges=[],
    )
    result = find_callers(storage, "Missing")
    assert result["callers"] == []
    assert result["resolved_node"] is None


def test_find_callers_depth_1(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "target", "label": "submitAnswer"},
            {"id": "caller1", "label": "doSubmit"},
            {"id": "caller2", "label": "handleSubmit"},
            {"id": "unrelated", "label": "draw"},
        ],
        edges=[
            {"source": "caller1", "target": "target", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "caller2", "target": "target", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "target", "target": "unrelated", "relation": "calls", "confidence": "EXTRACTED"},
        ],
    )
    result = find_callers(storage, "submitAnswer")
    assert result["resolved_node"] == "target"
    caller_ids = {c["node_id"] for c in result["callers"]}
    assert caller_ids == {"caller1", "caller2"}
    assert "unrelated" not in caller_ids


def test_find_callers_respects_limit(tmp_path: Path, storage: Storage) -> None:
    nodes = [{"id": "target", "label": "T"}]
    edges = []
    for i in range(50):
        nodes.append({"id": f"c{i}", "label": f"Caller{i}"})
        edges.append({
            "source": f"c{i}", "target": "target",
            "relation": "calls", "confidence": "EXTRACTED",
        })
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=nodes, edges=edges,
    )
    result = find_callers(storage, "T", limit=5)
    assert len(result["callers"]) == 5


def test_find_callers_filters_non_calls_relation(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "target", "label": "T"},
            {"id": "ref", "label": "Ref"},
            {"id": "call", "label": "Call"},
        ],
        edges=[
            {"source": "ref", "target": "target", "relation": "references", "confidence": "EXTRACTED"},
            {"source": "call", "target": "target", "relation": "calls", "confidence": "EXTRACTED"},
        ],
    )
    result = find_callers(storage, "T")
    ids = {c["node_id"] for c in result["callers"]}
    assert ids == {"call"}


def test_find_callers_filters_non_extracted(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "target", "label": "T"},
            {"id": "ext", "label": "Ext"},
            {"id": "inf", "label": "Inf"},  # INFERRED - filtered by default loader
        ],
        edges=[
            {"source": "ext", "target": "target", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "inf", "target": "target", "relation": "calls", "confidence": "INFERRED"},
        ],
    )
    # Default loader filters INFERRED, so only `ext` survives.
    result = find_callers(storage, "T")
    ids = {c["node_id"] for c in result["callers"]}
    assert ids == {"ext"}


# --------------------------------------------------------------------------- find_related


def test_find_related_returns_neighbors(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "x", "label": "X"},
            {"id": "neigh1", "label": "Neigh1"},
            {"id": "neigh2", "label": "Neigh2"},
            {"id": "far", "label": "Far"},
        ],
        edges=[
            {"source": "x", "target": "neigh1", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "neigh2", "target": "x", "relation": "imports", "confidence": "EXTRACTED"},
            {"source": "far", "target": "neigh1", "relation": "calls", "confidence": "EXTRACTED"},
        ],
    )
    result = find_related(storage, "X", depth=1)
    ids = {n["node_id"] for n in result["related"]}
    assert {"neigh1", "neigh2"} <= ids
    assert "far" not in ids  # depth=1, far is depth-2


def test_find_related_depth_2_reaches_far(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "x", "label": "X"},
            {"id": "mid", "label": "Mid"},
            {"id": "far", "label": "Far"},
        ],
        edges=[
            {"source": "x", "target": "mid", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "mid", "target": "far", "relation": "calls", "confidence": "EXTRACTED"},
        ],
    )
    result = find_related(storage, "X", depth=2)
    ids = {n["node_id"] for n in result["related"]}
    assert "far" in ids


def test_find_related_relations_filter(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "x", "label": "X"},
            {"id": "called", "label": "Called"},
            {"id": "implemented", "label": "Implemented"},
        ],
        edges=[
            {"source": "x", "target": "called", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "x", "target": "implemented", "relation": "implements", "confidence": "EXTRACTED"},
        ],
    )
    result = find_related(storage, "X", relations=("calls",))
    ids = {n["node_id"] for n in result["related"]}
    assert ids == {"called"}


# --------------------------------------------------------------------------- get_community


def test_get_community_returns_peers(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "a", "label": "A"},
            {"id": "b", "label": "B"},
            {"id": "c", "label": "C"},
            {"id": "d", "label": "D"},
        ],
        edges=[],
        communities={"0": ["a", "b"], "1": ["c", "d"]},
        community_labels={"0": "Auth", "1": "Storage"},
    )
    result = get_community(storage, "A")
    assert result["community"]["id"] == 0
    assert result["community"]["label"] == "Auth"
    ids = {m["node_id"] for m in result["members"]}
    assert ids == {"a", "b"}


def test_get_community_by_id(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "a", "label": "A"},
            {"id": "b", "label": "B"},
        ],
        edges=[],
        communities={"5": ["a", "b"]},
        community_labels={"5": "Cluster5"},
    )
    result = get_community(storage, 5)
    assert result["community"]["id"] == 5
    assert {m["node_id"] for m in result["members"]} == {"a", "b"}


def test_get_community_unknown_returns_empty(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "a", "label": "A"}], edges=[],
        communities={"0": ["a"]},
    )
    result = get_community(storage, 999)
    assert result["members"] == []


# --------------------------------------------------------------------------- find_rationale


def test_find_rationale_returns_explaining_docs(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "code", "label": "MyClass", "file_type": "code"},
            {"id": "adr", "label": "ADR-001", "file_type": "document"},
            {"id": "spec", "label": "system-spec", "file_type": "document"},
        ],
        edges=[
            {"source": "adr", "target": "code", "relation": "rationale_for", "confidence": "EXTRACTED", "confidence_score": 0.9},
            {"source": "spec", "target": "code", "relation": "rationale_for", "confidence": "EXTRACTED", "confidence_score": 0.7},
        ],
    )
    result = find_rationale(storage, "MyClass")
    ids = [n["node_id"] for n in result["rationale"]]
    # Sorted by confidence_score DESC
    assert ids == ["adr", "spec"]


def test_find_rationale_empty_when_no_edges(tmp_path: Path, storage: Storage) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "code", "label": "X"}], edges=[],
    )
    result = find_rationale(storage, "X")
    assert result["rationale"] == []


# --------------------------------------------------------------------------- trace_feature


def test_trace_feature_returns_empty_for_unknown_feature(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import trace_feature

    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "x", "label": "totally_unrelated"}], edges=[],
    )
    result = trace_feature(storage, "submit answer mastery")
    assert result["entries"] == []
    assert result["paths"] == []


def test_trace_feature_picks_token_match_entry_point(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import trace_feature

    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "step", "label": "user_submits_answer_step",
             "source_file": "steps/answer.py", "source_location": "L10"},
            {"id": "ctrl", "label": "AnswerController.submit",
             "source_file": "src/controllers.py", "source_location": "L40"},
            {"id": "svc", "label": "StudyService.submit_answer",
             "source_file": "src/study.py", "source_location": "L77"},
            {"id": "fsrs", "label": "FsrsCalculator.update_mastery",
             "source_file": "src/fsrs.py", "source_location": "L120"},
            {"id": "noise", "label": "draw_chart",
             "source_file": "src/ui.py", "source_location": "L1"},
        ],
        edges=[
            {"source": "step", "target": "ctrl", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "ctrl", "target": "svc", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "svc", "target": "fsrs", "relation": "calls", "confidence": "EXTRACTED"},
        ],
    )
    result = trace_feature(storage, "user submits answer", max_depth=4)
    entry_ids = [e["node_id"] for e in result["entries"]]
    assert "step" in entry_ids
    # The chain should include step → ctrl → svc → fsrs (the full DFS path).
    chain_ids = {n["node_id"] for p in result["paths"] for n in p["chain"]}
    assert {"step", "ctrl", "svc"} <= chain_ids


def test_trace_feature_respects_max_depth(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import trace_feature

    nodes = [{"id": f"n{i}", "label": f"feature_chain_{i}",
              "source_file": "f.py", "source_location": f"L{i}"} for i in range(8)]
    edges = [
        {"source": f"n{i}", "target": f"n{i+1}", "relation": "calls", "confidence": "EXTRACTED"}
        for i in range(7)
    ]
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=nodes, edges=edges,
    )
    result = trace_feature(storage, "feature_chain_0", max_depth=2)
    chain = result["paths"][0]["chain"]
    # Entry + at most 2 levels deep
    assert len(chain) <= 4


# --------------------------------------------------------------------------- find_tests_for


def test_find_tests_for_empty_when_unknown(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import find_tests_for

    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "x", "label": "X"}], edges=[],
    )
    result = find_tests_for(storage, "Missing")
    assert result["tests"] == []
    assert result["resolved_node"] is None


def test_find_tests_for_filters_to_test_paths(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import find_tests_for

    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "tgt", "label": "submit_answer", "source_file": "src/study.py"},
            # tests under tests/ — should match
            {"id": "t1", "label": "test_submits", "source_file": "tests/test_study.py"},
            # Production code that also calls it — should NOT match
            {"id": "prod", "label": "Controller.do", "source_file": "src/controller.py"},
            # Spec file in JS convention — should match
            {"id": "t2", "label": "submitsCorrectly", "source_file": "ui/answer.spec.ts"},
        ],
        edges=[
            {"source": "t1", "target": "tgt", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "prod", "target": "tgt", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "t2", "target": "tgt", "relation": "references", "confidence": "EXTRACTED"},
        ],
    )
    result = find_tests_for(storage, "submit_answer")
    ids = {t["node_id"] for t in result["tests"]}
    assert ids == {"t1", "t2"}
    assert "prod" not in ids


def test_find_tests_for_custom_patterns(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import find_tests_for

    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "tgt", "label": "X"},
            # Kotlin convention — no default pattern matches
            {"id": "kspec", "label": "XSpec", "source_file": "src/test/kotlin/XSpec.kt"},
        ],
        edges=[
            {"source": "kspec", "target": "tgt", "relation": "tests", "confidence": "EXTRACTED"},
        ],
    )
    # Default patterns include "/test/" so this matches via that alone
    result = find_tests_for(storage, "X")
    assert {t["node_id"] for t in result["tests"]} == {"kspec"}

    # But custom patterns can narrow
    result2 = find_tests_for(storage, "X", test_path_patterns=("Spec.kt",))
    assert {t["node_id"] for t in result2["tests"]} == {"kspec"}


def test_find_tests_for_drops_inferred_edges(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import find_tests_for

    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "tgt", "label": "T"},
            {"id": "tx", "label": "test_x", "source_file": "tests/test_x.py"},
        ],
        edges=[
            {"source": "tx", "target": "tgt", "relation": "calls", "confidence": "INFERRED"},
        ],
    )
    # Default loader filters INFERRED → no rows present, find returns empty
    result = find_tests_for(storage, "T")
    assert result["tests"] == []


def test_trace_feature_breaks_cycles(tmp_path: Path, storage: Storage) -> None:
    from stropha.retrieval.graph import trace_feature

    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "a", "label": "submit_action_a"},
            {"id": "b", "label": "submit_action_b"},
        ],
        edges=[
            {"source": "a", "target": "b", "relation": "calls", "confidence": "EXTRACTED"},
            {"source": "b", "target": "a", "relation": "calls", "confidence": "EXTRACTED"},  # cycle
        ],
    )
    # Should not infinite loop or duplicate.
    result = trace_feature(storage, "submit action", max_depth=10)
    [n["node_id"] for p in result["paths"] for n in p["chain"]]
    # Each node visited at most once per entry path
    for path in result["paths"]:
        ids = [n["node_id"] for n in path["chain"]]
        assert len(ids) == len(set(ids))


# --------------------------------------------------------------------------- names and text call sites


def _file_chunk(storage: Storage, path: str, symbol: str, content: str, language: str) -> None:
    storage.upsert_chunk(
        Chunk(
            chunk_id=f"{path}:{symbol}",
            rel_path=path,
            language=language,
            kind="function",
            symbol=symbol,
            parent_chunk_id=None,
            start_line=10,
            end_line=10 + content.count("\n"),
            content=content,
            content_hash=f"hash-{path}-{symbol}",
        ),
        [0.0] * 4,
        "stub",
        4,
    )


def _seed_same_names(storage: Storage, tmp_path: Path) -> None:
    calls = {"relation": "calls", "confidence": "EXTRACTED"}
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[
            {"id": "cases_yaml_reconnect", "label": "reconnect", "source_file": "cases.yaml"},
            {"id": "db_pool_reconnect", "label": ".reconnect()", "source_file": "src/db.py"},
            {"id": "ui_socket_reconnect", "label": ".reconnect()", "source_file": "src/ui.py"},
            {"id": "caller", "label": "start()", "source_file": "src/main.py"},
        ],
        edges=[{"source": "caller", "target": "db_pool_reconnect", **calls}],
    )


def test_resolve_prefers_the_called_function_over_a_same_named_data_node(
    tmp_path: Path, storage: Storage
) -> None:
    _seed_same_names(storage, tmp_path)
    assert resolve_symbol_to_node(storage, "reconnect") == "db_pool_reconnect"
    assert resolve_symbol_to_node(storage, "Socket.reconnect") == "ui_socket_reconnect"


def test_callers_and_tests_missing_from_the_graph_come_from_indexed_text(
    tmp_path: Path, storage: Storage
) -> None:
    _seed_same_names(storage, tmp_path)
    _file_chunk(storage, "src/main.py", "start", "def start():\n    pool.reconnect()", "python")
    _file_chunk(storage, "src/watch.py", "tick", "def tick():\n    pool.reconnect()", "python")
    _file_chunk(storage, "src/db.py", "Pool", "    def reconnect(self):\n        pass", "python")
    _file_chunk(storage, "src/near.py", "x", "force_reconnect()\nreconnects(1)", "python")
    _file_chunk(storage, "docs/db.md", "Pool", "call `reconnect()` first", "markdown")
    _file_chunk(storage, "tests/check.py", "case", "def case():\n    p.reconnect()", "python")

    callers = find_callers(storage, "reconnect")
    assert [c["source_file"] for c in callers["callers"]] == ["src/main.py"]
    assert [(s["path"], s["line"], s["in_symbol"]) for s in callers["text_call_sites"]] == [
        ("src/watch.py", 11, "tick"),
        ("tests/check.py", 11, "case"),
    ]
    from stropha.retrieval.graph import find_tests_for

    tests = find_tests_for(storage, "reconnect")
    assert [s["path"] for s in tests["text_call_sites"]] == ["tests/check.py"]


@pytest.mark.parametrize(
    ("line", "declares"),
    [
        ("public static Map<String, List<A>> save(int a) {", True),
        ("  Foo save();", True),
        ("  save(a, b) {", True),
        ("  async save(a): Promise<void> {", True),
        ("export async function save(a) {", True),
        ("func (s *Store) save(", True),
        ("pub fn save(a: i32)", True),
        ("  save(a, function() {", False),
        ("  save(a);", False),
        ("return new save(1)", False),
        ("for a in save(b):", False),
        ("List<A> a = save(b)", False),
        ("if save(a) {", False),
        ("  this.save(a) {", False),
    ],
)
def test_declarations_are_not_calls(line: str, declares: bool) -> None:
    from stropha.retrieval.graph import _declares

    assert _declares(line, line.index("save(")) is declares


def test_text_calls_cover_type_arguments_and_stay_in_the_language(
    tmp_path: Path, storage: Storage
) -> None:
    _seed_graph(
        storage, tmp_path / "graphify-out" / "graph.json",
        nodes=[{"id": "a", "label": "Cache", "file_type": "code", "source_file": "src/Cache.java"}],
        edges=[],
    )
    _file_chunk(storage, "src/A.java", "a", "Cache<K> c = new Cache<K, V>(3);", "java")
    _file_chunk(storage, "src/b.kt", "b", "val c = Cache(3)", "kotlin")
    _file_chunk(storage, "tools/c.py", "c", "Cache(3)", "python")
    sites = find_callers(storage, "Cache")["text_call_sites"]
    assert [s["path"] for s in sites] == ["src/A.java", "src/b.kt"]
