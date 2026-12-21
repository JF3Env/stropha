"""Smart search — unified search with automatic query routing.

Combines query intent classification with automatic dispatch to the
appropriate tool (search_code, find_callers, find_tests_for, etc.).

Usage:
    from stropha.retrieval.smart_search import smart_search
    
    results = smart_search(
        query="what calls FsrsCalculator",
        storage=storage,
        embedder=embedder,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ..logging import get_logger
from ..models import SearchHit
from .graph import parse_location_to_line
from .query_router import QueryIntent, RoutedQuery, is_graph_intent, route_query

if TYPE_CHECKING:
    from ..embeddings.base import Embedder
    from ..storage import Storage

log = get_logger(__name__)


@dataclass
class SmartSearchResult:
    """Result of smart search."""
    hits: list[SearchHit]
    routed: RoutedQuery
    tool_used: str
    graph_result: dict[str, Any] | None = None  # raw result from graph tools


def smart_search(
    query: str,
    storage: Storage,
    embedder: Embedder,
    *,
    top_k: int = 10,
    use_router: bool = True,
    use_llm_router: bool | None = None,
    router: Any = None,
    search_engine: Any = None,
    repo_id: int | None = None,
) -> SmartSearchResult:
    """Unified search with automatic query routing.

    Routes queries to the appropriate tool:
    - "what calls X" → find_callers
    - "tests for X" → find_tests_for
    - "what relates to X" → find_related
    - "trace feature X" → trace_feature
    - Everything else → hybrid search

    Args:
        query: The search query.
        storage: Storage instance.
        embedder: Embedder instance.
        top_k: Maximum results to return.
        use_router: Whether to use query routing. If False, always uses
                    hybrid search.
        use_llm_router: Whether to use LLM for ambiguous queries.
        router: Optional :class:`RouterStage` (WIN-234) instance to
            classify the query. When provided, ``use_llm_router`` is
            ignored (the router's own config dictates LLM use). When
            ``None`` (the default), falls back to the legacy
            :func:`route_query` helper.
        search_engine: Optional configured retrieval stage. Direct callers
            may omit it to retain the legacy :class:`SearchEngine` fallback.
        repo_id: Optional repository scope. ``None`` intentionally searches
            across repositories.

    Returns:
        SmartSearchResult with hits, routing info, and tool used.
    """
    from . import graph
    from .search import SearchEngine

    # Route the query
    if not use_router:
        routed = RoutedQuery(
            intent=QueryIntent.SEARCH_CODE,
            symbol=None,
            original_query=query,
            confidence=1.0,
            reason="routing disabled",
        )
    elif router is not None and hasattr(router, "route"):
        # WIN-234: a Stage-shaped router was injected. Use its
        # adapter-specific policy + degrade gracefully on any
        # internal failure.
        try:
            routed = router.route(query)
        except Exception as exc:
            log.warning(
                "smart_search.router_failed",
                error=str(exc),
                adapter=getattr(router, "adapter_name", "?"),
            )
            routed = RoutedQuery(
                intent=QueryIntent.SEARCH_CODE,
                symbol=None,
                original_query=query,
                confidence=0.1,
                reason=(
                    f"router '{getattr(router, 'adapter_name', '?')}' "
                    f"raised: {exc!r} — falling back to SEARCH_CODE"
                ),
            )
    else:
        # Legacy direct call into route_query. Preserved for tests
        # and any caller that doesn't yet thread a router through.
        routed = route_query(query, use_llm=use_llm_router)
    
    # Check if graph is required and available
    if is_graph_intent(routed.intent) and not graph.graph_loaded(storage, repo_id=repo_id):
        log.info(
            "smart_search.graph_not_loaded_fallback",
            intent=routed.intent.value,
        )
        # Fall back to search_code
        routed = RoutedQuery(
            intent=QueryIntent.SEARCH_CODE,
            symbol=routed.symbol,
            original_query=query,
            confidence=routed.confidence * 0.5,
            reason=f"graph not loaded, fallback from {routed.intent.value}",
        )
    
    hits: list[SearchHit] = []
    result: dict[str, Any] | None = None
    if routed.intent == QueryIntent.FIND_CALLERS and routed.symbol:
        result = graph.find_callers(storage, routed.symbol, limit=top_k, repo_id=repo_id)
        hits = _graph_nodes_to_hits([*result.get("callers", []), *_text_nodes(result)][:top_k])
    elif routed.intent == QueryIntent.FIND_TESTS and routed.symbol:
        result = graph.find_tests_for(storage, routed.symbol, limit=top_k, repo_id=repo_id)
        hits = _graph_nodes_to_hits([*result.get("tests", []), *_text_nodes(result)][:top_k])
    elif routed.intent == QueryIntent.FIND_RELATED and routed.symbol:
        result = graph.find_related(storage, routed.symbol, limit=top_k, repo_id=repo_id)
        hits = _graph_nodes_to_hits(result.get("related", []))
    elif routed.intent == QueryIntent.TRACE_FEATURE:
        # trace_feature uses the full query, not just symbol
        feature = routed.symbol or routed.original_query
        result = graph.trace_feature(storage, feature, max_paths=top_k, repo_id=repo_id)
        path_nodes = [node for path in result.get("paths", []) for node in path.get("chain", [])]
        unique: dict[str, dict[str, Any]] = {}
        for node in path_nodes or result.get("nodes", []):
            node_id = node.get("node_id") or node.get("symbol")
            if node_id:
                unique.setdefault(node_id, node)
        hits = _graph_nodes_to_hits(list(unique.values())[:top_k])
    elif routed.intent == QueryIntent.GET_SYMBOL and routed.symbol:
        scope: dict[str, Any] = {} if repo_id is None else {"repo_id": repo_id}
        hits = storage.lookup_by_symbol(routed.symbol, limit=top_k, **scope)
    if hits:
        return SmartSearchResult(
            hits=hits, routed=routed, tool_used=routed.intent.value, graph_result=result
        )
    if routed.intent != QueryIntent.SEARCH_CODE:
        # An empty route is often a misread question, so search instead and say so.
        routed = replace(
            routed,
            confidence=routed.confidence * 0.5,
            reason=f"{routed.intent.value} found nothing for {routed.symbol!r}; "
            "these are plain search results",
        )

    # Default: hybrid search
    engine = search_engine or SearchEngine(storage, embedder)
    scope = {} if repo_id is None else {"repo_id": repo_id}
    return SmartSearchResult(
        hits=engine.search(query, top_k=top_k, **scope),
        routed=routed,
        tool_used="search_code",
        graph_result=result,
    )


def _node_line(node: dict[str, Any]) -> int | None:
    return parse_location_to_line(node.get("source_location"))


def _text_nodes(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Calls the graph missed, in the shape of graph nodes."""
    return [
        {
            "node_id": f"{site['path']}:{site['line']}",
            "symbol": site["in_symbol"],
            "source_file": site["path"],
            "source_location": f"L{site['line']}",
            "chunk_snippet": site["text"],
        }
        for site in result.get("text_call_sites") or []
    ]


def _graph_nodes_to_hits(nodes: list[dict[str, Any]]) -> list[SearchHit]:
    """Convert graph node dicts to SearchHit objects."""
    hits = []
    for i, node in enumerate(nodes):
        # Try to find chunk from node info
        chunk = node.get("chunk") or {}
        rel_path = node.get("chunk_rel_path") or chunk.get("rel_path") or node.get("source_file")
        start_line = (
            node.get("chunk_start_line")
            or chunk.get("start_line")
            or _node_line(node)
        )
        end_line = node.get("chunk_end_line") or chunk.get("end_line") or start_line
        snippet = node.get("chunk_snippet") or chunk.get("snippet") or node.get("label", "")
        
        if not rel_path:
            continue
        
        hit = SearchHit(
            chunk_id=node.get("chunk_id", f"graph:{node.get('node_id', '')}"),
            rel_path=rel_path,
            start_line=start_line or 1,
            end_line=end_line or 1,
            language=_guess_language(rel_path),
            kind=node.get("kind", "symbol"),
            symbol=node.get("symbol") or node.get("label") or node.get("node_id", "").split(":")[-1],
            # SearchHit only carries the truncated ``snippet`` (Pydantic
            # model has no separate ``content`` field). Truncate from the
            # full graph-node label / chunk snippet here.
            snippet=snippet[:200] if snippet else "",
            score=1.0 - (i * 0.05),  # rank-based score
            rank=i + 1,
            repo=None,
        )
        hits.append(hit)
    
    return hits


def _guess_language(path: str) -> str:
    """Guess language from file extension."""
    ext_map = {
        ".py": "python",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".js": "javascript",
        ".jsx": "jsx",
        ".java": "java",
        ".kt": "kotlin",
        ".go": "go",
        ".rs": "rust",
        ".vue": "vue",
        ".md": "markdown",
        ".feature": "gherkin",
    }
    for ext, lang in ext_map.items():
        if path.endswith(ext):
            return lang
    return "unknown"
