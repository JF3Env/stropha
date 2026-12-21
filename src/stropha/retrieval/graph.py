"""Graph traversal helpers backing the ``find_*`` MCP tools.

Reads the SQLite mirror populated by :class:`stropha.ingest.graphify_loader.GraphifyLoader`.
Pure SQL — no LLM, no NetworkX in the hot path. All queries are O(degree)
because every traversal direction is indexed
(``idx_graph_edges_target_relation`` / ``idx_graph_edges_source_relation``).

Per RFC §5 (``docs/architecture/stropha-graphify-integration.md``):
- ``find_callers``: who calls X? (``calls`` edges, target = X, BFS depth ≤ 3)
- ``find_related``: anything connected to X (any relation, depth ≤ 2)
- ``get_community``: peer nodes in the same community as X
- ``find_rationale``: which rationale node explains X (``rationale_for`` edges)

All functions:
- return ``[]`` when the graph mirror is empty (no graphify-out loaded)
- enrich each hit with the matching chunk's ``rel_path`` / ``start_line`` /
  ``end_line`` / ``snippet`` when ``source_file`` matches
- never raise — a missing symbol is just an empty list
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..logging import get_logger
from ..storage.sqlite import Storage

log = get_logger(__name__)


# --------------------------------------------------------------------- models


@dataclass(frozen=True)
class GraphNode:
    """Hydrated graphify node, optionally joined with a stropha chunk."""

    node_id: str
    label: str
    file_type: str | None
    source_file: str | None
    source_location: str | None
    community_id: int | None
    community_label: str | None
    repo_id: int | None = None  # schema v7: multi-repo support
    chunk_rel_path: str | None = None
    chunk_start_line: int | None = None
    chunk_end_line: int | None = None
    chunk_snippet: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "file_type": self.file_type,
            "source_file": self.source_file,
            "source_location": self.source_location,
            "repo_id": self.repo_id,
            "community": (
                {"id": self.community_id, "label": self.community_label}
                if self.community_id is not None
                else None
            ),
            "chunk": (
                {
                    "rel_path": self.chunk_rel_path,
                    "start_line": self.chunk_start_line,
                    "end_line": self.chunk_end_line,
                    "snippet": self.chunk_snippet,
                }
                if self.chunk_rel_path
                else None
            ),
        }


@dataclass(frozen=True)
class GraphEdge:
    """One edge in the result subgraph."""

    source: str
    target: str
    relation: str
    confidence: str
    confidence_score: float | None
    source_file: str | None
    source_location: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "confidence": self.confidence,
            "confidence_score": self.confidence_score,
            "source_file": self.source_file,
            "source_location": self.source_location,
        }


# --------------------------------------------------------------------- helpers


def graph_loaded(storage: Storage, *, repo_id: int | None = None) -> bool:
    """True iff the graphify mirror tables exist AND have data.

    Used by ``server.py`` to gate tool registration: ``find_*`` tools never
    appear in ``tools/list`` when the graph is absent (RFC §8 MUST NOT).
    """
    try:
        # The graphify loader writes per-repo suffixed meta keys in multi-repo
        # mode (``last_loaded_at:{repo_id}``) and the bare key in single-repo
        # mode, so accept either — otherwise a multi-repo index would report
        # "no graph" despite a fully populated mirror.
        if repo_id is None:
            row = storage._conn.execute(
                "SELECT 1 FROM graph_meta WHERE key = ? OR key LIKE ? LIMIT 1",
                ("last_loaded_at", "last_loaded_at:%"),
            ).fetchone()
        else:
            row = storage._conn.execute(
                "SELECT 1 FROM graph_meta WHERE key = ? LIMIT 1",
                (f"last_loaded_at:{repo_id}",),
            ).fetchone()
    except sqlite3.OperationalError:
        return False
    if row is None:
        return False
    if repo_id is None:
        n = storage._conn.execute(
            "SELECT COUNT(*) AS n FROM graph_nodes"
        ).fetchone()["n"]
    else:
        n = storage._conn.execute(
            "SELECT COUNT(*) AS n FROM graph_nodes WHERE repo_id = ?",
            (repo_id,),
        ).fetchone()["n"]
    return int(n) > 0


_LOC_LINE = re.compile(r"L?(\d+)")


def parse_location_to_line(loc: str | None) -> int | None:
    """Best-effort: convert ``'L42'`` / ``'42'`` / ``'42:5'`` into ``42``."""
    if not loc:
        return None
    m = _LOC_LINE.search(loc)
    if not m:
        return None
    try:
        return int(m.group(1))
    except (ValueError, TypeError):
        return None


def _like(text: str) -> str:
    """Escape LIKE wildcards; ``_`` is part of most identifiers."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def resolve_symbol_to_node(
    storage: Storage, symbol: str, *, repo_id: int | None = None,
) -> str | None:
    """Find the most likely ``node_id`` for a symbol.

    graphify labels functions ``name()``, methods ``.name()``, and classes
    ``Name``, but data files can hold nodes with the bare name of a function. Order:
      1. nodes named exactly ``symbol``: callables first, then the most called
      2. label ends with ``.symbol``
      3. label contains ``symbol``
    ``Class.method`` prefers the method whose node id names the class.
    """
    if not symbol:
        return None
    cur = storage._conn.cursor()
    repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()
    wanted = symbol.strip().removesuffix("()")
    owner, _, name = wanted.rpartition(".")
    labels = [wanted, f"{wanted}()"]
    if name:
        labels += [f"{name}()", f".{name}()"]
    placeholders = ",".join("?" * len(labels))
    rows = cur.execute(
        f"SELECT node_id, label FROM graph_nodes WHERE label IN ({placeholders}){repo_clause}",
        (*labels, *repo_args),
    ).fetchall()
    if owner:
        # graphify ids are lower-case paths: ``..._postgresstorage_ensure_connected``.
        tail = re.sub(r"\W+", "_", f"{owner.rpartition('.')[2]}_{name}").lower().strip("_")
        owned = [r for r in rows if r["node_id"].lower().endswith(tail)]
        rows = owned or [r for r in rows if r["label"] in labels[:2]]
    if rows:
        if len(rows) == 1:
            return rows[0]["node_id"]
        ids = [r["node_id"] for r in rows][:200]
        id_marks = ",".join("?" * len(ids))
        called = {
            r["target"]: int(r["n"])
            for r in cur.execute(
                f"SELECT target, COUNT(*) AS n FROM graph_edges WHERE target IN ({id_marks}) "
                f"AND relation = 'calls'{repo_clause} GROUP BY target",
                (*ids, *repo_args),
            ).fetchall()
        }
        best = min(
            rows,
            key=lambda r: (
                not r["label"].endswith("()"), -called.get(r["node_id"], 0), r["node_id"]
            ),
        )
        return best["node_id"]
    for pattern, order in ((f"%.{_like(wanted)}", "DESC"), (f"%{_like(wanted)}%", "ASC")):
        row = cur.execute(
            f"SELECT node_id FROM graph_nodes WHERE label LIKE ? ESCAPE '\\'{repo_clause} "
            f"ORDER BY LENGTH(label) {order} LIMIT 1",
            (pattern, *repo_args),
        ).fetchone()
        if row:
            return row["node_id"]
    return None


_NOT_CODE = ("markdown", "json", "yaml", "toml", "text", "xml", "html", "css", "properties")
# Words that may stand right before a call; any other word there is a type or a
# modifier, so the name is being declared: "def x(", "public static Foo<T> x(".
_BEFORE_CALL = frozenset(
    ["return", "new", "await", "throw", "yield", "else", "case", "in", "of", "and", "or", "not", "if", "do", "assert", "raise", "go", "defer", "delete", "typeof", "echo", "print", "when", "unless", "then", "elif", "while", "until", "from", "with", "match", "default", "for", "is", "as", "except", "catch", "select", "where", "del"]
)
_TYPE_THEN_NAME = re.compile(r"^[\s\w.$@<>,?\[\]&*]*?(\w+)(?:<[^()=]*>)?[\[\]*&?]*\s+[*&#]*$")
_GO_METHOD = re.compile(r"\bfunc\s+\([^()]*\)\s+$")
# "foo(a, b) {" at the start of a line declares a method in JS, TS and PHP classes.
_METHOD_BODY = re.compile(r"^\s*\w+\([^()]*\)\s*(?::[^=;]*)?\{\s*$")


_LANGUAGE_FAMILIES = (
    {"java", "kt", "kts", "scala", "groovy"},
    {"js", "jsx", "mjs", "cjs", "ts", "tsx", "vue", "svelte"},
    {"c", "h", "cc", "cpp", "cxx", "hh", "hpp", "m", "mm"},
)


def _may_call(path: str, defined_in: set[str]) -> bool:
    """False when no definition is in a language that ``path`` can call."""
    caller = path.rpartition(".")[2].lower()
    return not defined_in or any(
        caller == callee or any({caller, callee} <= family for family in _LANGUAGE_FAMILIES)
        for callee in defined_in
    )


def _path_matches(path: str, patterns: tuple[str, ...]) -> bool:
    # The leading slash lets "/tests/" match a top-level "tests/" folder.
    return not patterns or any(p.lower() in f"/{path.lower()}" for p in patterns)


def _declares(line: str, start: int) -> bool:
    """True when the name at ``start`` is being defined, not called."""
    before = line[:start]
    if not before.strip():
        return _METHOD_BODY.match(line) is not None
    if re.search(r"\bfunction\s*\*?\s*$", before) or _GO_METHOD.search(before):
        return True
    words = _TYPE_THEN_NAME.match(before)
    return words is not None and words[1] not in _BEFORE_CALL


def _text_call_sites(
    storage: Storage,
    symbol: str,
    *,
    known_paths: set[str],
    limit: int,
    repo_id: int | None,
    path_patterns: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Indexed lines that contain ``name(`` in files the graph did not report.

    The graph misses calls through objects (``storage.commit()``), so an empty
    answer would wrongly tell the agent that nothing calls the symbol.
    """
    name = symbol.strip().removesuffix("()").rpartition(".")[2]
    if not re.fullmatch(r"\w{3,}", name):
        return []
    repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()
    rows = storage._conn.execute(
        "SELECT rel_path, symbol, start_line, end_line, content FROM chunks "
        f"WHERE (content LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\'){repo_clause} "
        f"AND language NOT IN ({','.join('?' * len(_NOT_CODE))}) "
        "ORDER BY rel_path, end_line - start_line LIMIT 2000",
        (f"%{_like(name)}(%", f"%{_like(name)}%>(%", *repo_args, *_NOT_CODE),
    ).fetchall()
    # The optional part is a list of type arguments: new Foo<>(), parse::<T>().
    call = re.compile(rf"(?<!\w){re.escape(name)}(?:(?:::)?<[^()]*>)?\(")
    defined_in = {
        row["source_file"].rpartition(".")[2].lower()
        for row in storage._conn.execute(
            f"SELECT DISTINCT source_file FROM graph_nodes WHERE label IN (?, ?, ?){repo_clause} "
            "AND file_type = 'code'",
            (name, f"{name}()", f".{name}()", *repo_args),
        ).fetchall()
        if row["source_file"]
    }
    sites: list[dict[str, Any]] = []
    reported = set(known_paths)
    for row in rows:
        path = row["rel_path"]
        if path in reported or not _path_matches(path, path_patterns):
            continue
        if not _may_call(path, defined_in):
            continue
        for offset, line in enumerate(row["content"].splitlines()):
            match = call.search(line)
            if match is None or _declares(line, match.start()):
                continue
            reported.add(path)
            sites.append(
                {
                    "path": path,
                    "line": int(row["start_line"]) + offset,
                    "in_symbol": row["symbol"],
                    "text": line.strip()[:160],
                }
            )
            break
        if len(sites) >= limit:
            break
    return sites


def _hydrate_node(storage: Storage, row: sqlite3.Row) -> GraphNode:
    """Take a graph_nodes row and (when possible) attach a chunk snippet."""
    line = parse_location_to_line(row["source_location"])
    rel_path = row["source_file"]
    # Get repo_id if present in the row (schema v7)
    repo_id = row["repo_id"] if "repo_id" in row.keys() else None
    chunk = None
    if rel_path:
        # Pick the chunk whose [start_line, end_line] contains the node's line.
        # When repo_id is available, scope chunk lookup to that repo to avoid
        # cross-repo collisions on identical file paths.
        if line is not None:
            if repo_id is not None:
                chunk = storage._conn.execute(
                    """SELECT rel_path, start_line, end_line, content
                       FROM chunks
                       WHERE rel_path = ? AND repo_id = ?
                         AND start_line <= ? AND end_line >= ?
                       ORDER BY (end_line - start_line) ASC LIMIT 1""",
                    (rel_path, repo_id, line, line),
                ).fetchone()
            else:
                chunk = storage._conn.execute(
                    """SELECT rel_path, start_line, end_line, content
                       FROM chunks
                       WHERE rel_path = ? AND start_line <= ? AND end_line >= ?
                       ORDER BY (end_line - start_line) ASC LIMIT 1""",
                    (rel_path, line, line),
                ).fetchone()
        # Fallback: file-level chunk
        if chunk is None:
            if repo_id is not None:
                chunk = storage._conn.execute(
                    """SELECT rel_path, start_line, end_line, content
                       FROM chunks WHERE rel_path = ? AND repo_id = ?
                       ORDER BY start_line ASC LIMIT 1""",
                    (rel_path, repo_id),
                ).fetchone()
            else:
                chunk = storage._conn.execute(
                    """SELECT rel_path, start_line, end_line, content
                       FROM chunks WHERE rel_path = ? ORDER BY start_line ASC LIMIT 1""",
                    (rel_path,),
                ).fetchone()
    snippet = None
    if chunk and chunk["content"]:
        snippet = chunk["content"][:400]
    return GraphNode(
        node_id=row["node_id"],
        label=row["label"],
        file_type=row["file_type"],
        source_file=row["source_file"],
        source_location=row["source_location"],
        community_id=row["community_id"],
        community_label=row["community_label"],
        repo_id=repo_id,
        chunk_rel_path=chunk["rel_path"] if chunk else None,
        chunk_start_line=chunk["start_line"] if chunk else None,
        chunk_end_line=chunk["end_line"] if chunk else None,
        chunk_snippet=snippet,
    )


def _fetch_node_rows(
    storage: Storage,
    node_ids: Sequence[str],
    *,
    repo_id: int | None = None,
) -> dict[str, sqlite3.Row]:
    if not node_ids:
        return {}
    placeholders = ",".join("?" * len(node_ids))
    repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()
    rows = storage._conn.execute(
        f"SELECT * FROM graph_nodes WHERE node_id IN ({placeholders}){repo_clause}",
        (*node_ids, *repo_args),
    ).fetchall()
    return {r["node_id"]: r for r in rows}


# --------------------------------------------------------------------- tools


def find_callers(
    storage: Storage,
    symbol: str,
    *,
    depth: int = 1,
    limit: int = 20,
    confidence: tuple[str, ...] = ("EXTRACTED",),
    repo_id: int | None = None,
) -> dict[str, Any]:
    """Return code locations that call ``symbol`` (BFS up incoming ``calls`` edges)."""
    depth = max(1, min(depth, 3))
    limit = max(1, min(limit, 100))

    target_id = resolve_symbol_to_node(storage, symbol, repo_id=repo_id)
    if target_id is None:
        return {
            "symbol": symbol,
            "resolved_node": None,
            "callers": [],
            "edges": [],
            "text_call_sites": _text_call_sites(
                storage, symbol, known_paths=set(), limit=limit, repo_id=repo_id
            ),
        }

    visited: set[str] = {target_id}
    frontier: list[str] = [target_id]
    found_ids: list[str] = []
    edges: list[GraphEdge] = []
    conf_placeholders = ",".join("?" * len(confidence))
    repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()

    for _ in range(depth):
        if not frontier or len(found_ids) >= limit:
            break
        f_placeholders = ",".join("?" * len(frontier))
        rows = storage._conn.execute(
            f"""SELECT source, target, relation, confidence, confidence_score,
                       source_file, source_location
                FROM graph_edges
                WHERE target IN ({f_placeholders})
                  AND relation = 'calls'
                  AND confidence IN ({conf_placeholders})
                  {repo_clause}
                LIMIT ?""",
            (*frontier, *confidence, *repo_args, limit * 4),
        ).fetchall()
        new_frontier: list[str] = []
        for r in rows:
            edges.append(
                GraphEdge(
                    source=r["source"], target=r["target"], relation=r["relation"],
                    confidence=r["confidence"],
                    confidence_score=r["confidence_score"],
                    source_file=r["source_file"],
                    source_location=r["source_location"],
                )
            )
            if r["source"] not in visited:
                visited.add(r["source"])
                new_frontier.append(r["source"])
                found_ids.append(r["source"])
                if len(found_ids) >= limit:
                    break
        frontier = new_frontier

    rows_by_id = _fetch_node_rows(storage, found_ids, repo_id=repo_id)
    callers = [_hydrate_node(storage, rows_by_id[nid]).as_dict()
               for nid in found_ids if nid in rows_by_id]
    return {
        "symbol": symbol,
        "resolved_node": target_id,
        "depth": depth,
        "callers": callers,
        "edges": [e.as_dict() for e in edges],
        # Matched by name only: another symbol with the same name can appear here.
        "text_call_sites": _text_call_sites(
            storage,
            symbol,
            known_paths={c["source_file"] for c in callers if c["source_file"]},
            limit=limit,
            repo_id=repo_id,
        ),
        "provenance": "graphify-out/graph.json (confidence={})".format(",".join(confidence)),
    }


def find_related(
    storage: Storage,
    symbol: str,
    *,
    depth: int = 1,
    limit: int = 20,
    relations: Sequence[str] | None = None,
    confidence: tuple[str, ...] = ("EXTRACTED",),
    repo_id: int | None = None,
) -> dict[str, Any]:
    """Return any node connected to ``symbol`` regardless of edge direction.

    Useful when the caller doesn't know the relationship type ahead of time.
    Symmetric BFS (in + out edges).
    """
    depth = max(1, min(depth, 3))
    limit = max(1, min(limit, 100))

    src_id = resolve_symbol_to_node(storage, symbol, repo_id=repo_id)
    if src_id is None:
        return {"symbol": symbol, "resolved_node": None, "related": [], "edges": []}

    visited: set[str] = {src_id}
    frontier: list[str] = [src_id]
    found_ids: list[str] = []
    edges: list[GraphEdge] = []
    conf_placeholders = ",".join("?" * len(confidence))
    repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()
    rel_clause = ""
    rel_args: tuple[str, ...] = ()
    if relations:
        rel_placeholders = ",".join("?" * len(relations))
        rel_clause = f" AND relation IN ({rel_placeholders})"
        rel_args = tuple(relations)

    for _ in range(depth):
        if not frontier or len(found_ids) >= limit:
            break
        f_placeholders = ",".join("?" * len(frontier))
        rows = storage._conn.execute(
            f"""SELECT source, target, relation, confidence, confidence_score,
                       source_file, source_location
                FROM graph_edges
                WHERE (source IN ({f_placeholders}) OR target IN ({f_placeholders}))
                  AND confidence IN ({conf_placeholders}) {rel_clause}
                  {repo_clause}
                LIMIT ?""",
            (*frontier, *frontier, *confidence, *rel_args, *repo_args, limit * 4),
        ).fetchall()
        new_frontier: list[str] = []
        for r in rows:
            edges.append(
                GraphEdge(
                    source=r["source"], target=r["target"], relation=r["relation"],
                    confidence=r["confidence"],
                    confidence_score=r["confidence_score"],
                    source_file=r["source_file"],
                    source_location=r["source_location"],
                )
            )
            for cand in (r["source"], r["target"]):
                if cand not in visited:
                    visited.add(cand)
                    new_frontier.append(cand)
                    found_ids.append(cand)
                    if len(found_ids) >= limit:
                        break
            if len(found_ids) >= limit:
                break
        frontier = new_frontier

    rows_by_id = _fetch_node_rows(storage, found_ids, repo_id=repo_id)
    related = [_hydrate_node(storage, rows_by_id[nid]).as_dict()
               for nid in found_ids if nid in rows_by_id]
    return {
        "symbol": symbol,
        "resolved_node": src_id,
        "depth": depth,
        "relations_filter": list(relations) if relations else None,
        "related": related,
        "edges": [e.as_dict() for e in edges],
        "provenance": "graphify-out/graph.json (confidence={})".format(",".join(confidence)),
    }


def get_community(
    storage: Storage,
    symbol_or_community_id: str | int,
    *,
    limit: int = 50,
    repo_id: int | None = None,
) -> dict[str, Any]:
    """Return all members of the community containing ``symbol_or_community_id``."""
    limit = max(1, min(limit, 200))
    cur = storage._conn.cursor()

    cid: int | None = None
    if isinstance(symbol_or_community_id, int):
        cid = symbol_or_community_id
    else:
        # Symbol → resolve → community
        nid = resolve_symbol_to_node(storage, symbol_or_community_id, repo_id=repo_id)
        if nid is None:
            return {"query": symbol_or_community_id, "community": None, "members": []}
        repo_clause = " AND repo_id = ?" if repo_id is not None else ""
        repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()
        row = cur.execute(
            f"SELECT community_id, community_label FROM graph_nodes "
            f"WHERE node_id = ?{repo_clause}",
            (nid, *repo_args),
        ).fetchone()
        if row is None or row["community_id"] is None:
            return {
                "query": symbol_or_community_id,
                "resolved_node": nid,
                "community": None,
                "members": [],
                "message": "This graph has no community for the symbol. Incremental graph "
                "updates skip clustering; use find_related for its neighbours.",
            }
        cid = row["community_id"]

    repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    repo_args = (repo_id,) if repo_id is not None else ()
    rows = cur.execute(
        f"SELECT * FROM graph_nodes WHERE community_id = ?{repo_clause} "
        "AND COALESCE(source_file, 'unknown') <> '' "  # skips built-ins such as Any
        "ORDER BY label LIMIT ?",
        (cid, *repo_args, limit),
    ).fetchall()
    if not rows:
        return {
            "query": symbol_or_community_id,
            "community": {"id": cid, "label": None},
            "members": [],
        }
    label = rows[0]["community_label"]
    members = [_hydrate_node(storage, r).as_dict() for r in rows]
    return {
        "query": symbol_or_community_id,
        "community": {"id": cid, "label": label, "size": len(members)},
        "members": members,
        "provenance": "graphify-out/graph.json",
    }


def find_rationale(
    storage: Storage,
    symbol: str,
    *,
    limit: int = 10,
    repo_id: int | None = None,
) -> dict[str, Any]:
    """Return ``rationale``-style nodes that explain ``symbol``.

    Walks ``rationale_for`` edges where ``target = symbol_node``. The
    surfaced nodes are typically docs / ADRs / design comments.
    """
    limit = max(1, min(limit, 50))
    target_id = resolve_symbol_to_node(storage, symbol, repo_id=repo_id)
    if target_id is None:
        return {"symbol": symbol, "resolved_node": None, "rationale": []}

    repo_clause = " AND e.repo_id = ? AND n.repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id, repo_id) if repo_id is not None else ()
    rows = storage._conn.execute(
        f"""SELECT n.*, e.confidence, e.confidence_score, e.source_file AS edge_source_file,
                  e.source_location AS edge_source_location
           FROM graph_edges e
           JOIN graph_nodes n ON n.node_id = e.source
           WHERE e.target = ? AND e.relation = 'rationale_for'
             {repo_clause}
           ORDER BY COALESCE(e.confidence_score, 0) DESC LIMIT ?""",
        (target_id, *repo_args, limit),
    ).fetchall()
    if not rows:
        return {"symbol": symbol, "resolved_node": target_id, "rationale": []}
    out = []
    for r in rows:
        node = _hydrate_node(storage, r).as_dict()
        node["edge"] = {
            "confidence": r["confidence"],
            "confidence_score": r["confidence_score"],
            "source_file": r["edge_source_file"],
            "source_location": r["edge_source_location"],
        }
        out.append(node)
    return {
        "symbol": symbol,
        "resolved_node": target_id,
        "rationale": out,
        "provenance": "graphify-out/graph.json (rationale_for edges)",
    }


def find_tests_for(
    storage: Storage,
    symbol: str,
    *,
    limit: int = 20,
    confidence: tuple[str, ...] = ("EXTRACTED",),
    test_path_patterns: tuple[str, ...] = ("test_", "_test", "/tests/", "/test/", ".spec.", ".test."),
    repo_id: int | None = None,
) -> dict[str, Any]:
    """Return test code that exercises ``symbol``.

    Closes the trio promised by ``stropha-system.md`` §3.5 and the RFC
    intro (``find_callers`` / ``find_tests_for`` / ``trace_feature``).

    Strategy:
      1. Resolve ``symbol`` to a node in the graph.
      2. Find every node that ``calls`` / ``references`` / ``implements``
         the target with ``EXTRACTED`` confidence.
      3. Filter callers whose ``source_file`` matches any of
         ``test_path_patterns`` — that's the test surface.
      4. Hydrate hits with the matching chunk.

    The path-pattern heuristic catches the common conventions
    (``tests/test_foo.py``, ``foo.test.ts``, ``FooSpec.kt``, …).
    Override ``test_path_patterns`` to suit a project's layout.
    """
    limit = max(1, min(limit, 100))
    target_id = resolve_symbol_to_node(storage, symbol, repo_id=repo_id)
    if target_id is None:
        return {
            "symbol": symbol,
            "resolved_node": None,
            "tests": [],
            "text_call_sites": _text_call_sites(
                storage,
                symbol,
                known_paths=set(),
                limit=limit,
                repo_id=repo_id,
                path_patterns=test_path_patterns,
            ),
        }

    conf_placeholders = ",".join("?" * len(confidence))
    # We accept any edge type that signals "this node touches the target".
    rel_set = ("calls", "references", "implements", "tests")
    rel_placeholders = ",".join("?" * len(rel_set))
    repo_clause = " AND e.repo_id = ? AND n.repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id, repo_id) if repo_id is not None else ()

    rows = storage._conn.execute(
        f"""SELECT n.*, e.relation, e.confidence, e.confidence_score
            FROM graph_edges e
            JOIN graph_nodes n ON n.node_id = e.source
            WHERE e.target = ?
              AND e.relation IN ({rel_placeholders})
              AND e.confidence IN ({conf_placeholders})
              {repo_clause}
            ORDER BY COALESCE(e.confidence_score, 0) DESC
            LIMIT ?""",
        (target_id, *rel_set, *confidence, *repo_args, limit * 4),
    ).fetchall()

    tests: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows:
        if not _path_matches(r["source_file"] or "", test_path_patterns):
            continue
        if r["node_id"] in seen:
            continue
        seen.add(r["node_id"])
        node = _hydrate_node(storage, r).as_dict()
        node["edge"] = {
            "relation": r["relation"],
            "confidence": r["confidence"],
            "confidence_score": r["confidence_score"],
        }
        tests.append(node)
        if len(tests) >= limit:
            break

    return {
        "symbol": symbol,
        "resolved_node": target_id,
        "tests": tests,
        "text_call_sites": _text_call_sites(
            storage,
            symbol,
            known_paths={t["source_file"] for t in tests if t["source_file"]},
            limit=limit,
            repo_id=repo_id,
            path_patterns=test_path_patterns,
        ),
        "test_path_patterns": list(test_path_patterns),
        "provenance": "graphify-out/graph.json (calls/references/implements/tests edges)",
    }


def has_rationale_edges(storage: Storage, *, repo_id: int | None = None) -> bool:
    """True iff at least one ``rationale_for`` edge exists.

    Used to conditionally register the ``find_rationale`` tool — RFC §2.2 OBJ-6.
    """
    try:
        repo_clause = " AND repo_id = ?" if repo_id is not None else ""
        repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()
        row = storage._conn.execute(
            f"SELECT 1 FROM graph_edges WHERE relation = 'rationale_for'"
            f"{repo_clause} LIMIT 1",
            repo_args,
        ).fetchone()
    except sqlite3.OperationalError:
        return False
    return row is not None


# --------------------------------------------------------------------- trace_feature


def trace_feature(
    storage: Storage,
    feature: str,
    *,
    max_paths: int = 5,
    max_depth: int = 6,
    confidence: tuple[str, ...] = ("EXTRACTED",),
    repo_id: int | None = None,
) -> dict[str, Any]:
    """Trace a feature description through the call graph.

    Per spec §6.3.5: turn a free-text feature description (typically a
    Gherkin scenario or a behavioural outcome) into a chain of code chunks
    that participate in the feature.

    Strategy:
      1. Pick the top-N graph nodes whose label loosely matches ``feature``
         (substring or token overlap). These are the "entry points" — for
         a BDD codebase they will be step-definition methods; for a plain
         codebase, top-level functions named after the feature.
      2. For each entry point, walk outbound ``calls`` edges DFS up to
         ``max_depth``, collecting unique nodes.
      3. Hydrate each node with the matching stropha chunk (snippet +
         line range) so the caller can render the trace inline.

    The result is a list of paths (rooted at entry points) plus a flat
    set of all unique nodes touched. Cycles are broken at first revisit.
    """
    max_paths = max(1, min(max_paths, 20))
    max_depth = max(1, min(max_depth, 10))

    cur = storage._conn.cursor()

    # 1. Find candidate entry-point nodes. Token-overlap scoring is more
    #    forgiving than the exact `resolve_symbol_to_node` because feature
    #    descriptions are natural language ("user submits an answer").
    feature_tokens = {
        t.lower() for t in feature.replace("/", " ").split() if len(t) >= 3
    }
    if not feature_tokens:
        return {"feature": feature, "entries": [], "paths": [], "nodes": []}

    # Pull a manageable candidate pool — graph_nodes is small enough to
    # scan in Python for non-trivial scoring.
    repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    repo_args: tuple[int, ...] = (repo_id,) if repo_id is not None else ()
    rows = cur.execute(
        f"SELECT * FROM graph_nodes WHERE label IS NOT NULL{repo_clause}",
        repo_args,
    ).fetchall()

    def score(label: str) -> int:
        lower_label = label.lower()
        return sum(1 for t in feature_tokens if t in lower_label)

    scored = [(score(r["label"]), r) for r in rows]
    scored = [t for t in scored if t[0] > 0]
    scored.sort(key=lambda t: -t[0])
    entry_rows = [r for _, r in scored[:max_paths]]

    if not entry_rows:
        return {"feature": feature, "entries": [], "paths": [], "nodes": []}

    # 2. DFS each entry point along outbound `calls` edges.
    conf_placeholders = ",".join("?" * len(confidence))
    edge_repo_clause = " AND repo_id = ?" if repo_id is not None else ""
    paths: list[dict[str, Any]] = []
    all_node_ids: set[str] = set()
    for entry in entry_rows:
        entry_id = entry["node_id"]
        all_node_ids.add(entry_id)
        chain: list[dict[str, Any]] = [_hydrate_node(storage, entry).as_dict()]
        visited = {entry_id}
        stack: list[tuple[str, int]] = [(entry_id, 0)]
        while stack:
            node_id, depth = stack.pop()
            if depth >= max_depth:
                continue
            edges = cur.execute(
                f"""SELECT target FROM graph_edges
                    WHERE source = ? AND relation = 'calls'
                      AND confidence IN ({conf_placeholders})
                      {edge_repo_clause}
                    LIMIT 8""",
                (node_id, *confidence, *repo_args),
            ).fetchall()
            for er in edges:
                tgt = er["target"]
                if tgt in visited:
                    continue
                visited.add(tgt)
                all_node_ids.add(tgt)
                tgt_row = cur.execute(
                    f"SELECT * FROM graph_nodes WHERE node_id = ?{repo_clause}",
                    (tgt, *repo_args),
                ).fetchone()
                if tgt_row is None:
                    continue
                chain.append(_hydrate_node(storage, tgt_row).as_dict())
                stack.append((tgt, depth + 1))
                if len(chain) >= 30:  # cap per entry to keep responses readable
                    break
            if len(chain) >= 30:
                break
        paths.append({
            "entry": _hydrate_node(storage, entry).as_dict(),
            "depth_explored": max_depth,
            "chain": chain,
            "chain_size": len(chain),
        })

    return {
        "feature": feature,
        "entries": [_hydrate_node(storage, e).as_dict() for e in entry_rows],
        "paths": paths,
        "nodes": [
            _hydrate_node(storage, cur.execute(
                f"SELECT * FROM graph_nodes WHERE node_id = ?{repo_clause}",
                (nid, *repo_args),
            ).fetchone()).as_dict()
            for nid in sorted(all_node_ids)
            if cur.execute(
                f"SELECT 1 FROM graph_nodes WHERE node_id = ?{repo_clause} LIMIT 1",
                (nid, *repo_args),
            ).fetchone()
        ],
        "provenance": "graphify-out/graph.json (calls edges, conf={})".format(
            ",".join(confidence)
        ),
    }
