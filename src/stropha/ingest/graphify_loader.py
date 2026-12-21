"""Graphify graph loader — populates ``graph_nodes`` / ``graph_edges`` / ``graph_meta``.

Reads ``graphify-out/graph.json`` (NetworkX node-link format produced by the
graphify CLI) and mirrors it into SQLite so the MCP tools (``find_callers``,
``find_related``, ``get_community``, ``find_rationale``) can answer structural
queries without re-loading the JSON on every call.

Per RFC §6.1 (``docs/architecture/stropha-graphify-integration.md``):
- **Idempotent**: ``load()`` called N times produces the same database state.
- **Transactional**: a failure mid-load leaves the previous version intact
  (everything wrapped in a single SQLite transaction).
- **Confidence-filtered**: edges below the configured confidence level are
  dropped at load time. Default ``EXTRACTED`` only — the high-precision
  subset derived deterministically from the AST.

Configuration (``~/.stropha/config.yaml``):
    graph:
      confidence: EXTRACTED  # EXTRACTED, INFERRED, or comma-separated
      fts_augment: true

The loader does NOT call graphify itself. The graph is produced out-of-band
(``graphify .`` for the LLM-augmented bootstrap, or ``graphify update . --no-cluster``
for code-only incremental refreshes — installed as a post-commit hook step).

Usage:

    from stropha.ingest.graphify_loader import GraphifyLoader

    loader = GraphifyLoader(storage, repo_root)
    if loader.is_stale():
        result = loader.load()
        log.info("graphify_loader.done", **result.as_log_kwargs())
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config import get_config
from ..logging import get_logger
from ..stages.storage import StorageStage
from ..storage.sqlite import Storage  # noqa: F401  — keep for backward-compat re-export

log = get_logger(__name__)

# RFC §6.1 default. Comma-separated list of confidence tiers to keep.
DEFAULT_CONFIDENCE = ("EXTRACTED",)

# Set of all valid graphify confidence tiers. Used to validate user input.
_VALID_CONFIDENCE = {"EXTRACTED", "INFERRED", "AMBIGUOUS"}


def _resolve_confidence_filter(config_value: str | None = None) -> tuple[str, ...]:
    """Parse the unified configuration's confidence filter into tiers.

    Empty / unset / invalid values fall back to :data:`DEFAULT_CONFIDENCE`.
    """
    # Use provided value or get from config
    value = config_value or get_config().graph.confidence
    if not value:
        return DEFAULT_CONFIDENCE
    parts = tuple(p.strip().upper() for p in value.split(",") if p.strip())
    valid = tuple(p for p in parts if p in _VALID_CONFIDENCE)
    if not valid:
        log.warning(
            "graphify_loader.confidence_invalid",
            value=value,
            falling_back_to=list(DEFAULT_CONFIDENCE),
        )
        return DEFAULT_CONFIDENCE
    return valid


@dataclass(frozen=True)
class LoadResult:
    """Outcome of a :meth:`GraphifyLoader.load` invocation.

    Phase C diff-load reports the granular ``nodes_added`` /
    ``nodes_deleted`` / ``edges_added`` / ``edges_deleted`` counts so
    the cost dashboard can show how much actually changed run-over-run.
    The legacy ``nodes_loaded`` / ``edges_loaded`` totals reflect the
    full incoming payload size (every node in graph.json — same
    meaning as before).
    """

    nodes_loaded: int
    edges_loaded: int
    edges_filtered: int
    communities: int
    duration_ms: int
    graph_path: str
    confidence_filter: tuple[str, ...]
    # Diff-load granular counts (Phase C). 0 on first load.
    nodes_added: int = 0
    nodes_deleted: int = 0
    edges_added: int = 0
    edges_deleted: int = 0

    def as_log_kwargs(self) -> dict[str, object]:
        return {
            "nodes": self.nodes_loaded,
            "edges_loaded": self.edges_loaded,
            "edges_filtered": self.edges_filtered,
            "communities": self.communities,
            "duration_ms": self.duration_ms,
            "graph_path": self.graph_path,
            "confidence_filter": list(self.confidence_filter),
            "nodes_added": self.nodes_added,
            "nodes_deleted": self.nodes_deleted,
            "edges_added": self.edges_added,
            "edges_deleted": self.edges_deleted,
        }


def _node_communities(
    payload: dict[str, Any], nodes: list[dict[str, Any]]
) -> dict[str, tuple[int, str | None]]:
    """Map node id to ``(community id, label)``.

    Current graphify stores both on each node; older exports used the
    top-level ``communities`` and ``community_labels`` maps.
    """
    found: dict[str, tuple[int, str | None]] = {}
    labels = payload.get("community_labels") or {}
    for raw_id, members in (payload.get("communities") or {}).items():
        try:
            community = int(raw_id)
        except (TypeError, ValueError):
            continue
        for node_id in members or []:
            found[str(node_id)] = (community, labels.get(str(community)))
    for node in nodes:
        value = node.get("community")
        if "id" in node and isinstance(value, int):
            found[str(node["id"])] = (value, node.get("community_name"))
    return found


class GraphifyLoader:
    """Mirror ``graphify-out/graph.json`` into the SQLite ``graph_*`` tables.

    The loader is conditional: if no graph file exists the loader simply
    reports ``is_stale() → False`` and ``load()`` is a no-op. This keeps
    stropha working in repos that have never run graphify.

    Multi-repo support (schema v7):
      Each repo's graph is isolated by ``repo_id``. Node IDs are prefixed
      with ``{repo_id}:`` to avoid collisions when multiple repos share
      the same index database. Example: repo_id=3, node "FooClass" becomes
      "3:FooClass" in the database. Queries filter by repo_id and the
      prefix is stripped when returning results to callers.
    """

    def __init__(
        self,
        storage: StorageStage,
        repo_root: Path,
        *,
        repo_id: int | None = None,
        graph_path: Path | None = None,
        confidence_filter: tuple[str, ...] | None = None,
    ) -> None:
        self._storage = storage
        self._repo_id = repo_id  # None = legacy single-repo mode
        self._repo_root = repo_root
        # Allow override (tests, --refresh-graph flag, custom out dir).
        self._graph_path = graph_path or self._resolve_graph_path(repo_root)
        self._confidence = confidence_filter or _resolve_confidence_filter()

    @property
    def repo_id(self) -> int | None:
        return self._repo_id

    # ------------------------------------------------------------------ paths

    @staticmethod
    def _resolve_graph_path(repo_root: Path) -> Path:
        """Default location: ``<repo_root>/graphify-out/graph.json``.

        ``graph.graphify_out`` in ``~/.stropha/config.yaml`` can point to an
        output directory outside the repository.
        """
        configured = get_config().graph.graphify_out
        if configured:
            return configured.expanduser() / "graph.json"
        return repo_root / "graphify-out" / "graph.json"

    @property
    def graph_path(self) -> Path:
        return self._graph_path

    @property
    def confidence_filter(self) -> tuple[str, ...]:
        return self._confidence

    # --------------------------------------------------------------- staleness

    def exists(self) -> bool:
        """True iff the graph file is present on disk."""
        return self._graph_path.is_file()

    def is_stale(self) -> bool:
        """True iff the graph should be reloaded.

        Compares file mtime with ``graph_meta.last_loaded_mtime``. Returns
        ``False`` when the graph is missing entirely (nothing to load).

        For multi-repo mode (repo_id is set), checks the per-repo mtime key.
        """
        if not self.exists():
            return False
        try:
            file_mtime = self._graph_path.stat().st_mtime
        except OSError:
            return False
        # Pass the base key name; _get_meta() adds the repo suffix
        last_str = self._get_meta("last_loaded_mtime")
        if last_str is None:
            return True
        try:
            return float(file_mtime) > float(last_str)
        except (TypeError, ValueError):
            return True

    def _prefix_node_id(self, node_id: str) -> str:
        """Prefix node_id with repo_id for multi-repo isolation."""
        if self._repo_id is not None:
            return f"{self._repo_id}:{node_id}"
        return node_id

    # --------------------------------------------------------------------- io

    def load(self) -> LoadResult | None:
        """Replace ``graph_nodes`` / ``graph_edges`` from the graph file.

        Returns ``None`` if the graph file does not exist. Otherwise returns
        a :class:`LoadResult` summarising the reload.

        Multi-repo mode (schema v7):
          When ``repo_id`` is set, node IDs are prefixed with ``{repo_id}:``
          and stored with the repo_id foreign key. Queries in the diff-load
          phase are scoped to this repo_id, so loading repo A's graph does
          not delete repo B's nodes/edges.
        """
        if not self.exists():
            log.info("graphify_loader.missing", path=str(self._graph_path))
            return None
        start = datetime.now(UTC)
        log.info(
            "graphify_loader.start",
            path=str(self._graph_path),
            confidence=list(self._confidence),
            repo_id=self._repo_id,
        )
        try:
            payload = json.loads(self._graph_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            log.error(
                "graphify_loader.parse_failed",
                path=str(self._graph_path),
                error=str(exc),
            )
            return None

        nodes = list(payload.get("nodes") or [])
        # NetworkX node-link uses ``links``; some exports use ``edges``.
        raw_edges = list(payload.get("links") or payload.get("edges") or [])

        node_communities = _node_communities(payload, nodes)

        cur = self._storage._conn.cursor()
        # Phase C diff-load: compute incoming vs existing IDs, then issue
        # targeted INSERT OR REPLACE / DELETE statements instead of a
        # global DELETE + INSERT. On no-op runs this is a no-write
        # operation; on partial updates only the touched rows move.
        #
        # Multi-repo mode: scope all queries by repo_id so loading one
        # repo's graph doesn't touch another repo's data.
        #
        # Only start a new transaction if we're not already in one.
        # The pipeline may call us after committing, or an outer caller
        # may have an open transaction we should join.
        own_transaction = not self._storage._conn.in_transaction
        if own_transaction:
            cur.execute("BEGIN IMMEDIATE")
        try:
            # ---- nodes diff ---------------------------------------------
            # Build incoming rows with prefixed node_id and repo_id column
            repo_filter = "repo_id IS NULL" if self._repo_id is None else "repo_id = ?"
            repo_args = () if self._repo_id is None else (self._repo_id,)
            existing_nodes = {
                row[0]: tuple(row[i] for i in range(8))
                for row in cur.execute(
                    f"""SELECT node_id, label, file_type, source_file, source_location,
                               community_id, community_label, repo_id
                        FROM graph_nodes WHERE {repo_filter}""",
                    repo_args,
                ).fetchall()
            }
            incoming_node_rows = []
            for n in nodes:
                if "id" not in n:
                    continue
                node_id = self._prefix_node_id(str(n["id"]))
                community_id, community_label = node_communities.get(str(n["id"]), (None, None))
                known = existing_nodes.get(node_id)
                if community_id is None and known is not None:
                    # Fast graph updates skip clustering: keep the last known group.
                    community_id, community_label = known[5], known[6]
                incoming_node_rows.append(
                    (
                        node_id,
                        str(n.get("label") or n["id"]),
                        n.get("file_type"),
                        n.get("source_file"),
                        n.get("source_location"),
                        community_id,
                        community_label,
                        self._repo_id,  # repo_id column (schema v7)
                    )
                )
            incoming_node_ids = {r[0] for r in incoming_node_rows}
            existing_node_ids = set(existing_nodes)

            nodes_to_delete = existing_node_ids - incoming_node_ids
            if nodes_to_delete:
                cur.executemany(
                    "DELETE FROM graph_nodes WHERE node_id = ?",
                    [(nid,) for nid in nodes_to_delete],
                )

            # Unchanged rows are left alone: rewriting them also rewrites their
            # entries in every index of the table.
            changed_rows = [r for r in incoming_node_rows if existing_nodes.get(r[0]) != r]
            if changed_rows:
                cur.executemany(
                    """INSERT OR REPLACE INTO graph_nodes
                       (node_id, label, file_type, source_file, source_location,
                        community_id, community_label, repo_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    changed_rows,
                )
            nodes_added = len(incoming_node_ids - existing_node_ids)

            # ---- edges diff ---------------------------------------------
            # SQLite-PRIMARY-KEY caveat: NULLs in a PRIMARY KEY column are
            # treated as distinct, so `INSERT OR REPLACE` cannot dedupe
            # rows whose source_file / source_location are NULL. We
            # coerce missing values to "" both on insert and on the
            # uniqueness key so the diff-load remains idempotent for
            # INFERRED edges (which often lack a precise source location).
            edges_loaded = 0
            edges_filtered = 0
            edge_rows: list[tuple] = []
            edge_keys: set[tuple] = set()
            for e in raw_edges:
                conf = (e.get("confidence") or "").upper()
                if conf not in self._confidence:
                    edges_filtered += 1
                    continue
                source_file_norm = e.get("source_file") or ""
                source_location_norm = e.get("source_location") or ""
                # Prefix source and target node IDs for multi-repo isolation
                row = (
                    self._prefix_node_id(str(e["source"])),
                    self._prefix_node_id(str(e["target"])),
                    str(e.get("relation") or ""),
                    conf,
                    e.get("confidence_score"),
                    e.get("context"),
                    source_file_norm,
                    source_location_norm,
                    e.get("weight"),
                    self._repo_id,  # repo_id column (schema v7)
                )
                edge_rows.append(row)
                # Primary key matches schema v4: (source, target, relation,
                # source_file, source_location). Use the normalised values
                # so the set comparison is symmetric with what's stored.
                edge_keys.add((row[0], row[1], row[2], row[6], row[7]))
                edges_loaded += 1

            # Fetch existing edge keys scoped to this repo
            if self._repo_id is not None:
                existing_edge_keys = {
                    (r[0], r[1], r[2], r[3] or "", r[4] or "")
                    for r in cur.execute(
                        """SELECT source, target, relation, source_file, source_location
                           FROM graph_edges WHERE repo_id = ?""",
                        (self._repo_id,),
                    ).fetchall()
                }
            else:
                existing_edge_keys = {
                    (r[0], r[1], r[2], r[3] or "", r[4] or "")
                    for r in cur.execute(
                        """SELECT source, target, relation, source_file, source_location
                           FROM graph_edges WHERE repo_id IS NULL"""
                    ).fetchall()
                }

            edges_to_delete = existing_edge_keys - edge_keys
            if edges_to_delete:
                cur.executemany(
                    """DELETE FROM graph_edges
                       WHERE source = ? AND target = ? AND relation = ?
                         AND COALESCE(source_file, '') = ?
                         AND COALESCE(source_location, '') = ?""",
                    list(edges_to_delete),
                )

            # First normalise any legacy NULL rows so subsequent INSERT
            # OR REPLACE can dedupe against them. This is a one-shot
            # cleanup; new inserts always use "" so it's a no-op after
            # the first Phase-C-aware run.
            cur.execute(
                """UPDATE graph_edges
                   SET source_file = COALESCE(source_file, ''),
                       source_location = COALESCE(source_location, '')
                   WHERE source_file IS NULL OR source_location IS NULL"""
            )

            if edge_rows:
                cur.executemany(
                    """INSERT OR REPLACE INTO graph_edges
                       (source, target, relation, confidence, confidence_score,
                        context, source_file, source_location, weight, repo_id)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    edge_rows,
                )
            edges_added = len(edge_keys - existing_edge_keys)

            # ---- meta (regenerate; use per-repo keys in multi-repo mode) --
            now_iso = datetime.now(UTC).isoformat()
            file_mtime = self._graph_path.stat().st_mtime
            # Use per-repo meta keys when repo_id is set
            suffix = f":{self._repo_id}" if self._repo_id is not None else ""
            for k, v in (
                (f"last_loaded_at{suffix}", now_iso),
                (f"last_loaded_mtime{suffix}", str(file_mtime)),
                (f"graph_path{suffix}", str(self._graph_path)),
                (f"confidence_filter{suffix}", ",".join(self._confidence)),
            ):
                cur.execute(
                    "INSERT OR REPLACE INTO graph_meta(key, value) VALUES(?, ?)",
                    (k, v),
                )
            if own_transaction:
                self._storage.commit()
        except Exception:
            if own_transaction:
                self._storage._conn.rollback()
            raise

        duration_ms = int(
            (datetime.now(UTC) - start).total_seconds() * 1000
        )
        result = LoadResult(
            nodes_loaded=len(nodes),
            edges_loaded=edges_loaded,
            edges_filtered=edges_filtered,
            communities=len({cid for cid, _ in node_communities.values()}),
            duration_ms=duration_ms,
            graph_path=str(self._graph_path),
            confidence_filter=self._confidence,
            nodes_added=nodes_added,
            nodes_deleted=len(nodes_to_delete),
            edges_added=edges_added,
            edges_deleted=len(edges_to_delete),
        )
        log.info("graphify_loader.done", **result.as_log_kwargs())
        return result

    # ------------------------------------------------------------- introspection

    def stats(self) -> dict[str, object] | None:
        """Return a summary suitable for ``Storage.stats()['graph']``.

        ``None`` when the loader has never populated the tables.

        Multi-repo mode: reports stats for this repo only when repo_id is set,
        or aggregate stats when repo_id is None.
        """
        cur = self._storage._conn.cursor()
        last_loaded = self._get_meta("last_loaded_at")
        if last_loaded is None:
            return None

        # Scope queries by repo_id when set
        if self._repo_id is not None:
            n_nodes = cur.execute(
                "SELECT COUNT(*) AS n FROM graph_nodes WHERE repo_id = ?",
                (self._repo_id,),
            ).fetchone()["n"]
            n_edges = cur.execute(
                "SELECT COUNT(*) AS n FROM graph_edges WHERE repo_id = ?",
                (self._repo_id,),
            ).fetchone()["n"]
            by_conf = {
                row["confidence"]: int(row["n"])
                for row in cur.execute(
                    """SELECT confidence, COUNT(*) AS n FROM graph_edges
                       WHERE repo_id = ? GROUP BY confidence""",
                    (self._repo_id,),
                ).fetchall()
            }
            n_communities = cur.execute(
                """SELECT COUNT(DISTINCT community_id) AS n FROM graph_nodes
                   WHERE community_id IS NOT NULL AND repo_id = ?""",
                (self._repo_id,),
            ).fetchone()["n"]
        else:
            # Aggregate stats across all repos
            n_nodes = cur.execute(
                "SELECT COUNT(*) AS n FROM graph_nodes"
            ).fetchone()["n"]
            n_edges = cur.execute(
                "SELECT COUNT(*) AS n FROM graph_edges"
            ).fetchone()["n"]
            by_conf = {
                row["confidence"]: int(row["n"])
                for row in cur.execute(
                    "SELECT confidence, COUNT(*) AS n FROM graph_edges GROUP BY confidence"
                ).fetchall()
            }
            n_communities = cur.execute(
                "SELECT COUNT(DISTINCT community_id) AS n FROM graph_nodes WHERE community_id IS NOT NULL"
            ).fetchone()["n"]

        return {
            "nodes": int(n_nodes),
            "edges_total": int(n_edges),
            "edges_by_confidence": by_conf,
            "communities": int(n_communities),
            "last_loaded_at": last_loaded,
            "graph_path": self._get_meta("graph_path") or str(self._graph_path),
            "confidence_filter": (
                (self._get_meta("confidence_filter") or "").split(",")
                if self._get_meta("confidence_filter")
                else list(self._confidence)
            ),
            "repo_id": self._repo_id,
        }

    # ------------------------------------------------------------------ helpers

    def _get_meta(self, key: str) -> str | None:
        """Get a meta value, using per-repo key suffix when repo_id is set."""
        suffix = f":{self._repo_id}" if self._repo_id is not None else ""
        row = self._storage._conn.execute(
            "SELECT value FROM graph_meta WHERE key = ?", (f"{key}{suffix}",)
        ).fetchone()
        return row["value"] if row else None
