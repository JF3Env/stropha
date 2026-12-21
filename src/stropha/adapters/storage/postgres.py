"""Storage adapter for PostgreSQL + pgvector + native full-text search.

This is the MVCC-backed sibling of the ``sqlite-vec`` adapter. It implements
the same :class:`stropha.stages.storage.StorageStage` protocol so the Pipeline,
retrieval streams and CLI depend only on the abstract surface — they neither
know nor care that the backend is Postgres.

Why this exists
---------------
SQLite serializes writers and takes a database-wide exclusive lock during
``VACUUM``/rebuild, so a long indexing run blocks the live MCP read path
("database is locked"). PostgreSQL uses MVCC: readers never block writers and
writers never block readers, so the index can be rebuilt while the server keeps
serving. See ``docs/architecture`` for the migration rationale.

Mapping from the sqlite-vec schema
----------------------------------
- ``vec_chunks`` (vec0 virtual table) -> ``chunks.embedding vector(N)`` (pgvector),
  KNN via the L2 operator ``<->``. Vectors are assumed normalized, so the same
  ``score = max(0, 1 - d²/2)`` transform reproduces cosine similarity.
- ``fts_chunks`` (FTS5 contentless) -> ``chunks.fts tsvector`` (GIN index),
  ranked with ``ts_rank_cd``. The indexed document is the SAME augmented text
  produced by :func:`stropha.storage.sqlite._fts_text` (CamelCase split, doubled
  file stem, path/dir tokens) so BM25-style ordering stays comparable.

The PostgreSQL backend provides the same indexing, retrieval, graph, session,
episode, project-memory and cross-session-cache surfaces as ``sqlite-vec``.
Shared consumers use the compatibility layer below where they still issue
SQLite-dialect queries.

The heavy ``psycopg`` import is deferred to :meth:`__init__` so importing this
module (which the adapter autoloader does for *every* install) stays cheap and
never fails when the optional ``postgres`` extra is absent.
"""

from __future__ import annotations

import functools
import json
import threading
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from ...errors import EmbeddingDimensionMismatchError, StorageError
from ...logging import get_logger
from ...models import (
    SOURCE_SNAPSHOT_META_PREFIX,
    Chunk,
    EpisodeRecord,
    ProjectMemoryRecord,
    RepoStats,
    SearchHit,
    SessionRecord,
    StoredFileMeta,
)
from ...pipeline.base import StageHealth
from ...pipeline.registry import register_adapter
from ...secondary_embeddings import SECONDARY_EMBEDDING_DIM

# Pure text helpers reused verbatim so FTS/symbol tokenization matches the
# sqlite-vec backend exactly. These pull in ``storage.sqlite`` (and therefore
# ``sqlite_vec``, a core dependency), which is cheap and always installed.
from ...storage.sqlite import (
    SCHEMA_VERSION,
    _fts_text,
    _identifier_tokens,
    _repo_from_row,
    _snippet,
    _source_evidence_from_row,
)
from ...storage_schema import REPO_SCOPED_TABLES, repo_scoped_meta_keys

if TYPE_CHECKING:
    from ...ingest.git_meta import RepoIdentity
    from ...secondary_embeddings import SecondaryEmbeddingChunk, SecondaryEmbeddingVector
    from ...stages.storage import FileSnapshotChunkWrite

log = get_logger(__name__)

_HNSW_VECTOR_MAX_DIM = 2000
_HNSW_HALFVEC_MAX_DIM = 4000

# Shared SELECT list: chunk columns + repo_* aliases consumed by
# ``_repo_from_row``. Mirrors ``_REPO_JOIN_COLUMNS`` in storage/sqlite.py.
_REPO_COLS = f"""
    c.chunk_id, c.rel_path, c.language, c.kind, c.symbol,
    c.start_line, c.end_line, c.content,
    NULL::text        AS source_slice_sha256,
    (SELECT value FROM meta
      WHERE key = '{SOURCE_SNAPSHOT_META_PREFIX}' || c.repo_id::text)
                      AS source_snapshot_version,
    f.content_hash    AS source_file_sha256,
    f.last_indexed_at AS source_observed_at,
    r.normalized_key AS repo_normalized_key,
    r.remote_url     AS repo_url,
    r.root_path      AS repo_local_path,
    r.default_branch AS repo_default_branch,
    r.head_commit    AS repo_head_commit
"""


def _vec_literal(vec: list[float]) -> str:
    """pgvector text input form: ``[1.0,2.0,3.0]`` (cast with ``::vector``)."""
    return "[" + ",".join(str(float(x)) for x in vec) + "]"


def _hnsw_index_expression(column: str, dim: int) -> str | None:
    """Return an HNSW index expression supported by pgvector for ``dim``."""
    if dim <= _HNSW_VECTOR_MAX_DIM:
        return f"{column} vector_l2_ops"
    if dim <= _HNSW_HALFVEC_MAX_DIM:
        return f"({column}::halfvec({dim})) halfvec_l2_ops"
    return None


def _distance_expression(column: str, dim: int) -> str:
    """Return distance SQL matching the selected HNSW expression index."""
    if _HNSW_VECTOR_MAX_DIM < dim <= _HNSW_HALFVEC_MAX_DIM:
        return f"({column}::halfvec({dim})) <-> %s::halfvec({dim})"
    return f"{column} <-> %s::vector"


def _scoped_read(method: Any) -> Any:
    """End standalone psycopg reads without committing a caller's outer write.

    The reads share the single writer connection (``self._raw``), and
    psycopg's transaction stack is per-connection and LIFO: two threads that
    push/pop ``transaction()`` contexts in an interleaved order corrupt it and
    fail with ``OutOfOrderTransactionNesting``. Frontend endpoints run in
    ``asyncio.to_thread`` workers and overlap freely, so every scoped read
    takes the re-entrant reader lock. Re-entrant because ``stats`` composes
    other scoped reads (``list_repos``, ``_db_size``, ``_graph_stats``).
    """

    @functools.wraps(method)
    def wrapped(self: PostgresStorage, *args: Any, **kwargs: Any) -> Any:
        with self._scoped_read_lock, self._raw.transaction():
            return method(self, *args, **kwargs)

    return wrapped


# Function words of English and Portuguese questions. They match most chunks, and
# ``ts_rank_cd`` neither skips them nor weighs rare words higher, so they cost
# time and blur the ranking.
_QUERY_STOPWORDS = frozenset(
    """
    an and are as at be been but by can could did do does for from had has have how if in
    into is it its me my not of on or our should so than that the their them then there
    these they this those to was we were what when where which while who why will with would
    you your ao aos as com como da das de do dos em entre essa esse esta este eu foi isso
    mais mas na nas no nos num numa ou para pela pelo por porque qual quais quando que se
    sem ser seu sua sao são tem um uma umas uns onde
    """.split()  # noqa: SIM905 - easier to read and edit than a list
)


def _pg_tsquery(query: str) -> str:
    """Turn free text into a safe ``to_tsquery('simple', ...)`` OR-expression.

    Mirrors ``_sanitize_fts_query`` (CamelCase split + drop ≤1-char tokens) but
    emits Postgres tsquery syntax (``tok1 | tok2``) instead of FTS5's
    ``"tok1" OR "tok2"``. Tokens are lowercased and stripped to word chars so
    the query never trips tsquery's grammar. Function words are dropped unless
    the query has nothing else.
    """
    import re

    from ...storage.sqlite import _split_identifiers

    cleaned = re.sub(r"[^\w\s.]+", " ", query)
    cleaned = _split_identifiers(cleaned)
    tokens = []
    for tok in cleaned.split():
        norm = re.sub(r"\W", "", tok).lower()
        if len(norm) > 1:
            tokens.append(norm)
    # de-dup preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            uniq.append(token)
    content_words = [token for token in uniq if token not in _QUERY_STOPWORDS]
    return " | ".join(content_words or uniq)


# --------------------------------------------------------------------------
# SQLite-dialect compatibility shim for the ``_conn`` escape hatch.
#
# Several modules (retrieval/graph.py, retrieval/cross_session_cache.py,
# ingest/graphify_loader.py, ingest/graph_vec_loader.py, ingest/glossary.py,
# the graph-vec stream and graph-aware enricher) reach into ``storage._conn``
# and run SQLite-dialect SQL. Rather than rewrite all of them, ``_conn`` on the
# Postgres backend returns this shim, which translates the SQLite-isms those
# modules use into Postgres on the fly:
#   * ``?``           -> ``%s``
#   * ``x IS NOT ?``  -> ``x IS DISTINCT FROM %s``
#   * ``INSERT OR REPLACE INTO t (...)`` -> ``... ON CONFLICT (<pk>) DO UPDATE``
#   * ``INSERT OR IGNORE INTO t (...)``  -> ``... ON CONFLICT DO NOTHING``
#   * ``BEGIN [IMMEDIATE]`` / ``PRAGMA ...`` -> swallowed (psycopg owns txns)
# The backend's own typed methods use the raw psycopg connection (``self._raw``)
# directly, so this translation never touches the index/search hot paths.
# --------------------------------------------------------------------------

# Conflict targets for the ``INSERT OR REPLACE`` statements issued via _conn.
_UPSERT_PK: dict[str, list[str]] = {
    "graph_nodes": ["node_id"],
    "graph_edges": ["source", "target", "relation", "source_file", "source_location"],
    "graph_meta": ["key"],
}

# Session advisory-lock key that serializes concurrent index writers so two
# `stropha index` runs can't deadlock on chunks/files. Arbitrary constant.
_INDEX_LOCK_KEY = 0x53545250  # "STRP"
_FTS_AUGMENT_BATCH_SIZE = 1_000

# pgvector applies WHERE after the HNSW scan, which yields only
# ``hnsw.ef_search`` (default 40) rows for the whole table. A repo-scoped query
# could then return few or no rows, so scopes up to this size are ranked exactly
# (about 60 ms for 48,000 chunks of 768 dims).
_EXACT_SCAN_MAX_CHUNKS = 100_000
_HNSW_EF_SEARCH_MAX = 1_000

# Columns introduced after their tables first shipped. PostgreSQL's
# CREATE TABLE IF NOT EXISTS does not add them to an existing table, so mirror
# SQLite's guarded forward migrations explicitly.
_FORWARD_COLUMN_MIGRATIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "chunks": (
        ("repo_id", "bigint REFERENCES repos(id)"),
        ("embedding_text", "text"),
        ("enricher_id", "text"),
    ),
    "files": (
        ("last_enricher_id", "text"),
        ("last_embedder_model", "text"),
    ),
    "sessions": (("scratchpad", "text NOT NULL DEFAULT ''"),),
    "project_memory": (("provenance_commit", "text"),),
    "episodes": (("provenance_commit", "text"),),
    "graph_nodes": (
        ("embedding", "bytea"),
        ("embedding_model", "text"),
        ("embedding_dim", "integer"),
        ("repo_id", "bigint REFERENCES repos(id)"),
    ),
    "graph_edges": (("repo_id", "bigint REFERENCES repos(id)"),),
}

# The additive migration columns plus the table introduced in v14 must exist
# before schema_version can advertise the current shape.
_REQUIRED_SCHEMA_COLUMNS = (
    *(
        (table, column)
        for table, columns in _FORWARD_COLUMN_MIGRATIONS.items()
        for column, _declaration in columns
    ),
    ("secondary_embeddings", "chunk_rowid"),
    ("secondary_embeddings", "content_hash"),
    ("secondary_embeddings", "embedder_id"),
    ("secondary_embeddings", "embedding_dim"),
    ("secondary_embeddings", "embedding"),
)

# Every index `_run_migration_ddl` creates. Add new ones here too: a database
# missing any of them runs the DDL again.
_REQUIRED_INDEXES = (
    "idx_chunks_content_hash",
    "idx_chunks_embedding",
    "idx_chunks_enricher",
    "idx_chunks_fts",
    "idx_chunks_language",
    "idx_chunks_rel_path",
    "idx_chunks_repo",
    "idx_csc_expires",
    "idx_csc_model",
    "idx_csc_repo",
    "idx_enrichments_enricher",
    "idx_episodes_repo_created",
    "idx_episodes_session",
    "idx_files_content_hash",
    "idx_files_repo_path",
    "idx_graph_edges_relation",
    "idx_graph_edges_repo",
    "idx_graph_edges_source_relation",
    "idx_graph_edges_target_relation",
    "idx_graph_nodes_community",
    "idx_graph_nodes_label",
    "idx_graph_nodes_repo",
    "idx_graph_nodes_source_file",
    "idx_pm_expires",
    "idx_pm_repo",
    "idx_pm_repo_kind",
    "idx_secondary_embeddings_embedding",
    "idx_secondary_embeddings_identity",
    "idx_sessions_client_id",
    "idx_sessions_updated_at",
)

# DSNs whose schema this process has already migrated and structurally
# verified. The MCP daemon builds a fresh Storage per transport session;
# without this memo every session re-runs ~25 idempotent DDL statements, and
# CREATE INDEX IF NOT EXISTS takes a SHARE lock on its table *even when the
# index already exists* — queueing behind any in-flight `stropha index` write
# transaction and wedging session creation until the indexer commits.
_MIGRATED_DSNS: set[str] = set()

# A cold-start migration can still collide with a concurrent indexing run, so
# bound each attempt's lock wait and retry instead of hanging indefinitely.
_MIGRATE_LOCK_TIMEOUT = "5s"
_MIGRATE_LOCK_RETRIES = 3
_MIGRATE_LOCK_RETRY_DELAY_S = 2.0


def _translate_sqlite_sql(sql: str) -> str | None:
    """Translate a SQLite-dialect statement to Postgres. ``None`` = swallow."""
    import re

    stripped = sql.lstrip()
    upper = stripped[:7].upper()
    if upper.startswith("BEGIN") or upper.startswith("PRAGMA"):
        return None

    m = re.match(
        r"^\s*INSERT\s+OR\s+(REPLACE|IGNORE)\s+INTO\s+(\w+)\s*\(([^)]*)\)",
        sql,
        flags=re.IGNORECASE,
    )
    if m:
        mode = m.group(1).upper()
        table = m.group(2).lower()
        cols = [c.strip() for c in m.group(3).split(",")]
        base = re.sub(
            r"^\s*INSERT\s+OR\s+(REPLACE|IGNORE)\s+INTO",
            "INSERT INTO",
            sql,
            count=1,
            flags=re.IGNORECASE,
        )
        pk = _UPSERT_PK.get(table)
        if mode == "IGNORE" or pk is None:
            sql = base.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
        else:
            non_pk = [c for c in cols if c not in pk]
            set_clause = ", ".join(f"{c}=EXCLUDED.{c}" for c in non_pk)
            if not set_clause:
                set_clause = f"{pk[0]}=EXCLUDED.{pk[0]}"
            sql = (
                base.rstrip().rstrip(";")
                + f" ON CONFLICT ({', '.join(pk)}) DO UPDATE SET {set_clause}"
            )

    # `x IS NOT ?` is valid SQLite but a syntax error in Postgres.
    sql = re.sub(r"\bIS\s+NOT\s+\?", "IS DISTINCT FROM ?", sql, flags=re.IGNORECASE)
    # qmark -> psycopg pyformat. The codebase never embeds a literal `?`.
    return sql.replace("?", "%s")


class _Row:
    """sqlite3.Row-like row: supports positional (``row[0]``), by-name
    (``row["col"]``), ``.get()``, ``.keys()``, iteration and ``dict(row)``.

    The graph/cache/glossary consumers mix all of these access styles
    (e.g. the graphify loader reads ``row[0]`` while graph.py reads
    ``row["col"]``), which psycopg's ``dict_row`` / ``tuple_row`` cannot
    satisfy alone.
    """

    __slots__ = ("_cols", "_map", "_vals")

    def __init__(self, cols: list[str], vals: Any) -> None:
        self._cols = cols
        self._vals = vals
        self._map = {c: vals[i] for i, c in enumerate(cols)}

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return self._vals[key]
        return self._map[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._map.get(key, default)

    def keys(self) -> list[str]:
        return self._cols

    def __iter__(self) -> Any:
        return iter(self._vals)

    def __len__(self) -> int:
        return len(self._vals)

    def __contains__(self, key: Any) -> bool:
        return key in self._map


def _sqlite_like_row(cursor: Any) -> Any:
    def make(values: Any) -> _Row:
        cols = [d.name for d in (cursor.description or [])]
        return _Row(cols, values)

    return make


class _CompatCursor:
    """Cursor wrapper that translates SQLite-dialect SQL before executing."""

    def __init__(self, cur: Any) -> None:
        self._cur = cur

    def execute(self, sql: str, params: Any = ()) -> _CompatCursor:
        translated = _translate_sqlite_sql(sql)
        if translated is not None:
            self._cur.execute(translated, params)
        return self

    def executemany(self, sql: str, seq: Any) -> _CompatCursor:
        translated = _translate_sqlite_sql(sql)
        if translated is not None:
            self._cur.executemany(translated, list(seq))
        return self

    def fetchone(self) -> Any:
        return self._cur.fetchone()

    def fetchall(self) -> Any:
        return self._cur.fetchall()

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    @property
    def lastrowid(self) -> Any:
        return None

    def close(self) -> None:
        self._cur.close()

    def __iter__(self) -> Any:
        return iter(self._cur)

    def __enter__(self) -> _CompatCursor:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class _CompatConn:
    """``storage._conn`` shim presenting a sqlite3-like API over psycopg."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def cursor(self) -> _CompatCursor:
        # sqlite3.Row-like rows so external consumers can use both positional
        # (``row[0]`` — the graphify loader) and by-name (``row["col"]`` —
        # graph.py) access on the same result.
        return _CompatCursor(self._raw.cursor(row_factory=_sqlite_like_row))

    def execute(self, sql: str, params: Any = ()) -> _CompatCursor:
        cur = self.cursor()
        cur.execute(sql, params)
        return cur

    def executemany(self, sql: str, seq: Any) -> _CompatCursor:
        cur = self.cursor()
        cur.executemany(sql, seq)
        return cur

    def commit(self) -> None:
        self._raw.commit()

    def rollback(self) -> None:
        self._raw.rollback()

    @property
    def in_transaction(self) -> bool:
        import psycopg

        return self._raw.info.transaction_status != psycopg.pq.TransactionStatus.IDLE


class PostgresStorageConfig(BaseModel):
    dsn: str = Field(
        default="postgresql://stropha:stropha@127.0.0.1:54329/stropha",
        description=(
            "libpq connection string for the Postgres+pgvector backend. "
            "Defaults to the local Docker instance started by "
            "`STROPHA_USE_POSTGRES=1 bin/stropha-mcp-ensure`. Override with "
            "`pipeline.storage.config.dsn` in ~/.stropha/config.yaml."
        ),
    )
    read_pool_size: int = Field(
        default=8,
        ge=1,
        le=64,
        description="Maximum concurrent PostgreSQL retrieval connections.",
    )
    read_pool_timeout: float = Field(
        default=5.0,
        gt=0.0,
        le=60.0,
        description="Maximum seconds to wait for a retrieval connection.",
    )


@register_adapter(stage="storage", name="postgres")
class PostgresStorage:
    """StorageStage backed by PostgreSQL + pgvector + tsvector."""

    Config = PostgresStorageConfig

    # Graph subsystem is ported: graphify mirror load + find_* traversal run
    # against the Postgres graph tables (via the typed methods + the _conn
    # compatibility shim). Pipeline.run() loads the graph mirror for this
    # backend.
    graph_capable = True

    def __init__(
        self,
        config: PostgresStorageConfig | None = None,
        *,
        embedding_dim: int | None = None,
        force_rebuild: bool = False,
    ) -> None:
        if config is None:
            config = PostgresStorageConfig()
        if embedding_dim is None:
            raise ValueError(
                "PostgresStorage requires `embedding_dim=` (propagate from the active embedder)."
            )
        self._adapter_config = config
        self._dsn = config.dsn
        self._dim = embedding_dim
        self._index_lock_held = False
        self._scoped_read_lock = threading.RLock()

        try:
            import psycopg
            import psycopg_pool  # noqa: F401
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dep
            raise StorageError(
                "PostgresStorage needs psycopg. Install the extra: "
                "`uv pip install 'psycopg[binary,pool]>=3.2'` (or `pip install "
                "'stropha[postgres]'`)."
            ) from exc

        try:
            self._raw = self._connect()
        except psycopg.Error as exc:
            raise StorageError(
                f"Could not connect to Postgres at {self._dsn!r}: {exc}. Is it "
                f"running? Try `STROPHA_USE_POSTGRES=1 bin/stropha-mcp-ensure`."
            ) from exc

        # ``_conn`` is the StorageStage escape hatch. External consumers
        # (graph traversal, cross_session_cache, glossary, graphify loaders)
        # issue SQLite-dialect SQL through it, so it is the compatibility shim.
        # The backend's own methods use ``self._raw`` (native psycopg) directly.
        self._conn = _CompatConn(self._raw)

        self._migrate()
        if force_rebuild:
            self._reset_dim_dependent_tables_if_needed()
        self._check_dimension_consistency()
        self._read_pool = self._open_read_pool()

    # ----- connection lifecycle -------------------------------------------

    def _connect(self) -> Any:
        """Open a fresh psycopg connection using the configured DSN."""
        import psycopg
        from psycopg.rows import dict_row

        scope_lock = self._scoped_read_lock

        class SharedConnection(psycopg.Connection[Any]):
            """End a transaction only when no other thread is in a scoped read.

            psycopg rejects ``commit()``/``rollback()`` while any thread is inside
            ``transaction()``. The health check runs one on every MCP call, so
            two active sessions used to break each other's searches.
            """

            def commit(self) -> None:
                with scope_lock:
                    super().commit()

            def rollback(self) -> None:
                with scope_lock:
                    super().rollback()

        return SharedConnection.connect(self._dsn, row_factory=dict_row, autocommit=False)

    def _open_read_pool(self) -> Any:
        """Create the independent bounded pool used by retrieval reads."""
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        pool = None
        try:
            pool = ConnectionPool(
                conninfo=self._dsn,
                min_size=1,
                max_size=self._adapter_config.read_pool_size,
                timeout=self._adapter_config.read_pool_timeout,
                kwargs={"autocommit": True, "row_factory": dict_row},
                check=ConnectionPool.check_connection,
                name="stropha-retrieval",
                open=True,
            )
            pool.wait(timeout=self._adapter_config.read_pool_timeout)
            return pool
        except Exception as exc:
            if pool is not None:
                pool.close()
            self._raw.close()
            raise StorageError(f"Could not initialize PostgreSQL read pool: {exc}") from exc

    @contextmanager
    def _read_connection(self) -> Iterator[Any]:
        """Use the writer during indexing; otherwise check out a pooled reader."""
        if self._index_lock_held:
            with self._raw.transaction():
                yield self._raw
            return

        from psycopg_pool import PoolTimeout

        try:
            with self._read_pool.connection(
                timeout=self._adapter_config.read_pool_timeout
            ) as connection:
                yield connection
        except PoolTimeout as exc:
            raise StorageError("Timed out waiting for a PostgreSQL retrieval connection") from exc

    def _reconnect(self) -> None:
        """Replace a dead connection with a fresh one, rebinding the
        SQLite-dialect shim (``self._conn``) so every downstream consumer
        (search, graph traversal, session store) transparently uses the new
        connection — they all reach Postgres through ``self._raw``."""
        import contextlib

        with contextlib.suppress(Exception):  # old connection already broken
            self._raw.close()
        self._raw = self._connect()
        self._conn._raw = self._raw
        log.warning("postgres.reconnected")

    def ensure_connected(self) -> None:
        """Best-effort connection heal, safe to call at every request boundary.

        The backend holds a single long-lived psycopg connection. When the
        Postgres container is bounced out from under a running daemon (e.g. a
        Colima/Docker VM restart on laptop sleep), that connection dies and —
        without this — every subsequent query fails on a dead socket until the
        daemon is restarted. Here we cheaply detect the drop (one ``SELECT 1``)
        and reconnect. Never raises: a real outage simply surfaces later as the
        usual ``StorageError`` from the actual query.
        """
        # Don't disturb an in-flight indexing transaction (advisory lock held).
        if self._index_lock_held:
            return
        import psycopg

        try:
            if self._raw.closed:
                self._reconnect()
                return
            if self._raw.info.transaction_status == psycopg.pq.TransactionStatus.INERROR:
                self._raw.rollback()  # otherwise every later statement fails
            with self._raw.cursor() as cur:
                cur.execute("SELECT 1")
            # Commit, not rollback: another session's write may sit between its
            # INSERT and its own commit, and a rollback here would discard it.
            self._raw.commit()
        except (psycopg.OperationalError, psycopg.InterfaceError):
            try:
                self._reconnect()
            except Exception as exc:  # reconnect failed; the real query surfaces it
                log.warning("postgres.reconnect_failed", error=str(exc))

    # ----- schema ---------------------------------------------------------

    def _migrate(self) -> None:
        if self._dsn in _MIGRATED_DSNS:
            return
        import time

        import psycopg

        if self._schema_is_current():
            _MIGRATED_DSNS.add(self._dsn)
            return
        for attempt in range(_MIGRATE_LOCK_RETRIES):
            try:
                self._run_migration_ddl()
                break
            except psycopg.errors.LockNotAvailable as exc:
                self._raw.rollback()
                if attempt == _MIGRATE_LOCK_RETRIES - 1:
                    raise StorageError(
                        "Schema migration timed out waiting for a table lock "
                        "(a concurrent indexing run is probably holding a "
                        "long write transaction). Retry once indexing "
                        "finishes."
                    ) from exc
                log.warning(
                    "postgres.migrate_lock_retry",
                    attempt=attempt + 1,
                    retries=_MIGRATE_LOCK_RETRIES,
                )
                time.sleep(_MIGRATE_LOCK_RETRY_DELAY_S)
            except StorageError:
                self._raw.rollback()
                raise
        _MIGRATED_DSNS.add(self._dsn)

    def _schema_is_current(self) -> bool:
        """Report whether the DDL would be a no-op, reading catalogs only.

        Even no-op DDL takes table locks (``ADD COLUMN IF NOT EXISTS`` takes
        ACCESS EXCLUSIVE), so running it on every start deadlocks with the
        write transactions of another indexer and blocks searches.
        """
        try:
            with self._raw.cursor() as cur:
                cur.execute(
                    "SELECT to_regclass('meta') IS NOT NULL "
                    "AND to_regclass('repos') IS NOT NULL AS present;"
                )
                if not cur.fetchone()["present"]:
                    return False
                cur.execute(
                    "SELECT key, value FROM meta WHERE key IN ('schema_version', 'embedding_dim');"
                )
                meta = {row["key"]: row["value"] for row in cur.fetchall()}
                if "embedding_dim" not in meta or int(meta.get("schema_version", 0)) < (
                    SCHEMA_VERSION
                ):
                    return False
                cur.execute(
                    "SELECT count(*) AS n FROM pg_indexes "
                    "WHERE schemaname = current_schema() AND indexname = ANY(%s);",
                    (list(_REQUIRED_INDEXES),),
                )
                if cur.fetchone()["n"] != len(_REQUIRED_INDEXES):
                    return False
                self._verify_schema_columns(cur)
                return True
        except StorageError:
            return False  # a column is missing: let the DDL add it
        finally:
            self._raw.rollback()

    def _run_migration_ddl(self) -> None:
        with self._raw.cursor() as cur:
            # SET LOCAL scopes the timeout to this transaction (psycopg opened
            # one implicitly: autocommit=False), so the bounded lock wait never
            # leaks into the search/index paths sharing this connection.
            cur.execute(f"SET LOCAL lock_timeout = '{_MIGRATE_LOCK_TIMEOUT}';")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key   text PRIMARY KEY,
                    value text NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS repos (
                    id               bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    normalized_key   text NOT NULL UNIQUE,
                    remote_url       text,
                    root_path        text NOT NULL,
                    default_branch   text,
                    head_commit      text,
                    first_indexed_at text NOT NULL,
                    last_indexed_at  text NOT NULL
                );
                """
            )
            self._create_chunk_tables(cur)
            self._create_aux_tables(cur)
            self._verify_schema_columns(cur)
            cur.execute(
                "INSERT INTO meta(key, value) VALUES ('schema_version', %s) "
                "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value "
                "WHERE CAST(meta.value AS integer) < CAST(EXCLUDED.value AS integer);",
                (str(SCHEMA_VERSION),),
            )
            cur.execute(
                "INSERT INTO meta(key, value) VALUES ('embedding_dim', %s) "
                "ON CONFLICT (key) DO NOTHING;",
                (str(self._dim),),
            )
        self._raw.commit()

    @staticmethod
    def _add_forward_columns(cur: Any, table: str) -> None:
        for column, declaration in _FORWARD_COLUMN_MIGRATIONS.get(table, ()):
            cur.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {declaration};")

    @staticmethod
    def _verify_schema_columns(cur: Any) -> None:
        tables = [table for table, _column in _REQUIRED_SCHEMA_COLUMNS]
        columns = [column for _table, column in _REQUIRED_SCHEMA_COLUMNS]
        cur.execute(
            """
            SELECT required.table_name, required.column_name
            FROM unnest(%s::text[], %s::text[])
                AS required(table_name, column_name)
            WHERE NOT EXISTS (
                SELECT 1
                FROM information_schema.columns AS actual
                WHERE actual.table_schema = current_schema()
                  AND actual.table_name = required.table_name
                  AND actual.column_name = required.column_name
            )
            ORDER BY required.table_name, required.column_name;
            """,
            (tables, columns),
        )
        missing = cur.fetchall()
        if missing:
            names = ", ".join(f"{row['table_name']}.{row['column_name']}" for row in missing)
            raise StorageError(
                f"PostgreSQL schema v{SCHEMA_VERSION} verification failed; "
                f"missing required columns: {names}"
            )

    def _create_chunk_tables(self, cur: Any) -> None:
        """Create chunks/files/enrichments + indexes. Idempotent."""
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id              bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                chunk_id        text NOT NULL UNIQUE,
                rel_path        text NOT NULL,
                language        text NOT NULL,
                kind            text NOT NULL,
                symbol          text,
                parent_chunk_id text,
                start_line      integer NOT NULL,
                end_line        integer NOT NULL,
                content         text NOT NULL,
                content_hash    text NOT NULL,
                embedding_model text NOT NULL,
                embedding_dim   integer NOT NULL,
                indexed_at      text NOT NULL,
                repo_id         bigint REFERENCES repos(id),
                embedding_text  text,
                enricher_id     text,
                embedding       vector({self._dim}),
                fts             tsvector
            );
            """
        )
        self._add_forward_columns(cur, "chunks")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_rel_path ON chunks(rel_path);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_content_hash ON chunks(content_hash);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_language ON chunks(language);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_repo ON chunks(repo_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_enricher ON chunks(enricher_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_fts ON chunks USING gin(fts);")
        hnsw_expression = _hnsw_index_expression("embedding", self._dim)
        if hnsw_expression is not None:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON chunks "
                f"USING hnsw ({hnsw_expression});"
            )
        else:
            log.warning(
                "postgres.hnsw_skipped",
                dim=self._dim,
                max_dim=_HNSW_HALFVEC_MAX_DIM,
            )
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS secondary_embeddings (
                chunk_rowid  bigint PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                content_hash text NOT NULL,
                embedder_id  text NOT NULL,
                embedding_dim integer NOT NULL,
                embedding    vector({SECONDARY_EMBEDDING_DIM}) NOT NULL
            );
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_secondary_embeddings_identity "
            "ON secondary_embeddings(embedder_id, embedding_dim);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_secondary_embeddings_embedding "
            "ON secondary_embeddings USING hnsw (embedding vector_l2_ops);"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS files (
                id                  bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                repo_id             bigint NOT NULL REFERENCES repos(id),
                rel_path            text NOT NULL,
                content_hash        text NOT NULL,
                size_bytes          bigint NOT NULL,
                mtime               double precision NOT NULL,
                last_indexed_at     text NOT NULL,
                last_chunk_count    integer NOT NULL DEFAULT 0,
                last_enricher_id    text,
                last_embedder_model text,
                UNIQUE (repo_id, rel_path)
            );
            """
        )
        self._add_forward_columns(cur, "files")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_files_repo_path ON files(repo_id, rel_path);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_files_content_hash ON files(content_hash);")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS enrichments (
                content_hash   text NOT NULL,
                enricher_id    text NOT NULL,
                embedding_text text NOT NULL,
                cached_at      text NOT NULL,
                PRIMARY KEY (content_hash, enricher_id)
            );
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_enrichments_enricher ON enrichments(enricher_id);"
        )

    def _create_aux_tables(self, cur: Any) -> None:
        """Non-dim-dependent tables. Created once; NOT dropped on dim reset.

        Includes durable session state, project memory, episodes, the
        cross-session cache and the graph mirror used by MCP tools.
        """
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id       text PRIMARY KEY,
                client_id        text,
                created_at       text NOT NULL,
                updated_at       text NOT NULL,
                seen_chunk_ids   text NOT NULL DEFAULT '[]',
                pinned_chunk_ids text NOT NULL DEFAULT '[]',
                meta             text NOT NULL DEFAULT '{}',
                scratchpad       text NOT NULL DEFAULT ''
            );
            """
        )
        self._add_forward_columns(cur, "sessions")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sessions_client_id ON sessions(client_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at);")

        # ----- project memory (v9/v11) -----
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS project_memory (
                id                bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                repo_id           bigint NOT NULL REFERENCES repos(id),
                kind              text NOT NULL,
                key               text NOT NULL,
                value             text NOT NULL,
                source            text,
                created_at        text NOT NULL,
                updated_at        text NOT NULL,
                expires_at        text,
                provenance_commit text,
                UNIQUE (repo_id, kind, key)
            );
            """
        )
        self._add_forward_columns(cur, "project_memory")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pm_repo ON project_memory(repo_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pm_repo_kind ON project_memory(repo_id, kind);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pm_expires ON project_memory(expires_at);")

        # ----- episodes (v10/v11) -----
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id                bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                repo_id           bigint NOT NULL REFERENCES repos(id),
                session_id        text,
                title             text NOT NULL,
                summary           text NOT NULL DEFAULT '',
                touched_files     text NOT NULL DEFAULT '[]',
                touched_symbols   text NOT NULL DEFAULT '[]',
                created_at        text NOT NULL,
                updated_at        text NOT NULL,
                provenance_commit text
            );
            """
        )
        self._add_forward_columns(cur, "episodes")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_episodes_repo_created "
            "ON episodes(repo_id, created_at DESC);"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id);")

        # ----- cross_session_cache (v13) -----
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS cross_session_cache (
                id               bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                repo_id          bigint NOT NULL REFERENCES repos(id),
                query_text       text NOT NULL,
                query_embedding  bytea NOT NULL,
                embedding_model  text NOT NULL,
                embedding_dim    integer NOT NULL,
                results_json     text NOT NULL,
                session_id       text,
                created_at       text NOT NULL,
                last_hit_at      text,
                hit_count        integer NOT NULL DEFAULT 0,
                expires_at       text
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_csc_repo ON cross_session_cache(repo_id);")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_csc_model "
            "ON cross_session_cache(embedding_model, embedding_dim);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_csc_expires ON cross_session_cache(expires_at);"
        )

        # ----- graph subsystem (v4/v5/v7). Edge PK columns are NOT NULL DEFAULT
        # '' because Postgres forbids NULL in a PRIMARY KEY (SQLite allows it,
        # which is why the loader already coerces them to ''). Embeddings are
        # stored as the same little-endian float32 BLOB the loaders pack, so the
        # graph-vec stream's struct.unpack works unchanged. -----
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS graph_nodes (
                node_id          text PRIMARY KEY,
                label            text NOT NULL,
                file_type        text,
                source_file      text,
                source_location  text,
                community_id     integer,
                community_label  text,
                embedding        bytea,
                embedding_model  text,
                embedding_dim    integer,
                repo_id          bigint REFERENCES repos(id)
            );
            """
        )
        self._add_forward_columns(cur, "graph_nodes")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_graph_nodes_label ON graph_nodes(label);")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_graph_nodes_source_file ON graph_nodes(source_file);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_graph_nodes_community ON graph_nodes(community_id);"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_graph_nodes_repo ON graph_nodes(repo_id);")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS graph_edges (
                source           text NOT NULL,
                target           text NOT NULL,
                relation         text NOT NULL,
                confidence       text NOT NULL,
                confidence_score real,
                context          text,
                source_file      text NOT NULL DEFAULT '',
                source_location  text NOT NULL DEFAULT '',
                weight           real,
                repo_id          bigint REFERENCES repos(id),
                PRIMARY KEY (source, target, relation, source_file, source_location)
            );
            """
        )
        self._add_forward_columns(cur, "graph_edges")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_graph_edges_target_relation "
            "ON graph_edges(target, relation, confidence);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_graph_edges_source_relation "
            "ON graph_edges(source, relation, confidence);"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_graph_edges_relation "
            "ON graph_edges(relation, confidence);"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_graph_edges_repo ON graph_edges(repo_id);")
        cur.execute(
            "CREATE TABLE IF NOT EXISTS graph_meta (key text PRIMARY KEY, value text NOT NULL);"
        )

    def _check_dimension_consistency(self) -> None:
        stored = self.get_meta("embedding_dim")
        if stored is not None and int(stored) != self._dim:
            raise EmbeddingDimensionMismatchError(
                f"Index was built with embedding_dim={stored} but the active "
                f"embedder produces dim={self._dim}. Re-index with --rebuild to "
                f"switch embedding models."
            )
        if stored is None:
            self.set_meta("embedding_dim", str(self._dim))
            self._raw.commit()

    def _reset_dim_dependent_tables_if_needed(self) -> None:
        """On --rebuild with a changed dim, drop the vector-typed tables.

        pgvector ``vector(N)`` is fixed-width per column (like sqlite-vec's
        vec0), so a dim change requires recreating ``chunks``. Repos are
        preserved so ids stay stable across rebuilds.
        """
        stored = self.get_meta("embedding_dim")
        if stored is None or int(stored) == self._dim:
            return
        log.info("postgres.dim_change_reset", old=stored, new=self._dim)
        import psycopg

        try:
            with self._raw.cursor() as cur:
                cur.execute(f"SET LOCAL lock_timeout = '{_MIGRATE_LOCK_TIMEOUT}';")
                cur.execute("DROP TABLE IF EXISTS secondary_embeddings;")
                cur.execute("DROP TABLE IF EXISTS chunks CASCADE;")
                cur.execute("DROP TABLE IF EXISTS files CASCADE;")
                cur.execute("DROP TABLE IF EXISTS enrichments CASCADE;")
                self._create_chunk_tables(cur)
                cur.execute("DELETE FROM meta WHERE key = 'embedding_dim';")
        except psycopg.errors.LockNotAvailable as exc:
            self._raw.rollback()
            raise StorageError(
                "Dimension-changing rebuild timed out waiting for active Postgres readers. "
                "Stop the MCP daemon or retry after active searches finish."
            ) from exc
        self._raw.commit()

    # ----- re-embedding with another model ----------------------------------

    @staticmethod
    def read_index_dim(config: PostgresStorageConfig) -> int:
        """Return the stored embedding dim without building an embedder."""
        import psycopg

        try:
            with psycopg.connect(config.dsn) as conn:
                row = conn.execute("SELECT value FROM meta WHERE key = 'embedding_dim';").fetchone()
        except psycopg.Error as exc:
            raise StorageError(f"Could not read the index dimension: {exc}") from exc
        if row is None:
            raise StorageError("The index is empty; run `stropha index` instead.")
        return int(row[0])

    def prepare_reembed(self) -> None:
        """Create the staging table for vectors of a new embedding model.

        Staged vectors are keyed by the exact text they were computed from, so
        an interrupted run resumes and chunks edited meanwhile are picked up.
        """
        self._raw.execute(
            """
            CREATE TABLE IF NOT EXISTS reembed_staging (
                embedder_id text NOT NULL,
                text_md5    text NOT NULL,
                embedding   vector NOT NULL,
                PRIMARY KEY (embedder_id, text_md5)
            );
            """
        )
        self._raw.commit()

    def uses_embedder(self, embedder_id: str, model: str) -> bool:
        """Whether every chunk already carries this embedder's vectors."""
        row = self._raw.execute(
            "SELECT EXISTS (SELECT 1 FROM chunks WHERE embedding_model <> %s) AS other;",
            (model,),
        ).fetchone()
        same_id = self.get_meta("active_embedder_id") == embedder_id
        self._raw.commit()
        return same_id and not row["other"]

    def pending_reembed(self, embedder_id: str) -> list[int]:
        """One chunk id per distinct text with no staged vector, shortest first."""
        rows = self._raw.execute(
            """
            SELECT t.id FROM (
                SELECT md5(COALESCE(embedding_text, content)) AS text_md5,
                       min(id) AS id,
                       min(length(COALESCE(embedding_text, content))) AS size
                FROM chunks GROUP BY 1
            ) t
            WHERE NOT EXISTS (
                SELECT 1 FROM reembed_staging s
                WHERE s.embedder_id = %s AND s.text_md5 = t.text_md5
            )
            ORDER BY t.size, t.text_md5;
            """,
            (embedder_id,),
        ).fetchall()
        self._raw.commit()
        return [int(row["id"]) for row in rows]

    def load_reembed_texts(self, chunk_ids: list[int]) -> dict[str, str]:
        """Return ``{text hash: text}`` for the chunks that still exist."""
        rows = self._raw.execute(
            """
            SELECT md5(COALESCE(embedding_text, content)) AS text_md5,
                   COALESCE(embedding_text, content) AS text
            FROM chunks WHERE id = ANY(%s);
            """,
            (chunk_ids,),
        ).fetchall()
        self._raw.commit()
        return {row["text_md5"]: row["text"] for row in rows}

    def stage_reembedded(self, embedder_id: str, vectors: dict[str, list[float]]) -> None:
        with self._raw.cursor() as cur:
            cur.executemany(
                "INSERT INTO reembed_staging(embedder_id, text_md5, embedding) "
                "VALUES (%s, %s, %s::vector) ON CONFLICT DO NOTHING;",
                [(embedder_id, key, _vec_literal(vector)) for key, vector in vectors.items()],
            )
        self._raw.commit()

    def apply_reembed(self, *, embedder_id: str, model: str, dim: int) -> int:
        """Swap every chunk to its staged vector in one transaction.

        Chunk rows, graph, memory and the enrichment cache are kept; only the
        primary vector space and its identity change. Any failure rolls back
        to the old vectors. The caller must hold the index lock.
        """
        import psycopg

        hnsw_expression = _hnsw_index_expression("embedding", dim)
        try:
            with self._raw.cursor() as cur:
                cur.execute(f"SET LOCAL lock_timeout = '{_MIGRATE_LOCK_TIMEOUT}';")
                cur.execute("LOCK TABLE chunks, files IN ACCESS EXCLUSIVE MODE;")
                cur.execute("DROP INDEX IF EXISTS idx_chunks_embedding;")
                cur.execute(
                    "ALTER TABLE chunks ALTER COLUMN embedding "
                    f"TYPE vector({dim}) USING NULL::vector({dim});"
                )
                cur.execute(
                    f"""
                    UPDATE chunks c
                    SET embedding = s.embedding::vector({dim}),
                        embedding_model = %s, embedding_dim = %s
                    FROM reembed_staging s
                    WHERE s.embedder_id = %s
                      AND s.text_md5 = md5(COALESCE(c.embedding_text, c.content));
                    """,
                    (model, dim, embedder_id),
                )
                updated = int(cur.rowcount)
                cur.execute("SELECT COUNT(*) AS n FROM chunks WHERE embedding IS NULL;")
                missing = int(cur.fetchone()["n"])
                if missing:
                    raise StorageError(f"{missing} chunks have no new vector; nothing was changed.")
                if hnsw_expression is not None:
                    cur.execute(
                        f"CREATE INDEX idx_chunks_embedding ON chunks USING hnsw ({hnsw_expression});"
                    )
                cur.execute(
                    "UPDATE files SET last_embedder_model = %s "
                    "WHERE last_embedder_model IS NOT NULL;",
                    (model,),
                )
                self.set_meta("embedding_dim", str(dim))
                self.set_meta("active_embedder_id", embedder_id)
                cur.execute("DELETE FROM reembed_staging WHERE embedder_id = %s;", (embedder_id,))
        except psycopg.errors.LockNotAvailable as exc:
            self._raw.rollback()
            raise StorageError(
                "Timed out waiting for active Postgres readers. Stop the MCP daemon and retry."
            ) from exc
        except BaseException:
            self._raw.rollback()
            raise
        self._raw.commit()
        self._dim = dim
        return updated

    # ----- Stage contract -------------------------------------------------

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def stage_name(self) -> str:
        return "storage"

    @property
    def adapter_name(self) -> str:
        return "postgres"

    @property
    def adapter_id(self) -> str:
        return f"postgres:dim={self._dim}"

    @property
    def supports_concurrent_reads(self) -> bool:
        """Whether retrieval can safely fan out over independent connections."""
        return not self._index_lock_held and not self._read_pool.closed

    @property
    def read_pool_stats(self) -> dict[str, int]:
        """Current psycopg pool counters for operational diagnostics."""
        return dict(self._read_pool.get_stats())

    @property
    def config_schema(self) -> type[BaseModel]:
        return PostgresStorageConfig

    def health(self) -> StageHealth:
        try:
            stats = self.stats()
            pool_stats = self.read_pool_stats
            return StageHealth(
                status="ready",
                message=f"postgres ready ({stats['chunks']} chunks)",
                detail={
                    "dsn": self._sanitized_dsn(),
                    "chunks": str(stats["chunks"]),
                    "dim": str(stats["index_dim"]),
                    "read_pool_size": str(self._adapter_config.read_pool_size),
                    "read_pool_available": str(pool_stats.get("pool_available", 0)),
                    "read_pool_waiting": str(pool_stats.get("requests_waiting", 0)),
                    "read_pool_wait_ms": str(pool_stats.get("requests_wait_ms", 0)),
                },
            )
        except Exception as exc:  # pragma: no cover - defensive
            return StageHealth(status="error", message=f"postgres probe failed: {exc}")

    def _sanitized_dsn(self) -> str:
        """DSN with any password redacted, for logs/stats."""
        import re

        return re.sub(r"://([^:/@]+):[^@]*@", r"://\1:***@", self._dsn)

    @property
    def storage_target(self) -> str:
        """Where this backend persists data: the (password-redacted) DSN.

        Surfaced by the ``get_config`` MCP tool (``pipeline.storage.path``)
        so callers see the real Postgres target instead of the unused
        SQLite ``index.db`` path.
        """
        return self._sanitized_dsn()

    # ----- Lifecycle ------------------------------------------------------

    def commit(self) -> None:
        self._raw.commit()

    def clear(self) -> None:
        """Wipe the index, preserving repo identities (mirrors sqlite clear())."""
        with self._raw.cursor() as cur:
            cur.execute("DELETE FROM secondary_embeddings;")
            cur.execute("DELETE FROM chunks;")
            cur.execute("DELETE FROM files;")
            cur.execute("DELETE FROM enrichments;")
        self._raw.commit()

    def clear_repo(self, repo_id: int) -> None:
        """Delete indexed data for one repository, preserving all others."""
        with self._raw.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE repo_id = %s;", (repo_id,))
            cur.execute("DELETE FROM files WHERE repo_id = %s;", (repo_id,))
            cur.execute("DELETE FROM meta WHERE key = %s;", (f"last_indexed_sha_{repo_id}",))
        self._raw.commit()

    def delete_repo(self, repo_id: int) -> dict[str, int]:
        """Erase a repository and every row referencing it, identity included.

        ``clear_repo`` keeps the ``repos`` row on purpose so a rebuild reuses
        the id. This is the explicit teardown instead: graph, memory, episode
        and cache rows scoped to the repository go too, then the identity, so
        duplicate or stale entries stop being listed. One local path can map
        to several entries (a renamed remote, plus the ``path:`` fallback);
        each is removed independently. Index-only — nothing on disk is read
        or written.
        """
        removed: dict[str, int] = {}
        with self._raw.cursor() as cur:
            for table in REPO_SCOPED_TABLES:
                if not self._table_exists(cur, table):
                    continue
                cur.execute(f"DELETE FROM {table} WHERE repo_id = %s;", (repo_id,))
                removed[table] = max(0, int(cur.rowcount or 0))
            cur.execute(
                "DELETE FROM meta WHERE key = ANY(%s);", (list(repo_scoped_meta_keys(repo_id)),)
            )
            cur.execute("DELETE FROM repos WHERE id = %s;", (repo_id,))
            removed["repos"] = max(0, int(cur.rowcount or 0))
        self._raw.commit()
        return removed

    @staticmethod
    def _table_exists(cur: Any, name: str) -> bool:
        cur.execute("SELECT to_regclass(%s) AS present;", (f"public.{name}",))
        row = cur.fetchone()
        return bool(row and row["present"])

    def vacuum(self) -> tuple[int, int]:
        """Reclaim space. Postgres autovacuums online; this is a manual nudge.

        Returns ``(size_before, size_after)`` of the whole database in bytes.
        """
        size_before = self._db_size()
        self._raw.commit()
        prev = self._raw.autocommit
        self._raw.autocommit = True
        try:
            self._raw.execute("VACUUM;")
        finally:
            self._raw.autocommit = prev
        return (size_before, self._db_size())

    @_scoped_read
    def _db_size(self) -> int:
        row = self._raw.execute("SELECT pg_database_size(current_database()) AS n;").fetchone()
        return int(row["n"]) if row else 0

    def try_acquire_index_lock(self) -> bool:
        """Serialize concurrent index writers via a Postgres session advisory
        lock. Returns ``False`` when another connection already holds it
        (another ``stropha index`` is running) — which prevents the
        chunks/files deadlock two concurrent indexers would otherwise hit.
        Readers/search are unaffected (advisory locks don't block queries).
        """
        row = self._raw.execute(
            "SELECT pg_try_advisory_lock(%s) AS ok;", (_INDEX_LOCK_KEY,)
        ).fetchone()
        self._raw.commit()
        self._index_lock_held = bool(row and row["ok"])
        return self._index_lock_held

    def release_index_lock(self) -> None:
        # Always attempt the unlock, never trust ``_index_lock_held`` alone. The
        # writer session outlives this object (the daemon keeps one raw
        # connection across runtime reloads, and each reload builds a fresh
        # adapter whose flag starts False), so a lock acquired by an earlier
        # instance would otherwise stay held for the lifetime of the Postgres
        # session — which for a launchd-managed daemon is forever, and blocks
        # every later ``stropha index`` with a "wait for it to finish" error
        # that has nothing left to wait for. ``pg_advisory_unlock`` reports
        # false instead of raising when this session holds no such lock, so the
        # extra attempt costs nothing when there is nothing to release.
        was_held = self._index_lock_held
        try:
            # A failed write leaves psycopg in an aborted transaction, where
            # even pg_advisory_unlock is rejected until rollback. Successful
            # pipeline writes are already committed before lock release.
            self._raw.rollback()
            # ``pg_advisory_unlock`` returns false rather than raising when this
            # session holds no such lock, which is what makes an unconditional
            # attempt safe. There is no ``pg_try_advisory_unlock`` in PostgreSQL:
            # naming it raises 42883 and the lock leaks, so this path must use
            # the real function. The ``::bigint`` cast only pins the
            # single-argument overload.
            row = self._raw.execute(
                "SELECT pg_advisory_unlock(%s::bigint) AS released;", (_INDEX_LOCK_KEY,)
            ).fetchone()
            self._raw.commit()
            released = bool(row and row["released"])
            if was_held and not released:
                # Someone else took the lock between acquire and release.
                log.warning("postgres.index_lock_release_lost", reason="not held at release")
            elif released and not was_held:
                # A lock this instance never claimed, inherited on the shared
                # writer session. Releasing it here is the recovery path.
                log.warning("postgres.index_lock_released_untracked")
        except Exception as exc:  # pragma: no cover - defensive
            # Closing the session releases every session advisory lock. Reopen
            # it so a failed unlock does not also poison later requests.
            log.warning("postgres.index_lock_release_failed", error=str(exc))
            try:
                self._reconnect()
            except Exception as reconnect_exc:
                log.warning(
                    "postgres.index_lock_release_reconnect_failed",
                    error=str(reconnect_exc),
                )
        finally:
            self._index_lock_held = False

    def describe_index_lock_holder(self) -> str | None:
        """Name the session that owns the writer lock, for the busy error text.

        A session advisory lock is only released when its owning session ends,
        so telling the operator *which* session holds it — and how long it has
        been idle there — turns an unactionable "wait for it to finish" into one
        command. Returns ``None`` when the lock is already free or the catalog
        cannot be read (diagnostics must never mask the original error).
        """
        try:
            row = self._raw.execute(
                """
                SELECT a.pid,
                       EXTRACT(EPOCH FROM (now() - a.state_change))::bigint AS idle_s,
                       a.state
                FROM pg_locks l
                JOIN pg_stat_activity a ON a.pid = l.pid
                WHERE l.locktype = 'advisory' AND l.objid = %s
                LIMIT 1
                """,
                (_INDEX_LOCK_KEY,),
            ).fetchone()
            # Diagnostics must not leave the writer session idle in a
            # transaction: an open read keeps its locks for as long as the
            # session lives, and an idle-in-transaction session is exactly what
            # makes a later schema migration time out waiting for a table lock.
            self._raw.rollback()
        except Exception:  # pragma: no cover - diagnostics only
            return None
        if not row:
            return None
        pid = int(row["pid"])
        command = f'psql -c "SELECT pg_terminate_backend({pid})"'
        return (
            f"Held by Postgres backend pid {pid} (state {row['state']}, unchanged for "
            f"{row['idle_s']}s). A session advisory lock is released only when that "
            "session ends, so if the owning process is a daemon or an abandoned "
            f"indexer, free the lock with: {command}"
        )

    def close(self) -> None:
        import contextlib

        with contextlib.suppress(Exception):
            self._read_pool.close()
        with contextlib.suppress(Exception):
            self.release_index_lock()
        with contextlib.suppress(Exception):
            self._raw.close()

    # ----- Writes ---------------------------------------------------------

    def register_repo(self, identity: RepoIdentity, *, publish_watermark: bool = True) -> int:
        now = datetime.now(UTC).isoformat()
        row = self._raw.execute(
            """
            INSERT INTO repos (normalized_key, remote_url, root_path,
                               default_branch, head_commit,
                               first_indexed_at, last_indexed_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (normalized_key) DO UPDATE SET
                remote_url      = EXCLUDED.remote_url,
                root_path       = EXCLUDED.root_path,
                default_branch  = EXCLUDED.default_branch,
                head_commit     = CASE WHEN %s THEN EXCLUDED.head_commit
                                       ELSE repos.head_commit END,
                last_indexed_at = CASE WHEN %s THEN EXCLUDED.last_indexed_at
                                       ELSE repos.last_indexed_at END
            RETURNING id;
            """,
            (
                identity.normalized_key,
                identity.remote_url,
                str(identity.root_path),
                identity.default_branch,
                identity.head_commit if publish_watermark else None,
                now,
                now if publish_watermark else "",
                publish_watermark,
                publish_watermark,
            ),
        ).fetchone()
        self._raw.commit()
        return int(row["id"]) if row else 0

    def complete_repo_index(self, repo_id: int, head_commit: str | None) -> None:
        """Publish the repository watermark after all source snapshots succeed."""
        now = datetime.now(UTC).isoformat()
        cur = self._raw.execute(
            "UPDATE repos SET head_commit = %s, last_indexed_at = %s WHERE id = %s;",
            (head_commit, now, repo_id),
        )
        if cur.rowcount != 1:
            raise StorageError(f"Unknown repo_id {repo_id} while completing index")

    def upsert_chunk(
        self,
        chunk: Chunk,
        embedding: list[float],
        embedding_model: str,
        embedding_dim: int,
        repo_id: int | None = None,
        embedding_text: str | None = None,
        enricher_id: str | None = None,
    ) -> int:
        if len(embedding) != self._dim:
            raise StorageError(
                f"Embedding dim {len(embedding)} != index dim {self._dim} "
                f"for chunk {chunk.chunk_id}"
            )
        now = datetime.now(UTC).isoformat()
        effective_text = embedding_text if embedding_text is not None else chunk.content
        fts_doc = _fts_text(chunk.content, chunk.rel_path, chunk.symbol)
        row = self._raw.execute(
            """
            INSERT INTO chunks (
                chunk_id, rel_path, language, kind, symbol, parent_chunk_id,
                start_line, end_line, content, content_hash,
                embedding_model, embedding_dim, indexed_at, repo_id,
                embedding_text, enricher_id, embedding, fts
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s::vector, to_tsvector('simple', %s)
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                rel_path        = EXCLUDED.rel_path,
                language        = EXCLUDED.language,
                kind            = EXCLUDED.kind,
                symbol          = EXCLUDED.symbol,
                parent_chunk_id = EXCLUDED.parent_chunk_id,
                start_line      = EXCLUDED.start_line,
                end_line        = EXCLUDED.end_line,
                content         = EXCLUDED.content,
                content_hash    = EXCLUDED.content_hash,
                embedding_model = EXCLUDED.embedding_model,
                embedding_dim   = EXCLUDED.embedding_dim,
                indexed_at      = EXCLUDED.indexed_at,
                repo_id         = EXCLUDED.repo_id,
                embedding_text  = EXCLUDED.embedding_text,
                enricher_id     = EXCLUDED.enricher_id,
                embedding       = EXCLUDED.embedding,
                fts             = EXCLUDED.fts
            RETURNING id;
            """,
            (
                chunk.chunk_id,
                chunk.rel_path,
                chunk.language,
                chunk.kind,
                chunk.symbol,
                chunk.parent_chunk_id,
                chunk.start_line,
                chunk.end_line,
                chunk.content,
                chunk.content_hash,
                embedding_model,
                embedding_dim,
                now,
                repo_id,
                effective_text,
                enricher_id,
                _vec_literal(embedding),
                fts_doc,
            ),
        ).fetchone()
        if row is not None:
            self._raw.execute(
                "DELETE FROM secondary_embeddings WHERE chunk_rowid = %s AND content_hash <> %s;",
                (row["id"], chunk.content_hash),
            )
        return int(row["id"]) if row else 0

    # ----- independent secondary embeddings (WIN-300) --------------------

    @_scoped_read
    def list_chunks_needing_secondary_embeddings(
        self,
        embedder_id: str,
        embedding_dim: int = SECONDARY_EMBEDDING_DIM,
        limit: int = 1000,
    ) -> list[SecondaryEmbeddingChunk]:
        if embedding_dim != SECONDARY_EMBEDDING_DIM:
            raise StorageError(
                f"Secondary embedding dim {embedding_dim} != provisioned dim "
                f"{SECONDARY_EMBEDDING_DIM}"
            )
        if limit <= 0:
            return []
        rows = self._raw.execute(
            """
            SELECT c.chunk_id, c.content_hash, c.content
            FROM chunks c
            LEFT JOIN secondary_embeddings s ON s.chunk_rowid = c.id
            WHERE s.chunk_rowid IS NULL
               OR s.content_hash IS DISTINCT FROM c.content_hash
               OR s.embedder_id IS DISTINCT FROM %s
               OR s.embedding_dim IS DISTINCT FROM %s
            ORDER BY c.id
            LIMIT %s;
            """,
            (embedder_id, embedding_dim, limit),
        ).fetchall()
        return [
            {
                "chunk_id": row["chunk_id"],
                "content_hash": row["content_hash"],
                "content": row["content"],
            }
            for row in rows
        ]

    def upsert_secondary_embeddings(
        self,
        vectors: list[SecondaryEmbeddingVector],
        embedder_id: str,
        embedding_dim: int = SECONDARY_EMBEDDING_DIM,
    ) -> int:
        if embedding_dim != SECONDARY_EMBEDDING_DIM:
            raise StorageError(
                f"Secondary embedding dim {embedding_dim} != provisioned dim "
                f"{SECONDARY_EMBEDDING_DIM}"
            )
        params: list[tuple[str, int, str, str, str]] = []
        for item in vectors:
            embedding = item["embedding"]
            if len(embedding) != embedding_dim:
                raise StorageError(
                    f"Secondary embedding dim mismatch for {item['chunk_id']}: "
                    f"got {len(embedding)}, expected {embedding_dim}"
                )
            params.append(
                (
                    embedder_id,
                    embedding_dim,
                    _vec_literal(embedding),
                    item["chunk_id"],
                    item["content_hash"],
                )
            )
        if not params:
            return 0
        with self._raw.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO secondary_embeddings
                    (chunk_rowid, content_hash, embedder_id, embedding_dim, embedding)
                SELECT id, content_hash, %s, %s, %s::vector
                FROM chunks
                WHERE chunk_id = %s AND content_hash = %s
                ON CONFLICT (chunk_rowid) DO UPDATE SET
                    content_hash = EXCLUDED.content_hash,
                    embedder_id = EXCLUDED.embedder_id,
                    embedding_dim = EXCLUDED.embedding_dim,
                    embedding = EXCLUDED.embedding;
                """,
                params,
            )
            return max(0, int(cur.rowcount or 0))

    @_scoped_read
    def count_secondary_embeddings(
        self,
        embedder_id: str,
        embedding_dim: int = SECONDARY_EMBEDDING_DIM,
    ) -> int:
        if embedding_dim != SECONDARY_EMBEDDING_DIM:
            return 0
        row = self._raw.execute(
            """
            SELECT COUNT(*) AS n
            FROM secondary_embeddings s
            JOIN chunks c ON c.id = s.chunk_rowid
            WHERE s.content_hash = c.content_hash
              AND s.embedder_id = %s
              AND s.embedding_dim = %s;
            """,
            (embedder_id, embedding_dim),
        ).fetchone()
        return int(row["n"]) if row else 0

    def search_secondary_embeddings(
        self,
        query_vec: list[float],
        embedder_id: str,
        embedding_dim: int = SECONDARY_EMBEDDING_DIM,
        k: int = 10,
        *,
        repo_id: int | None = None,
    ) -> list[SearchHit]:
        if len(query_vec) != embedding_dim:
            raise StorageError(
                f"Secondary query dim {len(query_vec)} != requested dim {embedding_dim}"
            )
        if embedding_dim != SECONDARY_EMBEDDING_DIM:
            raise StorageError(
                f"Secondary embedding dim {embedding_dim} != provisioned dim "
                f"{SECONDARY_EMBEDDING_DIM}"
            )
        if k <= 0:
            return []
        vec = _vec_literal(query_vec)
        repo_clause = "AND c.repo_id = %s" if repo_id is not None else ""
        params: list[Any] = [vec, embedder_id, embedding_dim]
        if repo_id is not None:
            params.append(repo_id)
        params.extend([vec, k])
        with self._read_connection() as connection:
            rows = connection.execute(
                f"""
                SELECT {_REPO_COLS}, s.embedding <-> %s::vector AS distance
                FROM secondary_embeddings s
                JOIN chunks c ON c.id = s.chunk_rowid
                LEFT JOIN repos r ON r.id = c.repo_id
                LEFT JOIN files f ON f.repo_id = c.repo_id AND f.rel_path = c.rel_path
                WHERE s.content_hash = c.content_hash
                  AND s.embedder_id = %s
                  AND s.embedding_dim = %s
                  {repo_clause}
                ORDER BY s.embedding <-> %s::vector
                LIMIT %s;
                """,
                params,
            ).fetchall()
        hits: list[SearchHit] = []
        for rank, row in enumerate(rows, start=1):
            distance = float(row["distance"])
            score = max(0.0, 1.0 - (distance * distance) / 2.0)
            hits.append(self._hit(row, rank=rank, score=score))
        return hits

    @_scoped_read
    def chunk_is_fresh(
        self,
        chunk_id: str,
        content_hash: str,
        embedding_model: str,
        enricher_id: str | None = None,
    ) -> bool:
        row = self._raw.execute(
            "SELECT content_hash, embedding_model, enricher_id, "
            "embedding IS NOT NULL AS has_primary_vector, "
            "fts IS NOT NULL AS has_fts "
            "FROM chunks WHERE chunk_id = %s;",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return False
        if row["content_hash"] != content_hash:
            return False
        if row["embedding_model"] != embedding_model:
            return False
        if not row["has_primary_vector"] or not row["has_fts"]:
            return False
        if enricher_id is not None:
            stored = row["enricher_id"] or "noop"
            if stored != enricher_id:
                return False
        return True

    @_scoped_read
    def get_enrichment(self, content_hash: str, enricher_id: str) -> str | None:
        row = self._raw.execute(
            "SELECT embedding_text FROM enrichments WHERE content_hash = %s AND enricher_id = %s;",
            (content_hash, enricher_id),
        ).fetchone()
        return row["embedding_text"] if row else None

    def put_enrichment(self, content_hash: str, enricher_id: str, embedding_text: str) -> None:
        now = datetime.now(UTC).isoformat()
        self._raw.execute(
            """
            INSERT INTO enrichments (content_hash, enricher_id, embedding_text, cached_at)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (content_hash, enricher_id) DO UPDATE SET
                embedding_text = EXCLUDED.embedding_text,
                cached_at      = EXCLUDED.cached_at;
            """,
            (content_hash, enricher_id, embedding_text, now),
        )

    @_scoped_read
    def count_chunks_without_repo(self) -> int:
        row = self._raw.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE repo_id IS NULL;"
        ).fetchone()
        return int(row["n"]) if row else 0

    def backfill_chunks_to_repo(self, repo_id: int, sample_root: Any) -> int:
        with self._raw.transaction():
            rows = self._raw.execute(
                "SELECT rel_path FROM chunks WHERE repo_id IS NULL LIMIT 5;"
            ).fetchall()
        if not rows:
            return 0
        root = Path(sample_root)
        if not any((root / r["rel_path"]).is_file() for r in rows):
            log.warning("storage.backfill_skipped_sanity", repo_id=repo_id)
            return 0
        cur = self._raw.execute("UPDATE chunks SET repo_id = %s WHERE repo_id IS NULL;", (repo_id,))
        return int(cur.rowcount or 0)

    def set_meta(self, key: str, value: str) -> None:
        self._raw.execute(
            "INSERT INTO meta(key, value) VALUES (%s, %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value;",
            (key, value),
        )

    @_scoped_read
    def get_meta(self, key: str) -> str | None:
        row = self._raw.execute("SELECT value FROM meta WHERE key = %s;", (key,)).fetchone()
        return row["value"] if row else None

    # ----- File-level incremental ops -------------------------------------

    @_scoped_read
    def file_is_fresh(
        self,
        repo_id: int,
        rel_path: str,
        *,
        content_hash: str,
        mtime: float,
        size_bytes: int,
        enricher_id: str | None = None,
        embedder_model: str | None = None,
    ) -> bool:
        row = self._raw.execute(
            "SELECT f.content_hash, f.mtime, f.size_bytes, f.last_chunk_count, "
            "f.last_enricher_id, f.last_embedder_model, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.repo_id = f.repo_id "
            "AND c.rel_path = f.rel_path) AS actual_chunk_count, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.repo_id = f.repo_id "
            "AND c.rel_path = f.rel_path AND c.embedding IS NOT NULL) "
            "AS actual_vector_count, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.repo_id = f.repo_id "
            "AND c.rel_path = f.rel_path AND c.fts IS NOT NULL) "
            "AS actual_fts_count "
            "FROM files f WHERE f.repo_id = %s AND f.rel_path = %s;",
            (repo_id, rel_path),
        ).fetchone()
        if row is None:
            return False
        if row["content_hash"] != content_hash:
            return False
        if float(row["mtime"]) != float(mtime):
            return False
        if int(row["size_bytes"]) != int(size_bytes):
            return False
        if int(row["last_chunk_count"]) != int(row["actual_chunk_count"]):
            return False
        if int(row["actual_vector_count"]) != int(row["actual_chunk_count"]):
            return False
        if int(row["actual_fts_count"]) != int(row["actual_chunk_count"]):
            return False
        if enricher_id is not None and row["last_enricher_id"] != enricher_id:
            return False
        return not (embedder_model is not None and row["last_embedder_model"] != embedder_model)

    @_scoped_read
    def load_file_meta_map(self, repo_id: int) -> dict[str, StoredFileMeta]:
        """Bulk-load freshness columns for every ``files`` row of a repo.

        Postgres mirror of ``Storage.load_file_meta_map`` (WIN-425): one
        query for the whole repo so the reconcile path diffs the working
        tree in memory instead of one ``file_is_fresh`` SELECT per file.
        """
        rows = self._raw.execute(
            "SELECT rel_path, content_hash, mtime, size_bytes, last_chunk_count, "
            "last_enricher_id, last_embedder_model "
            "FROM files WHERE repo_id = %s;",
            (repo_id,),
        ).fetchall()
        return {
            r["rel_path"]: StoredFileMeta(
                content_hash=r["content_hash"],
                mtime=float(r["mtime"]),
                size_bytes=int(r["size_bytes"]),
                chunk_count=int(r["last_chunk_count"]),
                enricher_id=r["last_enricher_id"],
                embedder_model=r["last_embedder_model"],
            )
            for r in rows
        }

    @contextmanager
    def _file_snapshot_savepoint(self) -> Iterator[None]:
        """Isolate one snapshot mutation without taking commit ownership."""
        from psycopg.pq import TransactionStatus

        had_transaction = self._raw.info.transaction_status != TransactionStatus.IDLE
        if not had_transaction:
            self._raw.execute("BEGIN;")
        self._raw.execute("SAVEPOINT stropha_file_snapshot;")
        try:
            yield
            self._raw.execute("RELEASE SAVEPOINT stropha_file_snapshot;")
        except BaseException:
            try:
                self._raw.execute("ROLLBACK TO SAVEPOINT stropha_file_snapshot;")
                self._raw.execute("RELEASE SAVEPOINT stropha_file_snapshot;")
            except Exception:
                self._raw.rollback()
            else:
                if not had_transaction:
                    self._raw.rollback()
            raise

    def replace_file_snapshot(
        self,
        *,
        repo_id: int,
        rel_path: str,
        desired_chunk_ids: list[str],
        chunk_writes: list[FileSnapshotChunkWrite],
        embedding_model: str,
        embedding_dim: int,
        enricher_id: str | None,
        file_content_hash: str,
        size_bytes: int,
        mtime: float,
        reused_chunks: list[Chunk] | None = None,
    ) -> None:
        """Atomically replace one repo/path's chunks and file metadata."""
        desired_ids = set(desired_chunk_ids)
        if len(desired_ids) != len(desired_chunk_ids):
            raise StorageError("File snapshot desired_chunk_ids must be unique")
        if embedding_dim != self._dim:
            raise StorageError(f"Snapshot embedding dim {embedding_dim} != index dim {self._dim}")

        write_ids: set[str] = set()
        for item in chunk_writes:
            chunk = item["chunk"]
            embedding = item["embedding"]
            embedding_text = item["embedding_text"]
            if chunk.chunk_id in write_ids:
                raise StorageError(f"Duplicate snapshot write for chunk {chunk.chunk_id}")
            write_ids.add(chunk.chunk_id)
            if chunk.chunk_id not in desired_ids:
                raise StorageError(f"Snapshot write {chunk.chunk_id} is not in desired_chunk_ids")
            if chunk.rel_path != rel_path:
                raise StorageError(
                    f"Snapshot write {chunk.chunk_id} has path {chunk.rel_path!r}, "
                    f"expected {rel_path!r}"
                )
            if len(embedding) != embedding_dim:
                raise StorageError(
                    f"Embedding dim mismatch for {chunk.chunk_id}: "
                    f"got {len(embedding)}, expected {embedding_dim}"
                )
            if not isinstance(embedding_text, str):
                raise StorageError(f"Snapshot embedding text for {chunk.chunk_id} must be a string")

        reused = reused_chunks or []
        reused_ids: set[str] = set()
        for chunk in reused:
            if chunk.chunk_id in reused_ids:
                raise StorageError(f"Duplicate reused snapshot chunk {chunk.chunk_id}")
            reused_ids.add(chunk.chunk_id)
            if chunk.chunk_id in write_ids:
                raise StorageError(f"Snapshot chunk {chunk.chunk_id} cannot be written and reused")
            if chunk.chunk_id not in desired_ids:
                raise StorageError(f"Reused snapshot chunk {chunk.chunk_id} is not desired")
            if chunk.rel_path != rel_path:
                raise StorageError(
                    f"Reused snapshot chunk {chunk.chunk_id} has path "
                    f"{chunk.rel_path!r}, expected {rel_path!r}"
                )

        with self._file_snapshot_savepoint():
            existing_ids: set[str] = set()
            existing_rows: dict[str, Any] = {}
            if desired_chunk_ids:
                rows = self._raw.execute(
                    """SELECT id, chunk_id, repo_id, rel_path, content_hash FROM chunks
                       WHERE chunk_id = ANY(%s::text[]) FOR UPDATE;""",
                    (desired_chunk_ids,),
                ).fetchall()
                for row in rows:
                    chunk_id = str(row["chunk_id"])
                    existing_ids.add(chunk_id)
                    existing_rows[chunk_id] = row
                    if row["repo_id"] != repo_id or row["rel_path"] != rel_path:
                        raise StorageError(
                            f"Snapshot chunk {chunk_id} is outside "
                            f"repo_id={repo_id}, rel_path={rel_path!r}"
                        )

            missing_ids = desired_ids - existing_ids - write_ids
            if missing_ids:
                missing = ", ".join(sorted(missing_ids))
                raise StorageError(
                    f"Snapshot desired chunks have no stored row or write: {missing}"
                )
            missing_reused = reused_ids - existing_ids
            if missing_reused:
                missing = ", ".join(sorted(missing_reused))
                raise StorageError(f"Reused snapshot chunks have no stored row: {missing}")

            for item in chunk_writes:
                self.upsert_chunk(
                    item["chunk"],
                    item["embedding"],
                    embedding_model,
                    embedding_dim,
                    repo_id=repo_id,
                    embedding_text=item["embedding_text"],
                    enricher_id=enricher_id,
                )

            now = datetime.now(UTC).isoformat()
            for chunk in reused:
                row = existing_rows[chunk.chunk_id]
                if row["content_hash"] != chunk.content_hash:
                    raise StorageError(f"Reused snapshot chunk {chunk.chunk_id} changed content")
                self._raw.execute(
                    """UPDATE chunks SET
                           rel_path=%s, language=%s, kind=%s, symbol=%s,
                           parent_chunk_id=%s, start_line=%s, end_line=%s,
                           content=%s, content_hash=%s, indexed_at=%s,
                           fts=to_tsvector('simple', %s)
                       WHERE id=%s;""",
                    (
                        chunk.rel_path,
                        chunk.language,
                        chunk.kind,
                        chunk.symbol,
                        chunk.parent_chunk_id,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.content,
                        chunk.content_hash,
                        now,
                        _fts_text(chunk.content, chunk.rel_path, chunk.symbol),
                        row["id"],
                    ),
                )

            self._raw.execute(
                """DELETE FROM chunks
                   WHERE repo_id = %s AND rel_path = %s
                     AND NOT (chunk_id = ANY(%s::text[]));""",
                (repo_id, rel_path, desired_chunk_ids),
            )
            self.upsert_file_meta(
                repo_id=repo_id,
                rel_path=rel_path,
                content_hash=file_content_hash,
                size_bytes=size_bytes,
                mtime=mtime,
                chunk_count=len(desired_chunk_ids),
                enricher_id=enricher_id,
                embedder_model=embedding_model,
            )

    def delete_file_snapshot(self, *, repo_id: int, rel_path: str) -> int:
        """Atomically remove all chunk and metadata state for one repo/path."""
        with self._file_snapshot_savepoint():
            cur = self._raw.execute(
                "DELETE FROM chunks WHERE repo_id = %s AND rel_path = %s;",
                (repo_id, rel_path),
            )
            self._raw.execute(
                "DELETE FROM files WHERE repo_id = %s AND rel_path = %s;",
                (repo_id, rel_path),
            )
            return max(0, int(cur.rowcount or 0))

    def upsert_file_meta(
        self,
        *,
        repo_id: int,
        rel_path: str,
        content_hash: str,
        size_bytes: int,
        mtime: float,
        chunk_count: int,
        enricher_id: str | None = None,
        embedder_model: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        self._raw.execute(
            """
            INSERT INTO files
              (repo_id, rel_path, content_hash, size_bytes, mtime,
               last_indexed_at, last_chunk_count, last_enricher_id, last_embedder_model)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (repo_id, rel_path) DO UPDATE SET
                content_hash        = EXCLUDED.content_hash,
                size_bytes          = EXCLUDED.size_bytes,
                mtime               = EXCLUDED.mtime,
                last_indexed_at     = EXCLUDED.last_indexed_at,
                last_chunk_count    = EXCLUDED.last_chunk_count,
                last_enricher_id    = EXCLUDED.last_enricher_id,
                last_embedder_model = EXCLUDED.last_embedder_model;
            """,
            (
                repo_id,
                rel_path,
                content_hash,
                size_bytes,
                mtime,
                now,
                chunk_count,
                enricher_id,
                embedder_model,
            ),
        )

    def delete_file_meta(self, repo_id: int, rel_paths: list[str]) -> int:
        if not rel_paths:
            return 0
        cur = self._raw.execute(
            "DELETE FROM files WHERE repo_id = %s AND rel_path = ANY(%s);",
            (repo_id, list(rel_paths)),
        )
        return int(cur.rowcount or 0)

    @_scoped_read
    def list_stale_files(self, repo_id: int, current_rel_paths: list[str]) -> list[str]:
        rows = self._raw.execute(
            "SELECT rel_path FROM files WHERE repo_id = %s;", (repo_id,)
        ).fetchall()
        current = set(current_rel_paths)
        return [r["rel_path"] for r in rows if r["rel_path"] not in current]

    def rename_chunks(self, repo_id: int, old_rel_path: str, new_rel_path: str) -> int:
        if old_rel_path == new_rel_path:
            return 0
        from ...ingest.chunkers.base import make_chunk_id

        rows = self._raw.execute(
            """
            SELECT c.id, c.start_line, c.end_line, c.content, c.symbol,
                   c.content_hash, r.normalized_key AS repo_key
            FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id
            WHERE c.repo_id = %s AND c.rel_path = %s;
            """,
            (repo_id, old_rel_path),
        ).fetchall()
        moved = 0
        for row in rows:
            new_id = make_chunk_id(
                new_rel_path,
                row["start_line"],
                row["end_line"],
                row["content_hash"],
                repo_key=row["repo_key"],
            )
            fts_doc = _fts_text(row["content"], new_rel_path, row["symbol"])
            self._raw.execute(
                "UPDATE chunks SET rel_path = %s, chunk_id = %s, "
                "fts = to_tsvector('simple', %s) WHERE id = %s;",
                (new_rel_path, new_id, fts_doc, row["id"]),
            )
            moved += 1
        self._patch_file_meta_rename(repo_id, old_rel_path, new_rel_path)
        return moved

    def _patch_file_meta_rename(self, repo_id: int, old: str, new: str) -> None:
        self._raw.execute(
            "UPDATE files SET rel_path = %s WHERE repo_id = %s AND rel_path = %s "
            "AND NOT EXISTS (SELECT 1 FROM files WHERE repo_id = %s AND rel_path = %s);",
            (new, repo_id, old, repo_id, new),
        )
        self._raw.execute("DELETE FROM files WHERE repo_id = %s AND rel_path = %s;", (repo_id, old))

    def delete_chunks_by_repo_paths(self, repo_id: int, rel_paths: list[str]) -> int:
        if not rel_paths:
            return 0
        cur = self._raw.execute(
            "DELETE FROM chunks WHERE repo_id = %s AND rel_path = ANY(%s);",
            (repo_id, list(rel_paths)),
        )
        return int(cur.rowcount or 0)

    @_scoped_read
    def lookup_repo_id(self, normalized_key: str) -> int | None:
        row = self._raw.execute(
            "SELECT id FROM repos WHERE normalized_key = %s;", (normalized_key,)
        ).fetchone()
        return int(row["id"]) if row else None

    @_scoped_read
    def chunk_exists(self, chunk_id: str) -> bool:
        row = self._raw.execute(
            "SELECT 1 AS x FROM chunks WHERE chunk_id = %s LIMIT 1;", (chunk_id,)
        ).fetchone()
        return row is not None

    @_scoped_read
    def get_chunk_by_id(self, chunk_id: str) -> dict[str, Any] | None:
        row = self._raw.execute("SELECT * FROM chunks WHERE chunk_id = %s;", (chunk_id,)).fetchone()
        return dict(row) if row else None

    def delete_chunk(self, chunk_id: str) -> bool:
        cur = self._raw.execute("DELETE FROM chunks WHERE chunk_id = %s;", (chunk_id,))
        return bool(cur.rowcount)

    @_scoped_read
    def lookup_by_chunk_id(self, chunk_id: str) -> SearchHit | None:
        row = self._raw.execute(
            f"""
            SELECT {_REPO_COLS}
            FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id
            LEFT JOIN files f ON f.repo_id = c.repo_id AND f.rel_path = c.rel_path
            WHERE c.chunk_id = %s;
            """,
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        return self._hit(row, rank=0, score=1.0)

    def augment_fts_with_graph(self, repo_ids: Collection[int] | None = None) -> dict[str, int]:
        """Re-augment chunk tsvectors with graph node labels.

        ``repo_ids`` limits the work to those repositories; ``None`` covers all.
        Rows whose tsvector would not change are not written, because each
        write also touches the vector index of ``chunks``.

        Mirrors the sqlite-vec ``augment_fts_with_graph`` but writes the
        ``chunks.fts`` tsvector directly (no FTS5 satellite table). No-op
        sentinel when the graph mirror is empty.
        """
        with self._raw.transaction():
            probe = self._raw.execute("SELECT 1 AS x FROM graph_nodes LIMIT 1;").fetchone()
            if probe is None:
                return {"augmented": 0, "unchanged": 0, "missing_graph": 1}
            rows = self._raw.execute(
                """
                SELECT DISTINCT ON (c.id)
                       c.id, c.rel_path, c.symbol, c.content,
                       n.label, n.source_location
                FROM chunks c
                JOIN graph_nodes n
                  ON n.source_file = c.rel_path
                 AND n.repo_id IS NOT DISTINCT FROM c.repo_id
                WHERE n.source_location IS NOT NULL
                  AND (%(repos)s::bigint[] IS NULL OR c.repo_id = ANY(%(repos)s::bigint[]))
                ORDER BY c.id, n.source_location, n.label;
                """,
                {"repos": None if repo_ids is None else list(repo_ids)},
            ).fetchall()
        total = len(rows)
        log.info(
            "fts_augment.start",
            backend="postgres",
            total=total,
            batch_size=_FTS_AUGMENT_BATCH_SIZE,
        )
        augmented = 0
        for offset in range(0, total, _FTS_AUGMENT_BATCH_SIZE):
            batch = rows[offset : offset + _FTS_AUGMENT_BATCH_SIZE]
            values_sql = ", ".join(["(%s::bigint, %s::text)"] * len(batch))
            params: list[Any] = []
            for r in batch:
                extras = " ".join(
                    str(x) for x in (r["label"], r["source_location"]) if x
                )
                doc = _fts_text(r["content"], r["rel_path"], r["symbol"]) + "\n" + extras
                params.extend((r["id"], doc))
            written = self._raw.execute(
                f"""
                UPDATE chunks AS c
                SET fts = to_tsvector('simple', batch.doc)
                FROM (VALUES {values_sql}) AS batch(id, doc)
                WHERE c.id = batch.id
                  AND c.fts IS DISTINCT FROM to_tsvector('simple', batch.doc);
                """,
                params,
            )
            self._raw.commit()
            augmented += written.rowcount
            log.info(
                "fts_augment.progress",
                backend="postgres",
                processed=offset + len(batch),
                total=total,
                percent=round((offset + len(batch)) * 100 / total, 1),
            )
        log.info("fts_augment.done", backend="postgres", augmented=augmented)
        return {"augmented": augmented, "unchanged": total - augmented, "missing_graph": 0}

    @_scoped_read
    def _graph_stats(self) -> dict[str, Any] | None:
        # Multi-repo mode stores per-repo-suffixed meta keys
        # (``last_loaded_at:{repo_id}``); single-repo mode uses the bare key
        # (see ``GraphifyLoader`` in ingest/graphify_loader.py). Accept either
        # so a populated multi-repo mirror is NOT misreported as "no graph" —
        # this mirrors ``retrieval.graph.graph_loaded``. We surface the most
        # recent ``last_loaded_at`` (ISO strings sort chronologically) and
        # aggregate node/edge counts across every repo.
        row = self._raw.execute(
            "SELECT value FROM graph_meta "
            "WHERE key = %s OR key LIKE %s ORDER BY value DESC LIMIT 1;",
            ("last_loaded_at", "last_loaded_at:%"),
        ).fetchone()
        if row is None:
            return None
        n_nodes = self._raw.execute("SELECT COUNT(*) AS n FROM graph_nodes;").fetchone()["n"]
        n_edges = self._raw.execute("SELECT COUNT(*) AS n FROM graph_edges;").fetchone()["n"]
        by_conf = {
            r["confidence"]: int(r["n"])
            for r in self._raw.execute(
                "SELECT confidence, COUNT(*) AS n FROM graph_edges GROUP BY confidence;"
            ).fetchall()
        }
        n_comm = self._raw.execute(
            "SELECT COUNT(DISTINCT community_id) AS n FROM graph_nodes "
            "WHERE community_id IS NOT NULL;"
        ).fetchone()["n"]
        path_row = self._raw.execute(
            "SELECT value FROM graph_meta WHERE key = %s OR key LIKE %s LIMIT 1;",
            ("graph_path", "graph_path:%"),
        ).fetchone()
        conf_row = self._raw.execute(
            "SELECT value FROM graph_meta WHERE key = %s OR key LIKE %s LIMIT 1;",
            ("confidence_filter", "confidence_filter:%"),
        ).fetchone()
        return {
            "nodes": int(n_nodes),
            "edges_total": int(n_edges),
            "edges_by_confidence": by_conf,
            "communities": int(n_comm),
            "last_loaded_at": row["value"],
            "graph_path": path_row["value"] if path_row else None,
            "confidence_filter": (conf_row["value"] or "").split(",") if conf_row else None,
        }

    # ----- project memory (remember/recall/forget) ------------------------

    def remember(
        self,
        *,
        repo_id: int,
        kind: str,
        key: str,
        value: str,
        source: str | None = None,
        expires_at: str | None = None,
        provenance_commit: str | None = None,
    ) -> ProjectMemoryRecord:
        now = datetime.now(UTC).isoformat()
        row = self._raw.execute(
            """
            INSERT INTO project_memory
                (repo_id, kind, key, value, source, created_at, updated_at,
                 expires_at, provenance_commit)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (repo_id, kind, key) DO UPDATE SET
                value = EXCLUDED.value,
                source = EXCLUDED.source,
                updated_at = EXCLUDED.updated_at,
                expires_at = EXCLUDED.expires_at,
                provenance_commit = EXCLUDED.provenance_commit
            RETURNING id, created_at;
            """,
            (repo_id, kind, key, value, source, now, now, expires_at, provenance_commit),
        ).fetchone()
        self._raw.commit()
        return ProjectMemoryRecord(
            id=int(row["id"]),
            repo_id=repo_id,
            kind=kind,
            key=key,
            value=value,
            source=source,
            created_at=row["created_at"],
            updated_at=now,
            expires_at=expires_at,
            provenance_commit=provenance_commit,
        )

    @_scoped_read
    def recall(
        self,
        *,
        repo_id: int,
        kind: str | None = None,
        key: str | None = None,
        limit: int = 50,
        include_expired: bool = False,
    ) -> list[ProjectMemoryRecord]:
        clauses = ["repo_id = %s"]
        params: list[Any] = [repo_id]
        if kind is not None:
            clauses.append("kind = %s")
            params.append(kind)
        if key is not None:
            clauses.append("key = %s")
            params.append(key)
        if not include_expired:
            clauses.append("(expires_at IS NULL OR expires_at > %s)")
            params.append(datetime.now(UTC).isoformat())
        params.append(limit)
        rows = self._raw.execute(
            f"""
            SELECT id, repo_id, kind, key, value, source, created_at, updated_at,
                   expires_at, provenance_commit
            FROM project_memory WHERE {" AND ".join(clauses)}
            ORDER BY updated_at DESC LIMIT %s;
            """,
            params,
        ).fetchall()
        return [
            ProjectMemoryRecord(
                id=int(r["id"]),
                repo_id=r["repo_id"],
                kind=r["kind"],
                key=r["key"],
                value=r["value"],
                source=r["source"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                expires_at=r["expires_at"],
                provenance_commit=r.get("provenance_commit"),
            )
            for r in rows
        ]

    def forget(self, *, repo_id: int, kind: str, key: str) -> bool:
        cur = self._raw.execute(
            "DELETE FROM project_memory WHERE repo_id = %s AND kind = %s AND key = %s;",
            (repo_id, kind, key),
        )
        self._raw.commit()
        return bool(cur.rowcount)

    def prune_project_memory(
        self,
        *,
        repo_id: int | None = None,
        older_than_iso: str | None = None,
        expired_only: bool = False,
    ) -> int:
        clauses: list[str] = []
        params: list[Any] = []
        if repo_id is not None:
            clauses.append("repo_id = %s")
            params.append(repo_id)
        if expired_only:
            clauses.append("(expires_at IS NOT NULL AND expires_at <= %s)")
            params.append(datetime.now(UTC).isoformat())
        elif older_than_iso is not None:
            clauses.append("updated_at < %s")
            params.append(older_than_iso)
        if not clauses:
            return 0
        cur = self._raw.execute(
            f"DELETE FROM project_memory WHERE {' AND '.join(clauses)};", params
        )
        self._raw.commit()
        return int(cur.rowcount or 0)

    # ----- episodes -------------------------------------------------------

    def _row_to_episode(self, r: dict[str, Any]) -> EpisodeRecord:
        try:
            files = json.loads(r["touched_files"] or "[]")
            symbols = json.loads(r["touched_symbols"] or "[]")
        except (json.JSONDecodeError, TypeError):
            log.warning("episodes.corrupted_row", episode_id=r.get("id"))
            files, symbols = [], []
        return EpisodeRecord(
            id=r["id"],
            repo_id=r["repo_id"],
            session_id=r["session_id"],
            title=r["title"],
            summary=r["summary"],
            touched_files=files,
            touched_symbols=symbols,
            created_at=r["created_at"],
            updated_at=r["updated_at"],
            provenance_commit=r.get("provenance_commit"),
        )

    def record_episode(
        self,
        *,
        repo_id: int,
        title: str,
        summary: str = "",
        session_id: str | None = None,
        touched_files: list[str] | None = None,
        touched_symbols: list[str] | None = None,
        provenance_commit: str | None = None,
    ) -> EpisodeRecord:
        now = datetime.now(UTC).isoformat()
        files_norm = sorted(set(touched_files or []))
        symbols_norm = sorted(set(touched_symbols or []))
        row = self._raw.execute(
            """
            INSERT INTO episodes
                (repo_id, session_id, title, summary, touched_files,
                 touched_symbols, created_at, updated_at, provenance_commit)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id;
            """,
            (
                repo_id,
                session_id,
                title,
                summary,
                json.dumps(files_norm),
                json.dumps(symbols_norm),
                now,
                now,
                provenance_commit,
            ),
        ).fetchone()
        self._raw.commit()
        return EpisodeRecord(
            id=int(row["id"]),
            repo_id=repo_id,
            session_id=session_id,
            title=title,
            summary=summary,
            touched_files=files_norm,
            touched_symbols=symbols_norm,
            created_at=now,
            updated_at=now,
            provenance_commit=provenance_commit,
        )

    @_scoped_read
    def recall_episodes(
        self,
        *,
        repo_id: int,
        query: str | None = None,
        limit: int = 10,
        since_iso: str | None = None,
    ) -> list[EpisodeRecord]:
        clauses = ["repo_id = %s"]
        params: list[Any] = [repo_id]
        if query:
            clauses.append("(title ILIKE %s OR summary ILIKE %s)")
            params.extend([f"%{query}%", f"%{query}%"])
        if since_iso is not None:
            clauses.append("created_at >= %s")
            params.append(since_iso)
        params.append(max(1, min(limit, 200)))
        rows = self._raw.execute(
            f"""
            SELECT id, repo_id, session_id, title, summary, touched_files,
                   touched_symbols, created_at, updated_at, provenance_commit
            FROM episodes WHERE {" AND ".join(clauses)}
            ORDER BY created_at DESC LIMIT %s;
            """,
            params,
        ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    @_scoped_read
    def episode_co_occurrence(
        self,
        *,
        repo_id: int,
        key: str,
        in_files: bool = True,
        in_symbols: bool = True,
        limit: int = 10,
    ) -> dict[str, dict[str, int]]:
        from collections import Counter

        if not key:
            return {"files": {}, "symbols": {}}
        like = f"%{json.dumps(key)[1:-1]}%"
        clauses = ["repo_id = %s"]
        params: list[Any] = [repo_id]
        ors: list[str] = []
        if in_files:
            ors.append("touched_files ILIKE %s")
            params.append(like)
        if in_symbols:
            ors.append("touched_symbols ILIKE %s")
            params.append(like)
        if ors:
            clauses.append("(" + " OR ".join(ors) + ")")
        rows = self._raw.execute(
            f"SELECT touched_files, touched_symbols FROM episodes WHERE {' AND '.join(clauses)};",
            params,
        ).fetchall()
        file_counter: Counter[str] = Counter()
        symbol_counter: Counter[str] = Counter()
        for r in rows:
            try:
                files = json.loads(r["touched_files"] or "[]")
                syms = json.loads(r["touched_symbols"] or "[]")
            except (json.JSONDecodeError, TypeError):
                continue
            if key not in files and key not in syms:
                continue
            for f in files:
                if f != key:
                    file_counter[f] += 1
            for s in syms:
                if s != key:
                    symbol_counter[s] += 1
        return {
            "files": dict(file_counter.most_common(max(1, limit))),
            "symbols": dict(symbol_counter.most_common(max(1, limit))),
        }

    def forget_episode(self, *, episode_id: int) -> bool:
        cur = self._raw.execute("DELETE FROM episodes WHERE id = %s;", (episode_id,))
        self._raw.commit()
        return bool(cur.rowcount)

    # ----- facets + chunk helpers -----------------------------------------

    @_scoped_read
    def compute_facets(self, chunk_ids: list[str] | None = None) -> dict[str, dict[str, int]]:
        if chunk_ids is None:
            lang = self._raw.execute(
                "SELECT language, COUNT(*) AS n FROM chunks GROUP BY language;"
            ).fetchall()
            kind = self._raw.execute(
                "SELECT kind, COUNT(*) AS n FROM chunks GROUP BY kind;"
            ).fetchall()
            repo = self._raw.execute(
                "SELECT COALESCE(r.normalized_key, '(local)') AS repo, COUNT(*) AS n "
                "FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id GROUP BY repo;"
            ).fetchall()
        elif not chunk_ids:
            return {"language": {}, "kind": {}, "repo": {}}
        else:
            ids = list(chunk_ids)
            lang = self._raw.execute(
                "SELECT language, COUNT(*) AS n FROM chunks WHERE chunk_id = ANY(%s) "
                "GROUP BY language;",
                (ids,),
            ).fetchall()
            kind = self._raw.execute(
                "SELECT kind, COUNT(*) AS n FROM chunks WHERE chunk_id = ANY(%s) GROUP BY kind;",
                (ids,),
            ).fetchall()
            repo = self._raw.execute(
                "SELECT COALESCE(r.normalized_key, '(local)') AS repo, COUNT(*) AS n "
                "FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id "
                "WHERE c.chunk_id = ANY(%s) GROUP BY repo;",
                (ids,),
            ).fetchall()
        return {
            "language": {r["language"]: int(r["n"]) for r in lang},
            "kind": {r["kind"]: int(r["n"]) for r in kind},
            "repo": {r["repo"]: int(r["n"]) for r in repo},
        }

    @_scoped_read
    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        row = self._raw.execute(
            "SELECT chunk_id, rel_path, language, kind, symbol, parent_chunk_id, "
            "start_line, end_line, content, embedding_model FROM chunks WHERE chunk_id = %s;",
            (chunk_id,),
        ).fetchone()
        return dict(row) if row else None

    def delete_by_paths(self, rel_paths: list[str]) -> int:
        if not rel_paths:
            return 0
        cur = self._raw.execute("DELETE FROM chunks WHERE rel_path = ANY(%s);", (list(rel_paths),))
        return int(cur.rowcount or 0)

    # ----- sessions (server lifespan + working_set) -----------------------

    def _session_from_row(self, row: dict[str, Any]) -> SessionRecord:
        try:
            seen = set(json.loads(row["seen_chunk_ids"] or "[]"))
            pinned = set(json.loads(row["pinned_chunk_ids"] or "[]"))
            meta = json.loads(row["meta"] or "{}")
        except (json.JSONDecodeError, TypeError):
            log.warning("sessions.corrupted_row", session_id=row.get("session_id"))
            seen, pinned, meta = set(), set(), {}
        return SessionRecord(
            session_id=row["session_id"],
            client_id=row["client_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            seen_chunk_ids=seen,
            pinned_chunk_ids=pinned,
            meta=meta,
            scratchpad=row.get("scratchpad") or "",
        )

    _SESSION_COLS = (
        "session_id, client_id, created_at, updated_at, "
        "seen_chunk_ids, pinned_chunk_ids, meta, scratchpad"
    )

    @_scoped_read
    def get_session(self, session_id: str) -> SessionRecord | None:
        row = self._raw.execute(
            f"SELECT {self._SESSION_COLS} FROM sessions WHERE session_id = %s;",
            (session_id,),
        ).fetchone()
        return self._session_from_row(row) if row else None

    @_scoped_read
    def get_latest_session(self) -> SessionRecord | None:
        row = self._raw.execute(
            "SELECT session_id FROM sessions ORDER BY updated_at DESC LIMIT 1;"
        ).fetchone()
        return self.get_session(row["session_id"]) if row else None

    @_scoped_read
    def list_sessions(
        self, *, client_id: str | None = None, limit: int = 50
    ) -> list[SessionRecord]:
        if client_id is None:
            rows = self._raw.execute(
                f"SELECT {self._SESSION_COLS} FROM sessions ORDER BY updated_at DESC LIMIT %s;",
                (limit,),
            ).fetchall()
        else:
            rows = self._raw.execute(
                f"SELECT {self._SESSION_COLS} FROM sessions WHERE client_id = %s "
                "ORDER BY updated_at DESC LIMIT %s;",
                (client_id, limit),
            ).fetchall()
        return [self._session_from_row(r) for r in rows]

    def upsert_session(
        self,
        session_id: str,
        *,
        client_id: str | None = None,
        seen_chunk_ids: set[str] | None = None,
        pinned_chunk_ids: set[str] | None = None,
        meta: dict[str, Any] | None = None,
        scratchpad: str | None = None,
    ) -> SessionRecord:
        now = datetime.now(UTC).isoformat()
        existing = self._raw.execute(
            "SELECT created_at, client_id, scratchpad FROM sessions WHERE session_id = %s;",
            (session_id,),
        ).fetchone()
        seen_json = json.dumps(sorted(seen_chunk_ids or set()))
        pinned_json = json.dumps(sorted(pinned_chunk_ids or set()))
        meta_json = json.dumps(meta or {}, sort_keys=True)
        if existing is None:
            scratchpad_resolved = scratchpad or ""
            self._raw.execute(
                "INSERT INTO sessions (session_id, client_id, created_at, updated_at, "
                "seen_chunk_ids, pinned_chunk_ids, meta, scratchpad) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s);",
                (
                    session_id,
                    client_id,
                    now,
                    now,
                    seen_json,
                    pinned_json,
                    meta_json,
                    scratchpad_resolved,
                ),
            )
            created_at = now
            resolved_client_id = client_id
        else:
            resolved_client_id = client_id if client_id is not None else existing["client_id"]
            scratchpad_resolved = (
                scratchpad if scratchpad is not None else (existing["scratchpad"] or "")
            )
            self._raw.execute(
                "UPDATE sessions SET client_id = %s, updated_at = %s, seen_chunk_ids = %s, "
                "pinned_chunk_ids = %s, meta = %s, scratchpad = %s WHERE session_id = %s;",
                (
                    resolved_client_id,
                    now,
                    seen_json,
                    pinned_json,
                    meta_json,
                    scratchpad_resolved,
                    session_id,
                ),
            )
            created_at = existing["created_at"]
        self._raw.commit()
        return SessionRecord(
            session_id=session_id,
            client_id=resolved_client_id,
            created_at=created_at,
            updated_at=now,
            seen_chunk_ids=set(seen_chunk_ids or set()),
            pinned_chunk_ids=set(pinned_chunk_ids or set()),
            meta=dict(meta or {}),
            scratchpad=scratchpad_resolved,
        )

    def delete_session(self, session_id: str) -> bool:
        cur = self._raw.execute("DELETE FROM sessions WHERE session_id = %s;", (session_id,))
        self._raw.commit()
        return bool(cur.rowcount)

    def prune_sessions(self, *, older_than_iso: str) -> int:
        cur = self._raw.execute("DELETE FROM sessions WHERE updated_at < %s;", (older_than_iso,))
        self._raw.commit()
        return int(cur.rowcount or 0)

    # ----- Reads ----------------------------------------------------------

    def search_dense(
        self,
        query_vec: list[float],
        k: int = 10,
        *,
        repo_id: int | None = None,
    ) -> list[SearchHit]:
        if len(query_vec) != self._dim:
            raise StorageError(f"Query vector dim {len(query_vec)} != index dim {self._dim}")
        vec = _vec_literal(query_vec)
        distance_expression = _distance_expression("c.embedding", self._dim)
        repo_clause = "AND c.repo_id = %s" if repo_id is not None else ""
        params: list[Any] = [vec]
        if repo_id is not None:
            params.append(repo_id)
        params.extend([vec, k])
        with self._read_connection() as connection, connection.transaction():
            exact = False
            if repo_id is not None:
                size = connection.execute(
                    "SELECT COUNT(*) AS n FROM "
                    "(SELECT 1 FROM chunks WHERE repo_id = %s LIMIT %s) scope;",
                    (repo_id, _EXACT_SCAN_MAX_CHUNKS + 1),
                ).fetchone()
                exact = int(size["n"]) <= _EXACT_SCAN_MAX_CHUNKS
            if exact:
                # Adding 0 keeps the order but cannot use the HNSW index.
                order_expression = f"({distance_expression}) + 0"
            else:
                order_expression = distance_expression
                ef_search = _HNSW_EF_SEARCH_MAX if repo_id is not None else max(100, 2 * k)
                connection.execute(
                    "SELECT set_config('hnsw.ef_search', %s, true);",
                    (str(min(_HNSW_EF_SEARCH_MAX, ef_search)),),
                )
            rows = connection.execute(
                f"""
                SELECT {_REPO_COLS}, {distance_expression} AS distance
                FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id
                LEFT JOIN files f ON f.repo_id = c.repo_id AND f.rel_path = c.rel_path
                WHERE c.embedding IS NOT NULL
                  {repo_clause}
                ORDER BY {order_expression}
                LIMIT %s;
                """,
                params,
            ).fetchall()
        hits: list[SearchHit] = []
        for rank, row in enumerate(rows, start=1):
            distance = float(row["distance"])
            score = max(0.0, 1.0 - (distance * distance) / 2.0)
            hits.append(self._hit(row, rank=rank, score=score))
        return hits

    def search_bm25(
        self,
        query: str,
        k: int = 50,
        *,
        repo_id: int | None = None,
    ) -> list[SearchHit]:
        tsq = _pg_tsquery(query)
        if not tsq:
            return []
        repo_clause = "AND c.repo_id = %s" if repo_id is not None else ""
        params: list[Any] = [tsq, tsq]
        if repo_id is not None:
            params.append(repo_id)
        params.append(k)
        try:
            with self._read_connection() as connection:
                rows = connection.execute(
                    f"""
                    SELECT {_REPO_COLS},
                           ts_rank_cd(c.fts, to_tsquery('simple', %s)) AS score
                    FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id
                    LEFT JOIN files f ON f.repo_id = c.repo_id AND f.rel_path = c.rel_path
                    WHERE c.fts @@ to_tsquery('simple', %s)
                      {repo_clause}
                    ORDER BY score DESC
                    LIMIT %s;
                    """,
                    params,
                ).fetchall()
        except Exception as exc:
            log.warning("storage.fts_query_failed", error=str(exc))
            return []
        return [
            self._hit(row, rank=rank, score=float(row["score"]))
            for rank, row in enumerate(rows, start=1)
        ]

    def search_symbol_tokens(
        self,
        query: str,
        k: int = 20,
        *,
        repo_id: int | None = None,
    ) -> list[SearchHit]:
        tokens = _identifier_tokens(query)
        if not tokens:
            return []
        score_terms = " + ".join("(CASE WHEN c.symbol ILIKE %s THEN 1 ELSE 0 END)" for _ in tokens)
        where_clause = " OR ".join("c.symbol ILIKE %s" for _ in tokens)
        like_params = [f"%{t}%" for t in tokens]
        params: list[Any] = [*like_params, *like_params]
        repo_clause = "AND c.repo_id = %s" if repo_id is not None else ""
        if repo_id is not None:
            params.append(repo_id)
        params.append(k)
        with self._read_connection() as connection:
            rows = connection.execute(
                f"""
                SELECT {_REPO_COLS}, ({score_terms}) AS match_count
                FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id
                LEFT JOIN files f ON f.repo_id = c.repo_id AND f.rel_path = c.rel_path
                WHERE ({where_clause}) AND c.symbol IS NOT NULL
                  {repo_clause}
                ORDER BY match_count DESC, char_length(c.symbol) ASC
                LIMIT %s;
                """,
                params,
            ).fetchall()
        return [
            self._hit(row, rank=rank, score=float(row["match_count"]))
            for rank, row in enumerate(rows, start=1)
        ]

    @_scoped_read
    def lookup_by_symbol(
        self,
        symbol: str,
        limit: int = 10,
        *,
        repo_id: int | None = None,
    ) -> list[SearchHit]:
        repo_clause = "AND c.repo_id = %s" if repo_id is not None else ""
        params: list[Any] = [symbol, f"%.{symbol}", f"%{symbol}%"]
        if repo_id is not None:
            params.append(repo_id)
        params.extend([symbol, f"%.{symbol}", limit])
        rows = self._raw.execute(
            f"""
            SELECT {_REPO_COLS}
            FROM chunks c LEFT JOIN repos r ON r.id = c.repo_id
            LEFT JOIN files f ON f.repo_id = c.repo_id AND f.rel_path = c.rel_path
            WHERE (c.symbol = %s
               OR c.symbol ILIKE %s
               OR c.symbol ILIKE %s
            )
              {repo_clause}
            ORDER BY
                CASE WHEN c.symbol = %s THEN 0
                     WHEN c.symbol ILIKE %s THEN 1
                     ELSE 2 END,
                char_length(c.symbol)
            LIMIT %s;
            """,
            params,
        ).fetchall()
        return [self._hit(row, rank=rank, score=1.0) for rank, row in enumerate(rows, start=1)]

    @_scoped_read
    def file_outline(
        self,
        rel_path: str,
        *,
        repo_id: int | None = None,
    ) -> list[dict[str, Any]]:
        repo_clause = "AND repo_id = %s" if repo_id is not None else ""
        params: tuple[Any, ...] = (rel_path, repo_id) if repo_id is not None else (rel_path,)
        rows = self._raw.execute(
            "SELECT chunk_id, kind, symbol, parent_chunk_id, start_line, end_line "
            f"FROM chunks WHERE rel_path = %s {repo_clause} ORDER BY start_line;",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    @_scoped_read
    def list_repo_identities(self) -> list[RepoStats]:
        rows = self._raw.execute(
            "SELECT normalized_key, remote_url, root_path, default_branch, head_commit, "
            "last_indexed_at FROM repos ORDER BY id;"
        ).fetchall()
        return [
            RepoStats(
                normalized_key=row["normalized_key"],
                url=row["remote_url"],
                local_path=row["root_path"],
                default_branch=row["default_branch"],
                head_commit=row["head_commit"],
                files=0,
                chunks=0,
                last_indexed_at=row["last_indexed_at"] or None,
            )
            for row in rows
        ]

    @_scoped_read
    def list_repos(self) -> list[RepoStats]:
        rows = self._raw.execute(
            """
            SELECT r.normalized_key, r.remote_url AS url, r.root_path AS local_path,
                   r.default_branch, r.head_commit, r.last_indexed_at,
                   COALESCE(c.files, 0) AS files,
                   COALESCE(c.chunks, 0) AS chunks
            FROM repos r LEFT JOIN (
                -- Two hash aggregates: COUNT(DISTINCT) would sort every chunk.
                SELECT repo_id, COUNT(*) AS files, SUM(chunks) AS chunks
                FROM (SELECT repo_id, rel_path, COUNT(*) AS chunks
                      FROM chunks GROUP BY repo_id, rel_path) per_file
                GROUP BY repo_id
            ) c ON c.repo_id = r.id
            ORDER BY chunks DESC;
            """
        ).fetchall()
        return [
            RepoStats(
                normalized_key=row["normalized_key"],
                url=row["url"],
                local_path=row["local_path"],
                default_branch=row["default_branch"],
                head_commit=row["head_commit"],
                files=int(row["files"]),
                chunks=int(row["chunks"]),
                last_indexed_at=row["last_indexed_at"] or None,
            )
            for row in rows
        ]

    @_scoped_read
    def stats(self) -> dict[str, Any]:
        chunks = int(self._raw.execute("SELECT COUNT(*) AS n FROM chunks;").fetchone()["n"])
        files = int(
            self._raw.execute("SELECT COUNT(DISTINCT rel_path) AS n FROM chunks;").fetchone()["n"]
        )
        models = [
            dict(r)
            for r in self._raw.execute(
                "SELECT embedding_model, embedding_dim, COUNT(*) AS n "
                "FROM chunks GROUP BY embedding_model, embedding_dim;"
            ).fetchall()
        ]
        enrichers = [
            dict(r)
            for r in self._raw.execute(
                "SELECT COALESCE(enricher_id, '(none)') AS enricher_id, COUNT(*) AS n "
                "FROM chunks GROUP BY enricher_id;"
            ).fetchall()
        ]
        cache_size = int(
            self._raw.execute("SELECT COUNT(*) AS n FROM enrichments;").fetchone()["n"]
        )
        files_tracked = int(self._raw.execute("SELECT COUNT(*) AS n FROM files;").fetchone()["n"])
        return {
            "db_path": self._sanitized_dsn(),
            "size_bytes": self._db_size(),
            "chunks": chunks,
            "files": files,
            "files_tracked": files_tracked,
            "index_dim": self._dim,
            "models": models,
            "enrichers": enrichers,
            "enrichment_cache_size": cache_size,
            "repos": [r.model_dump() for r in self.list_repos()],
            "graph": self._graph_stats(),
        }

    # ----- helpers --------------------------------------------------------

    def _hit(self, row: dict[str, Any], *, rank: int, score: float) -> SearchHit:
        return SearchHit(
            rank=rank,
            score=score,
            rel_path=row["rel_path"],
            language=row["language"],
            kind=row["kind"],
            symbol=row["symbol"],
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            snippet=_snippet(row["content"]),
            chunk_id=row["chunk_id"],
            repo=_repo_from_row(row),
            source=_source_evidence_from_row(row),
        )

    # ----- context manager ------------------------------------------------
    # ``self._raw`` is the native psycopg connection used by this backend's
    # own methods; ``self._conn`` is the SQLite-dialect shim exposed to
    # external graph/cache/glossary consumers (the StorageStage escape hatch).

    def __enter__(self) -> PostgresStorage:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
