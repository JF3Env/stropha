"""Integration tests for the PostgreSQL + pgvector storage adapter.

These run against a live Postgres (the local Docker instance started by
``STROPHA_USE_POSTGRES=1 bin/stropha-mcp-ensure``). When no Postgres is
reachable the whole module is skipped, so ``uv run pytest -q`` stays green on
machines without one.

Each run provisions a throwaway ``stropha_pgtest`` database and drops it after,
so it never touches real index data.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

psycopg = pytest.importorskip("psycopg")

from stropha.adapters.storage import postgres as pg_mod  # noqa: E402
from stropha.adapters.storage.postgres import (  # noqa: E402
    PostgresStorage,
    PostgresStorageConfig,
    _distance_expression,
    _hnsw_index_expression,
)
from stropha.errors import StorageError  # noqa: E402
from stropha.ingest.git_meta import RepoIdentity  # noqa: E402
from stropha.ingest.graphify_loader import GraphifyLoader  # noqa: E402
from stropha.models import Chunk  # noqa: E402

BASE_DSN = os.environ.get("STROPHA_PG_DSN", "postgresql://stropha:stropha@127.0.0.1:54329/stropha")
TEST_DB = "stropha_pgtest"
DIM = 8


def test_large_vector_hnsw_uses_halfvec_expression() -> None:
    assert _hnsw_index_expression("embedding", 2000) == "embedding vector_l2_ops"
    assert _hnsw_index_expression("embedding", 2560) == (
        "(embedding::halfvec(2560)) halfvec_l2_ops"
    )
    assert _distance_expression("c.embedding", 2560) == (
        "(c.embedding::halfvec(2560)) <-> %s::halfvec(2560)"
    )
    assert _hnsw_index_expression("embedding", 4096) is None
    assert _distance_expression("c.embedding", 4096) == "c.embedding <-> %s::vector"


def test_large_vector_hnsw_expression_executes(pg_dsn: str) -> None:
    dim = 2560
    vector = "[1," + ",".join("0" for _ in range(dim - 1)) + "]"
    index_expression = _hnsw_index_expression("embedding", dim)
    distance_expression = _distance_expression("embedding", dim)
    assert index_expression is not None

    with psycopg.connect(pg_dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT to_regtype('halfvec') IS NOT NULL;")
        if not cur.fetchone()[0]:
            pytest.skip("halfvec needs pgvector 0.7 or newer")
        cur.execute(f"CREATE TEMP TABLE large_vectors (embedding vector({dim}));")
        cur.execute(
            f"CREATE INDEX large_vectors_hnsw ON large_vectors USING hnsw ({index_expression});"
        )
        cur.execute("INSERT INTO large_vectors(embedding) VALUES (%s::vector);", (vector,))
        cur.execute(
            f"SELECT {distance_expression} AS distance FROM large_vectors "
            f"ORDER BY {distance_expression} LIMIT 1;",
            (vector, vector),
        )
        assert float(cur.fetchone()[0]) == pytest.approx(0.0)


def test_full_text_query_drops_function_words() -> None:
    assert pg_mod._pg_tsquery("how does the watcher retry") == "watcher | retry"
    assert pg_mod._pg_tsquery("como o serviço libera a memória") == "serviço | libera | memória"
    # A query made only of them still searches for something.
    assert pg_mod._pg_tsquery("what is this") == "what | is | this"


def test_scoped_read_serializes_concurrent_transactions() -> None:
    """psycopg's transaction stack is per-connection and LIFO.

    Frontend endpoints share the writer connection through ``asyncio.to_thread``
    workers; interleaved push/pop of ``transaction()`` contexts corrupts the
    stack (``OutOfOrderTransactionNesting`` -> 503). The re-entrant reader lock
    in ``_scoped_read`` must keep every context fully LIFO across threads.
    """
    import threading

    class FakeTransaction:
        def __init__(self, conn: FakeConn) -> None:
            self._conn = conn

        def __enter__(self) -> FakeTransaction:
            with self._conn.guard:
                self._conn.stack.append(id(self))
            return self

        def __exit__(self, *exc: object) -> bool:
            with self._conn.guard:
                if not self._conn.stack or self._conn.stack[-1] != id(self):
                    raise AssertionError("transaction pop out of order")
                self._conn.stack.pop()
            return False

    class FakeConn:
        def __init__(self) -> None:
            self.stack: list[int] = []
            self.guard = threading.Lock()

        def transaction(self) -> FakeTransaction:
            return FakeTransaction(self)

    @pg_mod._scoped_read
    def probe(self: object) -> str:
        time.sleep(0.001)  # widen the enter/exit window like a real SQL round-trip
        return "ok"

    storage = SimpleNamespace(_raw=FakeConn(), _scoped_read_lock=threading.RLock())
    errors: list[BaseException] = []

    def worker() -> None:
        for _ in range(10):
            try:
                assert probe(storage) == "ok"
            except BaseException as exc:
                errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, f"interleaved transactions corrupted the stack: {errors[0]}"
    assert storage._raw.stack == []


def test_scoped_read_is_reentrant_for_composed_reads() -> None:
    """``stats`` composes other scoped reads; the lock must re-enter on the
    same thread instead of deadlocking."""
    import threading

    class FakeTransaction:
        def __enter__(self) -> FakeTransaction:
            return self

        def __exit__(self, *exc: object) -> bool:
            return False

    class FakeConn:
        def transaction(self) -> FakeTransaction:
            return FakeTransaction()

    @pg_mod._scoped_read
    def inner(self: object) -> str:
        return "inner"

    @pg_mod._scoped_read
    def outer(self: object) -> str:
        return f"{inner(self)}+outer"

    storage = SimpleNamespace(_raw=FakeConn(), _scoped_read_lock=threading.RLock())
    done = threading.Event()
    value: dict[str, str] = {}

    def run() -> None:
        value["result"] = outer(storage)
        done.set()

    thread = threading.Thread(target=run)
    thread.start()
    assert done.wait(5), "nested scoped reads deadlocked (lock is not re-entrant)"
    thread.join(timeout=1)
    assert value["result"] == "inner+outer"


def _swap_db(dsn: str, db: str) -> str:
    parts = urlsplit(dsn)
    return urlunsplit((parts.scheme, parts.netloc, f"/{db}", parts.query, parts.fragment))


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _emb(seed: int) -> list[float]:
    return _norm([math.sin(seed + i) for i in range(DIM)])


def _secondary_emb(seed: int) -> list[float]:
    return _norm([math.sin(seed + i) for i in range(256)])


def _chunk(i: int, path: str, symbol: str, content: str) -> Chunk:
    return Chunk(
        chunk_id=f"sha256:t{i}",
        rel_path=path,
        language="python",
        kind="method",
        symbol=symbol,
        start_line=1,
        end_line=2,
        content=content,
        content_hash=f"h{i}",
    )


def _snapshot_write(chunk: Chunk, seed: int = 0) -> dict[str, Any]:
    return {
        "chunk": chunk,
        "embedding": _emb(seed),
        "embedding_text": f"enriched:{chunk.content}",
    }


def _replace_snapshot(
    store: PostgresStorage,
    *,
    repo_id: int,
    rel_path: str,
    desired: list[str],
    writes: list[dict[str, Any]],
    file_hash: str = "file-hash",
    size: int = 100,
    mtime: float = 123.5,
    reused: list[Chunk] | None = None,
) -> None:
    store.replace_file_snapshot(
        repo_id=repo_id,
        rel_path=rel_path,
        desired_chunk_ids=desired,
        chunk_writes=writes,
        embedding_model="snapshot-primary:v1",
        embedding_dim=DIM,
        enricher_id="snapshot-enricher:v1",
        file_content_hash=file_hash,
        size_bytes=size,
        mtime=mtime,
        reused_chunks=reused,
    )


class _SnapshotResult:
    def __init__(self, *, rowcount: int = 0) -> None:
        self.rowcount = rowcount


class _AbortingSnapshotRaw:
    """Small psycopg transaction-state fake for savepoint recovery."""

    def __init__(
        self,
        fail_prefix: str | None = "INSERT INTO files",
        *,
        transaction_status: Any = psycopg.pq.TransactionStatus.INTRANS,
    ) -> None:
        self.calls: list[str] = []
        self.aborted = False
        self.rolled_back = False
        self.fail_prefix = fail_prefix
        self.info = type(
            "Info",
            (),
            {"transaction_status": transaction_status},
        )()

    def execute(self, sql: str, params: object = None) -> _SnapshotResult:
        normalized = " ".join(sql.split())
        self.calls.append(normalized)
        if normalized == "BEGIN;":
            self.info.transaction_status = psycopg.pq.TransactionStatus.INTRANS
            return _SnapshotResult()
        if normalized.startswith("ROLLBACK TO SAVEPOINT"):
            self.aborted = False
            return _SnapshotResult()
        if self.aborted:
            raise AssertionError("transaction remained aborted")
        if self.fail_prefix is not None and normalized.startswith(self.fail_prefix):
            self.aborted = True
            raise RuntimeError("snapshot write failed")
        return _SnapshotResult(rowcount=1 if normalized.startswith("DELETE FROM chunks") else 0)

    def rollback(self) -> None:
        self.aborted = False
        self.rolled_back = True
        self.info.transaction_status = psycopg.pq.TransactionStatus.IDLE


def test_snapshot_fake_rolls_back_savepoint_and_keeps_transaction_usable() -> None:
    store = PostgresStorage.__new__(PostgresStorage)
    store._dim = DIM
    raw = _AbortingSnapshotRaw()
    store._raw = raw

    with pytest.raises(RuntimeError, match="snapshot write failed"):
        _replace_snapshot(
            store,
            repo_id=1,
            rel_path="empty.py",
            desired=[],
            writes=[],
        )

    assert any(call.startswith("DELETE FROM chunks") for call in raw.calls)
    assert raw.calls[-2:] == [
        "ROLLBACK TO SAVEPOINT stropha_file_snapshot;",
        "RELEASE SAVEPOINT stropha_file_snapshot;",
    ]
    assert raw.rolled_back is False
    raw.execute("SELECT 1;")


def test_snapshot_fake_delete_rolls_back_and_keeps_transaction_usable() -> None:
    store = PostgresStorage.__new__(PostgresStorage)
    raw = _AbortingSnapshotRaw(fail_prefix="DELETE FROM files")
    store._raw = raw

    with pytest.raises(RuntimeError, match="snapshot write failed"):
        store.delete_file_snapshot(repo_id=1, rel_path="deleted.py")

    assert raw.calls[-2:] == [
        "ROLLBACK TO SAVEPOINT stropha_file_snapshot;",
        "RELEASE SAVEPOINT stropha_file_snapshot;",
    ]
    assert raw.rolled_back is False
    raw.execute("SELECT 1;")


def test_snapshot_fake_starts_transaction_without_committing() -> None:
    store = PostgresStorage.__new__(PostgresStorage)
    store._dim = DIM
    raw = _AbortingSnapshotRaw(
        fail_prefix=None,
        transaction_status=psycopg.pq.TransactionStatus.IDLE,
    )
    store._raw = raw

    _replace_snapshot(
        store,
        repo_id=1,
        rel_path="empty.py",
        desired=[],
        writes=[],
    )

    assert raw.calls[0:2] == ["BEGIN;", "SAVEPOINT stropha_file_snapshot;"]
    assert raw.calls[-1] == "RELEASE SAVEPOINT stropha_file_snapshot;"
    assert all("COMMIT" not in call for call in raw.calls)
    assert raw.info.transaction_status == psycopg.pq.TransactionStatus.INTRANS


@pytest.fixture(scope="module")
def pg_dsn() -> Iterator[str]:
    try:
        admin = psycopg.connect(BASE_DSN, autocommit=True)
    except psycopg.Error:
        pytest.skip("Postgres not reachable at STROPHA_PG_DSN")
    try:
        with admin.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (TEST_DB,))
            if cur.fetchone():
                cur.execute(f'DROP DATABASE "{TEST_DB}";')
            cur.execute(f'CREATE DATABASE "{TEST_DB}";')
        test_dsn = _swap_db(BASE_DSN, TEST_DB)
        with psycopg.connect(test_dsn, autocommit=True) as test_admin:
            test_admin.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        yield test_dsn
    finally:
        with admin.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid();",
                (TEST_DB,),
            )
            cur.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}";')
        admin.close()


@pytest.fixture
def store(pg_dsn: str) -> Iterator[PostgresStorage]:
    st = PostgresStorage(PostgresStorageConfig(dsn=pg_dsn), embedding_dim=DIM)
    st.clear()
    for table in ("graph_edges", "graph_nodes", "graph_meta"):
        st._raw.execute(f"DELETE FROM {table};")
    st.commit()
    yield st
    st.close()


def test_health_check_and_writes_coexist_with_reads_of_other_sessions(
    store: PostgresStorage,
) -> None:
    """Every MCP call pings the shared connection while other sessions read on it.

    An unguarded rollback or commit inside another thread's ``transaction()``
    fails with "Explicit rollback() forbidden within a Transaction context".
    """
    repo_id = _seed(store)

    def read(_: int) -> None:
        store.lookup_repo_id("local:/tmp/demo")
        store.stats()

    def ping(_: int) -> None:
        store.ensure_connected()

    def write(i: int) -> None:
        store.remember(repo_id=repo_id, kind="fact", key=f"k{i}", value="v")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fn, i) for i in range(60) for fn in (read, ping)]
        for i in range(60):
            write(i)
        for future in futures:
            future.result()
    saved = store.recall(repo_id=repo_id, limit=100)
    for record in saved:  # the database is shared by the whole module
        store.forget(repo_id=repo_id, kind=record.kind, key=record.key)
    assert len(saved) == 60


def test_health_check_clears_a_failed_transaction(store: PostgresStorage) -> None:
    with pytest.raises(psycopg.Error):
        store._raw.execute("SELECT * FROM no_such_table;")
    store.ensure_connected()
    assert store._raw.execute("SELECT 1 AS one;").fetchone()["one"] == 1


def _seed(st: PostgresStorage) -> int:
    repo_id = st.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/demo",
            remote_url=None,
            root_path=Path("/tmp/demo"),
            default_branch="main",
            head_commit="abc",
        )
    )
    rows = [
        ("auth.py", "validate_token", "def validate_token(t): return verify(t)"),
        ("auth.py", "login_user", "def login_user(u, p): return check(u, p)"),
        ("db.py", "ConnectionPool", "class ConnectionPool: ..."),
        ("search.py", "search_dense", "def search_dense(vec, k): return knn(vec, k)"),
    ]
    for i, (path, sym, content) in enumerate(rows):
        st.upsert_chunk(
            _chunk(i, path, sym, content), _emb(i), "demo", DIM, repo_id=repo_id, enricher_id="noop"
        )
    st.commit()
    return repo_id


def test_read_pool_checks_out_distinct_connections(store: PostgresStorage) -> None:
    barrier = Barrier(2)

    def backend_pid() -> int:
        with store._read_connection() as connection:
            pid = int(connection.execute("SELECT pg_backend_pid() AS pid;").fetchone()["pid"])
            barrier.wait(timeout=2)
            return pid

    with ThreadPoolExecutor(max_workers=2) as executor:
        pids = list(executor.map(lambda _: backend_pid(), range(2)))

    assert len(set(pids)) == 2


def test_read_pool_timeout_is_bounded(pg_dsn: str) -> None:
    pooled = PostgresStorage(
        PostgresStorageConfig(
            dsn=pg_dsn,
            read_pool_size=1,
            read_pool_timeout=0.05,
        ),
        embedding_dim=DIM,
    )
    try:
        with (
            pooled._read_connection(),
            pytest.raises(StorageError, match="Timed out"),
            pooled._read_connection(),
        ):
            pass
    finally:
        pooled.close()


def test_migrate_and_stats(store: PostgresStorage) -> None:
    _seed(store)
    s = store.stats()
    assert s["chunks"] == 4
    assert s["files"] == 3
    assert s["index_dim"] == DIM
    assert "***" in s["db_path"]  # password redacted
    assert store._raw.info.transaction_status == psycopg.pq.TransactionStatus.IDLE


def test_schema_v14_updates_existing_version_and_has_hnsw(
    store: PostgresStorage,
) -> None:
    store.set_meta("schema_version", "13")
    store.commit()
    store._run_migration_ddl()

    assert store.get_meta("schema_version") == "14"
    row = store._raw.execute(
        """
        SELECT indexdef FROM pg_indexes
        WHERE indexname = 'idx_secondary_embeddings_embedding';
        """
    ).fetchone()
    assert row is not None and "USING hnsw" in row["indexdef"]
    vector_type = store._raw.execute(
        """
        SELECT format_type(a.atttypid, a.atttypmod) AS type
        FROM pg_attribute a
        WHERE a.attrelid = 'secondary_embeddings'::regclass
          AND a.attname = 'embedding';
        """
    ).fetchone()
    assert vector_type is not None and vector_type["type"] == "vector(256)"


def test_opening_a_current_schema_takes_no_table_locks(
    store: PostgresStorage, pg_dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: no-op DDL at start-up deadlocked with a running indexer."""
    store._raw.execute("LOCK TABLE chunks, files, graph_nodes IN ROW EXCLUSIVE MODE;")
    pg_mod._MIGRATED_DSNS.discard(pg_dsn)
    with monkeypatch.context() as patched:
        patched.setattr(PostgresStorage, "_run_migration_ddl", lambda self: pytest.fail("ran DDL"))
        second = PostgresStorage(PostgresStorageConfig(dsn=pg_dsn), embedding_dim=DIM)
        second.close()
    store._raw.rollback()

    store._raw.execute("DROP INDEX idx_chunks_repo;")
    store._raw.commit()
    assert not store._schema_is_current()
    store._run_migration_ddl()
    assert store._schema_is_current()


def test_legacy_aux_columns_migrate_forward(store: PostgresStorage, pg_dsn: str) -> None:
    legacy_columns = (
        ("sessions", "scratchpad"),
        ("project_memory", "provenance_commit"),
        ("episodes", "provenance_commit"),
    )
    for table, column in legacy_columns:
        store._raw.execute(f"ALTER TABLE {table} DROP COLUMN {column};")
    store._raw.execute(
        """
        INSERT INTO sessions(
            session_id, client_id, created_at, updated_at,
            seen_chunk_ids, pinned_chunk_ids, meta
        ) VALUES ('legacy-session', NULL, 'now', 'now', '[]', '[]', '{}');
        """
    )
    store.set_meta("schema_version", "10")
    store.commit()
    pg_mod._MIGRATED_DSNS.discard(pg_dsn)

    store._migrate()
    store._run_migration_ddl()  # A verified migration remains idempotent.

    for table, column in legacy_columns:
        row = store._raw.execute(
            """
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = %s
              AND column_name = %s;
            """,
            (table, column),
        ).fetchone()
        assert row is not None
    assert store.get_meta("schema_version") == "14"
    scratchpad = store._raw.execute(
        "SELECT scratchpad FROM sessions WHERE session_id = 'legacy-session';"
    ).fetchone()
    assert scratchpad is not None and scratchpad["scratchpad"] == ""
    store._raw.execute("DELETE FROM sessions WHERE session_id = 'legacy-session';")
    store.commit()


def test_secondary_embedding_freshness_search_and_lifecycle(
    store: PostgresStorage,
) -> None:
    repo_id = _seed(store)
    pending = store.list_chunks_needing_secondary_embeddings("model2vec:v1")
    assert len(pending) == 4
    assert (
        store.upsert_secondary_embeddings(
            [
                {
                    "chunk_id": item["chunk_id"],
                    "content_hash": item["content_hash"],
                    "embedding": _secondary_emb(index),
                }
                for index, item in enumerate(pending)
            ],
            "model2vec:v1",
        )
        == 4
    )
    store.commit()

    assert store.count_secondary_embeddings("model2vec:v1") == 4
    assert store.list_chunks_needing_secondary_embeddings("model2vec:v1") == []
    hits = store.search_secondary_embeddings(_secondary_emb(0), "model2vec:v1", k=4)
    assert hits[0].chunk_id == pending[0]["chunk_id"]
    assert store.search_secondary_embeddings(_secondary_emb(0), "model2vec:v2") == []

    assert store.rename_chunks(repo_id, "auth.py", "renamed_auth.py") == 2
    store.commit()
    assert store.count_secondary_embeddings("model2vec:v1") == 4
    assert any(
        hit.rel_path == "renamed_auth.py"
        for hit in store.search_secondary_embeddings(_secondary_emb(0), "model2vec:v1", k=4)
    )

    store._raw.execute(
        "UPDATE chunks SET content_hash = 'changed' WHERE rel_path = 'renamed_auth.py';"
    )
    assert store.count_secondary_embeddings("model2vec:v1") == 2
    assert len(store.list_chunks_needing_secondary_embeddings("model2vec:v1")) == 2

    store.delete_chunks_by_repo_paths(repo_id, ["renamed_auth.py"])
    assert store.count_secondary_embeddings("model2vec:v1") == 2
    store.clear()
    assert store.count_secondary_embeddings("model2vec:v1") == 0


def test_load_file_meta_map_roundtrip(store: PostgresStorage) -> None:
    """WIN-425 reconcile relies on this batch read mirroring file_is_fresh:
    one query returns every file's (mtime, size, enricher, embedder)."""
    repo_id = _seed(store)
    store.upsert_file_meta(
        repo_id=repo_id,
        rel_path="auth.py",
        content_hash="h",
        size_bytes=10,
        mtime=123.5,
        chunk_count=2,
        enricher_id="noop",
        embedder_model="m1",
    )
    store.commit()
    m = store.load_file_meta_map(repo_id)
    assert "auth.py" in m
    assert m["auth.py"].mtime == 123.5
    assert m["auth.py"].size_bytes == 10
    assert m["auth.py"].enricher_id == "noop"
    assert m["auth.py"].embedder_model == "m1"
    assert store.load_file_meta_map(999999) == {}  # unknown repo -> empty


def test_atomic_file_snapshot_contract_live(
    store: PostgresStorage,
    pg_dsn: str,
) -> None:
    local_repo = store.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/snapshot-local",
            remote_url=None,
            root_path=Path("/tmp/snapshot-local"),
            default_branch="main",
            head_commit="snapshot-local",
        )
    )
    foreign_repo = store.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/snapshot-foreign",
            remote_url=None,
            root_path=Path("/tmp/snapshot-foreign"),
            default_branch="main",
            head_commit="snapshot-foreign",
        )
    )
    rel_path = "shared_snapshot.py"
    local = [
        _chunk(600, rel_path, "retained", "def retained(): pass"),
        _chunk(601, rel_path, "old_token", "def old_token(): pass"),
        _chunk(602, rel_path, "stale", "def stale(): pass"),
    ]
    foreign = _chunk(603, rel_path, "foreign", "def foreign(): pass")
    _replace_snapshot(
        store,
        repo_id=local_repo,
        rel_path=rel_path,
        desired=[chunk.chunk_id for chunk in local],
        writes=[_snapshot_write(chunk, index) for index, chunk in enumerate(local)],
        file_hash="local-v1",
    )
    with psycopg.connect(pg_dsn) as reader:
        assert (
            reader.execute(
                "SELECT COUNT(*) FROM chunks WHERE repo_id = %s;", (local_repo,)
            ).fetchone()[0]
            == 0
        )
    _replace_snapshot(
        store,
        repo_id=foreign_repo,
        rel_path=rel_path,
        desired=[foreign.chunk_id],
        writes=[_snapshot_write(foreign)],
        file_hash="foreign-v1",
    )
    store.commit()

    retained_rowid = int(
        store._raw.execute(
            "SELECT id FROM chunks WHERE chunk_id = %s;", (local[0].chunk_id,)
        ).fetchone()["id"]
    )
    retained_embedding = store._raw.execute(
        "SELECT embedding::text AS embedding FROM chunks WHERE id = %s;",
        (retained_rowid,),
    ).fetchone()["embedding"]
    store.upsert_secondary_embeddings(
        [
            {
                "chunk_id": local[0].chunk_id,
                "content_hash": local[0].content_hash,
                "embedding": _secondary_emb(0),
            },
            {
                "chunk_id": foreign.chunk_id,
                "content_hash": foreign.content_hash,
                "embedding": _secondary_emb(1),
            },
        ],
        "snapshot-secondary:v1",
    )
    store.commit()

    with pytest.raises(StorageError, match="outside repo_id"):
        _replace_snapshot(
            store,
            repo_id=local_repo,
            rel_path=rel_path,
            desired=[foreign.chunk_id],
            writes=[],
        )

    retained = local[0].model_copy(
        update={"symbol": "retained_renamed", "parent_chunk_id": "new-parent"}
    )
    dirty = _chunk(601, rel_path, "replacement_token", "def replacement_token(): pass")
    _replace_snapshot(
        store,
        repo_id=local_repo,
        rel_path=rel_path,
        desired=[retained.chunk_id, dirty.chunk_id],
        writes=[_snapshot_write(dirty, 3)],
        reused=[retained],
        file_hash="local-v2",
        size=222,
        mtime=456.25,
    )
    local_rows = store._raw.execute(
        "SELECT id, chunk_id FROM chunks WHERE repo_id = %s AND rel_path = %s ORDER BY chunk_id;",
        (local_repo, rel_path),
    ).fetchall()
    assert [row["chunk_id"] for row in local_rows] == ["sha256:t600", "sha256:t601"]
    assert int(local_rows[0]["id"]) == retained_rowid
    retained_row = store._raw.execute(
        "SELECT symbol, parent_chunk_id, embedding::text AS embedding FROM chunks WHERE id = %s;",
        (retained_rowid,),
    ).fetchone()
    assert retained_row["symbol"] == "retained_renamed"
    assert retained_row["parent_chunk_id"] == "new-parent"
    assert retained_row["embedding"] == retained_embedding
    assert (
        store._raw.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE repo_id = %s AND rel_path = %s;",
            (foreign_repo, rel_path),
        ).fetchone()["n"]
        == 1
    )
    assert store.count_secondary_embeddings("snapshot-secondary:v1") == 2
    assert [hit.chunk_id for hit in store.search_bm25("replacement token", repo_id=local_repo)] == [
        dirty.chunk_id
    ]
    assert [hit.chunk_id for hit in store.search_bm25("retained renamed", repo_id=local_repo)] == [
        retained.chunk_id
    ]
    file_row = store._raw.execute(
        """SELECT content_hash, size_bytes, mtime, last_chunk_count,
                  last_enricher_id, last_embedder_model
           FROM files WHERE repo_id = %s AND rel_path = %s;""",
        (local_repo, rel_path),
    ).fetchone()
    assert dict(file_row) == {
        "content_hash": "local-v2",
        "size_bytes": 222,
        "mtime": 456.25,
        "last_chunk_count": 2,
        "last_enricher_id": "snapshot-enricher:v1",
        "last_embedder_model": "snapshot-primary:v1",
    }

    store.commit()
    assert store.delete_file_snapshot(repo_id=local_repo, rel_path=rel_path) == 2
    with psycopg.connect(pg_dsn) as reader:
        assert (
            reader.execute(
                "SELECT COUNT(*) FROM chunks WHERE repo_id = %s AND rel_path = %s;",
                (local_repo, rel_path),
            ).fetchone()[0]
            == 2
        )
    assert store.count_secondary_embeddings("snapshot-secondary:v1") == 1
    assert (
        store._raw.execute(
            "SELECT 1 FROM files WHERE repo_id = %s AND rel_path = %s;",
            (local_repo, rel_path),
        ).fetchone()
        is None
    )
    store.commit()

    empty_source = _chunk(604, rel_path, "empty_source", "pass")
    _replace_snapshot(
        store,
        repo_id=local_repo,
        rel_path=rel_path,
        desired=[empty_source.chunk_id],
        writes=[_snapshot_write(empty_source)],
    )
    store.commit()
    _replace_snapshot(
        store,
        repo_id=local_repo,
        rel_path=rel_path,
        desired=[],
        writes=[],
        file_hash="empty-file",
        size=0,
        mtime=999.0,
    )
    assert (
        store._raw.execute(
            "SELECT COUNT(*) AS n FROM chunks WHERE repo_id = %s AND rel_path = %s;",
            (local_repo, rel_path),
        ).fetchone()["n"]
        == 0
    )
    empty_meta = store._raw.execute(
        "SELECT content_hash, size_bytes, mtime, last_chunk_count FROM files "
        "WHERE repo_id = %s AND rel_path = %s;",
        (local_repo, rel_path),
    ).fetchone()
    assert dict(empty_meta) == {
        "content_hash": "empty-file",
        "size_bytes": 0,
        "mtime": 999.0,
        "last_chunk_count": 0,
    }


def test_atomic_file_snapshot_rollback_keeps_postgres_usable(
    store: PostgresStorage,
) -> None:
    repo_id = store.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/snapshot-rollback",
            remote_url=None,
            root_path=Path("/tmp/snapshot-rollback"),
            default_branch="main",
            head_commit="snapshot-rollback",
        )
    )
    rel_path = "rollback_snapshot.py"
    retained = _chunk(700, rel_path, "retained", "def retained(): pass")
    stale = _chunk(701, rel_path, "stale", "def stale(): pass")
    _replace_snapshot(
        store,
        repo_id=repo_id,
        rel_path=rel_path,
        desired=[retained.chunk_id, stale.chunk_id],
        writes=[_snapshot_write(retained), _snapshot_write(stale, 1)],
        file_hash="before",
    )
    store.upsert_secondary_embeddings(
        [
            {
                "chunk_id": retained.chunk_id,
                "content_hash": retained.content_hash,
                "embedding": _secondary_emb(0),
            }
        ],
        "snapshot-secondary:v1",
    )
    store.commit()
    constraint = "snapshot_reject_content_hash"
    store._raw.execute(f"ALTER TABLE files DROP CONSTRAINT IF EXISTS {constraint};")
    store._raw.execute(
        f"ALTER TABLE files ADD CONSTRAINT {constraint} CHECK (content_hash <> 'reject');"
    )
    store.commit()

    try:
        pending = _chunk(702, "unrelated_snapshot.py", "pending", "pass")
        store.upsert_chunk(
            pending,
            _emb(2),
            "snapshot-primary:v1",
            DIM,
            repo_id=repo_id,
        )
        replacement = _chunk(703, rel_path, "replacement", "def replacement(): pass")
        with pytest.raises(psycopg.errors.CheckViolation):
            _replace_snapshot(
                store,
                repo_id=repo_id,
                rel_path=rel_path,
                desired=[retained.chunk_id, replacement.chunk_id],
                writes=[_snapshot_write(replacement, 3)],
                file_hash="reject",
            )

        rows = store._raw.execute(
            "SELECT chunk_id FROM chunks WHERE repo_id = %s AND rel_path = %s ORDER BY chunk_id;",
            (repo_id, rel_path),
        ).fetchall()
        assert [row["chunk_id"] for row in rows] == [retained.chunk_id, stale.chunk_id]
        assert store.chunk_exists(replacement.chunk_id) is False
        assert store.chunk_exists(pending.chunk_id) is True
        assert store.count_secondary_embeddings("snapshot-secondary:v1") == 1
        assert (
            store._raw.execute(
                "SELECT content_hash FROM files WHERE repo_id = %s AND rel_path = %s;",
                (repo_id, rel_path),
            ).fetchone()["content_hash"]
            == "before"
        )
        assert store._raw.execute("SELECT 1 AS n;").fetchone()["n"] == 1
        store.commit()
    finally:
        store._raw.rollback()
        store._raw.execute(f"ALTER TABLE files DROP CONSTRAINT IF EXISTS {constraint};")
        store.commit()


def test_storage_target_is_redacted_dsn(store: PostgresStorage) -> None:
    """get_config surfaces this as pipeline.storage.path — for the postgres
    backend it must be the DSN (password-redacted), never a SQLite file path."""
    target = store.storage_target
    assert target.startswith("postgresql://")
    assert "***" in target  # password redacted
    assert ":stropha@" not in target  # raw password not leaked
    assert not target.endswith(".db")  # not the unused SQLite index path


def test_search_dense_orders_by_similarity(store: PostgresStorage) -> None:
    _seed(store)
    hits = store.search_dense(_emb(0), k=3)
    assert hits, "expected dense hits"
    assert hits[0].symbol == "validate_token"  # exact-match vector
    assert hits[0].score == pytest.approx(1.0, abs=1e-3)
    assert hits == sorted(hits, key=lambda h: -h.score)
    assert hits[0].repo is not None
    assert hits[0].repo.normalized_key == "local:/tmp/demo"
    assert store._raw.info.transaction_status == psycopg.pq.TransactionStatus.IDLE


def test_repo_scoped_dense_search_is_not_starved_by_other_repos(store: PostgresStorage) -> None:
    small = _seed(store)
    big = store.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/big",
            remote_url=None,
            root_path=Path("/tmp/big"),
            default_branch="main",
            head_commit="abc",
        )
    )
    # 300 chunks closer to the query than any chunk of the small repo.
    for i in range(300):
        store.upsert_chunk(
            _chunk(1000 + i, f"big{i}.py", "f", f"big {i}"),
            [1.0, 1.0 + i * 1e-4] + [0.0] * (DIM - 2),
            "demo",
            DIM,
            repo_id=big,
            enricher_id="noop",
        )
    store.commit()
    query = [1.0, 1.0] + [0.0] * (DIM - 2)
    assert len(store.search_dense(query, k=4, repo_id=small)) == 4
    assert len(store.search_dense(query, k=60)) == 60


def test_search_bm25_finds_tokens(store: PostgresStorage) -> None:
    _seed(store)
    hits = store.search_bm25("validate token", k=5)
    assert any(h.symbol == "validate_token" for h in hits)


def test_search_symbol_tokens_camelcase(store: PostgresStorage) -> None:
    _seed(store)
    hits = store.search_symbol_tokens("ConnectionPool", k=5)
    assert hits[0].symbol == "ConnectionPool"
    assert hits[0].score >= 1.0


def test_search_lanes_scope_before_ranking_and_limit(store: PostgresStorage) -> None:
    local_repo = _seed(store)
    foreign_repo = store.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/foreign",
            remote_url=None,
            root_path=Path("/tmp/foreign"),
            default_branch="main",
            head_commit="def",
        )
    )
    foreign = _chunk(99, "foreign.py", "validate_token", "validate token " * 8)
    store.upsert_chunk(
        foreign,
        _emb(0),
        "demo",
        DIM,
        repo_id=foreign_repo,
        enricher_id="noop",
    )
    local = store.get_chunk_by_id("sha256:t0")
    assert local is not None
    store.upsert_secondary_embeddings(
        [
            {
                "chunk_id": "sha256:t0",
                "content_hash": local["content_hash"],
                "embedding": _secondary_emb(1),
            },
            {
                "chunk_id": foreign.chunk_id,
                "content_hash": foreign.content_hash,
                "embedding": _secondary_emb(0),
            },
        ],
        "model2vec:v1",
    )
    store.commit()

    assert store.search_dense(_emb(0), k=1, repo_id=local_repo)[0].repo is not None
    assert (
        store.search_dense(_emb(0), k=1, repo_id=local_repo)[0].repo.normalized_key
        == "local:/tmp/demo"
    )
    assert (
        store.search_bm25("validate token", k=1, repo_id=local_repo)[0].repo.normalized_key
        == "local:/tmp/demo"
    )
    assert (
        store.search_symbol_tokens("validate_token", k=1, repo_id=local_repo)[0].repo.normalized_key
        == "local:/tmp/demo"
    )
    assert (
        store.lookup_by_symbol("validate_token", limit=1, repo_id=local_repo)[0].repo.normalized_key
        == "local:/tmp/demo"
    )
    assert (
        store.search_secondary_embeddings(
            _secondary_emb(0), "model2vec:v1", k=1, repo_id=local_repo
        )[0].repo.normalized_key
        == "local:/tmp/demo"
    )


def test_file_outline_filters_duplicate_path_by_repo(store: PostgresStorage) -> None:
    local_repo = _seed(store)
    foreign_repo = store.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/outline-foreign",
            remote_url=None,
            root_path=Path("/tmp/outline-foreign"),
            default_branch="main",
            head_commit="def",
        )
    )
    store.upsert_chunk(
        _chunk(500, "auth.py", "foreign_auth", "def foreign_auth(): pass"),
        _emb(500),
        "demo",
        DIM,
        repo_id=foreign_repo,
    )
    store.commit()

    scoped = store.file_outline("auth.py", repo_id=local_repo)
    broad = store.file_outline("auth.py")

    assert {entry["symbol"] for entry in scoped} == {
        "validate_token",
        "login_user",
    }
    assert "foreign_auth" in {entry["symbol"] for entry in broad}


def test_graph_fts_augmentation_matches_path_and_repo(store: PostgresStorage) -> None:
    repo_a = _seed(store)
    repo_b = store.register_repo(
        RepoIdentity(
            normalized_key="local:/tmp/foreign",
            remote_url=None,
            root_path=Path("/tmp/foreign"),
            default_branch="main",
            head_commit="def",
        )
    )
    for index, repo_id in ((201, repo_a), (202, repo_b)):
        store.upsert_chunk(
            _chunk(index, "shared.py", f"shared_{index}", "def shared(): pass"),
            _emb(index),
            "demo",
            DIM,
            repo_id=repo_id,
            enricher_id="noop",
        )
    store._conn.execute(
        "INSERT OR REPLACE INTO graph_nodes "
        "(node_id, label, source_file, source_location, repo_id) VALUES (?, ?, ?, ?, ?)",
        ("repo-a-node", "repoaonlygraphterm", "shared.py", "L1", repo_a),
    )
    store.commit()

    store.augment_fts_with_graph()

    assert [
        hit.chunk_id
        for hit in store.search_bm25("repoaonlygraphterm", repo_id=repo_a)
        if hit.rel_path == "shared.py"
    ] == ["sha256:t201"]
    assert store.search_bm25("repoaonlygraphterm", repo_id=repo_b) == []


def test_graph_fts_augmentation_writes_only_what_changed(store: PostgresStorage) -> None:
    repo_id = _seed(store)
    path = store._raw.execute(
        "SELECT rel_path FROM chunks WHERE repo_id = %s LIMIT 1;", (repo_id,)
    ).fetchone()["rel_path"]
    store._conn.execute(
        "INSERT OR REPLACE INTO graph_nodes "
        "(node_id, label, source_file, source_location, repo_id) VALUES (?, ?, ?, ?, ?)",
        ("n", "onlyinthegraph", path, "L1", repo_id),
    )
    store.commit()

    assert store.augment_fts_with_graph({repo_id + 1})["augmented"] == 0
    assert store.search_bm25("onlyinthegraph") == []
    first = store.augment_fts_with_graph({repo_id})
    assert first["augmented"] > 0
    assert store.search_bm25("onlyinthegraph")
    again = store.augment_fts_with_graph({repo_id})
    assert again == {"augmented": 0, "unchanged": first["augmented"], "missing_graph": 0}


def test_graph_reload_writes_only_changed_nodes(store: PostgresStorage, tmp_path: Path) -> None:
    repo_id = _seed(store)
    graph = tmp_path / "graph.json"
    nodes = [
        {"id": "a", "label": "A", "source_file": "a.py", "community": 7, "community_name": "Auth"},
        {"id": "b", "label": "B", "source_file": "b.py", "community": 7, "community_name": "Auth"},
    ]

    def load() -> dict[str, tuple]:
        graph.write_text(json.dumps({"nodes": nodes, "links": []}))
        GraphifyLoader(store, tmp_path, repo_id=repo_id, graph_path=graph).load()
        rows = store._raw.execute(
            "SELECT label, community_id, community_label, xmin::text AS version FROM graph_nodes;"
        ).fetchall()
        return {r["label"]: tuple(r.values())[1:] for r in rows}

    before = load()
    assert before["A"][:2] == (7, "Auth")
    # A fast update has no communities and one renamed node.
    nodes[:] = [{"id": "a", "label": "A", "source_file": "a.py"}, {"id": "b", "label": "B2"}]
    after = load()
    assert after["A"] == before["A"]  # same row version: not rewritten
    assert after["B2"][:2] == (7, "Auth")


def test_graph_fts_augmentation_preserves_null_repo_matching(
    store: PostgresStorage,
) -> None:
    store.upsert_chunk(
        _chunk(203, "legacy.py", "legacy", "def legacy(): pass"),
        _emb(203),
        "demo",
        DIM,
        repo_id=None,
        enricher_id="noop",
    )
    store._conn.execute(
        "INSERT OR REPLACE INTO graph_nodes "
        "(node_id, label, source_file, source_location, repo_id) VALUES (?, ?, ?, ?, ?)",
        ("legacy-node", "legacynullgraphterm", "legacy.py", "L1", None),
    )
    store.commit()

    store.augment_fts_with_graph()

    assert [hit.chunk_id for hit in store.search_bm25("legacynullgraphterm")] == ["sha256:t203"]


def test_reembed_switches_dim_and_keeps_rows(pg_dsn: str) -> None:
    config = PostgresStorageConfig(dsn=pg_dsn)
    st = PostgresStorage(config, embedding_dim=DIM)
    try:
        st.clear()
        _seed(st)
        st.put_enrichment("h0", "noop", "cached text")
        st.commit()
        before = [r["id"] for r in st._raw.execute("SELECT id FROM chunks ORDER BY id;")]
        st.prepare_reembed()
        pending = st.pending_reembed("new:4")
        assert len(pending) == 4

        # Incomplete vectors: the swap must fail and leave the index usable.
        texts = st.load_reembed_texts(pending)
        vectors = {key: [float(i), 1.0, 0.0, 0.0] for i, key in enumerate(texts)}
        first = next(iter(vectors))
        st.stage_reembedded("new:4", {first: vectors[first]})
        assert len(st.pending_reembed("new:4")) == 3
        with pytest.raises(StorageError, match="3 chunks have no new vector"):
            st.apply_reembed(embedder_id="new:4", model="new", dim=4)
        assert PostgresStorage.read_index_dim(config) == DIM
        assert st.search_dense(_emb(0), k=1)[0].symbol == "validate_token"

        st.stage_reembedded("new:4", vectors)
        assert st.apply_reembed(embedder_id="new:4", model="new", dim=4) == 4
        assert PostgresStorage.read_index_dim(config) == 4
        assert [r["id"] for r in st._raw.execute("SELECT id FROM chunks ORDER BY id;")] == before
        assert st.get_enrichment("h0", "noop") == "cached text"
        assert st.get_meta("active_embedder_id") == "new:4"
        assert st.uses_embedder("new:4", "new") is True
        assert st.uses_embedder("other:4", "other") is False
        assert st.chunk_is_fresh("sha256:t0", "h0", "new", "noop") is True
        assert len(st.search_dense([0.0, 1.0, 0.0, 0.0], k=4)) == 4
        st.commit()
    finally:
        # The database is shared by this module: restore its original dim.
        st._raw.rollback()
        dim = st.dim
        st.close()
        if dim != DIM:
            PostgresStorage(config, embedding_dim=DIM, force_rebuild=True).close()


def test_chunk_freshness_drift(store: PostgresStorage) -> None:
    _seed(store)
    assert store.chunk_is_fresh("sha256:t0", "h0", "demo", "noop") is True
    assert store.chunk_is_fresh("sha256:t0", "DIFFERENT", "demo", "noop") is False
    assert store.chunk_is_fresh("sha256:t0", "h0", "OTHER-MODEL", "noop") is False


def test_clear_preserves_repos(store: PostgresStorage) -> None:
    _seed(store)
    store.clear()
    assert store.stats()["chunks"] == 0
    # repo identity survives a rebuild
    assert store.lookup_repo_id("local:/tmp/demo") is not None


def test_project_memory_roundtrip(store: PostgresStorage) -> None:
    repo_id = _seed(store)
    rec = store.remember(repo_id=repo_id, kind="decision", key="k1", value="v1")
    assert rec.id
    got = store.recall(repo_id=repo_id, kind="decision")
    assert got and got[0].value == "v1"
    # upsert preserves created_at, updates value
    store.remember(repo_id=repo_id, kind="decision", key="k1", value="v2")
    again = store.recall(repo_id=repo_id, key="k1")
    assert again[0].value == "v2"
    assert again[0].created_at == rec.created_at
    assert store.forget(repo_id=repo_id, kind="decision", key="k1") is True
    assert store.recall(repo_id=repo_id, key="k1") == []


def test_episodes_and_co_occurrence(store: PostgresStorage) -> None:
    repo_id = _seed(store)
    ep = store.record_episode(
        repo_id=repo_id,
        title="fix fsrs",
        summary="did the thing",
        touched_files=["a.py", "b.py"],
        touched_symbols=["Foo"],
    )
    assert ep.id
    found = store.recall_episodes(repo_id=repo_id, query="FSRS")  # ILIKE
    assert found and found[0].title == "fix fsrs"
    store.record_episode(repo_id=repo_id, title="more", touched_files=["a.py", "c.py"])
    co = store.episode_co_occurrence(repo_id=repo_id, key="a.py")
    assert "b.py" in co["files"] and "c.py" in co["files"]


def test_compute_facets(store: PostgresStorage) -> None:
    _seed(store)
    facets = store.compute_facets()
    assert facets["language"].get("python") == 4
    ids = [h.chunk_id for h in store.search_dense(_emb(0), k=2)]
    scoped = store.compute_facets(ids)
    assert sum(scoped["language"].values()) == len(ids)
    assert store.compute_facets([]) == {"language": {}, "kind": {}, "repo": {}}


def test_cross_session_cache_via_conn_shim(store: PostgresStorage) -> None:
    from stropha.retrieval import cross_session_cache as csc

    repo_id = _seed(store)
    csc.store(
        store,
        repo_id=repo_id,
        query_text="how does auth work",
        query_embedding=_emb(0),
        embedding_model="m",
        embedding_dim=DIM,
        results=[{"chunk_id": "x", "score": 1.0}],
    )
    hits = csc.find_similar(
        store,
        repo_id=repo_id,
        query_embedding=_emb(0),
        embedding_model="m",
        similarity_threshold=0.5,
    )
    assert hits and hits[0].results == [{"chunk_id": "x", "score": 1.0}]
    assert csc.stats(store, repo_id=repo_id)["total_entries"] == 1
    assert csc.prune(store, repo_id=repo_id) == 1


def test_graph_loaders_and_traversal_via_conn_shim(store: PostgresStorage) -> None:
    """Exercise the _conn shim with the graph subsystem's SQLite-dialect SQL.

    Inserts a 2-node 1-edge graph via `INSERT OR REPLACE` (translated to
    ON CONFLICT) and runs the graph.py traversal layer against Postgres.
    """
    from stropha.retrieval.graph import find_callers, graph_loaded, resolve_symbol_to_node

    repo_id = _seed(store)
    conn = store._conn  # the compatibility shim
    conn.execute(
        "INSERT OR REPLACE INTO graph_nodes "
        "(node_id, label, source_file, source_location, repo_id) VALUES (?, ?, ?, ?, ?)",
        ("n1", "auth.validate_token", "auth.py", "2:4", repo_id),
    )
    conn.execute(
        "INSERT OR REPLACE INTO graph_nodes "
        "(node_id, label, source_file, source_location, repo_id) VALUES (?, ?, ?, ?, ?)",
        ("n2", "api.handler", "api.py", "9:4", repo_id),
    )
    conn.execute(
        "INSERT OR REPLACE INTO graph_edges "
        "(source, target, relation, confidence, source_file, source_location, repo_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("n2", "n1", "calls", "EXTRACTED", "api.py", "9:4", repo_id),
    )
    conn.execute(
        "INSERT OR REPLACE INTO graph_meta (key, value) VALUES (?, ?)",
        ("last_loaded_at", "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()

    assert graph_loaded(store) is True
    assert resolve_symbol_to_node(store, "auth.validate_token") == "n1"
    res = find_callers(store, "auth.validate_token")
    assert res["resolved_node"] == "n1"
    assert len(res["edges"]) >= 1  # the n2 -> n1 'calls' edge was traversed

    # graph stats surface through the standard stats() dict
    gstats = store.stats()["graph"]
    assert gstats is not None and gstats["nodes"] == 2 and gstats["edges_total"] == 1


def test_graph_stats_multi_repo_suffixed_meta_keys(store: PostgresStorage) -> None:
    """Regression: ``stats()['graph']`` must surface a populated graph when the
    loader wrote per-repo-suffixed meta keys (multi-repo mode).

    Multi-repo loads write ``last_loaded_at:{repo_id}`` (no bare key). The
    aggregate ``_graph_stats`` previously queried only the bare key, so on a
    real multi-repo index ``get_config`` reported ``graph_traversal_available:
    false`` while the ``find_*`` tools (suffix-aware via
    ``retrieval.graph.graph_loaded``) worked — a false "graph is down" signal.
    """
    repo_id = _seed(store)
    conn = store._conn  # the compatibility shim
    # Keep this regression independent if the fixture's isolation policy changes.
    for tbl in ("graph_meta", "graph_nodes", "graph_edges"):
        store._raw.execute(f"DELETE FROM {tbl};")
    store._raw.commit()
    conn.execute(
        "INSERT OR REPLACE INTO graph_nodes "
        "(node_id, label, source_file, source_location, repo_id) VALUES (?, ?, ?, ?, ?)",
        (f"{repo_id}:n1", "auth.validate_token", "auth.py", "2:4", repo_id),
    )
    # Only a per-repo SUFFIXED meta key — deliberately no bare 'last_loaded_at'.
    conn.execute(
        "INSERT OR REPLACE INTO graph_meta (key, value) VALUES (?, ?)",
        (f"last_loaded_at:{repo_id}", "2026-02-02T00:00:00+00:00"),
    )
    conn.execute(
        "INSERT OR REPLACE INTO graph_meta (key, value) VALUES (?, ?)",
        (f"graph_path:{repo_id}", "/fake/graphify-out/graph.json"),
    )
    conn.commit()

    # Sanity: there is no bare key, only the suffixed one.
    bare = store._raw.execute(
        "SELECT COUNT(*) AS n FROM graph_meta WHERE key = 'last_loaded_at';"
    ).fetchone()["n"]
    assert bare == 0

    gstats = store.stats()["graph"]
    assert gstats is not None, "multi-repo graph must not report as 'no graph'"
    assert gstats["nodes"] == 1
    assert gstats["last_loaded_at"] == "2026-02-02T00:00:00+00:00"
    assert gstats["graph_path"] == "/fake/graphify-out/graph.json"


def test_index_advisory_lock_serializes_writers(pg_dsn: str) -> None:
    """Two concurrent indexers must not both hold the index lock (prevents the
    chunks/files deadlock). The second try-acquire returns False until the
    first releases."""
    a = PostgresStorage(PostgresStorageConfig(dsn=pg_dsn), embedding_dim=DIM)
    b = PostgresStorage(PostgresStorageConfig(dsn=pg_dsn), embedding_dim=DIM)
    try:
        assert a.try_acquire_index_lock() is True
        assert b.try_acquire_index_lock() is False  # a holds it
        a.release_index_lock()
        assert b.try_acquire_index_lock() is True  # now free
        b.release_index_lock()
    finally:
        a.close()
        b.close()


def test_sql_shim_translation() -> None:
    from stropha.adapters.storage.postgres import _translate_sqlite_sql

    assert _translate_sqlite_sql("SELECT * FROM t WHERE a = ?") == "SELECT * FROM t WHERE a = %s"
    assert _translate_sqlite_sql("BEGIN IMMEDIATE") is None
    assert _translate_sqlite_sql("PRAGMA table_info(x)") is None
    isnot = _translate_sqlite_sql("SELECT 1 FROM n WHERE embedding_model IS NOT ?")
    assert isnot is not None and "IS DISTINCT FROM %s" in isnot
    meta = _translate_sqlite_sql("INSERT OR REPLACE INTO graph_meta (key, value) VALUES (?, ?)")
    assert meta is not None and "ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value" in meta
    nodes = _translate_sqlite_sql(
        "INSERT OR REPLACE INTO graph_nodes (node_id, label) VALUES (?, ?)"
    )
    assert nodes is not None and "ON CONFLICT (node_id) DO UPDATE SET label=EXCLUDED.label" in nodes


def test_reads_not_blocked_by_open_write_txn(pg_dsn: str) -> None:
    """The whole point: an open write transaction must not block readers.

    On SQLite this is exactly the scenario that raises 'database is locked';
    Postgres MVCC lets the reader proceed and hides the uncommitted row.
    """
    writer = PostgresStorage(PostgresStorageConfig(dsn=pg_dsn), embedding_dim=DIM)
    reader = PostgresStorage(PostgresStorageConfig(dsn=pg_dsn), embedding_dim=DIM)
    try:
        writer.clear()
        repo_id = _seed(writer)  # commits 4 chunks

        # Writer opens a transaction and inserts WITHOUT committing.
        writer.upsert_chunk(
            _chunk(99, "pending.py", "pending_symbol", "def pending(): ..."),
            _emb(99),
            "demo",
            DIM,
            repo_id=repo_id,
            enricher_id="noop",
        )

        # Reader (separate connection) is not blocked and does not see the
        # uncommitted row.
        hits = reader.search_dense(_emb(0), k=10)
        assert hits, "reader should return committed data while writer txn is open"
        assert all(h.chunk_id != "sha256:t99" for h in hits)
        assert reader.chunk_exists("sha256:t99") is False

        # After commit the row becomes visible to a fresh read.
        writer.commit()
        assert reader.chunk_exists("sha256:t99") is True
    finally:
        writer.close()
        reader.close()
