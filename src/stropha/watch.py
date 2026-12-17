"""Persist saved working-tree changes through native filesystem notifications.

The post-commit hook covers committed state. This watcher covers uncommitted
saves without repeatedly walking and hashing the repository while idle.
"""

from __future__ import annotations

import contextlib
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from watchfiles import Change, watch

from .config import get_config
from .errors import FullReconcileRequiredError, PipelineError, StrophaError
from .logging import get_logger
from .pipeline import BuiltStages, Pipeline, PipelineStats, build_stages, load_pipeline_config
from .pipeline.builder import build_enricher, build_storage
from .stages.storage import StorageStage

log = get_logger(__name__)

_DEFAULT_INTERVAL_S = 1.0
_DEFAULT_DEBOUNCE_S = 2.0
_DEFAULT_RECONCILE_INTERVAL_S = 300.0
_MIN_SECONDARY_RECONCILE_SLOT_S = 60.0
_RETRY_INITIAL_S = 1.0
_RETRY_MAX_S = 30.0
_STARTUP_TIMEOUT_S = 5.0
_ADMISSION_RULE_FILES = frozenset({".gitignore", ".strophaignore", ".ragignore"})
_GIT_ADMISSION_PATHS = frozenset({("config",), ("index",), ("info", "exclude")})

FileChange = tuple[Change, str]
WatchFn = Callable[..., Iterator[set[FileChange]]]


@dataclass
class _PendingRefresh:
    """Coalesced native events plus bounded retry state."""

    changed: set[str] = field(default_factory=set)
    deleted: set[str] = field(default_factory=set)
    full_reconcile: bool = False
    retry_at: float | None = None
    failures: int = 0
    next_retry_s: float = field(default=_RETRY_INITIAL_S, repr=False)

    @property
    def has_work(self) -> bool:
        return self.full_reconcile or bool(self.changed or self.deleted)

    def merge(
        self,
        changed: Iterable[str],
        deleted: Iterable[str],
        *,
        full_reconcile: bool = False,
    ) -> None:
        if full_reconcile:
            self.full_reconcile = True
            self.changed.clear()
            self.deleted.clear()
            return
        if self.full_reconcile:
            return
        changed_set = set(changed)
        deleted_set = set(deleted)
        self.deleted.difference_update(changed_set)
        self.changed.update(changed_set)
        self.changed.difference_update(deleted_set)
        self.deleted.update(deleted_set)

    def is_ready(self, *, now: float) -> bool:
        return self.has_work and (self.retry_at is None or now >= self.retry_at)

    def mark_succeeded(self) -> None:
        self.changed.clear()
        self.deleted.clear()
        self.full_reconcile = False
        self.retry_at = None
        self.failures = 0
        self.next_retry_s = _RETRY_INITIAL_S

    def mark_failed(self, *, now: float) -> float:
        delay = self.next_retry_s
        self.retry_at = now + delay
        self.failures += 1
        self.next_retry_s = min(delay * 2, _RETRY_MAX_S)
        return delay


def _classify_changes(repo: Path, changes: Iterable[FileChange]) -> tuple[set[str], set[str], bool]:
    """Resolve event actions against final filesystem state."""
    changed: set[str] = set()
    deleted: set[str] = set()
    full_reconcile = False
    root = repo.expanduser().resolve()

    touched: set[str] = set()
    for _change, raw_path in changes:
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        try:
            relative = path.absolute().relative_to(root)
        except ValueError:
            continue
        if ".git" in relative.parts:
            if _is_git_admission_path(relative):
                full_reconcile = True
            continue
        rel_path = relative.as_posix()
        if rel_path in ("", "."):
            full_reconcile = True
            continue
        touched.add(rel_path)

    for rel_path in touched:
        path = root / rel_path
        if Path(rel_path).name in _ADMISSION_RULE_FILES or path.is_dir():
            full_reconcile = True
        elif path.is_file():
            changed.add(rel_path)
        else:
            deleted.add(rel_path)

    if full_reconcile:
        return set(), set(), True
    return changed, deleted, False


def _is_git_admission_path(relative: Path) -> bool:
    """Return whether Git metadata can change configured walker admission."""
    for index, part in enumerate(relative.parts):
        if part != ".git":
            continue
        remainder = relative.parts[index + 1 :]
        if not remainder or remainder in _GIT_ADMISSION_PATHS:
            return True
    return False


def _watch_filter(repo: Path) -> Callable[[Change, str], bool]:
    """Keep source and Git-admission events while discarding other Git internals."""
    root = repo.expanduser().resolve()

    def include(_change: Change, raw_path: str) -> bool:
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        try:
            relative = path.absolute().relative_to(root)
        except ValueError:
            return False
        return ".git" not in relative.parts or _is_git_admission_path(relative)

    return include


def _roots_by_depth(roots: Sequence[Path]) -> tuple[Path, ...]:
    """Order resolved roots deepest-first so nested checkouts match the innermost root."""
    return tuple(sorted(roots, key=lambda p: len(p.parts), reverse=True))


def _match_root(raw_path: str, roots_by_depth: Sequence[Path]) -> Path | None:
    """Return the deepest root containing ``raw_path``, or ``None`` if outside all roots."""
    if not roots_by_depth:
        return None
    path = Path(raw_path)
    if not path.is_absolute():
        if len(roots_by_depth) == 1:
            return roots_by_depth[0]
        for root in roots_by_depth:
            if (root / path).exists():
                return root
        return None
    abs_path = path.absolute()
    for root in roots_by_depth:
        try:
            abs_path.relative_to(root)
            return root
        except ValueError:
            continue
    return None


def _multi_watch_filter(roots: Sequence[Path]) -> Callable[[Change, str], bool]:
    """Filter events across multiple roots using one shared native watcher."""
    ordered = _roots_by_depth(roots)

    def include(_change: Change, raw_path: str) -> bool:
        owner = _match_root(raw_path, ordered)
        if owner is None:
            return False
        path = Path(raw_path)
        if not path.is_absolute():
            path = owner / path
        try:
            relative = path.absolute().relative_to(owner)
        except ValueError:
            return False
        return ".git" not in relative.parts or _is_git_admission_path(relative)

    return include


def _rotation_slot_s(reconcile_interval_s: float, root_count: int) -> float:
    """Return spacing between rotated safety-net reconciles for secondary roots."""
    if root_count <= 0:
        return reconcile_interval_s
    min_slot = min(_MIN_SECONDARY_RECONCILE_SLOT_S, reconcile_interval_s)
    return max(reconcile_interval_s / root_count, min_slot)


@dataclass
class _QueuedRepoState:
    """Per-repository coalesced work and debounce state in :class:`_RefreshQueue`."""

    pending: _PendingRefresh = field(default_factory=_PendingRefresh)
    settle_at: float | None = None


class _RefreshQueue:
    """Thread-safe deduplicated FIFO work queue feeding the single indexer worker.

    Observers push coalesced change sets without holding database connections
    or blocking on indexing. The worker pops one ready repository at a time in
    fair round-robin order so writes never overlap and one failing repository
    cannot starve healthy ones.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._tasks: dict[Path, _QueuedRepoState] = {}
        self._order: deque[Path] = deque()
        self._in_flight: Path | None = None

    def enqueue(
        self,
        repo: Path,
        changed: Iterable[str],
        deleted: Iterable[str],
        *,
        full_reconcile: bool = False,
        settle_at: float | None = None,
    ) -> None:
        with self._cond:
            state = self._tasks.setdefault(repo, _QueuedRepoState())
            state.pending.merge(changed, deleted, full_reconcile=full_reconcile)
            state.settle_at = settle_at
            if state.pending.has_work and repo != self._in_flight and repo not in self._order:
                self._order.append(repo)
            self._cond.notify()

    def pop_ready(
        self,
        *,
        now_fn: Callable[[], float],
        stop_event: threading.Event,
    ) -> tuple[Path, set[str], set[str], bool] | None:
        with self._cond:
            while not stop_event.is_set():
                now = now_fn()
                earliest_wake: float | None = None
                for repo in list(self._order):
                    state = self._tasks.get(repo)
                    if state is None or not state.pending.has_work:
                        self._order.remove(repo)
                        continue
                    wait_until: float | None = None
                    if state.settle_at is not None and now < state.settle_at:
                        wait_until = state.settle_at
                    if state.pending.retry_at is not None and now < state.pending.retry_at:
                        wait_until = (
                            state.pending.retry_at
                            if wait_until is None
                            else max(wait_until, state.pending.retry_at)
                        )
                    if wait_until is None:
                        self._order.remove(repo)
                        changed = set(state.pending.changed)
                        deleted = set(state.pending.deleted)
                        full_reconcile = state.pending.full_reconcile
                        state.pending.changed.clear()
                        state.pending.deleted.clear()
                        state.pending.full_reconcile = False
                        state.settle_at = None
                        self._in_flight = repo
                        return repo, changed, deleted, full_reconcile
                    if earliest_wake is None or wait_until < earliest_wake:
                        earliest_wake = wait_until

                if earliest_wake is None:
                    self._cond.wait()
                else:
                    delay = max(0.001, earliest_wake - now_fn())
                    self._cond.wait(timeout=delay)
            return None

    def mark_succeeded(self, repo: Path) -> None:
        with self._cond:
            if self._in_flight == repo:
                self._in_flight = None
            state = self._tasks.get(repo)
            if state is not None:
                state.pending.retry_at = None
                state.pending.failures = 0
                state.pending.next_retry_s = _RETRY_INITIAL_S
                if state.pending.has_work and repo not in self._order:
                    self._order.append(repo)
                elif not state.pending.has_work:
                    self._tasks.pop(repo, None)
            self._cond.notify()

    def mark_failed(
        self,
        repo: Path,
        changed: set[str],
        deleted: set[str],
        *,
        full_reconcile: bool,
        now: float,
    ) -> tuple[int, float]:
        with self._cond:
            if self._in_flight == repo:
                self._in_flight = None
            state = self._tasks.setdefault(repo, _QueuedRepoState())
            state.pending.merge(changed, deleted, full_reconcile=full_reconcile)
            delay = state.pending.mark_failed(now=now)
            failures = state.pending.failures
            if repo not in self._order:
                self._order.append(repo)
            self._cond.notify()
            return failures, delay

    def wake(self) -> None:
        with self._cond:
            self._cond.notify_all()


def _format_changes(changed: Iterable[str], deleted: Iterable[str]) -> str:
    changed_list = sorted(changed)
    deleted_list = sorted(deleted)
    parts: list[str] = []
    if changed_list:
        examples = ", ".join(changed_list[:5])
        more = f" (+{len(changed_list) - 5} more)" if len(changed_list) > 5 else ""
        parts.append(f"{len(changed_list)} changed: {examples}{more}")
    if deleted_list:
        parts.append(f"{len(deleted_list)} removed")
    return " · ".join(parts) if parts else "full reconcile"


def _run_watch_loop(
    repo: Path,
    *,
    interval_s: float,
    debounce_s: float,
    full_refresh: bool,
    stop_event: threading.Event,
    refresh: Callable[..., None],
    once: bool = False,
    watch_fn: WatchFn | None = None,
    now_fn: Callable[[], float] = time.monotonic,
    reconcile_interval_s: float = _DEFAULT_RECONCILE_INTERVAL_S,
    on_ready: Callable[[], None] | None = None,
    log_refresh: bool = True,
) -> None:
    """Consume native event batches, periodically reconcile, and retry failures."""
    watch_fn = watch if watch_fn is None else watch_fn
    interval_ms = max(1, int(interval_s * 1000))
    debounce_ms = max(1, int(debounce_s * 1000))
    # Keep backend batches responsive and apply the user-facing quiet period below.
    batch_window_ms = min(debounce_ms, 50)
    timeout_ms = max(50, min(interval_ms, debounce_ms, 1000))
    event_batches = iter(
        watch_fn(
            repo,
            watch_filter=_watch_filter(repo),
            debounce=batch_window_ms,
            step=batch_window_ms,
            stop_event=stop_event,
            rust_timeout=timeout_ms,
            yield_on_timeout=True,
            raise_interrupt=False,
            force_polling=None,
        )
    )

    first_batch = next(event_batches)
    if on_ready is not None:
        on_ready()

    pending = _PendingRefresh(full_reconcile=True)
    settle_at: float | None = None
    changed, deleted, requires_full = _classify_changes(repo, first_batch)
    pending.merge(changed, deleted, full_reconcile=requires_full)
    last_reconcile = now_fn()

    def apply_pending(now: float) -> bool:
        nonlocal last_reconcile, settle_at
        if settle_at is not None and now < settle_at:
            return False
        if not pending.is_ready(now=now):
            return False
        settle_at = None
        requested_full = pending.full_reconcile or full_refresh
        if log_refresh:
            log.info(
                "watch.refresh_start",
                summary=_format_changes(pending.changed, pending.deleted),
                full_reconcile=requested_full,
            )
        try:
            refresh(
                set(pending.changed),
                set(pending.deleted),
                full_reconcile=requested_full,
            )
        except Exception as exc:
            retry_in_s = pending.mark_failed(now=now_fn())
            log.warning(
                "watch.refresh_failed",
                error=str(exc),
                failures=pending.failures,
                retry_in_s=retry_in_s,
            )
            return False
        if requested_full:
            last_reconcile = now_fn()
        pending.mark_succeeded()
        if log_refresh:
            log.info("watch.refresh_done")
        return True

    initial_succeeded = apply_pending(now_fn())
    if once and initial_succeeded:
        return

    for batch in event_batches:
        if stop_event.is_set():
            break
        now = now_fn()
        changed, deleted, requires_full = _classify_changes(repo, batch)
        if changed or deleted or requires_full:
            pending.merge(changed, deleted, full_reconcile=requires_full)
            settle_at = now + max(0.0, debounce_s)
            log.info(
                "watch.changes_seen",
                summary=_format_changes(changed, deleted),
            )
        if now - last_reconcile >= reconcile_interval_s:
            pending.merge(set(), set(), full_reconcile=True)
            settle_at = None
        succeeded = apply_pending(now)
        if once and succeeded:
            return


def _run_resilient_watch_loop(
    repo: Path,
    *,
    interval_s: float,
    debounce_s: float,
    full_refresh: bool,
    stop_event: threading.Event,
    refresh: Callable[..., None],
    once: bool = False,
    watch_fn: WatchFn | None = None,
    now_fn: Callable[[], float] = time.monotonic,
    reconcile_interval_s: float = _DEFAULT_RECONCILE_INTERVAL_S,
    on_ready: Callable[[], None] | None = None,
    log_refresh: bool = True,
) -> None:
    """Restart an initialized native backend with bounded backoff."""
    ready = False
    backend_retry_s = _RETRY_INITIAL_S

    def mark_ready() -> None:
        nonlocal ready
        ready = True
        if on_ready is not None:
            on_ready()

    while not stop_event.is_set():
        try:
            _run_watch_loop(
                repo,
                interval_s=interval_s,
                debounce_s=debounce_s,
                full_refresh=full_refresh,
                stop_event=stop_event,
                refresh=refresh,
                once=once,
                watch_fn=watch_fn,
                now_fn=now_fn,
                reconcile_interval_s=reconcile_interval_s,
                on_ready=mark_ready,
                log_refresh=log_refresh,
            )
            if once or stop_event.is_set():
                return
            raise StrophaError("Native watcher stopped unexpectedly")
        except Exception as exc:
            if not ready:
                raise
            if stop_event.is_set():
                return
            log.warning(
                "watch.backend_failed",
                error=str(exc),
                retry_in_s=backend_retry_s,
            )
            if stop_event.wait(backend_retry_s):
                return
            backend_retry_s = min(backend_retry_s * 2, _RETRY_MAX_S)


def _pipeline_from_stages(
    repo: Path,
    built: BuiltStages,
    *,
    storage: StorageStage | None = None,
    enricher: Any = None,
    graphify: bool,
    enricher_concurrency: int,
    enricher_batch_size: int,
) -> Pipeline:
    return Pipeline(
        storage=storage or built.storage,
        embedder=built.embedder,
        secondary_embedder=built.secondary_embedder,
        enricher=enricher or built.enricher,
        walker=built.walker,
        chunker=built.chunker,
        repos=[repo],
        enricher_concurrency=enricher_concurrency,
        enricher_batch_size=enricher_batch_size,
        graphify=graphify,
    )


def _refresh_pipeline(
    pipeline: Pipeline,
    repo: Path,
    changed: set[str],
    deleted: set[str],
    *,
    full_reconcile: bool,
) -> None:
    if full_reconcile:
        stats = pipeline.run(mode="reconcile")
    else:
        try:
            stats = pipeline.refresh_paths(
                repo=repo,
                changed_or_added=changed,
                deleted=deleted,
            )
        except FullReconcileRequiredError as exc:
            log.info("watch.reconcile_required", reason=str(exc))
            stats = pipeline.run(mode="reconcile")
    _log_refresh_stats(stats, repo=repo)


def _log_refresh_stats(stats: PipelineStats, *, repo: Path | None = None) -> None:
    has_activity = bool(
        stats.files_evicted
        or stats.chunks_seen
        or stats.chunks_embedded
        or stats.chunks_skipped_fresh
        or stats.chunks_enriched_failed
    )
    log_fn = log.info if has_activity else log.debug
    extra = {"repo": str(repo)} if repo is not None else {}
    log_fn(
        "watch.refresh_summary",
        files=stats.files_visited,
        evicted=stats.files_evicted,
        chunks=stats.chunks_seen,
        embedded=stats.chunks_embedded,
        reused=stats.chunks_skipped_fresh,
        failed=stats.chunks_enriched_failed,
        **extra,
    )
    if stats.chunks_enriched_failed:
        raise PipelineError(
            f"Re-index incomplete: {stats.chunks_enriched_failed} chunks failed enrichment"
        )


def watch_repo(
    repo: Path,
    *,
    interval_s: float = _DEFAULT_INTERVAL_S,
    debounce_s: float = _DEFAULT_DEBOUNCE_S,
    full_refresh: bool = False,
    once: bool = False,
) -> None:
    """Watch ``repo`` and persist debounced saved-file changes."""
    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise StrophaError(f"Not a directory: {repo}")
    log.info(
        "watch.start",
        repo=str(repo),
        interval_s=interval_s,
        debounce_s=debounce_s,
        full_refresh=full_refresh,
        backend="watchfiles",
    )

    stop_event = threading.Event()

    def _on_signal(_sig: int, _frame: object) -> None:
        stop_event.set()
        log.info("watch.stop_requested")

    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
    except (ValueError, OSError):
        pass

    built = build_stages(load_pipeline_config())
    inference = get_config().inference
    pipeline = _pipeline_from_stages(
        repo,
        built,
        graphify=full_refresh,
        enricher_concurrency=inference.enricher_concurrency,
        enricher_batch_size=inference.effective_batch_size(),
    )
    try:
        _run_resilient_watch_loop(
            repo,
            interval_s=interval_s,
            debounce_s=debounce_s,
            full_refresh=full_refresh,
            stop_event=stop_event,
            refresh=lambda changed, deleted, *, full_reconcile: _refresh_pipeline(
                pipeline,
                repo,
                changed,
                deleted,
                full_reconcile=full_reconcile,
            ),
            once=once,
        )
    finally:
        with contextlib.suppress(Exception):
            built.storage.close()


def _reindex(repo: Path, *, full_refresh: bool) -> None:
    """Run one independently-owned reconcile pass against ``repo``."""
    built = build_stages(load_pipeline_config())
    inference = get_config().inference
    try:
        pipeline = _pipeline_from_stages(
            repo,
            built,
            graphify=full_refresh,
            enricher_concurrency=inference.enricher_concurrency,
            enricher_batch_size=inference.effective_batch_size(),
        )
        _log_refresh_stats(pipeline.run(mode="reconcile"))
    finally:
        if built.storage is not None:
            with contextlib.suppress(Exception):
                built.storage.close()


def _open_multi_watch(
    roots: Sequence[Path],
    *,
    watch_fn: WatchFn,
    batch_window_ms: int,
    timeout_ms: int,
    stop_event: threading.Event,
) -> tuple[tuple[Path, ...], Iterator[set[FileChange]] | None, set[FileChange]]:
    """Open one native watcher over all healthy secondary roots, dropping broken ones."""
    candidates = tuple(
        r for r in roots if r.is_dir() and os.access(r, os.R_OK | os.X_OK)
    )
    for unreadable in roots:
        if unreadable not in candidates:
            log.warning(
                "watch.additional_root_failed",
                repo=str(unreadable),
                error="directory is missing or unreadable",
            )
    if not candidates:
        return (), None, set()

    def _start(target_roots: Sequence[Path]) -> tuple[Iterator[set[FileChange]], set[FileChange]]:
        batches = iter(
            watch_fn(
                *target_roots,
                watch_filter=_multi_watch_filter(target_roots),
                debounce=batch_window_ms,
                step=batch_window_ms,
                stop_event=stop_event,
                rust_timeout=timeout_ms,
                yield_on_timeout=True,
                raise_interrupt=False,
                force_polling=None,
            )
        )
        return batches, next(batches)

    try:
        batches, first = _start(candidates)
        return candidates, batches, first
    except Exception as exc:
        if len(candidates) == 1:
            log.warning(
                "watch.additional_root_failed",
                repo=str(candidates[0]),
                error=str(exc),
            )
            return (), None, set()

    # Isolate which secondary root(s) caused initialization to fail so healthy
    # repositories continue being observed without breaking the daemon.
    healthy: list[Path] = []
    for candidate in candidates:
        if stop_event.is_set():
            return (), None, set()
        probe_stop = threading.Event()
        probe_batches: Iterator[set[FileChange]] | None = None
        try:
            probe_batches = iter(
                watch_fn(
                    candidate,
                    watch_filter=_watch_filter(candidate),
                    debounce=batch_window_ms,
                    step=batch_window_ms,
                    stop_event=probe_stop,
                    rust_timeout=timeout_ms,
                    yield_on_timeout=True,
                    raise_interrupt=False,
                    force_polling=None,
                )
            )
            next(probe_batches)
        except Exception as probe_exc:
            log.warning(
                "watch.additional_root_failed",
                repo=str(candidate),
                error=str(probe_exc),
            )
        else:
            healthy.append(candidate)
        finally:
            probe_stop.set()
            close_fn = getattr(probe_batches, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    if not healthy:
        return (), None, set()
    healthy_tuple = tuple(healthy)
    batches, first = _start(healthy_tuple)
    return healthy_tuple, batches, first


@dataclass
class WatchController:
    """Coordinate lightweight native observers, a shared queue, and one indexer worker.

    Observers hold zero database connections and never block on indexing. All
    secondary repositories share one multiplexed native observer plus staggered
    round-robin reconciliation, feeding a deduplicated FIFO queue drained
    strictly sequentially by a single indexer thread that owns one long-lived
    writer storage handle.
    """

    repo: Path
    additional_repos: tuple[Path, ...] = ()
    """Extra roots watched alongside ``repo`` (WIN-361 multi-repo watching).

    All additional roots share one multiplexed observer thread that pushes
    debounced path updates and staggered safety-net reconciles onto the same
    queue drained by the single indexer worker. Storage is built once inside
    the worker thread, keeping connection and thread counts O(1) regardless of
    how many repositories are indexed — and keeping SQLite handles inside the
    single thread that ever touches them.
    """
    interval_s: float = _DEFAULT_INTERVAL_S
    debounce_s: float = _DEFAULT_DEBOUNCE_S
    full_refresh: bool = False
    stages: BuiltStages | None = None
    enricher_concurrency: int = 1
    enricher_batch_size: int = 1
    reconcile_interval_s: float = _DEFAULT_RECONCILE_INTERVAL_S

    _stop_event: threading.Event = field(default_factory=threading.Event)
    _worker_ready_event: threading.Event = field(default_factory=threading.Event)
    _primary_ready_event: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = field(default=None, init=False)
    _primary_observer: threading.Thread | None = field(default=None, init=False)
    _secondary_observer: threading.Thread | None = field(default=None, init=False)
    _queue: _RefreshQueue = field(default_factory=_RefreshQueue, init=False)
    _startup_error: BaseException | None = field(default=None, init=False)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            log.warning("watch.already_running")
            return
        primary = self.repo.expanduser().resolve()
        if not primary.is_dir():
            raise StrophaError(f"Native watcher failed to start: Not a directory: {primary}")

        self._stop_event.clear()
        self._worker_ready_event.clear()
        self._primary_ready_event.clear()
        self._startup_error = None
        self._queue = _RefreshQueue()

        self._thread = threading.Thread(
            target=self._run_indexer,
            name="stropha-indexer",
            daemon=True,
        )
        self._thread.start()
        if not self._worker_ready_event.wait(_STARTUP_TIMEOUT_S):
            self.stop(timeout=2.0)
            raise StrophaError(
                f"Native watcher did not become ready within {_STARTUP_TIMEOUT_S:g} seconds"
            )
        if self._startup_error is not None:
            err = self._startup_error
            self.stop(timeout=2.0)
            raise StrophaError(f"Native watcher failed to start: {err}")

        self._primary_observer = threading.Thread(
            target=self._run_primary_observer,
            args=(primary,),
            name="stropha-watch",
            daemon=True,
        )
        self._primary_observer.start()
        if not self._primary_ready_event.wait(_STARTUP_TIMEOUT_S):
            self.stop(timeout=2.0)
            raise StrophaError(
                f"Native watcher did not become ready within {_STARTUP_TIMEOUT_S:g} seconds"
            )
        if self._startup_error is not None:
            err = self._startup_error
            self.stop(timeout=2.0)
            raise StrophaError(f"Native watcher failed to start: {err}")

        log.info(
            "watch.thread_started",
            repo=str(self.repo),
            interval_s=self.interval_s,
            debounce_s=self.debounce_s,
            backend="watchfiles",
        )

        # Secondary roots share one multiplexed observer thread and never gate
        # startup: an unreadable checkout cannot stop the daemon serving the
        # primary repository.
        extra_roots = self._resolved_additional_repos()
        self._secondary_observer = None
        if extra_roots:
            self._secondary_observer = threading.Thread(
                target=self._run_secondary_observer,
                args=(tuple(extra_roots),),
                name="stropha-watch:additional",
                daemon=True,
            )
            self._secondary_observer.start()
            log.info(
                "watch.additional_roots_started",
                count=len(extra_roots),
                observers=1,
            )

    def _resolved_additional_repos(self) -> list[Path]:
        """Extra roots that exist and are not the primary, de-duplicated."""
        primary = self.repo.expanduser().resolve()
        seen = {primary}
        roots: list[Path] = []
        for candidate in self.additional_repos:
            try:
                resolved = Path(candidate).expanduser().resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if resolved in seen or not resolved.is_dir():
                continue
            seen.add(resolved)
            roots.append(resolved)
        return roots

    def stop(self, timeout: float | None = None) -> None:
        threads = [
            t
            for t in (self._primary_observer, self._secondary_observer, self._thread)
            if t is not None
        ]
        if not any(thread.is_alive() for thread in threads):
            return
        log.info("watch.thread_stopping")
        self._stop_event.set()
        self._queue.wake()
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        for thread in threads:
            if deadline is None:
                thread.join()
            else:
                remaining = max(0.0, deadline - time.monotonic())
                thread.join(timeout=remaining)
        if any(thread.is_alive() for thread in threads):
            log.warning("watch.thread_did_not_stop", timeout=timeout)
        else:
            log.info("watch.thread_stopped")

    def _run_indexer(self) -> None:
        """Single sequential writer thread draining the shared refresh queue."""
        writer_storage: StorageStage | None = None
        writer_enricher: Any = None
        try:
            if self.stages is not None:
                writer_storage = build_storage(
                    self.stages.resolved,
                    embedding_dim=self.stages.embedder.dim,
                )
                writer_enricher = self.stages.enricher
                if getattr(writer_enricher, "_storage", None) is not None:
                    writer_enricher = build_enricher(
                        self.stages.resolved,
                        storage=writer_storage,
                    )
        except BaseException as exc:
            self._startup_error = exc
            self._worker_ready_event.set()
            if writer_storage is not None:
                with contextlib.suppress(Exception):
                    writer_storage.close()
            return

        self._worker_ready_event.set()
        try:
            while not self._stop_event.is_set():
                item = self._queue.pop_ready(
                    now_fn=time.monotonic,
                    stop_event=self._stop_event,
                )
                if item is None:
                    break
                repo, changed, deleted, full_reconcile = item
                requested_full = full_reconcile or self.full_refresh
                has_explicit = bool(changed or deleted)
                start_log = log.info if has_explicit else log.debug
                start_log(
                    "watch.refresh_start",
                    repo=str(repo),
                    summary=_format_changes(changed, deleted),
                    full_reconcile=requested_full,
                )
                try:
                    if self.stages is None:
                        _reindex(repo, full_refresh=self.full_refresh)
                    else:
                        assert writer_storage is not None
                        ensure_connected = getattr(writer_storage, "ensure_connected", None)
                        if callable(ensure_connected):
                            ensure_connected()
                        pipeline = _pipeline_from_stages(
                            repo,
                            self.stages,
                            storage=writer_storage,
                            enricher=writer_enricher,
                            graphify=self.full_refresh,
                            enricher_concurrency=self.enricher_concurrency,
                            enricher_batch_size=self.enricher_batch_size,
                        )
                        _refresh_pipeline(
                            pipeline,
                            repo,
                            changed,
                            deleted,
                            full_reconcile=requested_full,
                        )
                except Exception as exc:
                    failures, retry_in_s = self._queue.mark_failed(
                        repo,
                        changed,
                        deleted,
                        full_reconcile=requested_full,
                        now=time.monotonic(),
                    )
                    log.warning(
                        "watch.refresh_failed",
                        repo=str(repo),
                        error=str(exc),
                        failures=failures,
                        retry_in_s=retry_in_s,
                    )
                else:
                    self._queue.mark_succeeded(repo)
                    done_log = log.info if has_explicit else log.debug
                    done_log("watch.refresh_done", repo=str(repo))
        except BaseException as exc:
            if not self._stop_event.is_set():
                log.error("watch.indexer_failed", error=str(exc))
        finally:
            if writer_storage is not None:
                with contextlib.suppress(Exception):
                    writer_storage.close()

    def _run_primary_observer(self, primary: Path) -> None:
        """Observe the primary repository and push work to the shared queue."""
        ready = False

        def enqueue_primary(
            changed: set[str],
            deleted: set[str],
            *,
            full_reconcile: bool,
        ) -> None:
            self._queue.enqueue(
                primary,
                changed,
                deleted,
                full_reconcile=full_reconcile,
                settle_at=None,
            )

        def mark_ready() -> None:
            nonlocal ready
            ready = True
            self._primary_ready_event.set()

        try:
            _run_resilient_watch_loop(
                primary,
                interval_s=self.interval_s,
                debounce_s=self.debounce_s,
                full_refresh=self.full_refresh,
                stop_event=self._stop_event,
                refresh=enqueue_primary,
                reconcile_interval_s=self.reconcile_interval_s,
                on_ready=mark_ready,
                log_refresh=False,
            )
        except BaseException as exc:
            if not ready:
                self._startup_error = exc
                self._primary_ready_event.set()
            elif not self._stop_event.is_set():
                log.error("watch.thread_failed", error=str(exc))

    def _run_secondary_observer(self, roots: tuple[Path, ...]) -> None:
        """Observe all secondary roots via one watcher plus round-robin rotation."""
        interval_ms = max(1, int(self.interval_s * 1000))
        debounce_ms = max(1, int(self.debounce_s * 1000))
        batch_window_ms = min(debounce_ms, 50)
        timeout_ms = max(50, min(interval_ms, debounce_ms, 1000))
        backend_retry_s = _RETRY_INITIAL_S
        rotation_idx = 0

        def enqueue_batch(
            batch: set[FileChange],
            roots_by_depth: Sequence[Path],
            now: float,
        ) -> None:
            if not batch:
                return
            grouped: dict[Path, list[FileChange]] = {}
            for change, raw_path in batch:
                owner = _match_root(raw_path, roots_by_depth)
                if owner is not None:
                    grouped.setdefault(owner, []).append((change, raw_path))
            for owner, events in grouped.items():
                changed, deleted, requires_full = _classify_changes(owner, events)
                if not (changed or deleted or requires_full):
                    continue
                settle_at = now + max(0.0, self.debounce_s)
                log.info(
                    "watch.changes_seen",
                    repo=str(owner),
                    summary=_format_changes(changed, deleted),
                )
                self._queue.enqueue(
                    owner,
                    changed,
                    deleted,
                    full_reconcile=requires_full,
                    settle_at=settle_at,
                )

        while not self._stop_event.is_set():
            try:
                active_roots, event_batches, first_batch = _open_multi_watch(
                    roots,
                    watch_fn=watch,
                    batch_window_ms=batch_window_ms,
                    timeout_ms=timeout_ms,
                    stop_event=self._stop_event,
                )
                if not active_roots or event_batches is None:
                    return
                roots_by_depth = _roots_by_depth(active_roots)
                slot_s = _rotation_slot_s(self.reconcile_interval_s, len(active_roots))
                next_rotation_at = time.monotonic() + slot_s
                backend_retry_s = _RETRY_INITIAL_S
                log.info(
                    "watch.additional_roots_ready",
                    count=len(active_roots),
                    rotation_slot_s=round(slot_s, 2),
                )
                enqueue_batch(first_batch, roots_by_depth, time.monotonic())

                for batch in event_batches:
                    if self._stop_event.is_set():
                        return
                    now = time.monotonic()
                    enqueue_batch(batch, roots_by_depth, now)
                    if now >= next_rotation_at:
                        target = active_roots[rotation_idx % len(active_roots)]
                        rotation_idx += 1
                        next_rotation_at = now + slot_s
                        self._queue.enqueue(
                            target,
                            (),
                            (),
                            full_reconcile=True,
                            settle_at=None,
                        )
                if self._stop_event.is_set():
                    return
                raise StrophaError("Native secondary watcher stopped unexpectedly")
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                log.warning(
                    "watch.additional_backend_failed",
                    error=str(exc),
                    retry_in_s=backend_retry_s,
                )
                if self._stop_event.wait(backend_retry_s):
                    return
                backend_retry_s = min(backend_retry_s * 2, _RETRY_MAX_S)
