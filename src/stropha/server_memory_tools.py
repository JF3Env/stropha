"""Repo/session memory related helpers extracted from ``stropha.server``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .errors import ObservationError
from .logging import get_logger
from .models import RepoRef
from .retrieval.snippets import rank_by_words
from .server_models import (
    BootstrapResponse,
    CoOccurrenceResponse,
    CrossSessionCachePruneResponse,
    CrossSessionCacheStats,
    DetectedStackEntry,
    EpisodeEntry,
    ForgetResponse,
    MemoryEntry,
    RecallEpisodesResponse,
    RecallResponse,
    RecordEpisodeResponse,
    RememberResponse,
    ScratchpadResponse,
    StalenessResponse,
)
from .server_runtime import AppContext
from .server_workspace import repo_identities, repo_roots

_log = get_logger(__name__)

# These accept an optional keyword ``repo`` (Problem 2): a normalized key, a
# local path, or None (→ the session repository, then configured target_repo).
# Typed loosely so the server.py wrappers can forward ``repo``.
ResolveTargetRepoId = Callable[..., int | None]
CurrentHeadCommit = Callable[..., str | None]
PersistSessionState = Callable[[AppContext], None]


def _repo_root_path(storage: Any, repo_id: int) -> str | None:
    """Local filesystem path of a repo by id (``repos.root_path``)."""
    try:
        row = storage._conn.execute(
            "SELECT root_path FROM repos WHERE id = ?", (repo_id,)
        ).fetchone()
        return row["root_path"] if row else None
    except Exception:
        return None


def _repo_root_path_by_key(storage: Any, repo_key: str) -> str | None:
    """Resolve a local root through the storage adapter's public surface."""
    try:
        roots = dict(repo_roots(storage))
    except Exception:
        return None
    local_path = roots.get(repo_key)
    return local_path if isinstance(local_path, str) and local_path else None


def _resolve_repo(
    app: AppContext, repo: str | None, *, log: Any = None
) -> tuple[int | None, Path | None]:
    """Resolve ``repo`` to ``(repo_id, local_path)``.

    ``repo`` may be a normalized key (``github.com/org/name``), an absolute
    local path, or ``None`` → the selected or observed session repository,
    falling back to the server's configured ``target_repo`` for legacy clients.
    An explicit ``repo`` always wins. This lets multi-repo callers anchor
    operations to the repo they're actually reasoning about instead of the
    daemon's startup repo.
    """
    log = log or _log
    from .ingest.git_meta import detect as detect_repo

    selector = repo
    if selector is None:
        selected = getattr(app, "selected_repository", None)
        if isinstance(selected, str):
            selector = selected
        else:
            observed = getattr(getattr(app, "agent_state", None), "repository", None)
            if isinstance(observed, str):
                selector = observed

    if selector is not None:
        cand = selector.strip()
        if not cand:
            return None, None
        p = Path(cand).expanduser()
        if p.is_absolute():
            # local path → detect its normalized key
            try:
                key = detect_repo(p).normalized_key
            except Exception as exc:
                log.warning("mcp.memory.detect_repo_failed", repo=cand, error=str(exc))
                return None, None
            return app.storage.lookup_repo_id(key), p
        # otherwise treat as an already-normalized key
        rid = app.storage.lookup_repo_id(cand)
        root = _repo_root_path_by_key(app.storage, cand) if rid is not None else None
        return rid, (Path(root) if root else None)

    # The client's folder is known but matches no single repository. Falling back
    # to the daemon target would answer about an unrelated project.
    message = getattr(app, "workspace_message", None)
    if isinstance(message, str):
        raise ObservationError(message)

    # default: the configured target repo
    target = app.config.target_repo
    if target is None:
        return None, None
    try:
        key = detect_repo(target).normalized_key
    except Exception as exc:
        log.warning("mcp.memory.detect_repo_failed", error=str(exc))
        return None, None
    return app.storage.lookup_repo_id(key), Path(target)


def select_repository_impl(repository: str, app: AppContext) -> RepoRef:
    """Bind an indexed repository as this MCP session's default scope."""
    candidate = repository.strip()
    if not candidate:
        raise ObservationError("Repository selector must not be empty")

    repo_id, _ = _resolve_repo(app, candidate)
    if repo_id is None:
        raise ObservationError(f"Repository is not indexed: {candidate}")

    path = Path(candidate).expanduser()
    if path.is_absolute():
        from .ingest.git_meta import detect as detect_repo

        try:
            repo_key = detect_repo(path).normalized_key
        except Exception as exc:
            raise ObservationError(f"Repository could not be resolved: {candidate}") from exc
    else:
        repo_key = candidate

    try:
        repositories = repo_identities(app.storage)
    except Exception as exc:
        raise ObservationError(f"Repository metadata is unavailable: {repo_key}") from exc
    repository_stats = next(
        (repo for repo in repositories if repo.normalized_key == repo_key),
        None,
    )
    if repository_stats is None:
        raise ObservationError(f"Repository metadata is unavailable: {repo_key}")

    with app.observation_lock:
        app.selected_repository = repo_key

    return RepoRef(
        normalized_key=repository_stats.normalized_key,
        url=repository_stats.url,
        local_path=repository_stats.local_path,
        default_branch=repository_stats.default_branch,
        head_commit=repository_stats.head_commit,
    )


def resolve_target_repo_id(
    app: AppContext, *, repo: str | None = None, log: Any
) -> int | None:
    return _resolve_repo(app, repo, log=log)[0]


def current_head_commit(app: AppContext, *, repo: str | None = None) -> str | None:
    from .meta.provenance import current_head_commit as current_head_commit_impl

    _, local = _resolve_repo(app, repo)
    if local is None:
        return None
    return current_head_commit_impl(local)


def entry_from_record(rec: Any) -> MemoryEntry:
    return MemoryEntry(
        kind=rec.kind,
        key=rec.key,
        value=rec.value,
        source=rec.source,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
        expires_at=rec.expires_at,
        provenance_commit=getattr(rec, "provenance_commit", None),
    )


def episode_to_entry(rec: Any) -> EpisodeEntry:
    return EpisodeEntry(
        id=rec.id,
        title=rec.title,
        summary=rec.summary,
        session_id=rec.session_id,
        touched_files=rec.touched_files,
        touched_symbols=rec.touched_symbols,
        created_at=rec.created_at,
        updated_at=rec.updated_at,
        provenance_commit=getattr(rec, "provenance_commit", None),
    )


def _lookup_repo_key(storage: Any, repo_id: int) -> str | None:
    try:
        row = storage._conn.execute(
            "SELECT normalized_key FROM repos WHERE id = ?",
            (repo_id,),
        ).fetchone()
        return row["normalized_key"] if row else None
    except Exception:
        return None


def remember_impl(
    kind: str,
    key: str,
    value: str,
    app: AppContext,
    *,
    expires_at: str | None,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
    current_head_commit_fn: CurrentHeadCommit,
    repo: str | None = None,
) -> RememberResponse:
    repo_id = resolve_target_repo_id_fn(app, repo=repo)
    if repo_id is None:
        return RememberResponse(
            ok=False,
            error=(
                "no indexed repo for the requested repo (or target_repo) — "
                "run `stropha index` first so the memory entry has a repo to "
                "anchor against"
            ),
        )
    rec = app.storage.remember(
        repo_id=repo_id,
        kind=kind,
        key=key,
        value=value,
        source=app.session_id or None,
        expires_at=expires_at,
        provenance_commit=current_head_commit_fn(app, repo=repo),
    )
    return RememberResponse(ok=True, entry=entry_from_record(rec))


# A repository's notes together can be longer than any answer should be.
RECALL_CHARS = 8_000
RECALL_PREVIEW_CHARS = 200
_NOT_INDEXED = "The current project is not in the index, so it has no memory here."


def recall_impl(
    app: AppContext,
    *,
    kind: str | None,
    key: str | None,
    limit: int,
    include_expired: bool,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
    repo: str | None = None,
    query: str | None = None,
) -> RecallResponse:
    repo_id = resolve_target_repo_id_fn(app, repo=repo)
    if repo_id is None:
        return RecallResponse(entries=[], repo=None, note=_NOT_INDEXED)
    limit = max(1, min(limit, 200))
    rows = app.storage.recall(
        repo_id=repo_id,
        kind=kind,
        key=key,
        limit=200 if query else limit,
        include_expired=include_expired,
    )
    if query:
        texts = [f"{row.kind} {row.key} {row.value}" for row in rows]
        rows = [rows[position] for position in rank_by_words(query, texts)][:limit]
    if not rows:
        return RecallResponse(entries=[], repo=None, note=_what_exists(app, repo_id))
    entries = [entry_from_record(row) for row in rows]
    left, cut = RECALL_CHARS, 0
    for position, entry in enumerate(entries):
        left -= len(entry.value)
        if left < 0 and position > 0 and len(entry.value) > RECALL_PREVIEW_CHARS:
            left += len(entry.value) - RECALL_PREVIEW_CHARS
            cut += 1
            entry.value = entry.value[:RECALL_PREVIEW_CHARS].rstrip() + "…"
    return RecallResponse(
        entries=entries,
        repo=_lookup_repo_key(app.storage, repo_id),
        note=f"{cut} long values end in '…'. Pass key= or query= to read them in full."
        if cut
        else None,
    )


def _what_exists(app: AppContext, repo_id: int) -> str:
    """Tell an empty memory from a filter that matched nothing."""
    counts = Counter(row.kind for row in app.storage.recall(repo_id=repo_id, limit=200))
    if not counts:
        return "This project has no memory yet. Save facts with remember()."
    kinds = ", ".join(f"{kind} ({count})" for kind, count in counts.most_common())
    return f"Nothing matches these filters. This project has: {kinds}."


def forget_impl(
    kind: str,
    key: str,
    app: AppContext,
    *,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
    repo: str | None = None,
) -> ForgetResponse:
    repo_id = resolve_target_repo_id_fn(app, repo=repo)
    if repo_id is None:
        return ForgetResponse(removed=False, kind=kind, key=key)
    removed = app.storage.forget(repo_id=repo_id, kind=kind, key=key)
    return ForgetResponse(removed=removed, kind=kind, key=key)


def cache_stats_impl(
    app: AppContext,
    *,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
) -> CrossSessionCacheStats:
    from .retrieval.cross_session_cache import stats

    repo_id = resolve_target_repo_id_fn(app)
    if repo_id is None:
        return CrossSessionCacheStats(total_entries=0, total_hits=0, distinct_models=0, repo=None)
    counters = stats(app.storage, repo_id=repo_id)
    return CrossSessionCacheStats(
        total_entries=counters["total_entries"],
        total_hits=counters["total_hits"],
        distinct_models=counters["distinct_models"],
        repo=None,
    )


def cache_prune_impl(
    app: AppContext,
    *,
    expired_only: bool,
    older_than_iso: str | None,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
) -> CrossSessionCachePruneResponse:
    from .retrieval.cross_session_cache import prune

    repo_id = resolve_target_repo_id_fn(app)
    if repo_id is None:
        return CrossSessionCachePruneResponse(removed=0)
    removed = prune(
        app.storage,
        repo_id=repo_id,
        expired_only=expired_only,
        older_than_iso=older_than_iso,
    )
    return CrossSessionCachePruneResponse(removed=removed)


def scratchpad_read_impl(app: AppContext) -> ScratchpadResponse:
    return ScratchpadResponse(content=app.scratchpad, char_count=len(app.scratchpad))


def scratchpad_write_impl(
    content: str,
    app: AppContext,
    *,
    persist_session_state_fn: PersistSessionState,
) -> ScratchpadResponse:
    app.scratchpad = content
    persist_session_state_fn(app)
    return ScratchpadResponse(content=app.scratchpad, char_count=len(app.scratchpad))


def scratchpad_append_impl(
    text: str,
    app: AppContext,
    *,
    persist_session_state_fn: PersistSessionState,
) -> ScratchpadResponse:
    if not text:
        return ScratchpadResponse(content=app.scratchpad, char_count=len(app.scratchpad))
    if app.scratchpad and not app.scratchpad.endswith("\n"):
        app.scratchpad = app.scratchpad + "\n" + text
    else:
        app.scratchpad = app.scratchpad + text
    persist_session_state_fn(app)
    return ScratchpadResponse(content=app.scratchpad, char_count=len(app.scratchpad))


def scratchpad_clear_impl(
    app: AppContext,
    *,
    persist_session_state_fn: PersistSessionState,
) -> ScratchpadResponse:
    app.scratchpad = ""
    persist_session_state_fn(app)
    return ScratchpadResponse(content="", char_count=0)


def check_staleness_impl(
    kind: str,
    key: str,
    app: AppContext,
    *,
    anchor_files: list[str] | None,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
    repo: str | None = None,
) -> StalenessResponse:
    from .meta.provenance import staleness_signal

    repo_id = resolve_target_repo_id_fn(app, repo=repo)
    if repo_id is None:
        return StalenessResponse(found=False, reason="no indexed repo (target or repo arg)")
    rows = app.storage.recall(repo_id=repo_id, kind=kind, key=key, limit=1)
    if not rows:
        return StalenessResponse(found=False, reason="entry not found")
    entry = rows[0]
    # Diff the entry's OWN repo tree (resolved from its repo_id), NOT
    # app.config.target_repo. In a multi-repo index a mimoria memory must be
    # diffed against the mimoria tree + its commit, else the changed-file
    # intersection can never match (Problem 2).
    local = _repo_root_path(app.storage, repo_id)
    if not local:
        return StalenessResponse(
            found=True,
            stale=None,
            since_commit=entry.provenance_commit,
            reason="repo local path unknown; cannot diff",
        )
    signal = staleness_signal(
        Path(local),
        since_commit=entry.provenance_commit,
        anchor_files=anchor_files,
    )
    return StalenessResponse(
        found=True,
        stale=signal.stale,
        since_commit=signal.since_commit,
        current_commit=signal.current_commit,
        changed_files=signal.changed_files,
        reason=signal.reason,
    )


def bootstrap_environment_impl(app: AppContext) -> BootstrapResponse:
    from .retrieval.bootstrap import detect_bootstrap

    _, target = _resolve_repo(app, None)
    if target is None:
        target = Path.cwd()
    snapshot = detect_bootstrap(target)
    return BootstrapResponse(
        repo_path=snapshot.repo_path,
        stacks=[
            DetectedStackEntry(
                name=stack.name,
                language=stack.language,
                build_command=stack.build_command,
                test_command=stack.test_command,
                run_command=stack.run_command,
                matched_markers=list(stack.matched_markers),
            )
            for stack in snapshot.stacks
        ],
        entry_points=snapshot.entry_points,
        has_git=snapshot.has_git,
        has_tests_dir=snapshot.has_tests_dir,
        has_docs_dir=snapshot.has_docs_dir,
        has_graphify_out=snapshot.has_graphify_out,
    )


def record_episode_impl(
    title: str,
    summary: str,
    touched_files: list[str] | None,
    touched_symbols: list[str] | None,
    app: AppContext,
    *,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
    current_head_commit_fn: CurrentHeadCommit,
    repo: str | None = None,
) -> RecordEpisodeResponse:
    repo_id = resolve_target_repo_id_fn(app, repo=repo)
    if repo_id is None:
        return RecordEpisodeResponse(
            ok=False,
            error=(
                "no indexed repo for the requested repo (or target_repo) — "
                "run `stropha index` first so the episode has a repo to "
                "anchor against"
            ),
        )
    rec = app.storage.record_episode(
        repo_id=repo_id,
        session_id=app.session_id or None,
        title=title,
        summary=summary,
        touched_files=touched_files or [],
        touched_symbols=touched_symbols or [],
        provenance_commit=current_head_commit_fn(app, repo=repo),
    )
    return RecordEpisodeResponse(ok=True, entry=episode_to_entry(rec))


def recall_episodes_impl(
    app: AppContext,
    *,
    query: str | None,
    limit: int,
    since: str | None,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
    repo: str | None = None,
) -> RecallEpisodesResponse:
    repo_id = resolve_target_repo_id_fn(app, repo=repo)
    if repo_id is None:
        return RecallEpisodesResponse(entries=[], repo=None, note=_NOT_INDEXED)
    limit = max(1, min(limit, 200))
    rows = app.storage.recall_episodes(
        repo_id=repo_id, query=query, limit=limit, since_iso=since
    )
    if query and not rows:
        # No episode has the exact phrase, so look for its words.
        every = app.storage.recall_episodes(repo_id=repo_id, limit=200, since_iso=since)
        texts = [" ".join([e.title, e.summary, *e.touched_files]) for e in every]
        rows = [every[position] for position in rank_by_words(query, texts)][:limit]
    if not rows:
        total = len(app.storage.recall_episodes(repo_id=repo_id, limit=200))
        return RecallEpisodesResponse(
            entries=[],
            repo=None,
            note=f"Nothing matches. This project has {total} recorded episodes.",
        )
    return RecallEpisodesResponse(
        entries=[episode_to_entry(row) for row in rows],
        repo=_lookup_repo_key(app.storage, repo_id),
    )


def co_occurrence_impl(
    key: str,
    app: AppContext,
    *,
    limit: int,
    in_files: bool,
    in_symbols: bool,
    resolve_target_repo_id_fn: ResolveTargetRepoId,
    repo: str | None = None,
) -> CoOccurrenceResponse:
    repo_id = resolve_target_repo_id_fn(app, repo=repo)
    if repo_id is None:
        return CoOccurrenceResponse(key=key, files={}, symbols={}, repo=None)
    result = app.storage.episode_co_occurrence(
        repo_id=repo_id,
        key=key,
        in_files=in_files,
        in_symbols=in_symbols,
        limit=max(1, min(limit, 200)),
    )
    return CoOccurrenceResponse(
        key=key,
        files=result.get("files", {}),
        symbols=result.get("symbols", {}),
        repo=_lookup_repo_key(app.storage, repo_id),
    )
