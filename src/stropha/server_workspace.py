"""Bind an MCP session to the repository its client has open.

One daemon serves every client, so its configured target says nothing about
the project an agent works in. Clients that support MCP roots report their
folder; without this, each agent had to call ``select_repository`` first or
silently get another project's results.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

from .logging import get_logger

if TYPE_CHECKING:
    from .server_runtime import AppContext

log = get_logger(__name__)

_ROOTS_TIMEOUT_S = 3.0
_MAX_LISTED = 12

RepoRoots = Sequence[tuple[str, str | None]]


def repo_identities(storage: Any) -> list[Any]:
    """Return every indexed repository without paying for its chunk counts."""
    if callable(getattr(type(storage), "list_repo_identities", None)):
        return list(storage.list_repo_identities())
    return list(storage.list_repos())


def repo_roots(storage: Any) -> list[tuple[str, str | None]]:
    """Return ``(normalized_key, local path)`` of every indexed repository."""
    return [(repo.normalized_key, repo.local_path) for repo in repo_identities(storage)]


def locate_path(path: Path, roots: RepoRoots) -> tuple[str, str] | None:
    """Return ``(repo key, repo-relative path)`` for an absolute path."""
    candidates = {path, path.resolve()}
    best: tuple[int, str, str] | None = None
    for key, root in roots:
        if not root:
            continue
        for base in {Path(root), Path(root).resolve()}:
            for candidate in candidates:
                if candidate.is_relative_to(base) and (best is None or len(base.parts) > best[0]):
                    best = (len(base.parts), key, candidate.relative_to(base).as_posix())
    return None if best is None else best[1:]


def match_workspace(folders: Sequence[Path], roots: RepoRoots) -> tuple[str | None, str | None]:
    """Return ``(repo key, None)``, or ``(None, message)`` when none fits."""
    from .ingest.git_meta import detect

    known = {key for key, _root in roots}
    for folder in folders:
        try:
            key = detect(folder).normalized_key
        except Exception:
            key = None
        if key in known:
            return key, None
        located = locate_path(folder, roots)
        if located is not None:
            return located[0], None

    inside = sorted(
        {
            root
            for _key, root in roots
            if root
            for folder in folders
            if Path(root).resolve().is_relative_to(folder.resolve())
        }
    )
    if len(inside) == 1:
        return next(key for key, root in roots if root == inside[0]), None
    names = ", ".join(str(folder) for folder in folders)
    if inside:
        listed = ", ".join(inside[:_MAX_LISTED]) + (", ..." if len(inside) > _MAX_LISTED else "")
        return None, (
            f"The open folder ({names}) contains several indexed repositories. Call "
            f"select_repository with one of: {listed}. Or pass include_other_repos=true."
        )
    return None, (
        f"The open folder ({names}) is not indexed by stropha, so use your own file tools "
        "there. To query another project, call select_repository (list_repos shows them) "
        "or pass include_other_repos=true."
    )


async def bind_workspace(app: AppContext, session: Any) -> None:
    """Select the client's open repository, once per session."""
    if app.workspace_checked:
        return
    app.workspace_checked = True
    if app.selected_repository is not None or app.agent_state is not None:
        return
    params = getattr(session, "client_params", None)
    if params is None or params.capabilities.roots is None:
        return
    try:
        answer = await asyncio.wait_for(session.list_roots(), _ROOTS_TIMEOUT_S)
    except Exception as exc:
        log.warning("mcp.workspace.roots_failed", error=str(exc) or type(exc).__name__)
        return
    folders = [
        Path(unquote(urlparse(str(root.uri)).path))
        for root in answer.roots
        if str(root.uri).startswith("file:")
    ]
    if not folders:
        return
    try:
        key, message = await asyncio.to_thread(
            lambda: match_workspace(folders, repo_roots(app.storage))
        )
    except Exception as exc:
        log.warning("mcp.workspace.match_failed", error=str(exc))
        return
    with app.observation_lock:
        if app.selected_repository is None:
            app.selected_repository = key
            app.workspace_message = message
    log.info("mcp.workspace.bound", repository=key, indexed=key is not None)
