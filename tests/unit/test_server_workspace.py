"""The session's repository follows the folder the MCP client has open."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest

from stropha.errors import ObservationError
from stropha.server_memory_tools import _resolve_repo
from stropha.server_workspace import bind_workspace, locate_path, match_workspace


def _roots(tmp_path: Path) -> list[tuple[str, str | None]]:
    for name in ("a", "b", "b/nested", "loose/one"):
        (tmp_path / name).mkdir(parents=True)
    return [
        ("path:a", str(tmp_path / "a")),
        ("path:b", str(tmp_path / "b")),
        ("path:nested", str(tmp_path / "b/nested")),
        ("path:one", str(tmp_path / "loose/one")),
        ("path:gone", None),
    ]


def test_locate_path_prefers_the_innermost_repository(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    assert locate_path(tmp_path / "b/x.py", roots) == ("path:b", "x.py")
    assert locate_path(tmp_path / "b/nested/d/x.py", roots) == ("path:nested", "d/x.py")
    assert locate_path(tmp_path / "ab/x.py", roots) is None


def test_locate_path_follows_symlinks_both_ways(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    (tmp_path / "link").symlink_to(tmp_path / "a")
    assert locate_path(tmp_path / "link/x.py", roots) == ("path:a", "x.py")
    assert locate_path(tmp_path / "a/x.py", [("k", str(tmp_path / "link"))]) == ("k", "x.py")


def test_match_workspace(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    assert match_workspace([tmp_path / "a"], roots) == ("path:a", None)
    assert match_workspace([tmp_path / "b/nested/deep"], roots) == ("path:nested", None)
    assert match_workspace([tmp_path / "loose"], roots) == ("path:one", None)

    key, message = match_workspace([tmp_path], roots)
    assert key is None and message is not None and "several indexed" in message
    (tmp_path / "other").mkdir()
    key, message = match_workspace([tmp_path / "other"], roots)
    assert key is None and message is not None and "not indexed" in message


def test_match_workspace_recognizes_another_clone_by_remote(tmp_path: Path) -> None:
    clone = tmp_path / "clone"
    clone.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=clone, check=True)
    url = "https://github.com/acme/app.git"
    subprocess.run(["git", "remote", "add", "origin", url], cwd=clone, check=True)
    assert match_workspace([clone], [("github.com/acme/app", "/elsewhere")]) == (
        "github.com/acme/app",
        None,
    )


class _Storage:
    def __init__(self, roots: list[tuple[str, str | None]]) -> None:
        self._roots = roots

    def list_repo_identities(self) -> list[Any]:
        return [SimpleNamespace(normalized_key=k, local_path=p) for k, p in self._roots]

    def lookup_repo_id(self, key: str) -> int | None:
        return next((i for i, (k, _p) in enumerate(self._roots, 1) if k == key), None)


def _app(roots: list[tuple[str, str | None]], target: Path) -> Any:
    return SimpleNamespace(
        storage=_Storage(roots),
        config=SimpleNamespace(target_repo=target),
        selected_repository=None,
        workspace_checked=False,
        workspace_message=None,
        agent_state=None,
        observation_lock=threading.Lock(),
    )


class _Session:
    def __init__(self, folder: Path | None, *, fail: bool = False) -> None:
        capabilities = SimpleNamespace(roots=None if folder is None else object())
        self.client_params = SimpleNamespace(capabilities=capabilities)
        self._folder = folder
        self._fail = fail
        self.calls = 0

    async def list_roots(self) -> Any:
        self.calls += 1
        if self._fail:
            raise RuntimeError("closed")
        assert self._folder is not None
        return SimpleNamespace(roots=[SimpleNamespace(uri=self._folder.as_uri())])


def test_session_is_bound_once_to_the_open_folder(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    app, session = _app(roots, tmp_path / "a"), _Session(tmp_path / "b")
    anyio.run(bind_workspace, app, session)
    anyio.run(bind_workspace, app, session)
    assert session.calls == 1
    assert _resolve_repo(app, None)[0] == 2


def test_unindexed_folder_never_falls_back_to_the_daemon_target(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    (tmp_path / "other").mkdir()
    app = _app(roots, tmp_path / "a")
    anyio.run(bind_workspace, app, _Session(tmp_path / "other"))
    with pytest.raises(ObservationError, match="not indexed"):
        _resolve_repo(app, None)
    assert _resolve_repo(app, "path:b")[0] == 2  # an explicit choice still works


@pytest.mark.parametrize("kind", ["no-roots", "failing"])
def test_clients_without_usable_roots_keep_the_daemon_target(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "a"
    app = _app([(f"path:{target}", str(target)), *_roots(tmp_path)], target)
    session = _Session(None) if kind == "no-roots" else _Session(tmp_path / "b", fail=True)
    anyio.run(bind_workspace, app, session)
    assert _resolve_repo(app, None)[0] == 1
