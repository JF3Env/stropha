"""HTTP transport helpers for ``stropha.server``."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Sequence
from typing import Any
from uuid import uuid4

import anyio
from anyio.abc import TaskStatus
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.server import FastMCP
from mcp.server.streamable_http import StreamableHTTPServerTransport
from mcp.server.streamable_http_manager import (
    MCP_SESSION_ID_HEADER,
    StreamableHTTPSessionManager,
    logger,
)
from mcp.types import ContentBlock
from mcp.types import Tool as MCPTool
from starlette.applications import Starlette

from .config.models import MCP_PROFILES, McpProfile
from .errors import ConfigError
from .server_payload import compact_output
from .server_tool_manifest import (
    ALWAYS_LOADED_TOOLS,
    MCP_TOOL_MANIFEST,
    ToolManifestEntry,
    profile_allows_tool,
    tool_names_for_profile,
)


class RestartTolerantTransport(StreamableHTTPServerTransport):
    """Ignore mismatched stale session headers during restart recovery."""

    async def _validate_request_headers(self, request, send) -> bool:  # type: ignore[override]
        request_session_id = request.headers.get(MCP_SESSION_ID_HEADER)
        if request_session_id and request_session_id != self.mcp_session_id:
            return True
        return await super()._validate_request_headers(request, send)


class RestartTolerantSessionManager(StreamableHTTPSessionManager):
    """Recover from stale ``mcp-session-id`` headers after daemon restart."""

    shutdown_callback: Callable[[], None] | None = None

    @contextlib.asynccontextmanager
    async def run(self):  # type: ignore[override]
        try:
            async with super().run():
                yield
        finally:
            if self.shutdown_callback is not None:
                try:
                    self.shutdown_callback()
                except Exception:
                    logger.exception("MCP process-level shutdown callback failed")

    async def _handle_stateful_request(self, scope, receive, send) -> None:  # type: ignore[override]
        request_mcp_session_id = self._header(scope, MCP_SESSION_ID_HEADER)

        if request_mcp_session_id is not None and request_mcp_session_id in self._server_instances:
            transport = self._server_instances[request_mcp_session_id]
            logger.debug("Session already exists, handling request directly")
            if transport.idle_scope is not None and self.session_idle_timeout is not None:
                transport.idle_scope.deadline = anyio.current_time() + self.session_idle_timeout
            await transport.handle_request(scope, receive, send)
            return

        if request_mcp_session_id is not None:
            logger.info("Recovering stale MCP session %s with a fresh transport", request_mcp_session_id)
            await self._recover_stale_session(
                scope, receive, send, session_id=request_mcp_session_id,
            )
            return

        await self._serve_with_new_session(scope, receive, send, server_stateless=False, session_id=None)

    async def _recover_stale_session(self, scope, receive, send, *, session_id: str) -> None:
        """Serve a request whose ``mcp-session-id`` we no longer know — typically
        a client reusing a session id from before a daemon restart (WIN-427).

        We attempt the transparent stateless recovery, but GUARANTEE the HTTP
        response is completed so the client never hangs. The streamable-http
        transport can tear down mid-flight on this path and leave the ASGI
        response unfinished ("ASGI callable returned without completing
        response"); when that happens we close the stream with a spec-aligned
        404 + JSON-RPC error telling the client to re-initialize. Successful
        recoveries are untouched (the fallback only fires when the response
        did not finish).
        """
        state = {"started": False, "finished": False}

        async def tracking_send(message: dict[str, Any]) -> None:
            mtype = message.get("type")
            if mtype == "http.response.start":
                state["started"] = True
            elif mtype == "http.response.body" and not message.get("more_body", False):
                state["finished"] = True
            await send(message)

        try:
            await self._serve_with_new_session(
                scope, receive, tracking_send,
                server_stateless=True, session_id=session_id,
            )
        except Exception:
            logger.exception("Stale-session recovery for %s failed mid-flight", session_id)

        if not state["finished"]:
            await self._complete_expired_session(
                send, started=state["started"], session_id=session_id,
            )

    @staticmethod
    async def _complete_expired_session(
        send, *, started: bool, session_id: str,
    ) -> None:
        """Finish an HTTP response the recovery path left dangling so the client
        gets a clean result instead of hanging."""
        if started:
            # Response already opened but never closed — send the terminating
            # empty body chunk so the client sees EOF rather than hanging.
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return
        body = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": (
                        f"MCP session {session_id} is unknown (server restarted). "
                        "Re-initialize the session and retry."
                    ),
                },
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 404,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    @staticmethod
    def _header(scope, name: str) -> str | None:
        needle = name.lower().encode("latin-1")
        for key, value in scope.get("headers", []):
            if key.lower() == needle:
                return value.decode("latin-1")
        return None

    async def _serve_with_new_session(
        self,
        scope,
        receive,
        send,
        *,
        server_stateless: bool,
        session_id: str | None,
    ) -> None:
        if self._task_group is None:
            raise RuntimeError("Task group is not initialized. Make sure to use run().")

        async with self._session_creation_lock:
            new_session_id = session_id or uuid4().hex
            http_transport = RestartTolerantTransport(
                mcp_session_id=new_session_id,
                is_json_response_enabled=self.json_response,
                event_store=self.event_store,
                security_settings=self.security_settings,
                retry_interval=self.retry_interval,
            )

            assert http_transport.mcp_session_id is not None
            self._server_instances[http_transport.mcp_session_id] = http_transport
            logger.info("Created new transport with session ID: %s", new_session_id)

            async def run_server(*, task_status: TaskStatus[None] = anyio.TASK_STATUS_IGNORED) -> None:
                async with http_transport.connect() as streams:
                    read_stream, write_stream = streams
                    task_status.started()
                    try:
                        idle_scope = anyio.CancelScope()
                        if self.session_idle_timeout is not None:
                            idle_scope.deadline = anyio.current_time() + self.session_idle_timeout
                            http_transport.idle_scope = idle_scope

                        with idle_scope:
                            await self.app.run(
                                read_stream,
                                write_stream,
                                self.app.create_initialization_options(),
                                stateless=server_stateless,
                            )

                        if idle_scope.cancelled_caught:
                            assert http_transport.mcp_session_id is not None
                            logger.info("Session %s idle timeout", http_transport.mcp_session_id)
                            self._server_instances.pop(http_transport.mcp_session_id, None)
                            await http_transport.terminate()
                    except Exception:
                        logger.exception("Session %s crashed", http_transport.mcp_session_id)
                    finally:
                        if (
                            http_transport.mcp_session_id
                            and http_transport.mcp_session_id in self._server_instances
                            and not http_transport.is_terminated
                        ):
                            logger.info(
                                "Cleaning up crashed session %s from active instances.",
                                http_transport.mcp_session_id,
                            )
                            del self._server_instances[http_transport.mcp_session_id]

            await self._task_group.start(run_server)

        # Serve the request OUTSIDE ``_session_creation_lock``. The lock only
        # needs to guard transport creation + registration + task start — the
        # stateless path (StreamableHTTPSessionManager._handle_stateless_request)
        # holds no lock during ``handle_request`` either. Holding it across
        # ``handle_request`` serialises the FULL request lifetime, so a single
        # slow/stuck request — or a burst of clients reconnecting with stale
        # session ids after a daemon restart or a Postgres bounce — piles up on
        # the lock and deadlocks the whole /mcp endpoint while /health stays
        # green. The transport is already registered in ``_server_instances``
        # and its server task has started, so serving here is safe.
        await http_transport.handle_request(scope, receive, send)


class RestartTolerantFastMCP(FastMCP[Any]):
    """FastMCP variant that tolerates stale HTTP session ids after restart."""

    _tool_manifest: tuple[ToolManifestEntry, ...] = ()
    _tool_profile: McpProfile = "full"

    @property
    def tool_profile(self) -> McpProfile:
        return self._tool_profile

    def set_tool_profile(self, profile: McpProfile) -> None:
        """Select the daemon-lifetime MCP surface."""
        if profile not in MCP_PROFILES:
            choices = ", ".join(MCP_PROFILES)
            raise ConfigError(f"mcp.profile must be one of: {choices}")
        self._tool_profile = profile

    def set_tool_manifest(self) -> None:
        """Attach and validate the canonical tool inventory."""
        names = tuple(entry.name for entry in MCP_TOOL_MANIFEST)
        if len(names) != len(set(names)):
            raise ConfigError("MCP tool manifest contains duplicate names")
        self._tool_manifest = MCP_TOOL_MANIFEST
        self.validate_tool_manifest()

    def validate_tool_manifest(self) -> None:
        """Fail startup when registration drifts from the manifest."""
        registered = tuple(tool.name for tool in self._tool_manager.list_tools())
        declared = tuple(entry.name for entry in self._tool_manifest)
        if registered != declared:
            missing = sorted(set(registered) - set(declared))
            stale = sorted(set(declared) - set(registered))
            raise ConfigError(
                "MCP tool manifest does not match registration order "
                f"(missing={missing}, stale={stale})"
            )

    def visible_tool_names(self) -> tuple[str, ...]:
        """Return the names discoverable in the active profile."""
        if not self._tool_manifest:
            return tuple(tool.name for tool in self._tool_manager.list_tools())
        return tool_names_for_profile(self._tool_profile)

    def tool_is_available(self, name: str) -> bool:
        """Return whether a tool may be discovered and invoked."""
        if not self._tool_manifest:
            return any(tool.name == name for tool in self._tool_manager.list_tools())
        return profile_allows_tool(self._tool_profile, name)

    async def list_tools(self) -> list[MCPTool]:
        tools = await super().list_tools()
        for tool in tools:
            if tool.name in ALWAYS_LOADED_TOOLS:
                tool.meta = {**(tool.meta or {}), "anthropic/alwaysLoad": True}
        if not self._tool_manifest:
            return tools
        by_name = {tool.name: tool for tool in tools}
        return [by_name[name] for name in self.visible_tool_names()]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
    ) -> Sequence[ContentBlock] | dict[str, Any]:
        if not self.tool_is_available(name):
            raise ToolError(
                f"Tool {name!r} is not available in MCP profile {self._tool_profile!r}"
            )
        await self._bind_workspace()
        output = await super().call_tool(name, arguments)
        tool = self._tool_manager.get_tool(name)
        return compact_output(
            output,
            tool.output_schema if tool else None,
            name,
            visible=frozenset(self.visible_tool_names()),
        )

    async def _bind_workspace(self) -> None:
        from .server_runtime import AppContext
        from .server_workspace import bind_workspace

        try:
            request = self.get_context().request_context
        except ValueError:  # called outside an MCP request
            return
        app = request.lifespan_context
        if isinstance(app, AppContext):
            await bind_workspace(app, request.session)

    def streamable_http_app(self) -> Starlette:
        if self._session_manager is None:
            manager = RestartTolerantSessionManager(
                app=self._mcp_server,
                event_store=self._event_store,
                retry_interval=self._retry_interval,
                json_response=self.settings.json_response,
                stateless=self.settings.stateless_http,
                security_settings=self.settings.transport_security,
            )
            from .server_runtime import close_shared_runtime

            manager.shutdown_callback = lambda: close_shared_runtime(self)
            self._session_manager = manager
        return super().streamable_http_app()
