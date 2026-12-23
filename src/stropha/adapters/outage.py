"""Keep an unreachable optional server from slowing down every search."""

from __future__ import annotations

import threading
import time

import httpx

_RETRY_AFTER_S = 30.0
_PROBE_TIMEOUT_S = 2.0


class OutageGuard:
    """Remembers that a server is down and notices when it is back.

    A powered-off machine does not refuse connections, it lets them time out.
    So the caller never tries again itself: once a retry is due, a background
    ``GET /health`` does, and the server counts as down until it answers.
    """

    def __init__(self, client: httpx.Client) -> None:
        self._client = client
        self._lock = threading.Lock()
        self._down = False
        self._retry_at = 0.0

    @property
    def down(self) -> bool:
        return self._down

    def mark_down(self) -> None:
        with self._lock:
            self._down = True
            self._retry_at = time.monotonic() + _RETRY_AFTER_S

    def should_skip(self) -> bool:
        """Whether to do without the server now. Starts a due probe, never waits for it."""
        with self._lock:
            if self._down and time.monotonic() >= self._retry_at:
                self._retry_at = time.monotonic() + _RETRY_AFTER_S
                threading.Thread(target=self._probe, name="outage-probe", daemon=True).start()
            return self._down

    def _probe(self) -> None:
        try:
            self._client.get("/health", timeout=_PROBE_TIMEOUT_S)
        except httpx.HTTPError:
            return
        self._down = False
