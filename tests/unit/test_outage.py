"""Tests for the guard around optional servers."""

from __future__ import annotations

import threading
from unittest.mock import patch

import httpx

from stropha.adapters import outage
from stropha.adapters.outage import OutageGuard


def _wait_for_probe() -> None:
    for thread in threading.enumerate():
        if thread.name == "outage-probe":
            thread.join(timeout=5)


def test_probe_runs_in_the_background_until_the_server_answers() -> None:
    probes: list[str] = []
    release = threading.Event()
    up = False

    def handler(request: httpx.Request) -> httpx.Response:
        probes.append(request.url.path)
        release.wait(5)
        if not up:
            raise httpx.ConnectTimeout("timed out", request=request)
        return httpx.Response(200)

    client = httpx.Client(base_url="http://gpu", transport=httpx.MockTransport(handler))
    guard = OutageGuard(client)
    with patch.object(outage.time, "monotonic", return_value=1000.0) as clock:
        assert not guard.should_skip()
        guard.mark_down()
        assert guard.should_skip()
        assert probes == []  # not due yet

        clock.return_value = 1031.0
        assert guard.should_skip()  # returns while the probe is still waiting
        assert guard.should_skip()
        release.set()
        _wait_for_probe()
        assert probes == ["/health"]
        assert guard.down

        up = True
        clock.return_value = 1062.0
        guard.should_skip()
        _wait_for_probe()
        assert not guard.should_skip()
