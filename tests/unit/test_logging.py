"""Tests for the logging entry point."""

from __future__ import annotations

import logging

from stropha.logging import configure_logging


def test_http_client_request_lines_are_silenced() -> None:
    configure_logging("INFO")
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)
    assert logging.getLogger("httpx").isEnabledFor(logging.WARNING)
