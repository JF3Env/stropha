"""Return freed native heap memory to the operating system."""

from __future__ import annotations

import ctypes
import gc


def release_free_memory() -> None:
    """Collect garbage, then ask glibc to give free heap pages back.

    glibc keeps the pages of large freed native allocations (ONNX weights) in
    the process, so dropping a model alone barely lowers RSS. ``malloc_trim``
    is a glibc extension; elsewhere (macOS, musl) only the collection runs.
    """
    gc.collect()
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (AttributeError, OSError, TypeError):
        return
    trim(0)
