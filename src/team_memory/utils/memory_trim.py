"""Lightweight process memory trimming helpers (GC + macOS malloc zone relief)."""

from __future__ import annotations

import ctypes
import gc
import sys

_malloc_relief_fn = None
_malloc_relief_checked = False


def _get_macos_malloc_relief():
    global _malloc_relief_fn, _malloc_relief_checked
    if _malloc_relief_checked:
        return _malloc_relief_fn
    _malloc_relief_checked = True
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("libSystem.B.dylib")
        fn = lib.malloc_zone_pressure_relief
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        fn.restype = ctypes.c_size_t
        _malloc_relief_fn = fn
    except Exception:
        _malloc_relief_fn = None
    return _malloc_relief_fn


def trim_memory() -> int:
    """Run Python GC and return freed heap pages to the OS on macOS.

    Returns the number of unreachable objects collected by ``gc.collect()``.
    """
    collected = gc.collect()
    fn = _get_macos_malloc_relief()
    if fn is not None:
        try:
            fn(None, 0)
        except Exception:
            pass
    return collected
