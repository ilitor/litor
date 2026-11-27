from __future__ import annotations

import os
import sys

NO_BACKTRACE = "GGML_NO_BACKTRACE"
DEVELOPER_SWITCH = "LITOR_BACKTRACE"

ARENA_VAR = "MALLOC_ARENA_MAX"
ARENA_VALUE = "2"
M_ARENA_MAX = -8

def limit_own_arenas() -> bool:
    if not sys.platform.startswith("linux") or ARENA_VAR in os.environ:
        return False
    try:
        import ctypes
        return bool(ctypes.CDLL(None).mallopt(M_ARENA_MAX, int(ARENA_VALUE)))
    except (OSError, AttributeError, ValueError):
        return False

