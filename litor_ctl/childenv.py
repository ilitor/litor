from __future__ import annotations

import os
import sys

NO_BACKTRACE = "GGML_NO_BACKTRACE"
DEVELOPER_SWITCH = "LITOR_BACKTRACE"

ARENA_VAR = "MALLOC_ARENA_MAX"
ARENA_VALUE = "2"
M_ARENA_MAX = -8

def arena_env(env: dict | None = None) -> dict:
    target = os.environ if env is None else env
    if sys.platform.startswith("linux") and ARENA_VAR not in target:
        target[ARENA_VAR] = ARENA_VALUE
    return target

def limit_own_arenas() -> bool:
    if not sys.platform.startswith("linux") or ARENA_VAR in os.environ:
        return False
    try:
        import ctypes
        return bool(ctypes.CDLL(None).mallopt(M_ARENA_MAX, int(ARENA_VALUE)))
    except (OSError, AttributeError, ValueError):
        return False

def developer_wants_backtrace(env=None) -> bool:
    for source in (env, os.environ):
        value = str((source or {}).get(DEVELOPER_SWITCH, "")).strip().lower()
        if value and value not in ("0", "no", "off", "false"):
            return True
    return False

def quiet_crash_env(env: dict | None = None) -> dict:
    target = os.environ if env is None else env
    if NO_BACKTRACE not in target and not developer_wants_backtrace(target):
        target[NO_BACKTRACE] = "1"
    return target
