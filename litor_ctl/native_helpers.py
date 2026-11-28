from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Callable

PROTOCOL = 1
ENABLE_ENV = "LITOR_NATIVE_HELPERS"
DIR_ENV = "LITOR_NATIVE_HELPER_DIR"
MAX_OUTPUT = 1 << 20
DEFAULT_TIMEOUT = 10.0

class Unavailable(Exception):

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason

class Rejected(Exception):

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

def enabled(name: str, environ=None) -> bool:
    raw = str((os.environ if environ is None else environ).get(ENABLE_ENV, "")).strip().lower()
    if raw in ("", "0", "off", "none", "no", "false"):
        return False
    names = {x.strip() for x in raw.split(",") if x.strip()}
    return "all" in names or name in names

def program(name: str, environ=None) -> Path | None:
    env = os.environ if environ is None else environ
    if not enabled(name, env):
        return None
    folder = str(env.get(DIR_ENV, "")).strip()
    if not folder:
        return None
    path = Path(folder) / (f"litor-{name}.exe" if os.name == "nt" else f"litor-{name}")
    try:
        details = path.stat()
    except OSError:
        return None
    return path if stat.S_ISREG(details.st_mode) else None

def _strict_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out

def _no_constants(name):
    raise ValueError(f"{name} is not JSON")

def parse(text: str) -> dict:
    value = json.loads(text, object_pairs_hook=_strict_object, parse_constant=_no_constants)
    if not isinstance(value, dict):
        raise ValueError("not a JSON object")
    return value

