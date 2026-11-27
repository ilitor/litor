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

