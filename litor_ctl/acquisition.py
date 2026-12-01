from __future__ import annotations

import contextlib
import os
import sys
import threading

ENV = "LITOR_NO_ACQUIRE"

_lock = threading.Lock()
_depth = 0

class AcquisitionRefused(RuntimeError):

    code = "acquisition_refused"
    exit_code = 5

    def __init__(self, what: str, command: str | None = None):
        self.what = what
        self.command = command or explicit_commands()
        super().__init__(
            f"{what} is missing or out of date. Starting and serving never install or download "
            f"anything. Run: {self.command}")

def explicit_commands() -> str:
    if os.name == "nt":
        return "START-HERE.bat (first-time setup), START-HERE.bat --update (update) or `litor install`"
    return "./setup.sh (first-time setup), ./setup.sh --update (update) or `litor install`"

def is_forbidden() -> bool:
    return _depth > 0 or os.environ.get(ENV, "").strip().lower() in ("1", "true", "yes", "on")

@contextlib.contextmanager
def forbidden():
    global _depth
    with _lock:
        _depth += 1
    try:
        yield
    finally:
        with _lock:
            _depth -= 1

def require(what: str, command: str | None = None) -> None:
    if is_forbidden():
        raise AcquisitionRefused(what, command)

def main_guard(fn, *, fail=None):
    try:
        return fn()
    except AcquisitionRefused as exc:
        if fail is not None:
            return fail(str(exc), None)
        print(f"litor: {exc}", file=sys.stderr)
        return exc.exit_code
