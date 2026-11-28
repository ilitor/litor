from __future__ import annotations

import atexit
import concurrent.futures
import os
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path

from server import winjob
from litor_ctl import procs

_REAL_POPEN = subprocess.Popen
LINUX = sys.platform.startswith("linux")
MODE = (os.environ.get("LITOR_LIFELINE") or "").strip().lower()

_libc = None
if LINUX:
    try:
        import ctypes
        _libc = ctypes.CDLL(None, use_errno=True)
        _libc.prctl.argtypes = (ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong)
    except (OSError, AttributeError):
        _libc = None

PR_SET_PDEATHSIG = 1

_anchor: _Anchor | None = None
_anchor_lock = threading.Lock()

def _the_anchor() -> _Anchor:
    global _anchor
    with _anchor_lock:
        if _anchor is None:
            _anchor = _Anchor()
        return _anchor

def _die_with_parent(parent: int, then=None):
    def run() -> None:
        _libc.prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
        if os.getppid() != parent:
            os.kill(os.getpid(), signal.SIGKILL)
        if then is not None:
            then()
    return run

_WATCHER = r'''
pid, token = int(sys.argv[1]), sys.argv[2]
for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
    signal.signal(s, signal.SIG_IGN)               # it ends with its pipe, not with the terminal
os.set_blocking(0, True)
data = b""
while True:
    chunk = os.read(0, 16)
    if not chunk:
        break
    data += chunk
    if b"x" in data:                                # released: the child is gone or was ended on purpose
        sys.exit(0)
'''

_watchers: dict[int, subprocess.Popen] = {}
_watchers_lock = threading.Lock()

def _start_token(pid: int) -> str:
    if sys.platform.startswith("linux"):
        try:
            fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            rest = fields[fields.rindex(")") + 2:].split()
            return "" if rest[0] == "Z" else "l:" + rest[19]
        except (OSError, ValueError, IndexError):

            if os.path.exists("/proc/self/stat"):
                return ""
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, stdin=subprocess.DEVNULL, text=True,
                             timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""
    return "" if not out else "p:" + out

def mechanism() -> str:
    if os.name == "nt":
        return "job"
    if LINUX and _libc is not None and MODE != "watcher":
        return "pdeathsig"
    return "watcher"

_children: set = set()
_children_lock = threading.Lock()

atexit.register(end_children)

def _after_exit(child: subprocess.Popen, token: str | None) -> None:
    child.wait()
    with _children_lock:
        _children.discard(child)
    release(child)
    if token is not None:
        procs.drop_record(child.pid, token)

ISOLATED_ROLES = ("engine", "vision")

def _own_group(then=None):
    def run() -> None:
        os.setpgid(0, 0)
        if then is not None:
            then()
    return run

_console_handler = None

def install_stop_handlers(request_stop, finished: threading.Event | None = None) -> None:
    def in_main(reason: str):
        def handler(signum, frame):
            request_stop(reason)
        return handler
    for name, reason in (("SIGTERM", "sigterm"), ("SIGHUP", "sighup"), ("SIGBREAK", "sigbreak")):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:

            if name == "SIGHUP" and signal.getsignal(sig) == signal.SIG_IGN:
                continue
            signal.signal(sig, in_main(reason))
        except (ValueError, OSError):
            pass
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    events = {2: "console-close", 5: "logoff", 6: "shutdown"}
    prototype = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

    def on_console_event(event: int) -> bool:
        reason = events.get(event)
        if reason is None:
            return False
        request_stop(reason)
        if finished is not None:
            finished.wait(4.5)
        return True

    global _console_handler
    _console_handler = prototype(on_console_event)
    ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_handler, True)
