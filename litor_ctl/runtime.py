from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

from litor_ctl.private_files import private_mkdir as _private_mkdir
from litor_ctl.childenv import arena_env, limit_own_arenas, quiet_crash_env
import argparse
import errno
import hashlib
import json
import os
import re
import secrets
import signal
import socket
import stat
import subprocess
import sys
import threading
import uuid
from pathlib import Path

try:
    import fcntl
except ImportError:
    fcntl = None

from litor_ctl import owner_transport, paths, posix_owner, private_files, procs, profiles, readiness, winproc
from server import launch_identity
from litor_ctl.profiles import ProfileError

MAX_MESSAGE = 64 * 1024
ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
_STARTED_HOSTS: dict[str, subprocess.Popen] = {}

def _is_private(details: os.stat_result, path: Path) -> bool:
    if WINDOWS:
        try:
            return private_files.is_unshared(path)
        except OSError:
            return False
    return not posix_owner.owner_only_wrong(path, details)

def _lock_file(descriptor: int, *, exclusive: bool) -> bool:
    if WINDOWS:
        return winproc.try_lock(descriptor, exclusive=exclusive)
    try:
        fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            return False
        raise
    return True

def _unlock_file(descriptor: int) -> None:
    if WINDOWS:
        winproc.unlock(descriptor)

def _make_private(base: Path) -> None:
    try:
        private_files.restrict_to_current_user(base, directory=True)
    except OSError:
        pass
    if _is_private(None, base):
        return
    try:
        private_files.repair_access(base, tree=False)
    except OSError:
        pass

_NO_ACL_WARNED: set[str] = set()

def _warn_no_acls(base: Path) -> None:
    if str(base) not in _NO_ACL_WARNED:
        _NO_ACL_WARNED.add(str(base))
        print(f"[litor] {base} is on a drive that has no file permissions (FAT or exFAT), so other accounts on this PC could "
              f"read what Litor keeps there. Use a drive formatted as NTFS if that matters.", file=sys.stderr, flush=True)

def acquire_activity_lease(*, shared: bool) -> int:
    directory = runtime_dir()
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(directory / ".activity.lock", flags, 0o600)
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode) or not _is_private(details, directory / ".activity.lock"):
            raise ProfileError("runtime activity lock must be owner-only", 5)
        if not _lock_file(descriptor, exclusive=not shared):
            raise ProfileError("a managed runtime or calibration owns the local engine lease", 6)
        return descriptor
    except BaseException:
        if "descriptor" in locals():
            os.close(descriptor)
        raise

def _paths(name: str) -> tuple[Path, Path, Path]:
    directory = runtime_dir()
    digest = hashlib.sha256((str(directory) + "\0" + name).encode("utf-8")).hexdigest()[:16]

    address = owner_transport.address_for(directory, name)
    return directory / f"{name}.json", address, directory / f"{name}.host.log"

def _read_state(name: str, pending_ok: bool = False) -> dict | None:
    path, socket_path, _ = _paths(_name(name))
    try:
        details = path.lstat()
    except FileNotFoundError:
        return None
    if pending_ok and stat.S_ISREG(details.st_mode) and details.st_size == 0:
        return None
    if not stat.S_ISREG(details.st_mode) or not _is_private(details, path) or details.st_size > 16 * 1024:
        raise ProfileError("runtime state file is not private or is invalid", 5)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError, ValueError):
        if pending_ok:
            return None
        raise ProfileError("runtime state file is unreadable", 5) from None

    address_ok = bool(re.fullmatch(r"tcp:127\.0\.0\.1:[1-9][0-9]{0,4}", str(state.get("socket", "")))) \
        if WINDOWS and isinstance(state, dict) else (isinstance(state, dict) and state.get("socket") == socket_path)
    if not isinstance(state, dict) or state.get("schema_version") != 1 or state.get("profile") != name or \
            not address_ok or not isinstance(state.get("token"), str) or \
            not re.fullmatch(r"[0-9a-f]{64}", state["token"]):
        raise ProfileError("runtime state file has an unsupported shape", 5)
    return state

def _child_marker(name: str, token: str) -> Path:
    return runtime_dir() / f"{name}-{token}.child.json"

def _pid_exists(pid: int, started: int | None = None) -> bool:
    if WINDOWS:
        return winproc.pid_alive(pid, started)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True

_MARKER_SLACK = 2.0

def _child_present(child: dict, written: float | None = None) -> bool:
    started = child.get("started") if type(child.get("started")) is int else None
    if not _pid_exists(child["pid"], started):
        return False
    if started is None and written is not None:
        created = procs.started_epoch(child["pid"])
        if created is not None and created > written + _MARKER_SLACK:
            return False
    if WINDOWS and started is None:
        image = winproc.process_image(child["pid"])
        if image is not None:
            name = os.path.basename(image).lower()
            if "python" not in name and "litor" not in name:
                return False
    return True

def _host_lease_active(name: str) -> bool:
    path, _, _ = _paths(name)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        if not _lock_file(descriptor, exclusive=True):
            return True
        _unlock_file(descriptor)
        return False
    finally:
        os.close(descriptor)

def status(name: str) -> dict:
    state = _read_state(name)
    if state is None:
        return {"ok": True, "profile": name, "state": "stopped"}
    try:
        active = _host_lease_active(name)
    except FileNotFoundError:
        return {"ok": True, "profile": name, "state": "stopped"}
    if not active:
        return {"ok": False, "profile": name, "state": "stale", "error": "owner_host_lost",
                "next_action": "runtime start will recover after the owned child exits", "exit_code": 6}
    return _rpc(name, "status")

def _ready_pid_is_child(ready_pid, child_pid: int) -> bool:
    if type(ready_pid) is not int or ready_pid <= 0:
        return False
    if ready_pid == child_pid:
        return True
    if not WINDOWS:
        return False
    current = ready_pid
    for _ in range(3):
        parent = procs.parent_of(current)
        if parent is None or parent <= 0:
            return False
        if parent == child_pid:
            return True
        current = parent
    return False

CHILD_EXIT_GRACE = 10.0
DIE_WITH_MISSES = 3
STATUS_RPC_TIMEOUT = 10.0
VERIFY_BUDGET = 180.0
STOP_KILL_GRACE = 8.0
STOP_REAP_WAIT = 10.0
def _progress(on_status, first: dict):
    if on_status is not None:
        try:
            on_status(first)
        except Exception:
            return None
    return on_status

def _owner_alive(name: str) -> bool:
    try:
        if _read_state(name) is None:
            return False
        return _host_lease_active(name)
    except (ProfileError, OSError):
        return False

def _stop_lost(name: str) -> dict | None:
    try:
        state = _read_state(name)
    except ProfileError:
        state = None
    if state is not None:
        try:
            if _host_lease_active(name):
                return None
        except FileNotFoundError:
            state = None
    outcome = procs.end_leftovers(profile=name)
    recovered = False
    if state is not None:
        recovered = _recover_stale(name, wait=20)
    if state is None and not any(outcome[key] for key in ("ended", "stuck", "unverifiable")):
        return None
    stuck = bool(outcome["stuck"] or outcome["unverifiable"])
    return {"ok": not stuck, "profile": name, "state": "failed" if stuck else "stopped", "recovered": recovered,
            "ended": outcome["ended"], "leftover_unverified": outcome["unverifiable"],
            "exit_code": 6 if stuck else 0,
            **({"error": "leftover_process_not_ended"} if stuck else {})}

if __name__ == "__main__":
    raise SystemExit(main())
