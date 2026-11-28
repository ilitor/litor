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

HELPER_GONE = "The helper program that runs this model stopped by itself, or does not answer."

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

def _supported() -> None:
    if os.name == "nt" or (os.name == "posix" and hasattr(socket, "AF_UNIX")):
        return
    raise ProfileError("managed runtime has no qualified local control transport on this platform", 5)

def _name(value: str) -> str:
    if not profiles.PROFILE_ID.fullmatch(value):
        raise ProfileError("runtime commands require a saved profile name")
    return value

def runtime_dir() -> Path:
    _supported()
    override = os.environ.get("LITOR_RUNTIME_DIR")
    if override:
        base = Path(override).expanduser()
    else:
        base = paths.state_base() / "runtime"
    if not base.is_absolute():
        raise ProfileError("LITOR_RUNTIME_DIR must be absolute")
    existed = base.exists()
    _private_mkdir(base, parents=True, exist_ok=True)
    details = base.lstat()
    if WINDOWS and stat.S_ISDIR(details.st_mode):
        if not private_files.volume_has_acls(base):
            _warn_no_acls(base)
            return base
        if not existed:
            _make_private(base)
        if not _is_private(details, base):

            _make_private(base)
            try:
                details = base.lstat()
            except OSError:
                pass
    if not stat.S_ISDIR(details.st_mode) or not _is_private(details, base):
        raise ProfileError(_not_private_message(base), 5)
    return base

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

def _not_private_message(base: Path) -> str:
    if WINDOWS:
        try:
            names = private_files.who_can_reach(base) if base.is_dir() else []
            readable = True
        except OSError:
            names, readable = [], False
        if not readable:
            return (f"Litor cannot read the permissions of {base}, the folder where it keeps its running state. Run Litor once as "
                    f"yourself (not as administrator), or delete that folder: Litor makes a private one again.")
        who = ", ".join(names) if names else "other accounts"
        return (f"Litor keeps its running state in {base}, and {who} can open that folder. Litor could not change that. "
                f"Right-click the folder, choose Properties > Security, and remove those accounts (or delete the folder: Litor "
                f"makes a private one again).")
    return "runtime directory must be owner-only (mode 0700)"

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

def active_managed_instances() -> list[dict]:
    directory = runtime_dir()
    names = [path.stem for path in directory.glob("*.json") if profiles.PROFILE_ID.fullmatch(path.stem)]
    if len(names) > 64:
        raise ProfileError("too many managed runtime records to verify exclusive access", 6)
    active = []
    for name in names:
        current = status(name)
        if current.get("state") != "stopped":
            active.append({"profile": name, "state": current.get("state", "unknown")})
    return active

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

def _write_new(path: Path, data: bytes) -> int:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:

        if not _lock_file(descriptor, exclusive=True):
            raise OSError(errno.EWOULDBLOCK, "the runtime lease is held")
        with os.fdopen(os.dup(descriptor), "wb") as stream:
            stream.write(data)
            stream.flush()
        os.fsync(descriptor)
        return descriptor
    except BaseException:
        os.close(descriptor)
        path.unlink(missing_ok=True)
        raise

def _rpc(name: str, command: str, *, timeout: float = 5, params: dict | None = None) -> dict:
    state = _read_state(name)
    if state is None:
        raise ProfileError("runtime is not managed or is stopped", 3)
    request = {"token": state["token"], "command": command}
    if params:
        request.update(params)
    raw = (json.dumps(request) + "\n").encode("utf-8")

    try:
        client = owner_transport.connect(state["socket"], timeout=timeout)
    except OSError:
        raise ProfileError(HELPER_GONE, 3) from None
    try:
        try:
            client.sendall(raw)
            answer = bytearray()
            while len(answer) <= MAX_MESSAGE:
                chunk = client.recv(4096)
                if not chunk:
                    break
                answer.extend(chunk)
                if b"\n" in chunk:
                    break
        except socket.timeout:
            raise ProfileError("runtime operation wait expired; inspect runtime status", 8) from None
        except OSError:
            raise ProfileError(HELPER_GONE, 3) from None
    finally:
        client.close()
    if len(answer) > MAX_MESSAGE:
        raise ProfileError("runtime control response is too large", 6)
    try:
        result = json.loads(answer.split(b"\n", 1)[0])
    except (ValueError, UnicodeError):
        raise ProfileError("runtime control returned an invalid response", 6) from None
    if not isinstance(result, dict) or type(result.get("ok")) is not bool:
        raise ProfileError("runtime control returned an invalid response", 6)
    return result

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

def _start_candidate(name: str) -> tuple[dict, str]:
    from litor_cli.cli import _launch_plan
    plan, _ = _launch_plan(name)
    digest = hashlib.sha256(Path(plan["source_config"]).read_bytes()).hexdigest()
    return plan, digest

def _engine_preflight(plan: dict) -> None:
    try:
        cfg = json.loads(Path(plan["source_config"]).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, KeyError, TypeError):
        return
    if not isinstance(cfg, dict):
        return
    from litor_ctl import engine_component
    if not engine_component.is_reference(cfg.get("exe")):
        return
    try:
        engine_component.expand(cfg["exe"], cfg)
    except engine_component.EngineMissing as exc:
        raise ProfileError(str(exc), exc.exit_code) from None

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

def _check_start_candidate(name: str, expected_profile_revision: str | None,
                           expected_source_sha256: str | None) -> tuple[dict, str]:
    plan, digest = _start_candidate(name)
    if expected_profile_revision is not None and plan["profile_revision"] != expected_profile_revision:
        raise ProfileError("profile_changed_after_start_plan", 6)
    if expected_source_sha256 is not None and digest != expected_source_sha256:
        raise ProfileError("source_changed_after_start_plan", 6)
    return plan, digest

CHILD_EXIT_GRACE = 10.0
DIE_WITH_MISSES = 3
STATUS_RPC_TIMEOUT = 10.0
VERIFY_BUDGET = 180.0
STOP_KILL_GRACE = 8.0
STOP_REAP_WAIT = 10.0
MAX_START_WAIT = 1800

_NO_ROOM = re.compile(r"out of memory|not enough (?:free |graphics |gpu |video )?memory|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|"
                      r"hipErrorOutOfMemory|cannot allocate memory|MemoryError|address already in use|port .* (?:in use|busy)", re.I)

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

def plan_stop(name: str) -> dict:
    current = status(_name(name))
    if current.get("state") not in ("ready", "starting", "failed") or not current.get("owner_id"):
        return {"ok": False, "profile": name, "state": current.get("state", "unknown"),
                "error": "runtime_not_owned", "exit_code": 6}
    return {"ok": True, "plan": {"profile": name, "state": current["state"],
                                 "owner_id": current["owner_id"],
                                 "instance_id": current.get("instance_id"),
                                 "profile_revision": current.get("profile_revision"),
                                 "would_drain": False, "would_stop": False}}

def stop(name: str, *, timeout: float = 330,
         expected_owner_id: str | None = None,
         expected_instance_id: str | None = None) -> dict:
    if not 1 <= timeout <= 600:
        raise ProfileError("stop wait must be 1..600 seconds")
    name = _name(name)
    if expected_owner_id is not None and (not isinstance(expected_owner_id, str) or
            not re.fullmatch(r"[0-9a-f]{32}", expected_owner_id)):
        raise ProfileError("expected owner ID must be 32 lowercase hex characters")
    if expected_instance_id is not None and (not isinstance(expected_instance_id, str) or
            not re.fullmatch(r"[0-9a-f]{32}", expected_instance_id)):
        raise ProfileError("expected instance ID must be 32 lowercase hex characters")
    params = {"expected_owner_id": expected_owner_id,
              "expected_instance_id": expected_instance_id}
    lost = _stop_lost(name)
    if lost is not None:
        return lost
    result = _rpc(name, "stop", timeout=timeout, params=params)
    if not result["ok"]:
        return result
    owned = _STARTED_HOSTS.pop(name, None)
    if owned is not None:
        try:
            owned.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _STARTED_HOSTS[name] = owned
    return result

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

def recover_lost(name: str) -> dict | None:
    return _stop_lost(_name(name))

def cleanup(profile: str | None = None) -> dict:
    if profile is not None:
        profile = _name(profile)
    outcome = procs.end_leftovers(profile=profile)
    if profile is not None:
        try:
            if _read_state(profile) is not None and not _host_lease_active(profile):
                outcome["recovered"] = _recover_stale(profile, wait=20)
        except (ProfileError, FileNotFoundError):
            pass
    stuck = bool(outcome["stuck"] or outcome["unverifiable"])
    return {"ok": not stuck, "state": "cleaned" if not stuck else "failed", **outcome,
            "exit_code": 6 if stuck else 0}

def verify(name: str, *, timeout: float = 300, load: bool = False,
           expected_owner_id: str | None = None,
           expected_instance_id: str | None = None) -> dict:
    if not 1 <= timeout <= 600 or type(load) is not bool:
        raise ProfileError("verify wait must be 1..600 seconds and load must be true or false")
    for label, identity in (("owner", expected_owner_id), ("instance", expected_instance_id)):
        if identity is not None and (not isinstance(identity, str) or
                                     not re.fullmatch(r"[0-9a-f]{32}", identity)):
            raise ProfileError(f"expected {label} ID must be 32 lowercase hex characters")
    return _rpc(_name(name), "verify", timeout=timeout + 5,
                params={"wait": timeout, "load": load,
                        "expected_owner_id": expected_owner_id,
                        "expected_instance_id": expected_instance_id})

if __name__ == "__main__":
    raise SystemExit(main())
