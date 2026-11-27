from __future__ import annotations

from litor_ctl.private_files import private_mkdir as _private_mkdir
import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from litor_ctl import paths
from litor_ctl import atomic as _atomic_mod

WINDOWS = os.name == "nt"
SCHEMA = 1
try:
    import psutil
except ImportError:
    psutil = None

def parent_of(pid: int) -> int | None:
    if sys.platform.startswith("linux"):
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            return int(raw[raw.rindex(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            return None
    if psutil is not None:
        try:
            return psutil.Process(pid).ppid()
        except (psutil.Error, OSError):
            return None
    return None

def exe_path(pid: int) -> str | None:
    if sys.platform.startswith("linux"):
        try:
            return os.readlink(f"/proc/{pid}/exe")
        except OSError:
            return None
    if psutil is not None:
        try:
            return psutil.Process(pid).exe() or None
        except (psutil.Error, OSError):
            return None
    return None

def same_file(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))

@dataclass(frozen=True)
class Ident:
    pid: int
    token: str
    cmd: tuple[str, ...]

def procs_dir(create: bool = True) -> Path:
    base = paths.state_base() / "procs"
    if create and not base.exists():
        _private_mkdir(base, parents=True, exist_ok=True)
        if WINDOWS:
            from litor_ctl import private_files
            private_files.restrict_to_current_user(base, directory=True)
    return base

def drop_record(pid: int, token: str | None = None) -> None:
    path = procs_dir(create=False) / f"{pid}.json"
    try:
        if token is not None:
            record = _load(path)
            if record is None or record["token"] != token:
                return
        path.unlink(missing_ok=True)
    except OSError:
        pass

def _load(path: Path) -> dict | None:
    try:
        if path.stat().st_size > 16 * 1024:
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ok = (isinstance(record, dict) and record.get("schema") == SCHEMA and type(record.get("pid")) is int and
          isinstance(record.get("token"), str) and isinstance(record.get("cmd"), list) and
          all(isinstance(part, str) for part in record["cmd"]) and isinstance(record.get("parent"), dict) and
          type(record["parent"].get("pid")) is int and isinstance(record["parent"].get("token"), str))
    return record if ok else None

def records(profile: str | None = None) -> list[dict]:
    base = procs_dir(create=False)
    if not base.is_dir():
        return []
    found = []
    for path in sorted(base.glob("*.json")):
        record = _load(path)
        if record is None:
            continue
        if profile is None or record.get("profile") == profile:
            found.append(record)
    return found

def _short_name(path: str) -> str | None:
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
        return os.path.basename(buf.value) if 0 < n < len(buf) else None
    except (AttributeError, OSError, ValueError):
        return None

def _name_may_be(name: str, base: str, short: str | None) -> bool:
    n = name.lower()
    if n == base or (short is not None and n == short):
        return True
    stem = n.split("~", 1)[0] if "~" in n else ""
    return bool(stem) and base.replace(" ", "").startswith(stem)

def _engine_candidates(engine_exe: str):
    full = ["pid", "ppid", "cmdline", "create_time"]
    if not WINDOWS:
        yield from psutil.process_iter(full)
        return
    import ntpath
    base = ntpath.basename(str(engine_exe)).lower()
    short = (_short_name(engine_exe) or "").lower() or None
    for p in psutil.process_iter(["pid", "name"]):
        name = p.info.get("name")
        if name and not _name_may_be(name, base, short):
            continue
        try:
            p.info = p.as_dict(attrs=full)
        except (psutil.Error, OSError):
            continue
        yield p

