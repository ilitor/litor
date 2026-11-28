from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

NEXT = "Pick another folder, for example one on a drive you own, like D:\\Litor-models. Nothing was downloaded or changed."
NEXT_POSIX = "Pick another folder you own, for example ~/litor-models. Nothing was downloaded or changed."

_WIN_BAD = re.compile(r'[<>"|?*\x00-\x1f]')
_POSIX_SYSTEM = ("/bin", "/boot", "/dev", "/etc", "/lib", "/lib32", "/lib64", "/proc", "/root", "/run", "/sbin", "/sys", "/usr", "/var/lib", "/System",
                 "/Library", "/private/etc")

_POSIX_MOUNTS = ("/run/media",)
SAID_NOTHING_CHANGED = "Nothing was downloaded or changed."

def _next() -> str:
    return NEXT if os.name == "nt" else NEXT_POSIX

def _system_roots() -> list[str]:
    if os.name != "nt":
        return list(_POSIX_SYSTEM)
    roots = []
    for var in ("SystemRoot", "windir", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        value = os.environ.get(var)
        if value:
            roots.append(value)
    drive = os.environ.get("SystemDrive", "C:")
    roots += [drive + "\\Windows", drive + "\\Program Files", drive + "\\Program Files (x86)"]
    return roots

def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path)).rstrip("\\/")

def _inside(path: str, root: str) -> bool:
    p, r = _norm(path), _norm(root)
    return p == r or p.startswith(r + os.sep)

def _is_system(full: str) -> bool:
    for root in _system_roots():
        if not _inside(full, root) or _inside(full, os.path.expanduser("~")):
            continue
        if any(_inside(full, mount) and _norm(full) != _norm(mount) for mount in _POSIX_MOUNTS):
            continue
        return True
    return False

def _can_write(folder: Path) -> bool:
    probe = folder / f".litor-write-test-{uuid.uuid4().hex[:8]}"
    try:
        with open(probe, "wb") as fh:
            fh.write(b"x")
    except OSError:
        return False
    try:
        probe.unlink()
    except OSError:
        pass
    return True

def words(problem_: tuple[str, str]) -> str:
    return f"{problem_[0]} {problem_[1]}".strip()

def without_nothing_changed(problem_: tuple[str, str]) -> str:
    what, nxt = problem_
    if nxt.endswith(SAID_NOTHING_CHANGED):
        nxt = nxt[: -len(SAID_NOTHING_CHANGED)]
    return f"{what} {nxt}".strip()
