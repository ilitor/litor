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

def problem(raw: str | os.PathLike | None) -> tuple[str, str] | None:
    text = os.fspath(raw).strip().strip('"') if raw else ""
    if not text:
        return None
    if _WIN_BAD.search(text.replace("\\\\?\\", "", 1)) or (os.name == "nt" and ":" in text[2:] and not text.startswith("\\\\?\\")):
        return (f"This does not look like one folder path: {text}.",
                "Type one full path, like D:\\Litor-models, with nothing else in front of or behind it. Nothing was downloaded or changed."
                if os.name == "nt" else "Type one full path, like ~/litor-models. Nothing was downloaded or changed.")
    path = Path(text).expanduser()
    if not path.is_absolute():
        return (f"This is not a full path: {text}.",
                "Type the whole path, starting with the drive, like D:\\Litor-models. Nothing was downloaded or changed."
                if os.name == "nt" else "Type the whole path, starting with /, like /data/litor-models. Nothing was downloaded or changed.")
    full = os.path.abspath(path)
    if _is_system(full):
        return (f"{full} is a system folder, and Litor should not keep model files there.", _next())
    try:
        if path.exists():
            if not path.is_dir():
                return (f"{full} is a file, not a folder.", _next())
            if not _can_write(path):
                return (f"Litor cannot write to {full}: Windows or the folder's owner does not allow it." if os.name == "nt"
                        else f"Litor cannot write to {full}: you do not have permission.", _next())
            return None
        above = path
        while not above.exists():
            if above.parent == above:
                return (f"The drive or folder for {full} is not there. Check the spelling, and that the drive is connected.", _next())
            above = above.parent
        if not above.is_dir():
            return (f"{above} is a file, so {full} cannot be created inside it.", _next())
        if not _can_write(above):
            return (f"{full} does not exist yet and cannot be created: Litor cannot write to {above}.", _next())
    except OSError as e:
        return (f"Litor cannot look at {full} ({type(e).__name__}).", _next())
    return None

def words(problem_: tuple[str, str]) -> str:
    return f"{problem_[0]} {problem_[1]}".strip()

def without_nothing_changed(problem_: tuple[str, str]) -> str:
    what, nxt = problem_
    if nxt.endswith(SAID_NOTHING_CHANGED):
        nxt = nxt[: -len(SAID_NOTHING_CHANGED)]
    return f"{what} {nxt}".strip()
