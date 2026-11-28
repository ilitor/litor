from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

POSIX = os.name == "posix"
_NOTED: set[str] = set()

def owner_only_wrong(path: str | os.PathLike, details: os.stat_result) -> bool:
    if not POSIX:
        return False
    if details.st_uid != os.getuid():
        return True
    if not stat.S_IMODE(details.st_mode) & 0o077:
        return False
    if stat.S_ISLNK(details.st_mode):
        return True
    want = 0o700 if stat.S_ISDIR(details.st_mode) else 0o600
    try:
        os.chmod(path, want)
        after = os.lstat(path)
    except (OSError, NotImplementedError):
        after = None
    if after is not None and after.st_uid == os.getuid() and not stat.S_IMODE(after.st_mode) & 0o077:
        return False

    folder = str(path if stat.S_ISDIR(details.st_mode) else Path(path).parent)
    if folder not in _NOTED:
        _NOTED.add(folder)
        print(f"litor: {folder} is on a drive that cannot keep files private to your account (a Windows drive seen from Linux, "
              "a USB stick or a network share). Litor goes on; keep your data on the Linux disk to make it private.", file=sys.stderr)
    return False

def _owner_name(uid: int) -> str:
    try:
        import pwd
        return pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError):
        return f"user {uid}"

def fix_target(path: str | os.PathLike) -> Path:
    target = Path(path)
    home = Path.home()
    uid = os.getuid()
    best = target
    current = target
    for _ in range(6):
        parent = current.parent
        if parent == current or parent == home or parent == Path(parent.anchor):
            break
        try:
            if parent.lstat().st_uid == uid:
                break
        except OSError:
            break
        best = parent
        current = parent
    return best

def owner_only_text(text: str, path: str | os.PathLike) -> str:
    if not POSIX:
        return text
    try:
        owner = os.lstat(path).st_uid
    except OSError:
        return text
    if owner == os.getuid():
        return text
    subject = text.split(" must ")[0].split(" is not ")[0].strip()
    target = fix_target(path)
    return (f"{subject} belongs to {_owner_name(owner)}, not to you (usually from running Litor once with sudo). "
            f"Run this once, then try again: sudo chown -R \"$USER\" {target}")
