from __future__ import annotations

from litor_ctl.private_files import private_mkdir as _private_mkdir
import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from litor_ctl import profiles
from litor_ctl.profiles import ProfileError
from litor_ctl import posix_owner

MAX_BYTES = 64 * 1024

def _identity(profile: str, name: str) -> tuple[str, str]:
    if not profiles.PROFILE_ID.fullmatch(profile) or not profiles.PROFILE_ID.fullmatch(name):
        raise ProfileError("recipe profile and name must use lowercase letters, digits, _ or -")
    return profile, name

def _directory(profile: str, *, create: bool = False) -> Path:
    profiles.load(profile)
    base = profiles.profile_dir()
    directory = base / ".ops" / profile
    for path in (base, directory.parent):
        if not path.exists() and not path.is_symlink():
            continue
        details = path.lstat()
        if not stat.S_ISDIR(details.st_mode):
            raise ProfileError("recipe directory must not be a symlink", 5)
        if os.name == "posix" and (posix_owner.owner_only_wrong(path, details)):
            raise ProfileError(posix_owner.owner_only_text("recipe directory must be owner-only (mode 0700)", path), 5)
    if create:
        _private_mkdir(directory.parent, exist_ok=True)
        _private_mkdir(directory, exist_ok=True)
    if directory.exists() or directory.is_symlink():
        details = directory.lstat()
        if not stat.S_ISDIR(details.st_mode):
            raise ProfileError("recipe directory must not be a symlink", 5)
        if os.name == "posix" and (posix_owner.owner_only_wrong(directory, details)):
            raise ProfileError(posix_owner.owner_only_text("recipe directory must be owner-only (mode 0700)", directory), 5)
    return directory

def _path(profile: str, name: str, *, create: bool = False) -> Path:
    _identity(profile, name)
    return _directory(profile, create=create) / f"{name}.json"

def _lock_name(profile: str) -> str:
    return "ops" + hashlib.sha256(profile.encode("utf-8")).hexdigest()[:24]

def _history_dir(profile: str, name: str, *, create: bool = False) -> Path:
    root = _path(profile, name).parent / ".history"
    directory = root / name
    for path in (root, directory):
        if path.is_symlink():
            raise ProfileError("recipe history directory must not be a symlink", 5)
    if create:
        _private_mkdir(root, exist_ok=True)
        _private_mkdir(directory, exist_ok=True)
    for path in (root, directory):
        if path.exists():
            details = path.lstat()
            if not stat.S_ISDIR(details.st_mode) or (os.name == "posix" and
                    (posix_owner.owner_only_wrong(path, details))):
                raise ProfileError(posix_owner.owner_only_text("recipe history directory must be owner-only", path), 5)
    return directory

def _bytes(recipe: dict) -> bytes:
    return (json.dumps(recipe, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")

def save(profile: str, name: str, proposed: dict, expected_revision: str) -> tuple[dict, str]:
    _validate(proposed, profile, name)
    with profiles._lock(_lock_name(profile)):
        current, revision = load(profile, name)
        if revision != expected_revision:
            raise ProfileError("recipe changed during edit; reload it before saving", 6)
        if current == proposed:
            return current, revision
        path = _path(profile, name)
        old = path.read_bytes()
        if profiles._revision(old) != revision:
            raise ProfileError("recipe changed during edit; reload it before saving", 6)
        history_dir = _history_dir(profile, name, create=True)
        backup = history_dir / f"{revision}.json"
        if backup.exists() or backup.is_symlink():
            details = backup.lstat()
            if not stat.S_ISREG(details.st_mode) or (os.name == "posix" and
                    (posix_owner.owner_only_wrong(backup, details))) or \
                    backup.read_bytes() != old:
                raise ProfileError("recipe history conflicts with the saved revision", 5)
        else:
            profiles._atomic(backup, old)
        profiles._atomic(path, _bytes(proposed))
    return load(profile, name)

def history(profile: str, name: str) -> list[dict]:
    _, current = load(profile, name)
    directory = _history_dir(profile, name)
    entries = []
    if directory.exists():
        for path in directory.glob("*.json"):
            if re.fullmatch(r"[0-9a-f]{16}", path.stem) and path.is_file() and not path.is_symlink():
                entries.append({"revision": path.stem, "saved_at": path.stat().st_mtime})
    return [{"revision": current, "current": True},
            *sorted((item for item in entries if item["revision"] != current),
                    key=lambda item: item["saved_at"], reverse=True)]

