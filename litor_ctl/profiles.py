from __future__ import annotations

from litor_ctl.private_files import private_mkdir as _private_mkdir
import hashlib
import json
import math
import os
import re
import shlex
import stat
import subprocess
import tempfile
from litor_ctl import atomic as _atomic_mod
from contextlib import contextmanager
from pathlib import Path

PROFILE_ID = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
class ProfileError(ValueError):

    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.exit_code = exit_code

def profile_dir() -> Path:
    explicit = os.environ.get("LITOR_PROFILE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Roaming") / "Litor" / "profiles"
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "litor" / "profiles"

def _name(name: str) -> str:
    if not PROFILE_ID.fullmatch(name):
        raise ProfileError("profile name must start with a lowercase letter and use only a-z, 0-9, _ or -")
    return name

def _path(name: str) -> Path:
    return profile_dir() / f"{_name(name)}.json"

def _bytes(profile: dict) -> bytes:
    return (json.dumps(profile, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")

def _revision(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]

def _launch_preset_of(name: str) -> str | None:
    if name.startswith("launch-"):
        return None
    try:
        candidate = f"launch-{name}"
        return candidate if _path(candidate).is_file() else None
    except (ProfileError, OSError, ValueError):
        return None

def list_profiles() -> list[dict]:
    directory = profile_dir()
    if not directory.exists():
        return []
    result = []
    for path in sorted(directory.glob("*.json")):
        if not PROFILE_ID.fullmatch(path.stem):
            continue
        try:
            profile, revision = load(path.stem)
            result.append({"id": path.stem, "revision": revision, "source_config": profile["source_config"]})
        except ProfileError as exc:
            result.append({"id": path.stem, "error": str(exc)})
    return result

def history(name: str) -> list[dict]:
    _name(name)
    directory = profile_dir() / ".history" / name
    entries = []
    if directory.exists():
        for path in directory.glob("*.json"):
            if re.fullmatch(r"[0-9a-f]{16}", path.stem) and path.is_file() and not path.is_symlink():
                entries.append({"revision": path.stem, "saved_at": path.stat().st_mtime})
    _, current = load(name)
    return [{"revision": current, "current": True},
            *sorted((item for item in entries if item["revision"] != current),
                    key=lambda item: item["saved_at"], reverse=True)]

def resolve(ref: str) -> tuple[Path, dict | None, str | None]:
    path = Path(ref).expanduser()
    if path.suffix.lower() == ".json" or path.is_absolute() or "/" in ref or "\\" in ref:
        return path.resolve(), None, None
    profile, revision = load(ref)
    return Path(profile["source_config"]), profile, revision
