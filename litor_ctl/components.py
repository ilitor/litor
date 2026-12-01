from __future__ import annotations

import hashlib
import json
import re
import shutil
import stat
import tarfile
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

SCHEMA_VERSION = 1

from litor_ctl import atomic as _atomic_mod

KINDS = ("application", "runtime", "agent-runtime", "tuning", "engine", "prepared-data")

@dataclass
class Component:

    id: str
    version: str
    kind: str
    backend: str | None
    platforms: tuple[str, ...]
    artifacts: tuple[Artifact, ...]
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    license: str = ""
    notes: str = ""

    entrypoint: str | None = None

    @property
    def cache_key(self) -> str:
        joined = "|".join(f"{a.name}:{a.sha256}" for a in sorted(self.artifacts, key=lambda a: a.name))
        return hashlib.sha256(f"{self.id}@{self.version}|{joined}".encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["schema_version"] = SCHEMA_VERSION
        data["cache_key"] = self.cache_key
        return data

def _is_unsafe_member(name: str) -> str | None:
    if not name or name in (".", "./"):
        return "an empty member name"
    if "\x00" in name:
        return "a NUL byte in the name"

    normalised = name.replace("\\", "/")
    if normalised.startswith("/"):
        return "an absolute path"
    if re.match(r"^[A-Za-z]:", normalised):
        return "a drive-letter path"
    if normalised.startswith("//"):
        return "a UNC path"
    parts = PurePosixPath(normalised).parts
    if any(part == ".." for part in parts):
        return "a '..' segment"
    return None

def _check_member_within(destination: Path, member_name: str) -> Path:
    unsafe = _is_unsafe_member(member_name)
    if unsafe:
        raise UnsafeArchive(f"the archive contains {unsafe}: {member_name!r}")
    target = (destination / member_name.replace("\\", "/")).resolve()
    root = destination.resolve()
    if target != root and root not in target.parents:
        raise UnsafeArchive(f"the archive member {member_name!r} would land outside the destination")
    return target

def _tar_mode(fmt: str) -> str:
    return {"tar.gz": "r:gz", "tar.xz": "r:xz", "tar.bz2": "r:bz2", "tar": "r:"}[fmt]

def _members(archive: Path, fmt: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if fmt == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                out.append((info.filename, "dir" if info.is_dir() else "file"))
        return out
    with tarfile.open(archive, _tar_mode(fmt)) as tar:
        for member in tar.getmembers():
            if member.isdir():
                kind = "dir"
            elif member.isfile():
                kind = "file"
            elif member.issym():
                kind = "symlink"
            elif member.islnk():
                kind = "hardlink"
            elif member.ischr() or member.isblk():
                kind = "device"
            elif member.isfifo():
                kind = "fifo"
            else:
                kind = "other"
            out.append((member.name, kind))
    return out

@dataclass
class InstalledComponent:

    id: str
    version: str
    cache_key: str
    path: str
    installed_at: float
    artifact_sha256: tuple[str, ...] = ()
    active: bool = False

