from __future__ import annotations

from litor_ctl.private_files import private_mkdir as _private_mkdir
import hashlib
import errno
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

from litor_cli import bench
from litor_ctl import journal, profiles, runtime
from litor_ctl.profiles import ProfileError
from litor_ctl import posix_owner

WINDOWS_LOCK_OFFSET = 1 << 16

def _lease_file(profile: str, *, create: bool) -> Path | None:
    if not profiles.PROFILE_ID.fullmatch(profile):
        raise ProfileError("benchmark lease needs a saved profile")
    directory = profiles.profile_dir()
    if create:
        _private_mkdir(directory, parents=True, exist_ok=True)
    elif not directory.exists():
        return None
    details = directory.lstat()
    if not stat.S_ISDIR(details.st_mode) or (os.name == "posix" and
            (posix_owner.owner_only_wrong(directory, details))):
        raise ProfileError(posix_owner.owner_only_text("benchmark lease directory must be owner-only", directory), 5)
    return directory / f".bench-{profile}.lock"

def _lease_descriptor(path: Path, *, create: bool) -> int:
    flags = os.O_RDWR | (os.O_CREAT if create else 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, 0o600)
    details = os.fstat(descriptor)
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1 or details.st_size > 65 or (os.name == "posix" and
            (posix_owner.owner_only_wrong(path, details))):
        os.close(descriptor)
        raise ProfileError(posix_owner.owner_only_text("benchmark lease file must be owner-only", path), 5)
    return descriptor

def _unlock(descriptor: int) -> None:
    if os.name == "nt":
        import msvcrt
        os.lseek(descriptor, WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_UN)

def _path_digest(path: Path) -> bytes:
    return hashlib.sha256(os.fsencode(os.path.abspath(path))).hexdigest().encode("ascii")

def cancel_requested(directory: Path) -> bool:
    marker = directory / "cancel.request"
    try:
        details = marker.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1 or details.st_size != 1 or (os.name == "posix" and
            (posix_owner.owner_only_wrong(marker, details))):
        raise ProfileError("benchmark cancellation marker is invalid", 5)
    return True

def create_job(profile: str, params: dict) -> dict:
    job_id = params["job_id"]
    intent = {key: value for key, value in params.items() if key != "job_id"}
    _settings(profile, intent)
    if benchmark_activity(profile, Path(intent["path"])) in ("active", "other_active"):
        raise ProfileError("another benchmark is running for this saved profile", 6)
    record = journal.begin_direct(profile, "bench.run", intent["if_profile_revision"], intent,
                                  operation_id=job_id)
    return {"ok": True, "job_id": record["operation_id"],
            "path": str(Path(intent["path"]) / "results.json")}

def _job_record(profile: str, job_id: str) -> dict:
    if not isinstance(job_id, str) or not journal.ID.fullmatch(job_id):
        raise ProfileError("benchmark job ID must be a 32-character hex value", 2)
    record = journal.load(profile, job_id)
    if record.get("kind") != "bench.run" or record.get("origin") != "direct":
        raise ProfileError("benchmark job ID does not identify a benchmark", 5)
    return record

def _receipt_result(path: Path, report: dict) -> dict:
    return {"ok": True, "report_path": str(path / "results.json"),
            "run_id": report["run_id"], "instance_id": report["instance_id"],
            "successful": report["successful"], "cancelled": report.get("cancelled", False)}

