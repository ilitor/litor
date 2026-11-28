from __future__ import annotations

import errno
import json
import math
import os
import stat
import threading
from contextlib import contextmanager
from pathlib import Path

from litor_ctl import calibration, journal, profiles
from litor_ctl.profiles import ProfileError
from litor_ctl import posix_owner

KINDS = {"measure": "engine.calibrate.measure", "apply": "engine.calibrate.apply",
         "rollback": "engine.calibrate.rollback"}
STAGES = frozenset({"preflight", "loading", "pcie_share", "draft_floor", "confirmation",
                    "cpu_workers", "expert_tier", "saving_report"})

WINDOWS_LOCK_OFFSET = 1 << 16

def _directory(profile: str) -> Path:
    return journal._directory(profile, create=True)

def _lease_path(profile: str) -> Path:
    return _directory(profile) / ".calibration-worker.lock"

def _open_lease(profile: str, *, create: bool) -> int | None:
    flags = os.O_RDWR | (os.O_CREAT if create else 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(_lease_path(profile), flags, 0o600)
    except FileNotFoundError:
        return None
    details = os.fstat(descriptor)
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1 or details.st_size > 32 or \
            (os.name == "posix" and
             (posix_owner.owner_only_wrong(_lease_path(profile), details))):
        os.close(descriptor)
        raise ProfileError(posix_owner.owner_only_text("calibration worker lease must be owner-only", _lease_path(profile)), 5)
    return descriptor

def _try_lock(descriptor: int) -> None:
    if os.name == "nt":
        import msvcrt
        os.lseek(descriptor, WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)

def _unlock(descriptor: int) -> None:
    if os.name == "nt":
        import msvcrt
        os.lseek(descriptor, WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_UN)

def _activity(profile: str, job_id: str) -> str:
    descriptor = _open_lease(profile, create=False)
    if descriptor is None:
        return "untracked"
    try:
        try:
            _try_lock(descriptor)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES) and getattr(exc, "winerror", None) != 33:
                raise
            os.lseek(descriptor, 0, os.SEEK_SET)
            marker = os.read(descriptor, 32)
            return "active" if marker == job_id.encode("ascii") else "other_active"
        else:
            try:
                os.lseek(descriptor, 0, os.SEEK_SET)
                return "ended" if os.read(descriptor, 32) == job_id.encode("ascii") else "untracked"
            finally:
                _unlock(descriptor)
    finally:
        os.close(descriptor)

def _cancel_path(profile: str, job_id: str) -> Path:
    return _directory(profile) / f"{job_id}.cancel"

def _cancel_requested(profile: str, job_id: str) -> bool:
    path = _cancel_path(profile, job_id)
    try:
        details = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(details.st_mode) or details.st_nlink != 1 or details.st_size != 1 or \
            (os.name == "posix" and
             (posix_owner.owner_only_wrong(path, details))):
        raise ProfileError("calibration cancellation marker is invalid", 5)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        current = os.fstat(descriptor)
        if current.st_ino != details.st_ino or os.read(descriptor, 2) != b"1":
            raise ProfileError("calibration cancellation marker changed", 5)
    finally:
        os.close(descriptor)
    return True

def _intent(params: dict) -> dict:
    return {"report_path": params["path"], "exclusive_ack": True,
            "if_source_sha256": params["if_source_sha256"],
            "if_report_sha256": params.get("if_report_sha256")}

def create(profile: str, action: str, params: dict) -> dict:
    if action not in KINDS or not isinstance(params.get("job_id"), str) or \
            not journal.ID.fullmatch(params["job_id"]):
        raise ProfileError("calibration job ID or action is invalid", 2)
    if _activity(profile, params["job_id"]) in ("active", "other_active"):
        raise ProfileError("another calibration worker is running for this profile", 6)
    record = journal.begin_direct(profile, KINDS[action], params["if_profile_revision"],
                                  _intent(params), operation_id=params["job_id"])
    return {"ok": True, "job_id": record["operation_id"], "action": action,
            "path": record["intent"]["report_path"]}

def _record(profile: str, job_id: str) -> dict:
    if not isinstance(job_id, str) or not journal.ID.fullmatch(job_id):
        raise ProfileError("calibration job ID must be a 32-character hex value", 2)
    record = journal.load(profile, job_id)
    if record.get("kind") not in KINDS.values() or record.get("origin") != "direct" or \
            "if_source_sha256" not in record["intent"]:
        raise ProfileError("calibration job ID does not identify a Desktop calibration", 5)
    return record

def run(profile: str, action: str, params: dict, work) -> tuple[str, dict]:
    job_id = params["job_id"]
    record = _record(profile, job_id)
    if record["state"] != "running" or record["kind"] != KINDS[action] or \
            record["profile_revision"] != params["if_profile_revision"] or \
            record["intent"] != _intent(params):
        raise ProfileError("calibration job no longer matches its reviewed request", 6)
    with _worker_lease(profile, job_id):
        return _run_owned(profile, action, job_id, work)

def _run_owned(profile: str, action: str, job_id: str, work) -> tuple[str, dict]:
    try:
        result = work()
        saved = journal.compact_direct_result(KINDS[action], result)
        try:
            journal.finish(profile, job_id, "succeeded", saved)
        except ProfileError:

            current = _record(profile, job_id)
            if current["state"] != "succeeded" or current["result"] != saved:
                raise
        return job_id, result
    except BaseException as exc:
        if _record(profile, job_id)["state"] == "running":
            unknown = isinstance(exc, (KeyboardInterrupt, SystemExit)) or \
                (isinstance(exc, ProfileError) and exc.exit_code == 8)
            cancelled = (action == "measure" and isinstance(exc, ProfileError) and
                         exc.exit_code == 130)
            journal.finish(profile, job_id, "completion_unknown" if unknown else "failed",
                           {"error_type": type(exc).__name__,
                            "cancelled": cancelled,
                            "exit_code": exc.exit_code if isinstance(exc, ProfileError) else
                            130 if unknown else 6})
        raise

