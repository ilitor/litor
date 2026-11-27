from __future__ import annotations

from litor_ctl.private_files import private_mkdir as _private_mkdir
import json
import math
import os
import re
import stat
import uuid
from pathlib import Path

from litor_ctl import profiles, recipes
from litor_ctl.profiles import ProfileError
from litor_ctl import posix_owner

MAX_RECORDS = 500
MAX_RECORD_BYTES = 64 * 1024
ID = re.compile(r"[0-9a-f]{32}\Z")
TERMINAL = frozenset({"succeeded", "failed", "completion_unknown"})
RECORD_KEYS = frozenset({"schema_version", "operation_id", "profile", "recipe", "kind",
                         "recipe_revision", "profile_revision", "owner_pid", "intent",
                         "state", "started_at", "finished_at", "cancellation_policy",
                         "events", "result"})
DIRECT_RECORD_KEYS = (RECORD_KEYS - {"recipe", "recipe_revision"}) | {"origin"}
def _directory(profile: str, *, create: bool = False) -> Path:
    directory = recipes._directory(profile, create=create) / ".runs"
    if create:
        _private_mkdir(directory, exist_ok=True)
    if directory.exists() or directory.is_symlink():
        details = directory.lstat()
        if not stat.S_ISDIR(details.st_mode):
            raise ProfileError("operation journal directory must not be a symlink", 5)
        if os.name == "posix" and (posix_owner.owner_only_wrong(directory, details)):
            raise ProfileError(posix_owner.owner_only_text("operation journal directory must be owner-only", directory), 5)
    return directory

def _path(profile: str, operation_id: str, *, create: bool = False) -> Path:
    if not ID.fullmatch(operation_id):
        raise ProfileError("operation ID must be a 32-character hex value")
    return _directory(profile, create=create) / f"{operation_id}.json"

def _bytes(record: dict) -> bytes:
    data = (json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if len(data) > MAX_RECORD_BYTES:
        raise ProfileError("operation journal record exceeds 64 KiB", 6)
    return data

def _lock_name(profile: str) -> str:
    import hashlib
    return "job" + hashlib.sha256(profile.encode("utf-8")).hexdigest()[:24]

def _load_file(path: Path, profile: str) -> dict:
    try:
        details = path.lstat()
        if not stat.S_ISREG(details.st_mode) or details.st_size > MAX_RECORD_BYTES:
            raise ProfileError("operation record must be a regular file under 64 KiB", 5)
        if os.name == "posix" and (posix_owner.owner_only_wrong(path, details)):
            raise ProfileError(posix_owner.owner_only_text("operation record must be owner-only", path), 5)
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ProfileError("operation record was not found", 5) from None
    except (OSError, UnicodeError, ValueError) as exc:
        if isinstance(exc, ProfileError):
            raise
        raise ProfileError(f"cannot read operation record ({type(exc).__name__})", 5) from None
    schema = record.get("schema_version") if isinstance(record, dict) else None
    expected_keys = RECORD_KEYS if schema == 1 else DIRECT_RECORD_KEYS if schema == 2 else None
    if not isinstance(record, dict) or expected_keys is None or set(record) != expected_keys or \
            type(record.get("schema_version")) is not int or \
            record.get("operation_id") != path.stem or record.get("profile") != profile or \
            not isinstance(record.get("profile_revision"), str) or \
            not re.fullmatch(r"[0-9a-f]{16}", record["profile_revision"]) or \
            not isinstance(record.get("state"), str) or record["state"] not in {"running", *TERMINAL} or \
            type(record.get("owner_pid")) is not int or record["owner_pid"] < 1 or \
            not isinstance(record.get("started_at"), (int, float)) or \
            not math.isfinite(record["started_at"]) or \
            record.get("cancellation_policy") != "caller_interrupt_may_leave_remote_work_running" or \
            not isinstance(record.get("events"), list) or not 1 <= len(record["events"]) <= 16 or \
            (record["state"] == "running" and record.get("finished_at") is not None) or \
            (record["state"] == "running" and record.get("result") is not None) or \
            (record["state"] in TERMINAL and not isinstance(record.get("finished_at"), (int, float))) or \
            (record["state"] in TERMINAL and not math.isfinite(record["finished_at"])) or \
            (record["state"] in TERMINAL and not isinstance(record.get("result"), dict)):
        raise ProfileError("operation record has an unsupported shape", 5)
    try:
        if schema == 1:
            if not isinstance(record.get("recipe"), str) or \
                    not profiles.PROFILE_ID.fullmatch(record["recipe"]) or \
                    not isinstance(record.get("recipe_revision"), str) or \
                    not re.fullmatch(r"[0-9a-f]{16}", record["recipe_revision"]):
                raise ProfileError("operation record has an invalid recipe revision", 5)
            recipes._validate({"schema_version": 1, "profile": profile, "id": record["recipe"],
                               "kind": record["kind"], "params": record["intent"]},
                              profile, record["recipe"])
        elif record.get("origin") != "direct":
            raise ProfileError("operation record has an invalid origin", 5)
        else:
            _validate_direct_intent(record["kind"], record["intent"])
    except (ProfileError, TypeError):
        raise ProfileError("operation record has an unsupported intent", 5) from None
    if not all(isinstance(event, dict) and set(event) == {"seq", "at", "state"} and
               type(event["seq"]) is int and event["seq"] == index and
               isinstance(event["at"], (int, float)) and math.isfinite(event["at"]) and
               isinstance(event["state"], str) and event["state"] in {"running", *TERMINAL}
               for index, event in enumerate(record["events"], 1)):
        raise ProfileError("operation record has invalid events", 5)
    if record["events"][0]["state"] != "running" or record["events"][-1]["state"] != record["state"]:
        raise ProfileError("operation record has inconsistent events", 5)
    if record["result"] is not None and set(record["result"]) - RESULT_KEYS:
        raise ProfileError("operation record has unsupported result fields", 5)
    return record

def load(profile: str, operation_id: str) -> dict:
    record = _load_file(_path(profile, operation_id), profile)
    if record["state"] == "running":
        return {**record, "completion_unverified": True}
    return record

def begin(profile: str, recipe: str, kind: str, recipe_revision: str,
          profile_revision: str, *, intent: dict | None = None) -> dict:
    if intent is None:
        intent = {}
    if not isinstance(intent, dict):
        raise ProfileError("operation intent must be typed")
    recipes._validate({"schema_version": 1, "profile": profile, "id": recipe,
                       "kind": kind, "params": intent}, profile, recipe)
    if not isinstance(recipe_revision, str) or not isinstance(profile_revision, str) or \
            not re.fullmatch(r"[0-9a-f]{16}", recipe_revision) or \
            not re.fullmatch(r"[0-9a-f]{16}", profile_revision):
        raise ProfileError("operation revisions must be full 16-character values")
    record = {"schema_version": 1, **_running_base(profile, kind, profile_revision, intent),
              "recipe": recipe, "recipe_revision": recipe_revision}
    return _save_new(profile, record)

