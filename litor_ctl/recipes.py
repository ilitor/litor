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

KINDS = frozenset({"runtime.restart", "engine.calibrate.measure", "components.verify"})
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

def _validate(recipe: object, profile: str, name: str) -> dict:
    if not isinstance(recipe, dict) or set(recipe) != {"schema_version", "profile", "id", "kind", "params"}:
        raise ProfileError("recipe needs schema_version, profile, id, kind and params")
    if type(recipe["schema_version"]) is not int or recipe["schema_version"] != 1:
        raise ProfileError("unsupported recipe schema version")
    if recipe["profile"] != profile or recipe["id"] != name:
        raise ProfileError("recipe profile or ID does not match its file")
    kind, params = recipe["kind"], recipe["params"]
    if not isinstance(kind, str) or kind not in KINDS or not isinstance(params, dict):
        raise ProfileError("recipe kind or parameters are unsupported")
    if kind == "runtime.restart":
        if set(params) != {"startup_wait_s"} or type(params["startup_wait_s"]) is not int or \
                not 1 <= params["startup_wait_s"] <= 600:
            raise ProfileError("restart recipe needs startup_wait_s in 1..600")
    elif kind == "engine.calibrate.measure":
        directory = params.get("report_dir")
        if set(params) != {"report_dir"} or not isinstance(directory, str) or not directory or "\x00" in directory or \
                not Path(directory).is_absolute():
            raise ProfileError("calibration recipe needs an absolute report_dir")
    elif set(params) - {"live"} or ("live" in params and type(params["live"]) is not bool):
        raise ProfileError("component verification recipe accepts only live=true|false")
    return recipe

def _default(profile: str, name: str, kind: str) -> dict:
    if not isinstance(kind, str) or kind not in KINDS:
        raise ProfileError("recipe kind is unsupported")
    if kind == "runtime.restart":
        params = {"startup_wait_s": 300}
    elif kind == "engine.calibrate.measure":
        params = {"report_dir": str(profiles.profile_dir().resolve() / ".reports")}
    else:
        params = {}
    return _validate({"schema_version": 1, "profile": profile, "id": name,
                      "kind": kind, "params": params}, profile, name)

def initialize(profile: str) -> list[str]:
    profiles.load(profile)
    defaults = (("restart", "runtime.restart"),
                ("calibrate", "engine.calibrate.measure"),
                ("check", "components.verify"))
    for name, kind in defaults:
        path = _path(profile, name)
        if path.exists() or path.is_symlink():
            saved, _ = load(profile, name)
            if saved["kind"] != kind:
                raise ProfileError(f"recipe {name!r} exists with a different kind; choose another name")
    created = []
    for name, kind in defaults:
        path = _path(profile, name)
        if not path.exists() and not path.is_symlink():
            try:
                create(profile, name, kind)
                created.append(name)
            except ProfileError as exc:
                if "already exists" not in str(exc):
                    raise
        saved, _ = load(profile, name)
        if saved["kind"] != kind:
            raise ProfileError(f"recipe {name!r} exists with a different kind; choose another name")
    return created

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

def plan(profile: str, name: str) -> dict:
    recipe, revision = load(profile, name)
    kind = recipe["kind"]
    if kind == "runtime.restart":
        from litor_ctl import runtime
        preflight = runtime.plan_restart(profile)
        profile_revision = preflight.get("candidate_profile_revision")
        operation = {"ok": preflight["ok"], "exit_code": preflight.get("exit_code", 6),
                     "preflight": preflight, "startup_wait_s": recipe["params"]["startup_wait_s"],
                     "run_effects": {"drain_current_instance": True, "start_new_instance": True,
                                     "rollback_previous_launch_on_activation_failure": True}}
    elif kind == "engine.calibrate.measure":
        from litor_ctl import calibration
        preflight = calibration.preview(profile)
        profile_revision = preflight["profile_revision"]
        operation = {"ok": preflight["component_preflight"]["ok"], "exit_code": 5,
                     "preflight": preflight, "report_dir": recipe["params"]["report_dir"],
                     "run_effects": {"start_engine_for_decode_sweep": True, "write_new_report": True,
                                     "change_run_config": False, "requires_exclusive_acknowledgement": True}}
    else:
        from litor_ctl.doctor import inspect as inspect_components
        path, _, _ = profiles.resolve(profile)
        live = recipe["params"].get("live", False)
        report = inspect_components(path, profile_id=profile, live=live)
        profile_revision = profiles.load(profile)[1]
        operation = {"ok": report["ok"], "exit_code": 5, "preflight": report,
                     "run_effects": {"read_components": True, "query_host_gpus": live, "write_files": False}}
    if profile_revision is not None and profile_revision != profiles.load(profile)[1]:
        raise ProfileError("profile changed during recipe preview; retry", 6)
    return {"profile": profile, "profile_revision": profile_revision,
            "recipe": name, "recipe_revision": revision,
            "kind": kind, "operation": operation, "would_execute": False}

