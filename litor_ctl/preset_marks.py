from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import uuid
from pathlib import Path

from litor_ctl import paths
from litor_ctl import atomic as _atomic_mod

SCHEMA_VERSION = 1
IDENTITY_KEYS = ("version", "build_id", "manifest_sha256", "backend", "platform", "variant")

def marks_path(base: Path | None = None) -> Path:
    return (base or paths.state_base()) / "tuning" / "recheck.json"

def identity_of(component, manifest_sha256: str) -> dict:
    return {"version": component.version, "build_id": component.build_id, "manifest_sha256": manifest_sha256,
            "backend": component.backend, "platform": component.platform, "variant": component.variant}

def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"schema_version": SCHEMA_VERSION, "pending": []}
    if not isinstance(data, dict) or not isinstance(data.get("pending"), list):
        return {"schema_version": SCHEMA_VERSION, "pending": []}
    return data

def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(prefix=".recheck-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=1, sort_keys=True)
            stream.write("\n")
        _atomic_mod.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def pending(base: Path | None = None) -> list[dict]:
    return list(_read(marks_path(base))["pending"])

def mark_engine_changed(before: dict | None, after: dict, *, base: Path | None = None,
                        now: dt.datetime | None = None) -> dict | None:
    if before is None:
        return None
    if all(before.get(key) == after.get(key) for key in IDENTITY_KEYS):
        return None
    path = marks_path(base)
    data = _read(path)
    when = (now or dt.datetime.now(dt.timezone.utc)).isoformat()
    mark = {"id": uuid.uuid4().hex, "reason": "engine_changed", "component": "litor-engine",
            "from": {k: before.get(k) for k in IDENTITY_KEYS}, "to": {k: after.get(k) for k in IDENTITY_KEYS},
            "marked_at": when}

    older = [m for m in data["pending"] if m.get("reason") == "engine_changed"]
    if older:
        mark["from"] = older[0]["from"]
        data["pending"] = [m for m in data["pending"] if m.get("reason") != "engine_changed"]
        if all(mark["from"].get(k) == mark["to"].get(k) for k in IDENTITY_KEYS):
            _write(path, data)
            return None
    data["pending"].append(mark)
    _write(path, data)
    return mark

def clear(mark_id: str, base: Path | None = None) -> bool:
    path = marks_path(base)
    data = _read(path)
    kept = [m for m in data["pending"] if m.get("id") != mark_id]
    if len(kept) == len(data["pending"]):
        return False
    data["pending"] = kept
    _write(path, data)
    return True
