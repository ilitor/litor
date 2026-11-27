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

def pending(base: Path | None = None) -> list[dict]:
    return list(_read(marks_path(base))["pending"])

