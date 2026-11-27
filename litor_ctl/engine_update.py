from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Callable

from litor_ctl import engine_component as ec, updater

EXIT_BUSY = 7
NEXT_STEP = "`litor update`"

def _installed_words(root) -> dict:
    return {"engine": ec.newest_installed_version(root)}

ATTEMPT_FILE = "notice-attempt.json"
CHECK_TIMEOUT_S = 5.0
CHECK_ENV = "LITOR_UPDATE_CHECK"

def _hours_since(text) -> float | None:
    try:
        return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(str(text))).total_seconds() / 3600.0
    except (TypeError, ValueError):
        return None

def _start_wait(model: RunningModel) -> float:
    try:
        from litor_ctl import profiles
        prof, _rev = profiles.load(model.profile)
        cfg = json.loads(Path(prof["source_config"]).read_text(encoding="utf-8-sig"))
        return min(1800.0, float(cfg.get("engine_ready_s") or 900) + 60)
    except Exception:
        return 960.0

class Declined(updater.UpdateError):

    def __init__(self, message: str):
        super().__init__(message, 0)

def summary(out: dict) -> str:
    parts = []
    for r in out.get("results", []):
        name = {"engine": "Engine", "control": "Control"}.get(r.get("component"), str(r.get("component")))
        status = r.get("status")
        if status == "updated":
            parts.append(f"{name} is now {r.get('installed_after') if isinstance(r.get('installed_after'), str) else (r.get('installed_after') or {}).get('version', 'new')}")
        elif status == "failed":
            parts.append(f"{name} was not changed: {str(r.get('error', '')).rstrip('.')}")
    text = "; ".join(parts) or "Nothing needed updating."
    for r in (out.get("models") or {}).get("restarts", []):
        text += " " + (r.get("message") or (f"{r['name']} is stopped." if not r.get("restarted") else f"{r['name']} is serving again."))
    return text

