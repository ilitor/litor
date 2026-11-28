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

def notice(root=None) -> dict | None:
    offers = ec.cached_offers(root)
    engine = offers.get("engine")
    if not engine:
        return None
    have = _installed_words(root)
    if not have["engine"]:
        return None
    head ="A new " + f"engine {engine}" + (f" (you have {have['engine']})" if have["engine"] else "") + " is available"
    return {"engine": engine, "have": have, "line": head}

ATTEMPT_FILE = "notice-attempt.json"
CHECK_TIMEOUT_S = 5.0
CHECK_ENV = "LITOR_UPDATE_CHECK"

def _hours_since(text) -> float | None:
    try:
        return (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(str(text))).total_seconds() / 3600.0
    except (TypeError, ValueError):
        return None

def refresh_cache(check: Callable[[], object], root=None, *, max_age_hours: float = 24.0) -> bool:
    import os
    if os.environ.get(CHECK_ENV, "").strip().lower() in ("0", "off", "no", "false", "never"):
        return False
    base = Path(root) if root else ec.components_dir()
    try:
        last = json.loads((base / ec.UPDATE_STATE).read_text(encoding="utf-8-sig")).get("last_check", {}).get("at")
    except (OSError, ValueError, AttributeError):
        last = None
    try:
        tried = json.loads((base / updater.STATE_DIR / ATTEMPT_FILE).read_text(encoding="utf-8")).get("at")
    except (OSError, ValueError, AttributeError):
        tried = None
    for stamp in (last, tried):
        age = _hours_since(stamp)
        if age is not None and age < max_age_hours:
            return False
    try:
        folder = base / updater.STATE_DIR
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ATTEMPT_FILE).write_text(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat()}), encoding="utf-8")
    except OSError:
        return False
    try:
        check()
    except BaseException:
        return False
    return True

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

