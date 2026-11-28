from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any

from litor_ctl import tune_knobs, tune_machine
from litor_ctl import atomic as _atomic_mod

SCHEMA = "litor.preset/1"
RECHECK_SET = "recheck/1"
DEFAULT_LAST_OK_DAYS = 90

class PresetError(ValueError):
    pass

def preset_dir() -> Path:
    explicit = os.environ.get("LITOR_PRESET_DIR")
    if explicit:
        return Path(explicit).expanduser()
    from litor_ctl import profiles
    return profiles.profile_dir().parent / "presets"

def _write_json(path: Path, obj: Any) -> None:
    _atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))

def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return default

def _path(pid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", pid):
        raise PresetError("that is not a preset id")
    return preset_dir() / f"{pid}.json"

_QUANT = re.compile(r"(UD-Q\d_K_\w+|IQ\d_[A-Z]+|Q\d_K_[A-Z]+|Q\d_K|Q\d_\d|Q\d|BF16|F16)", re.I)

def default_name(choices: dict[str, Any]) -> str:
    ctx = choices.get("context")
    ctx_s = f"{ctx // 1024}K" if ctx else "?"
    label = choices.get("quant") or choices.get("model") or "Model"
    wish = "Work" if choices.get("goal") == "room" else "Full speed"
    return f"{label} {ctx_s} – {wish}"

def _save_index(idx: dict[str, Any]) -> None:
    _write_json(preset_dir() / "active.json", idx)

def load(pid: str) -> dict[str, Any]:
    data = _read_json(_path(pid), None)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise PresetError("that preset does not exist")
    return data

def find(ref: str) -> dict[str, Any]:
    items = list_presets()
    exact = [p for p in items if p["id"] == ref]
    if exact:
        return exact[0]
    by_prefix = [p for p in items if len(ref) >= 4 and p["id"].startswith(ref)]
    by_name = [p for p in items if p["name"].lower() == ref.lower()]
    found = by_name or by_prefix
    if not found:
        raise PresetError(f"no preset called '{ref}'")
    if len(found) > 1:
        raise PresetError(f"'{ref}' matches {len(found)} presets; use the id")
    return found[0]

def _name_taken(name: str, exclude: str | None = None) -> bool:
    return any(p["name"].lower() == name.lower() and p["id"] != exclude for p in list_presets())

def _unique_name(name: str) -> str:
    if not _name_taken(name):
        return name
    n = 2
    while _name_taken(f"{name} ({n})"):
        n += 1
    return f"{name} ({n})"

def notice(preset: dict[str, Any]) -> str:
    a = preset.get("answers") or {}
    if a.get("default_repeatable") is False and a.get("class", "exact") in tune_knobs.ANSWER_NOTICE_UNSTEADY:
        return tune_knobs.ANSWER_NOTICE_UNSTEADY[a.get("class", "exact")]
    return tune_knobs.ANSWER_NOTICE.get(a.get("class", "exact"), "")

def start_requests(cfg: dict[str, Any]) -> int:
    n = cfg.get("parallel")
    if isinstance(n, int) and not isinstance(n, bool) and n >= 1:
        return n
    args = [str(a) for a in cfg.get("args") or []]
    for flag in ("--batch", "--slots"):
        if flag in args and args.index(flag) + 1 < len(args) and args[args.index(flag) + 1].isdigit():
            return int(args[args.index(flag) + 1])
    return 1

def _tuned_for_load(preset: dict[str, Any], cfg: dict[str, Any]) -> int | None:
    n = (preset.get("choices") or {}).get("concurrency")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 1 and start_requests(cfg) < 2 else None

def history_path() -> Path:
    return preset_dir() / "history.jsonl"

