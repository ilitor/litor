from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

_INSIDE = re.compile(r"^(.+?[/\\]control)(?=[/\\]|$)(.*)$", re.IGNORECASE)

def this_control() -> Path:
    return Path(__file__).resolve().parent.parent

def _same(a: str, b: Path) -> bool:
    try:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(str(b.resolve()))
    except OSError:
        return False

def repoint_value(value: Any, here: Path | None = None) -> Any:
    if not isinstance(value, str):
        return value
    m = _INSIDE.match(value)
    if not m:
        return value
    here = here or this_control()
    try:
        if os.path.exists(value) or _same(m.group(1), here):
            return value
    except OSError:
        return value
    rest = m.group(2).lstrip("/\\")
    candidate = here.joinpath(*re.split(r"[/\\]", rest)) if rest else here
    return str(candidate) if candidate.exists() else value

def repoint(cfg: dict, here: Path | None = None) -> dict:
    out = dict(cfg)
    if "cwd" in out:
        out["cwd"] = repoint_value(out["cwd"], here)
    if isinstance(out.get("args"), list):
        out["args"] = [repoint_value(a, here) for a in out["args"]]
    return out
