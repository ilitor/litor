from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ITEMS = ("models", "packs", "mtp")
STATE_FILE = "models-move.json"
MARGIN = 1.05
CHUNK = 8 * 1024 * 1024

class Stopped(Exception):
    pass

@dataclass
class Entry:
    rel: str
    size: int
    group: str

def _item_dirs(data: Path) -> list[Path]:
    try:
        names = sorted(p for p in data.iterdir() if p.is_dir() and p.name.lower() in ITEMS)
    except OSError:
        return []
    return names

def groups(entries: list[Entry]) -> list[dict]:
    out: dict[str, int] = {}
    for e in entries:
        out[e.group] = out.get(e.group, 0) + e.size
    return [{"group": g, "name": g, "bytes": b} for g, b in out.items()]

def _near(path: Path) -> Path:
    p = path
    while not p.exists() and p.parent != p:
        p = p.parent
    return p

def same_drive(a: Path, b: Path) -> bool:
    if os.environ.get("LITOR_MOVE_ALWAYS_COPY") == "1":
        return False
    try:
        return os.stat(_near(a)).st_dev == os.stat(_near(b)).st_dev
    except OSError:
        return False

def _same(a: Path, b: Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))

def _inside(child: Path, parent: Path) -> bool:
    c, p = os.path.normcase(os.path.abspath(child)), os.path.normcase(os.path.abspath(parent))
    return c != p and c.startswith(p.rstrip(os.sep) + os.sep)

def plan(old: Path, new: Path, *, free=None, write_test: bool = True) -> dict:
    old, new = Path(old), Path(new)
    free = free or (lambda p: shutil.disk_usage(p).free)
    entries = inventory(old) if old.is_dir() else []
    total = sum(e.size for e in entries)
    result = {"ok": False, "issue": None, "old": str(old), "new": str(new), "same": False, "same_drive": False, "free_bytes": 0,
              "models_bytes": total, "needed_bytes": 0, "models": groups(entries), "choices": {}}

    def refuse(code, message, details=""):
        result["issue"] = {"code": code, "message": message, "details": details}
        result["choices"] = {k: {"possible": False, "reason": message} for k in ("move", "keep", "empty")}
        return result

    if _same(old, new):
        result["same"] = True
        return refuse("same", "That is the folder Litor already uses.")
    if _inside(new, old) or _inside(old, new):
        return refuse("inside", "Pick a folder outside the current one.")
    if not new.exists():

        drive = Path(new.anchor) if new.anchor else None
        if drive is not None and not drive.exists():
            return refuse("not_found", f"Litor can't find {new}.", f"{drive} does not exist")
    if write_test:
        raw = _write_test(new)
        if raw:
            return refuse("not_writable", f"Litor can't save files in {new}.", raw)
    result["same_drive"] = same_drive(old, new)
    try:
        result["free_bytes"] = int(free(_near(new)))
    except OSError:
        result["free_bytes"] = 0

    needed = 0 if result["same_drive"] else int(total * MARGIN)
    result["needed_bytes"] = needed
    can_move = bool(entries) and result["free_bytes"] >= needed
    reason_move = "" if can_move else ("You have no models to move." if not entries
                                       else f"Your models need {_gb(needed)}, this drive has {_gb(result['free_bytes'])} free.")
    result["choices"] = {"move": {"possible": can_move, "reason": reason_move}, "keep": {"possible": True, "reason": ""},
                         "empty": {"possible": True, "reason": ""}}
    result["ok"] = True
    return result

def _gb(n: int) -> str:
    g = n / 1e9
    return f"{g:.0f} GB" if g >= 10 else f"{g:.1f} GB"

def _sha256_of(path: Path, stop: Callable[[], bool], tick: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if stop():
                raise Stopped()
            block = f.read(CHUNK)
            if not block:
                break
            h.update(block)
            if tick:
                tick(len(block))
    return h.hexdigest()

def _disk_full(e: OSError) -> bool:
    return e.errno in (errno.ENOSPC, errno.EDQUOT) or getattr(e, "winerror", None) in (112, 39)

def _quiet_remove(path: Path) -> None:
    try:
        os.remove(path)
    except OSError:
        pass

def _read_state(new: Path) -> dict:
    try:
        return json.loads((new / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}

def _write_state(new: Path, **fields) -> None:
    try:
        tmp = new / (STATE_FILE + ".tmp")
        tmp.write_text(json.dumps(fields, indent=1), encoding="utf-8")
        os.replace(tmp, new / STATE_FILE)
    except OSError:
        pass

def _save_state(old: Path, new: Path, **fields) -> None:
    _write_state(new, **fields)
    _write_state(old, **fields)

def _clear_state(*folders: Path) -> None:
    for f in folders:
        _quiet_remove(Path(f) / STATE_FILE)

def _same_path(a, b) -> bool:
    try:
        return _same(Path(a), Path(b))
    except (OSError, ValueError, TypeError):
        return False

def interrupted(data: Path) -> dict | None:
    data = Path(data)
    st = _read_state(data)
    if st.get("state") not in ("running", "stopped", "failed") or not st.get("from") or not st.get("to"):
        return None
    if not _same_path(st["from"], data):
        return None
    if not Path(st["from"]).is_dir():
        return None
    pid, token = st.get("pid"), st.get("token")
    if st["state"] == "running" and isinstance(pid, int) and token and pid != os.getpid():
        try:
            from litor_ctl import procs
            if procs.start_token(pid) == token:
                return None
        except Exception:
            pass
    return st

def repoint_config(cfg_file: Path, old: Path, new: Path) -> bool:
    try:
        cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False

    def fix(v):
        if isinstance(v, list):
            return [fix(x) for x in v]
        if isinstance(v, dict):
            return {k: fix(x) for k, x in v.items()}
        if isinstance(v, str):
            o = str(old)
            nv, no = os.path.normcase(v), os.path.normcase(o)
            if nv.startswith(no + os.sep) or nv.startswith(no + "/"):
                rest = v[len(o):]
                if re.split(r"[\\/]", rest.lstrip("\\/"))[0].lower() in ITEMS:
                    n = str(new) + rest
                    if Path(n).exists() and not Path(v).exists():
                        return n
        return v

    fixed = fix(cfg)
    if fixed == cfg:
        return False
    tmp = cfg_file.with_name(cfg_file.name + ".move-tmp")
    tmp.write_text(json.dumps(fixed, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, cfg_file)
    return True

def config_files(install: Path | None) -> list[Path]:
    if not install or not Path(install).is_dir():
        return []
    return [p for p in Path(install).glob("litor-*.json") if not p.name.endswith(".shared-settings.json")]

def _prune(folder: Path, stop_at: Path) -> None:
    p = folder
    while p != stop_at and _inside(p, stop_at):
        try:
            p.rmdir()
        except OSError:
            return
        p = p.parent

