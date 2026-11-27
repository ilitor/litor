from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

from litor_ctl import engine_component as ec, folder_use, longpath, retired, shape_engine, signing
from litor_ctl import updater
SHAPE_PREFIX = "shape:"

def shape_of_family(family) -> str | None:
    if not isinstance(family, str) or not family.startswith(SHAPE_PREFIX):
        return None
    shape = family[len(SHAPE_PREFIX):]
    return shape if shape_engine.valid(shape) else None

def _version_of(folder_name: str) -> str:
    return str(folder_name).split("-")[0]

def _label(version: str, backend: str, variant: str = "") -> str:
    return version + (f" ({backend}{'-' + variant if variant else ''})" if backend else "")

def _process_uses(folder: Path) -> bool:
    try:
        return folder_use.in_use(folder)
    except Exception:
        return False

def _decorate(rows: list[dict], serving: bool) -> None:
    for row in rows:
        busy = _process_uses(Path(row["path"]))
        row["running"] = busy
        if row["active"]:
            row["can_delete"], row["delete_blocked"], row["blocked_code"] = False, "This is the engine in use. Switch to another one first.", "active"
        elif busy:
            row["can_delete"], row["delete_blocked"], row["blocked_code"] = False, "A running program is using it. Stop the model first.", "running"
        else:
            row["can_delete"], row["delete_blocked"], row["blocked_code"] = True, None, None
        row["can_use"] = bool(row["fits"]) and not row["active"]

def _shape_families(ctx: "updater.Context") -> list[dict]:
    out = []
    try:
        shapes = shape_engine.installed_shapes(ctx.components)
    except Exception:
        return []
    for shape in shapes:
        rows = _qwen_entries(ctx, shape_engine.root(shape, ctx.components), shape_engine.component_id(shape), SHAPE_PREFIX + shape)
        if rows:
            out.append({"family": SHAPE_PREFIX + shape, "shape": shape, "title": None, "engines": rows})
    return out

class SwitchBusy(updater.Busy):

    def __init__(self, serving: list[dict]):
        updater.UpdateError.__init__(self, "A model is running, so the engine was not switched. Stop the model first (`litor launch --stop`, or Unload in the app), "
                                           "then switch. The running model keeps the engine it started with. Nothing was changed.", 7)
        self.serving = serving

def rows_of(listing: dict, family: str) -> list[dict]:
    return next((f["engines"] for f in listing["families"] if f["family"] == family), [])

def _sweep(engine_folder: Path) -> None:
    try:
        for entry in engine_folder.iterdir():
            if entry.is_dir() and entry.name.startswith(".deleting-"):
                shutil.rmtree(longpath.long_path(entry), ignore_errors=True)
    except OSError:
        pass
