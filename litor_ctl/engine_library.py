from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

from litor_ctl import engine_component as ec, folder_use, longpath, retired, shape_engine, signing
from litor_ctl import updater
QWEN = "qwen"
FAMILIES = (QWEN,)
TITLES = {QWEN: "Qwen and other models"}

SHAPE_PREFIX = "shape:"

def shape_of_family(family) -> str | None:
    if not isinstance(family, str) or not family.startswith(SHAPE_PREFIX):
        return None
    shape = family[len(SHAPE_PREFIX):]
    return shape if shape_engine.valid(shape) else None

def _walk_bytes(folder: Path) -> int:
    total = 0
    try:
        for base, _dirs, files in os.walk(longpath.long_path(folder)):
            for name in files:
                try:
                    total += os.lstat(os.path.join(base, name)).st_size
                except OSError:
                    continue
    except OSError:
        pass
    return total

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

def list_engines(ctx: "updater.Context") -> dict:
    try:
        serving = bool(ctx.serving())
    except Exception:
        serving = False
    qwen = _qwen_entries(ctx)
    shapes = _shape_families(ctx)
    for rows in (qwen, *(f["engines"] for f in shapes)):
        _decorate(rows, serving)
        rows.sort(key=lambda r: (ec._version_key(r["version"]), r["folder"]), reverse=True)
    families = [{"family": QWEN, "title": TITLES[QWEN], "engines": qwen}]
    families += shapes
    return {"schema_version": 1, "components_dir": str(ctx.components), "families": families,
            "total_bytes": sum(r["bytes"] for fam in families for r in fam["engines"]), "serving": serving}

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

def find_entry(listing: dict, spec: str, family: str | None = None) -> dict:
    entries = [e for fam in listing["families"] for e in fam["engines"] if family in (None, fam["family"])]
    spec = str(spec).strip()
    if spec.lower() in ("newest", "latest"):
        picks = [e for e in entries if e["newest"]]
    else:
        picks = [e for e in entries if e["folder"] == spec] or [e for e in entries if e["version"] == spec]
    if not picks:
        have = ", ".join(sorted({e["version"] for e in entries})) or "none"
        raise updater.UpdateError(f"no installed engine matches {spec!r} (installed: {have}); `litor components engines` lists them", 2)
    if len(picks) > 1:
        raise updater.UpdateError(f"{spec!r} matches more than one installed engine ({', '.join(p['folder'] for p in picks)}); use the folder name", 2)
    return picks[0]

class SwitchBusy(updater.Busy):

    def __init__(self, serving: list[dict]):
        updater.UpdateError.__init__(self, "A model is running, so the engine was not switched. Stop the model first (`litor launch --stop`, or Unload in the app), "
                                           "then switch. The running model keeps the engine it started with. Nothing was changed.", 7)
        self.serving = serving

def use_engine(ctx: "updater.Context", family: str, folder: str, root: str | None = None) -> dict:
    shape = shape_of_family(family)
    if retired.is_name(family):
        raise updater.UpdateError(retired.NOT_OFFERED, 2)
    if family not in FAMILIES and shape is None:
        raise updater.UpdateError("choose the Qwen engine", 2)
    if not folder or folder != Path(folder).name or folder.startswith("."):
        raise updater.UpdateError("that is not an installed engine", 2)
    with updater.update_lock(ctx.components):
        try:
            updater.wait_until_idle(ctx.serving, wait=ctx.wait, emit=ctx.emit, cancel=ctx.cancel, poll=ctx.poll)
        except updater.Busy as busy:
            raise SwitchBusy(busy.serving) from None
        if shape is not None:
            return _use_shape(ctx, shape, folder)
        return _use_qwen(ctx, folder)

def _use_shape(ctx: "updater.Context", shape: str, folder: str) -> dict:
    base, cid, family = shape_engine.root(shape, ctx.components), shape_engine.component_id(shape), SHAPE_PREFIX + shape
    found, _ = ec.scan(base, cid)
    target = next((item for item in found if item.root.name == folder), None)
    if target is None:
        raise updater.UpdateError("that engine is not installed (it may have been deleted already)", 2)
    backend, runtime = ctx.hardware.get("backend"), ctx.hardware.get("runtime")

    def picked() -> str | None:
        try:
            return ec.resolve(base, backend=backend, full=True, runtime=runtime, component_id=cid).root.name
        except ec.EngineMissing:
            return None
    before = picked()
    if before == folder:
        return {"component": cid, "family": family, "status": "already", "changed": False, "to": target.version, "folder": folder}
    try:
        signing.ensure_component_verifier()
        ec.verify_signature(target)
        ec.verify(target, full=True)
    except (ec.ComponentProblem, signing.SignatureError, OSError) as exc:
        raise updater.UpdateError(f"engine {target.version} can no longer be used: {exc}", 5) from None
    state = updater.State(base)
    section = state.section("engine")
    old_pin = section.pop("pinned", None)
    state.save()
    automatic = picked() == folder
    if not automatic:
        section["pinned"] = folder
        state.save()
    if picked() != folder:
        if old_pin:
            section["pinned"] = old_pin
        else:
            section.pop("pinned", None)
        state.save()
        raise updater.UpdateError(f"engine {target.version} can no longer be used: a start would not pick it", 5)
    state.history({"at": (ctx.now or updater.dt.datetime.now(updater.dt.timezone.utc)).isoformat(), "action": "use-shape-engine", "shape": shape,
                   "from": _version_of(before) if before else None, "to": target.version, "ok": True})
    state.save()
    return {"component": cid, "family": family, "status": "switched", "changed": True, "automatic": automatic,
            "from": _version_of(before) if before else None, "to": target.version, "folder": folder}

def _use_qwen(ctx: "updater.Context", folder: str) -> dict:
    found, _ = ec.scan(ctx.components)
    target = next((item for item in found if item.root.name == folder), None)
    wanted = ctx.hardware.get("backend")
    if target is not None and wanted and target.backend != wanted and target.backend in (ctx.hardware.get("makes") or []):

        before = ec.saved_backend()
        ec.save_backend(target.backend)
        ctx.hardware = {**updater.detect_hardware(), "backend_source": "saved choice"}
        try:
            out = use_qwen_unlocked(ctx, updater.State(ctx.components), folder)
        except BaseException:
            ec.save_backend(before)
            raise
        return {**out, "backend_saved": target.backend}
    return use_qwen_unlocked(ctx, updater.State(ctx.components), folder)

def use_qwen_unlocked(ctx: "updater.Context", state: "updater.State", folder: str) -> dict:
    found, _ = ec.scan(ctx.components)
    target = next((item for item in found if item.root.name == folder), None)
    if target is None:
        raise updater.UpdateError("that engine is not installed (it may have been deleted already)", 2)
    current, _why = updater.installed_engine(ctx.components, ctx.hardware)
    if current is not None and current.root.name == folder:
        return {"component": "engine", "family": QWEN, "status": "already", "changed": False, "to": target.version, "folder": folder}
    try:
        signing.ensure_component_verifier()
        ec.verify_signature(target)
        ec.verify(target, full=True)
    except (ec.ComponentProblem, signing.SignatureError, OSError) as exc:
        raise updater.UpdateError(f"engine {target.version} can no longer be used: {exc}", 5) from None
    out = updater.switch_engine(ctx, state, folder, target, unpin_if_automatic=True)
    return {**out, "family": QWEN, "changed": True, "status": "switched"}

def delete_engine(ctx: "updater.Context", family: str, folder: str, root: str | None = None) -> dict:
    shape = shape_of_family(family)
    if retired.is_name(family):
        raise updater.UpdateError(retired.NOT_OFFERED, 2)
    if family not in FAMILIES and shape is None:
        raise updater.UpdateError("choose the Qwen engine", 2)
    if not folder or folder != Path(folder).name or folder.startswith("."):
        raise updater.UpdateError("that is not an installed engine", 2)
    with updater.update_lock(ctx.components):
        listing = list_engines(ctx)
        fam = next((f for f in listing["families"] if f["family"] == family), None)
        rows = [e for e in (fam["engines"] if fam else []) if e["folder"] == folder and (root is None or e.get("root") in (None, root))]
        if not rows:
            raise updater.UpdateError("that engine is not installed (it may have been deleted already)", 2)
        row = rows[0]
        if not row["can_delete"]:
            raise updater.UpdateError(row["delete_blocked"], 2)
        target = Path(row["path"])
        aside = target.with_name(f".deleting-{uuid.uuid4().hex[:8]}")
        try:
            os.replace(longpath.long_path(target), longpath.long_path(aside))
        except OSError as exc:
            raise updater.UpdateError(f"the engine could not be removed because something is using it ({longpath.describe_oserror(exc)}). "
                                      "Close programs that use Litor and try again; nothing was changed.", 6) from None
        shutil.rmtree(longpath.long_path(aside), ignore_errors=True)
        _sweep(target.parent)
        if family == QWEN:
            state = updater.State(ctx.components)
            section = state.section("engine")
            if section.get("previous") == folder:
                section["previous"] = None
            if section.get("pinned") == folder:
                section.pop("pinned", None)
            if row["version"] not in {e["version"] for e in rows_of(list_engines(ctx), QWEN)}:
                (section.get("failed") or {}).pop(row["version"], None)
            state.history({"at": (ctx.now or updater.dt.datetime.now(updater.dt.timezone.utc)).isoformat(), "action": "delete-engine",
                           "from": row["version"], "to": None, "ok": True})
            state.save()
        elif shape is not None:
            state = updater.State(shape_engine.root(shape, ctx.components))
            section = state.section("engine")
            if section.get("pinned") == folder:
                section.pop("pinned", None)
            state.history({"at": (ctx.now or updater.dt.datetime.now(updater.dt.timezone.utc)).isoformat(), "action": "delete-shape-engine", "shape": shape,
                           "from": row["version"], "to": None, "ok": True})
            state.save()
        return {"component": ("engine" if family == QWEN else shape_engine.component_id(shape)), "family": family, "status": "deleted", "changed": True, "folder": folder,
                "version": row["version"], "freed_bytes": row["bytes"]}

def rows_of(listing: dict, family: str) -> list[dict]:
    return next((f["engines"] for f in listing["families"] if f["family"] == family), [])

def _sweep(engine_folder: Path) -> None:
    try:
        for entry in engine_folder.iterdir():
            if entry.is_dir() and entry.name.startswith(".deleting-"):
                shutil.rmtree(longpath.long_path(entry), ignore_errors=True)
    except OSError:
        pass
