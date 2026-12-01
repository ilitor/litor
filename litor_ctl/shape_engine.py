from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Callable

from litor_ctl import engine_component as ec

DIR = "shapes"
FAMILY_PREFIX = "qwen4exp_"
SHAPE_RE = re.compile(r"[a-z][a-z0-9_]{1,21}[a-z0-9]")

RESERVED = frozenset({"litor-engine", "litor-dsv41", "litor-control", "litor-vision", "litor-device", "litor-terminal", "litor-app", "litor-drafter"})

NO_SHAPE_ANSWER = "it does not say which model shape it was built for"
KEEP_VERSIONS = 2

USE_TITLE = True

WORDS = {
    "checking": "Checking the engine for {model}\u2026",
    "fetching": "{model} needs its own engine. It downloads separately, and the Litor engine stays as it is.",
    "installed": "Engine for {model} {version} ({backend}) is installed.",
    "ready": "Engine for {model} {version} ({backend}) is installed.",
    "updated": "Engine for {model} updated from {old} to {new}.",
    "not_in_feed": "The update feed has no engine for {model} for this computer.",
    "start_failed": "The engine for {model} {version} was not installed because it did not start correctly ({why}). The Litor engine is unchanged.",
    "fetch_failed": "The engine for {model} could not be downloaded: {why}",
    "newer_failed": "A newer engine for {model} is available but could not be installed ({why}). Still using {have}.",
    "missing": ("{model} needs its own engine, which is not installed or does not fit this PC: {reason}. Run `litor launch` again, or Download / repair in the app, "
                "to fetch it. Starting a model never downloads an engine."),
    "current": "The engine for {model} is up to date.",

    "setup_failed": "the engine for {model} could not be installed",
    "setup_failed_hint": "See the line above. Nothing was downloaded for the model. Run this again when the update feed has it.",
    "setup_ok": "engine for {model}: {version} in {folder}",
    "setup_skip": "no engine for {model} is installed: the model is downloaded and prepared now; set it up again when the engine can be fetched",
    "update_label": "Model engine",
}

def shown(shape: str, title: str | None = None) -> str:
    return title.strip() if USE_TITLE and isinstance(title, str) and title.strip() else shape

def title_from_feed(feed, shape: str) -> str | None:
    for model in getattr(feed, "models", ()) or ():
        if model.shape == shape and model.title:
            return model.title
    return None

def valid(shape) -> bool:
    return isinstance(shape, str) and bool(SHAPE_RE.fullmatch(shape)) and "__" not in shape and component_id(shape) not in RESERVED

def component_id(shape: str) -> str:
    return "litor-" + str(shape).replace("_", "-")

def shape_of_component(component: str) -> str | None:
    if not isinstance(component, str) or not component.startswith("litor-"):
        return None
    shape = component[len("litor-"):].replace("-", "_")
    return shape if valid(shape) and component_id(shape) == component else None

def family_of(shape: str) -> str:
    return FAMILY_PREFIX + shape

def shape_of_family(family) -> str | None:
    if not isinstance(family, str) or not family.startswith(FAMILY_PREFIX):
        return None
    shape = family[len(FAMILY_PREFIX):]
    return shape if valid(shape) else None

def reference(shape: str) -> str:
    return ec.REFERENCE_PREFIX + component_id(shape)

def exe_name() -> str:
    return "litor.exe" if os.name == "nt" else "litor"

def shapes_dir(components: Path | None = None) -> Path:
    return (Path(components) if components else ec.components_dir()) / DIR

def root(shape: str, components: Path | None = None) -> Path:
    if not valid(shape):
        raise ValueError(f"{shape!r} is not a model shape name")
    return shapes_dir(components) / shape

def installed(shape: str, components: Path | None = None) -> list[ec.EngineComponent]:
    found, _ = ec.scan(root(shape, components), component_id(shape))
    return sorted(found, key=lambda item: (ec._version_key(item.version), item.root.name))

def installed_shapes(components: Path | None = None) -> list[str]:
    try:
        names = sorted(d.name for d in shapes_dir(components).iterdir() if d.is_dir() and valid(d.name))
    except OSError:
        return []
    return [name for name in names if installed(name, components)]

def newest_version(shape: str, components: Path | None = None) -> str | None:
    found = installed(shape, components)
    return found[-1].version if found else None

def find(shape: str, components: Path | None = None, *, backend: str | None = None, full: bool = False, title: str | None = None) -> ec.EngineComponent:
    try:
        return ec.resolve(root(shape, components), backend=backend, full=full, component_id=component_id(shape))
    except ec.EngineIntegrityError:
        raise
    except ec.EngineMissing as exc:
        raise ShapeEngineMissing(shape, exc.reason, root(shape, components), problems=exc.problems, title=title) from None

class ShapeEngineMissing(ec.EngineMissing):

    code = "shape_engine_missing"

    def __init__(self, shape: str, reason: str, where: Path | None = None, *, problems: list | None = None, title: str | None = None):
        self.shape = shape
        self.reason = reason
        self.root = where
        self.problems = problems or []
        self.plain_notice = None
        RuntimeError.__init__(self, WORDS["missing"].format(model=shown(shape, title), reason=reason))
        self.what = f"the engine for {shown(shape, title)}"
        self.command = "litor launch"

def status(components: Path | None = None) -> list[dict]:
    rows = []
    for shape in installed_shapes(components):
        row = {"shape": shape, "component": component_id(shape), "installed": [item.to_dict() for item in installed(shape, components)], "usable": False, "engine": None}
        try:
            chosen = find(shape, components)
            row["engine"], row["usable"] = chosen.to_dict(), True
        except ec.EngineMissing as exc:
            row["notice"] = str(exc)
        rows.append(row)
    return rows

def _test_start(exe: Path, timeout: float = 120.0, shape: str | None = None) -> tuple[bool, str]:
    import subprocess
    env = dict(os.environ)
    var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    dirs = [d for d in ec.package_lib_dirs(Path(exe).parent) if Path(d).is_dir()]
    if dirs:
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), "--version"], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(exe).parent), env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"it could not be started ({exc})"
    first = ((done.stdout or "").strip().splitlines() or [""])[0]
    if done.returncode != 0 or not first.startswith("litor"):
        tail = ((done.stderr or "").strip().splitlines() or [first or f"exit {done.returncode}"])[-1]
        return False, tail[:160]
    if shape:
        ok, why = check_geometry(exe, shape, env, timeout)
        if not ok:
            return False, why
    return True, first

def check_geometry(exe: Path, shape: str, env: dict | None = None, timeout: float = 60.0) -> tuple[bool, str]:
    import subprocess
    try:
        done = subprocess.run([str(exe), "--geometry"], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(exe).parent), env=env)
    except (OSError, subprocess.SubprocessError):
        return False, NO_SHAPE_ANSWER
    named = ((done.stdout or "").strip().splitlines() or [""])[0].strip()
    if done.returncode != 0 or not named or named.startswith("litor") or " " in named:
        return False, NO_SHAPE_ANSWER
    if named != shape:
        return False, f"it was built for a different model shape ({named})"
    return True, ""

def choose(feed, shape: str, hardware: dict, title: str | None = None):
    from litor_ctl import feed as feedmod
    mine = [p for p in feed.shape_engines if p.shape == shape]
    if not mine:
        return None, [f"the feed lists no engine for {shown(shape, title)}"]
    return feedmod.select_engine(mine, hardware)

def _prune(shape_root: Path, shape: str, keep_name: str) -> list[str]:
    from litor_ctl import folder_use, longpath
    found, _ = ec.scan(shape_root, component_id(shape))
    ordered = sorted(found, key=lambda item: (ec._version_key(item.version), item.root.name), reverse=True)
    removed = []
    for item in ordered[KEEP_VERSIONS:]:
        if item.root.name == keep_name or folder_use.in_use(item.root):
            continue
        shutil.rmtree(longpath.long_path(item.root), ignore_errors=True)
        removed.append(item.root.name)
    return removed

def update_one(ctx, feed, shape: str, *, install_missing: bool = True, title: str | None = None) -> dict:
    from litor_ctl import feed as feedmod, longpath, updater
    comp = component_id(shape)
    name = shown(shape, title or title_from_feed(feed, shape))
    have = newest_version(shape, ctx.components)
    result = {"component": comp, "shape": shape, "status": "current" if have else "none-installed", "changed": False, "installed_before": have}
    if not have and not install_missing:
        return result
    pkg, reasons = choose(feed, shape, ctx.hardware, title=name if name != shape else None)
    if pkg is None:
        result.update(status="none-for-this-pc", note=WORDS["not_in_feed"].format(model=name), reasons=reasons)
        return result
    if have and feedmod.version_key(pkg.version) <= feedmod.version_key(have):
        result["note"] = WORDS["current"].format(model=name)
        return result
    place = root(shape, ctx.components)
    updater._free_space_check(place, pkg.size + pkg.installed_bytes, ctx, pkg.sha256, comp)
    archive = updater._download(ctx, comp, pkg.url, pkg.size, pkg.sha256, f"the engine for {name} {pkg.version}", feed)
    stage_root = None
    try:
        try:
            stage_root, _staged = updater.stage_engine(ctx, feed, pkg, archive, component_id=comp)
        except updater.UpdateError as exc:
            if exc.exit_code == 5:
                archive.unlink(missing_ok=True)
            raise
        folder = stage_root / "engine" / updater.folder_name(pkg)
        target = ec.engine_dir(place) / folder.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.rmtree(longpath.long_path(target), ignore_errors=True)
        updater._move_dir(folder, target)
        if os.name != "nt":
            (target / exe_name()).chmod(0o755)
        ctx.say("test", f"Test-starting the engine for {name} {pkg.version}", component=comp)
        ok, why = _test_start(target / exe_name(), shape=shape)
        if not ok:
            shutil.rmtree(longpath.long_path(target), ignore_errors=True)
            refused = updater.UpdateError(WORDS["start_failed"].format(model=name, version=pkg.version, why=why), 6)
            refused.refused_why = why
            raise refused
        removed = _prune(place, shape, target.name)
        archive.unlink(missing_ok=True)
        result.update(status="updated" if have else "installed", changed=True, installed_after=pkg.version, folder=target.name, removed=removed,
                      note=(WORDS["updated"].format(model=name, old=have, new=pkg.version) if have
                            else WORDS["installed"].format(model=name, version=pkg.version, backend=pkg.backend)))
        return result
    finally:
        if stage_root is not None:
            shutil.rmtree(longpath.long_path(stage_root), ignore_errors=True)

def ensure(shape: str, source: str, *, components: Path | None = None, hardware: dict | None = None, emit: Callable[[str], None] = print, cancel=None,
           quiet_when_current: bool = True, title: str | None = None, automatic: bool = False) -> Path | None:
    from litor_ctl import acquisition, feed as feedmod, signing, updater
    components = Path(components) if components else ec.components_dir()
    hw = hardware or updater.detect_hardware()
    have = newest_version(shape, components)
    name = shown(shape, title)
    if not have:
        emit(WORDS["fetching"].format(model=name))
    ctx = updater.Context(components=components, source=source, trusted=signing.load_trusted_keys(), hardware=hw, cancel=cancel,
                          feed_timeout=5.0 if have else 30.0,
                          automatic=bool(automatic and have),
                          emit=lambda event: emit(event["message"]) if event.get("event") == "phase" and event.get("message") and event.get("phase") != "feed" else None)
    try:
        with updater.update_lock(components):
            state = updater.State(components)
            try:
                feed = updater.open_feed(ctx, state)
            except feedmod.FeedError as exc:
                if have:
                    return find(shape, components, full=False, title=title).exe
                emit(WORDS["fetch_failed"].format(model=name, why=exc))
                return None
            state.save()
            result = update_one(ctx, feed, shape, title=title)
            state.save()
    except Exception as exc:
        if not isinstance(exc, (updater.UpdateError, feedmod.FeedError, signing.SignatureError, acquisition.AcquisitionRefused, OSError)) and not have:
            raise
        if have:
            if isinstance(exc, (updater.UpdateError, signing.SignatureError)):
                emit(WORDS["newer_failed"].format(model=name, why=getattr(exc, "refused_why", None) or str(exc).rstrip("."), have=have))
            try:
                return find(shape, components, full=False, title=title).exe
            except ec.EngineMissing:
                pass
        emit(str(exc) if getattr(exc, "refused_why", None) else WORDS["fetch_failed"].format(model=name, why=str(exc).rstrip(".")))
        return None
    if result["status"] == "none-for-this-pc":
        emit(result["note"])
        return None
    if result.get("changed") or not quiet_when_current:
        emit(result.get("note") or WORDS["ready"].format(model=name, version=newest_version(shape, components), backend=""))
    try:
        return find(shape, components, full=False, title=title).exe
    except ec.EngineMissing as exc:
        emit(str(exc))
        return None
