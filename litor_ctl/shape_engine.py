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

