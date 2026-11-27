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

