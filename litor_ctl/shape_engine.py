from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Callable

from litor_ctl import engine_component as ec

DIR = "shapes"
SHAPE_RE = re.compile(r"[a-z][a-z0-9_]{1,21}[a-z0-9]")

NO_SHAPE_ANSWER = "it does not say which model shape it was built for"
KEEP_VERSIONS = 2

USE_TITLE = True

def title_from_feed(feed, shape: str) -> str | None:
    for model in getattr(feed, "models", ()) or ():
        if model.shape == shape and model.title:
            return model.title
    return None

def exe_name() -> str:
    return "litor.exe" if os.name == "nt" else "litor"

def shapes_dir(components: Path | None = None) -> Path:
    return (Path(components) if components else ec.components_dir()) / DIR

def root(shape: str, components: Path | None = None) -> Path:
    if not valid(shape):
        raise ValueError(f"{shape!r} is not a model shape name")
    return shapes_dir(components) / shape

def newest_version(shape: str, components: Path | None = None) -> str | None:
    found = installed(shape, components)
    return found[-1].version if found else None

