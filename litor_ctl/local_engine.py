from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from litor_ctl import engine_component as ec
ADD_TIMEOUT_S = 10.0
LOCAL_SUFFIX = "-local"

_LIB = re.compile(r"\.(so(\.\d+)*|dll|dylib)$", re.IGNORECASE)
_HELPERS = ("litor-vision", "litor-vision.exe", "litor-vision-hip", "litor-vision-hip.exe", "litor-vision-sycl", "litor-vision-sycl.exe")

class AddBuildError(ValueError):
    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.exit_code = exit_code

def _entrypoint(folder: Path) -> Path:
    for name in ("litor.exe", "litor") if os.name == "nt" else ("litor",):
        if (folder / name).is_file():
            return folder / name
    raise AddBuildError(f"{folder} has no engine program (litor{'.exe' if os.name == 'nt' else ''}): give the folder `./setup --build` wrote it to", 2)

def _build_record(folder: Path) -> dict:
    try:
        data = json.loads((folder / "BUILD.json").read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def backend_of(build: dict) -> str | None:
    value = str(build.get("backend") or "").strip().lower()
    if value:
        return {"rocm": "hip", "amd": "hip", "nvidia": "cuda", "intel": "sycl"}.get(value, value)
    for key, family in (("cuda", "cuda"), ("hip", "hip"), ("rocm", "hip"), ("sycl", "sycl"), ("oneapi", "sycl"), ("metal", "metal")):
        if build.get(key):
            return family
    return None

def archs_of(build: dict, backend: str) -> list[str]:
    out = []
    value = build.get("archs") or []

    for item in (re.split(r"[;,\s]+", value) if isinstance(value, str) else value):
        text = str(item).strip()
        if backend == "cuda" and text.isdigit():
            out.append(f"sm_{text}")
        elif text:
            out.append(text)
    return out

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

