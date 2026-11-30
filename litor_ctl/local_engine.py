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

def _version_of(exe: Path, folder: Path) -> str:
    from litor_ctl.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))
    var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    env[var] = str(folder) + os.pathsep + env.get(var, "")
    try:
        done = subprocess.run([str(exe), "--version"], capture_output=True, text=True, errors="replace", timeout=ADD_TIMEOUT_S, env=env, cwd=str(folder),
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        raise AddBuildError(f"the engine did not answer `--version` within {ADD_TIMEOUT_S:g} seconds, so it was not added", 5) from None
    except OSError as exc:
        raise AddBuildError(f"the engine could not be run ({exc}), so it was not added", 5) from None
    if done.returncode != 0:
        why = ""
        if done.returncode < 0 and -done.returncode == getattr(signal, "SIGILL", 4):
            why = "it stopped on an instruction this processor does not have (built for another CPU)"
        elif os.name == "nt" and done.returncode & 0xFFFFFFFF == 0xC000001D:
            why = "it stopped on an instruction this processor does not have (built for another CPU)"
        else:
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or [f"exit code {done.returncode}"]
            why = f"`--version` failed: {tail[0][:200]}"
        raise AddBuildError(f"the engine does not run on this computer: {why}. It was not added.", 5)
    text = f"{done.stdout}\n{done.stderr}"
    m = re.search(r"\b(\d+\.\d+\.\d+(?:\.\d+)?)\b", text)
    if not m:
        raise AddBuildError("the engine answered `--version` without a version number, so it was not added", 5)
    return m.group(1)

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

def _files(folder: Path, exe: Path) -> list[Path]:
    picked = [exe]
    for path in sorted(folder.iterdir()):
        if path == exe or not path.is_file():
            continue
        if _LIB.search(path.name) or path.name in _HELPERS or path.name == "BUILD.json":
            picked.append(path)
    return picked

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

