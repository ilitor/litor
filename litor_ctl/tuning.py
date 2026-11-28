from __future__ import annotations

import json
import os
import platform
from litor_ctl import sysinfo
from litor_ctl.childenv import quiet_crash_env
import statistics
import subprocess
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from litor_ctl import atomic

SCHEMA_VERSION = 1

BACKENDS = ("metal", "cuda", "hip", "sycl", "cpu")

@dataclass(frozen=True)
class Dimension:

    id: str
    flags: tuple[str, ...]
    values: tuple[Any, ...]
    backends: tuple[str, ...]
    help: str

    benchmark_only: bool = False

BOOLEAN_FLAGS = frozenset(flag for _d in DIMENSIONS if all(isinstance(v, bool) for v in _d.values) for flag in _d.flags)

def flag_argv(flag: str, value: Any) -> list[str]:
    if flag in BOOLEAN_FLAGS or isinstance(value, bool):
        return [flag] if value in (True, "1", "true", "True") else []
    if value is None or value == "":
        return [flag]
    return [flag, str(value)]

def _why_excluded(dim: Dimension, backend: str) -> str | None:
    if backend in dim.backends:
        return None
    if backend == "metal":
        if dim.id in ("vram_reserve", "pcie_frac", "expert_cache"):
            return ("the Apple Silicon engine does not parse this flag; it is an NVIDIA/AMD device "
                    "concept, so a sweep could only record a boot failure")
        if dim.id in ("host_core", "pool_affinity", "pool_workers"):
            return ("the Metal build's CPU-side pool is not exposed; the flag parses but its "
                    "entry point is one of the unported kernels (metal/src/engine/stubs.cpp)")
    return f"not a {backend} setting"

def _arm_flags() -> set[str]:
    try:
        from litor_ctl.tune_knobs import arm_flags
    except ImportError:
        return set()
    return arm_flags()

def validate_dimensions(backend: str,
                        engine_flags: Sequence[str] | None = None) -> tuple[list[Dimension], list[dict[str, str]]]:
    offered: list[Dimension] = []
    excluded: list[dict[str, str]] = []
    known = set(engine_flags) if engine_flags is not None else None
    for dim in DIMENSIONS:
        reason = _why_excluded(dim, backend)
        if reason is None and known is not None:
            missing = [f for f in dim.flags if f not in known]
            if missing:
                reason = ("the engine binary does not accept " + ", ".join(missing) +
                          ", so a candidate using this dimension could not start")
        if reason is None:
            offered.append(dim)
        else:
            excluded.append({"id": dim.id, "reason": reason})
    return offered, excluded

def engine_command(engine: Path | str) -> list[str]:
    import sys
    path = str(engine)
    return [sys.executable, path] if path.lower().endswith(".py") else [path]

def engine_env(engine: Path | str) -> dict[str, str] | None:
    folder = Path(engine).resolve().parent
    if not (folder / "engine-component.json").is_file():
        return None
    var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
    env = quiet_crash_env(dict(os.environ))
    from litor_ctl import engine_component
    env[var] = os.pathsep.join(engine_component.package_lib_dirs(folder) + ([env[var]] if env.get(var) else []))
    return env

def engine_accepts_flag(engine: Path, flag: str, timeout: float = 15.0) -> bool:
    try:
        proc = subprocess.run([*engine_command(engine), flag], capture_output=True, text=True,
                              timeout=timeout, env=engine_env(engine))
    except (OSError, subprocess.SubprocessError):
        return False
    answer = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    return f"unknown argument: {flag}" not in answer

def machine_identity() -> dict[str, Any]:
    return {
        "platform": sysinfo.platform_string(),
        "machine": sysinfo.machine(),
        "processor": sysinfo.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
