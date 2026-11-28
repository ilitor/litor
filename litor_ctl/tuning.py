from __future__ import annotations

import json
import os
import platform
from litor_ctl import sysinfo
from litor_ctl.childenv import quiet_crash_env
import statistics
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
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

DIMENSIONS: tuple[Dimension, ...] = (
    Dimension("ple_io", ("--ple-io",), ("direct", "mmap", "ram"),
              ("metal", "cuda", "hip", "sycl", "cpu"),
              "How the n-gram table is read: unbuffered SSD reads, mmap, or locked in RAM."),
    Dimension("kv", ("--kv",), ("fp16", "int8", "q4_0", "k8v4"),
              ("metal", "cuda", "hip", "sycl", "cpu"),
              "KV storage format. Lower precision is cheaper and slightly less exact."),
    Dimension("kv_grow", ("--kv-grow",), (False, True),
              ("metal", "cuda", "hip", "sycl", "cpu"),
              "Allocate KV only for the cells actually reached, returning VRAM to the expert cache."),
    Dimension("expert_cache", ("--expert-cache",), (0, 1024, 2048, 4096, 8192, 12288, 16384),
              ("cuda", "hip", "sycl"), "MiB of device memory for the expert cache."),
    Dimension("host_core", ("--host-core",), ("first", "last"),
              ("cuda", "hip"), "Which cores run the host-side work."),
    Dimension("pool_affinity", ("--pool-affinity",), ("all", "p-cores", "auto"),
              ("cuda", "hip"), "CPU pool affinity for the expert I/O threads."),
    Dimension("pool_workers", ("--pool-workers",), (0, 2, 4, 8, 12, 16),
              ("cuda", "hip"), "I/O workers; 0 means every physical core except the host's."),
    Dimension("spec_min_p", ("--spec-min-p",), (0.001, 0.1, 0.5, 0.9),
              ("metal", "cuda", "hip", "sycl", "cpu"),
              "Draft-acceptance floor: how confident a speculative token must be to be proposed."),
    Dimension("vram_reserve", ("--vram-reserve-mib",), (256, 512, 768, 1024, 1280, 1536),
              ("cuda", "hip"),
              "Device memory left free for other programs. NVIDIA/AMD only."),
    Dimension("pcie_frac", ("--pcie-frac",), (0.0, 0.25, 0.5, 0.75, 0.95),
              ("cuda", "hip"), "Share of PCIe bandwidth the expert streamer may use. NVIDIA/AMD only."),
    Dimension("prompt_cache_tail", ("--prompt-cache-tail",), (False, True),
              ("cuda", "hip", "sycl"),
              "Prompt-cache tail retention. BENCHMARK ONLY: measured, never exported.",
              benchmark_only=True),
)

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

def dimension_flags() -> set[str]:
    out: set[str] = set()
    for dim in DIMENSIONS:
        out.update(dim.flags)
    return out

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

def engine_flag_inventory(engine: Path, wanted: Iterable[str] | None = None) -> list[str] | None:
    try:
        proc = subprocess.run([*engine_command(engine), "--help"], capture_output=True, text=True, errors="replace", timeout=20,
                              env=engine_env(engine))
    except (OSError, subprocess.SubprocessError):
        return None
    import re
    text = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    flags = sorted(set(re.findall(r"^\s+(--[a-z0-9-]+)", text, re.MULTILINE)))

    if not flags:
        return None
    known = set(flags)
    for flag in sorted(set(wanted or ()) - known):
        if engine_accepts_flag(engine, flag):
            known.add(flag)
    return sorted(known)

def engine_accepts_flag(engine: Path, flag: str, timeout: float = 15.0) -> bool:
    try:
        proc = subprocess.run([*engine_command(engine), flag], capture_output=True, text=True,
                              timeout=timeout, env=engine_env(engine))
    except (OSError, subprocess.SubprocessError):
        return False
    answer = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    return f"unknown argument: {flag}" not in answer

@dataclass
class Candidate:

    index: int
    settings: dict[str, Any]
    args: dict[str, str] = field(default_factory=dict)
    status: str = "pending"
    reason: str = ""
    metrics: list[dict[str, float]] = field(default_factory=list)

    kind: str = "trial"

    @property
    def is_baseline(self) -> bool:
        return self.kind == "baseline"

    @property
    def ok(self) -> bool:
        return self.status == "PASS" and bool(self.metrics)

    def median(self, metric: str) -> float | None:
        vals = [m[metric] for m in self.metrics if isinstance(m.get(metric), (int, float))]
        return statistics.median(vals) if vals else None

    def worst(self, metric: str) -> float | None:
        vals = [m[metric] for m in self.metrics if isinstance(m.get(metric), (int, float))]
        return min(vals) if vals else None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("is_baseline", None)
        metric = "tokens_per_s"
        data["median"] = self.median(metric)
        data["worst"] = self.worst(metric)
        data["measured"] = len(self.metrics)
        return data

def plan_tuning(engine: Path, backend: str, model: str, objective: str,
                workload: dict[str, Any], profile_revision: str | None = None,
                hold: Sequence[str] = (), max_trials: int = 16, total_time_s: float = 1800.0,
                repeats: int = 3, devices: Sequence[str] = (),
                model_path: Path | None = None, context: int | None = None,
                full_digests: bool = False) -> TuningPlan:
    flags = engine_flag_inventory(engine, wanted=dimension_flags() | _arm_flags())
    offered, excluded = validate_dimensions(backend, flags)
    held = set(hold)
    dimensions = [{"id": d.id, "values": list(d.values), "flags": list(d.flags), "help": d.help,
                   "benchmark_only": d.benchmark_only} for d in offered if d.id not in held]
    fixed = {d.id: ("held at the engine's own default" if d.benchmark_only else None)
             for d in offered if d.id in held}
    for dim_id in held:
        if dim_id not in {d.id for d in offered}:
            excluded.append({"id": dim_id, "reason": "held constant, or not a dimension of this backend"})
    if flags is not None and not dimensions:

        excluded.append({
            "id": "(plan)",
            "reason": ("every dimension for this backend was excluded against this engine binary; "
                       "check that --backend matches the engine package you are measuring"),
        })

    from litor_ctl import tune_history
    identity = tune_history.comparison_key(
        engine=tune_history.file_identity(engine, full=full_digests),
        model=(tune_history.file_identity(model_path, full=full_digests) if model_path
               else {"path": None, "exists": False, "method": None, "digest": None, "bytes": None}),
        backend=backend, workload=workload, context=context)
    return TuningPlan(
        id=uuid.uuid4().hex, backend=backend, engine=str(engine), identity=identity, context=context,
        engine_flags_known=flags is not None, model=model, profile_revision=profile_revision,
        objective=objective, workload=dict(workload), dimensions=dimensions, excluded=excluded,
        fixed=fixed, max_trials=max(0, int(max_trials)), total_time_s=float(total_time_s),
        repeats=max(1, int(repeats)), devices=list(devices),
    )

def verify_exported(engine: Path, args: dict[str, str], measure: Callable[[dict[str, str]], dict[str, float]],
                    *, repeats: int = 3) -> dict[str, Any]:
    results: list[dict[str, float]] = []
    for _ in range(max(1, repeats)):
        try:
            m = measure(args)
        except Exception as e:
            return {"verified": False, "reason": f"the exported configuration failed to run: {e}",
                    "measurements": results}
        if not isinstance(m.get("tokens_per_s"), (int, float)) or not m["tokens_per_s"]:
            return {"verified": False, "reason": "the exported configuration produced no tokens",
                    "measurements": results}
        if m.get("correct") is False:
            return {"verified": False, "reason": "a correctness check failed for the exported configuration",
                    "measurements": results}
        results.append(m)
    metric = "tokens_per_s"
    return {"verified": True, "metric": metric, "median": statistics.median(r[metric] for r in results),
            "measurements": results, "args": dict(args), "repeats": len(results)}

def machine_identity() -> dict[str, Any]:
    return {
        "platform": sysinfo.platform_string(),
        "machine": sysinfo.machine(),
        "processor": sysinfo.processor(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
