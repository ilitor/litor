from __future__ import annotations

import math
import statistics
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from litor_ctl import engine_component, tune_knobs, tune_machine
from litor_ctl.tune_session import RequestSet, RunResult, Session, StartFailed

MIN_FREE_RAM_MIB = 3584
EARLY_DROP = 0.05
STAGE_GAP_NOISY = 0.04

GRAPHICS_MEMORY_HINT = ("The graphics card ran out of memory. Other programs, such as the desktop, may be using part of it. "
                        "Close them, or leave more room and tune again with --goal room:2048.")

STAGNANT_WAIT_S = 60.0
STAGNANT_MIB = 512

class Cancelled(Exception):
    pass

@dataclass
class Options:
    mode: str = "quick"
    goal: str = "speed"
    reserve_mib: int = 0
    ram_wish_pct: int = 0
    use: str = "chat"
    allow_placement: bool = False
    allow_nonrepeatable: bool = False
    budget_s: float | None = None
    margin: float = 0.03
    rounds: int | None = None
    confirm_pairs: int | None = None
    per_request: bool = True
    min_free_ram_mib: int = MIN_FREE_RAM_MIB
    wait_ram_s: float = 600.0
    busy_pct: float = 25.0
    wait_busy_s: float = 300.0
    check_busy: bool = True
    concurrency: int = 1

    def resolved(self) -> "Options":
        o = Options(**self.__dict__)
        thorough = o.mode == "thorough"
        o.budget_s = o.budget_s or (7200.0 if thorough else 1200.0)
        o.rounds = o.rounds or (3 if thorough else 2)
        o.confirm_pairs = o.confirm_pairs if o.confirm_pairs is not None else (5 if thorough else 0)
        return o

@dataclass
class ArmReport:
    id: str
    label: str
    settings: dict[str, Any]
    env: dict[str, Any]
    answer: str
    status: str = "pending"
    reason: str = ""
    runs: list[dict[str, Any]] = field(default_factory=list)
    ratio_decode: float | None = None
    ratio_pp: float | None = None
    pairs: int = 0
    faster: int = 0
    won: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

@dataclass
class TuneResult:
    concurrency: int = 1
    outcome: str = "default_confirmed"

    code: str = "already_fastest"

    reason_code: str = ""

    values: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    not_tried: int = 0
    mode: str = "quick"
    seconds: float = 0.0
    waited_s: float = 0.0
    runs: int = 0
    base: dict[str, Any] = field(default_factory=dict)
    chosen: dict[str, Any] = field(default_factory=dict)
    gain_pct: float = 0.0
    gain_decode_pct: float = 0.0
    gain_pp_pct: float = 0.0
    settings: dict[str, Any] = field(default_factory=lambda: {"args": {}, "env": {}, "per_request": {}})
    answers: dict[str, Any] = field(default_factory=lambda: {"class": "exact", "fields": []})
    arms: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    noise: dict[str, Any] = field(default_factory=dict)
    pairs: int = 0
    faster_pairs: int = 0
    per_request: list[dict[str, Any]] = field(default_factory=list)
    per_request_confirm: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    trials: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

def metric(run: dict[str, Any] | RunResult, use: str) -> float | None:
    get = (lambda k: run.get(k)) if isinstance(run, dict) else (lambda k: getattr(run, k, None))
    if use == "prompt":
        p = get("pp_long_tok_s") or get("pp_tok_s")
        return float(p) if p else None
    d = get("decode_tok_s")
    if not d:
        return None
    if get("load_tok_s"):
        return float(get("load_tok_s"))
    if use == "coding":
        p = get("pp_long_tok_s") or get("pp_tok_s")
        if p:
            return math.sqrt(d * p)
    return float(d)

def median_ratio(ratios: list[float]) -> float | None:
    return statistics.median(ratios) if ratios else None

def accept_threshold(margin: float, aa_gap: float, drift: float) -> float:
    return 1.0 + max(margin, 2.0 * aa_gap, 2.0 * drift)

def is_win(ratios: list[float], pp_ratios: list[float], *, threshold: float, need: int | None = None) -> bool:
    if not ratios:
        return False
    need = len(ratios) if need is None else need
    faster = sum(1 for r in ratios if r > 1.0)
    if faster < need or statistics.median(ratios) < threshold:
        return False
    if pp_ratios and statistics.median(pp_ratios) < 0.98:
        return False
    return True

def rotate(items: list[Any], r: int) -> list[Any]:
    k = r % len(items) if items else 0
    return items[k:] + items[:k]

def preview(ctx: tune_knobs.Context, o: Options, *, history_bad: set[str] | None = None, avg_run_s: float = 150.0) -> dict[str, Any]:
    o = o.resolved()
    planned, skipped = plan_candidates(ctx, o, history_bad=history_bad, left_s=o.budget_s - avg_run_s, avg_run_s=avg_run_s)
    per_arm = o.rounds or 2
    runs = 1 + per_arm * (len(planned) + 1) - 1 + 1 + (o.confirm_pairs or 0) * 2 if planned else 1
    return {"mode": o.mode, "try": [{"id": p.arm.id, "label": p.arm.label} for p in planned], "left_out": list(skipped),
            "engine_runs": runs, "run_minutes": round(avg_run_s / 60.0, 1), "minutes": round(runs * avg_run_s / 60.0),
            "budget_minutes": round(o.budget_s / 60.0)}

def split_args(argv: list[str]) -> list[str]:
    return [str(a) for a in argv]

def detect_family(args: list[str]) -> str:
    for i, a in enumerate(args):
        if a == "--mtp" and i + 1 < len(args):
            return "qwen36" if str(args[i + 1]).isdigit() else "flash-next"
    if "--pack" in args or "--native" in args:
        return "flash-next"
    return "flash-next"

def model_gib_of(args: list[str]) -> float:
    from pathlib import Path
    import re
    total = 0
    seen: set[str] = set()
    for i, a in enumerate(args):
        if a in ("--native", "--model", "--ple-gguf") and i + 1 < len(args):
            p = Path(str(args[i + 1]))
            if not p.is_file() or str(p) in seen:
                continue
            m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", p.name)
            group = sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(3)}.gguf")) if m else [p]
            for f in group:
                if str(f) not in seen:
                    seen.add(str(f))
                    total += f.stat().st_size
    return round(total / 1024 ** 3, 1)

def context_from_config(cfg: dict[str, Any], *, engine_backend: str | None, opts: Options,
                        engine_flags: list[str] | None = None, system: dict[str, Any] | None = None,
                        family: str | None = None) -> tune_knobs.Context:
    args = split_args(cfg.get("args") or [])
    system = system or {"memory": tune_machine.memory(), "gpus": tune_machine.gpus(), "cpu": tune_machine.cpu()}
    gpu_cfg = cfg.get("gpu")
    wanted = gpu_cfg if isinstance(gpu_cfg, list) else ([gpu_cfg] if isinstance(gpu_cfg, int) else None)
    cards = system.get("gpus") or []
    used = [g for g in cards if not wanted or g.get("index") in wanted] or cards
    ctx_tokens = 32768
    for i, a in enumerate(args):
        if a == "--max-context" and i + 1 < len(args) and str(args[i + 1]).isdigit():
            ctx_tokens = int(args[i + 1])
    mem = system.get("memory") or {}
    cpu = system.get("cpu") or {}
    backend = engine_backend or ("cuda" if any(g.get("vendor") == "nvidia" for g in cards) else
                                 "hip" if any(g.get("vendor") == "amd" for g in cards) else "cpu")
    arch = None
    if backend == "hip":
        try:
            archs = engine_component.hip_archs_present()
            arch = archs[0] if archs else None
        except Exception:
            arch = None
    return tune_knobs.Context(
        backend=backend, family=family or detect_family(args), gpu_count=max(1, len(used)),
        vram_mib=min((g["vram_total_mib"] for g in used if g.get("vram_total_mib")), default=0),
        ram_gib=int((mem.get("total_mib") or 0) // 1024), model_gib=model_gib_of(args),
        hybrid_cpu=bool(cpu.get("hybrid")), logical_threads=int(cpu.get("logical") or 0), arch=arch,
        context_tokens=ctx_tokens, goal=opts.goal, use=opts.use, allow_placement=opts.allow_placement,
        allow_nonrepeatable=opts.allow_nonrepeatable, engine_flags=engine_flags, base_args=args)

RECHECK_SET_NAME = "recheck/1"
