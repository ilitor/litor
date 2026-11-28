from __future__ import annotations

import math
import statistics
import threading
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

RECHECK_SET_NAME = "recheck/1"
