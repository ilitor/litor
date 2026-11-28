from __future__ import annotations

import sys
from typing import Any, Sequence

from litor_ctl import user_args

ANSWER_ORDER = ("exact", "placement", "nonrepeatable", "quality")

ANSWER_NOTICE = {
    "exact": "Answers are identical to the standard setup.",
    "placement": "Answers may differ slightly from the standard setup.",
    "nonrepeatable": "Answers are not repeatable run to run.",
    "quality": "Includes a quality setting that changes the numbers.",
}

ANSWER_NOTICE_UNSTEADY = {
    "exact": "Answers can differ from run to run on this PC even with the standard setup; this setting does not add to that.",
}

def default_unsteady(ctx: "Context") -> bool:
    return ctx.backend == "sycl" or condition_holds("resident_ram", ctx)

PER_REQUEST: tuple[dict[str, Any], ...] = (
    {"key": "pcie_frac", "values": (0.2, 0.35, 0.0), "backends": ("cuda", "hip", "sycl"),
     "label": "PCIe share", "answer": "placement"},
    {"key": "spec_min_p", "values": (0.7, 0.5), "backends": ("cuda", "hip", "sycl", "metal"),
     "label": "speculative confidence floor", "answer": "exact"},
    {"key": "aux_cpus", "values": (1, 0), "backends": ("cuda", "hip"), "label": "spare CPU cores for helper threads",
     "answer": "exact"},
)

ANSWER_OF_FLAG: dict[str, str] = {
    "--expert-cache": "placement", "--vram-reserve-mib": "placement", "--adapt-every": "placement",
    "--adapt-swaps": "placement", "--adapt-decay": "placement", "--adapt-min-gain": "placement",
    "--pcie-frac": "placement", "--spec": "placement", "--mtp": "placement", "--lookup-chain": "placement",
    "--kv": "quality", "--adapt-async": "nonrepeatable",
}

def condition_holds(name: str, ctx: Context) -> bool:
    f = ctx.facts
    return {
        "resident_ram": bool(f.get("resident_ram")) or "--resident-experts" in ctx.base_args,
        "one_gpu": ctx.gpu_count <= 1,
        "two_gpus": ctx.gpu_count == 2,
        "hybrid_cpu": ctx.hybrid_cpu,
        "hybrid_experts": bool(f.get("hybrid_experts")),
        "vram_ge_24g": ctx.vram_mib >= 24000,
        "discrete_gpu": not (ctx.arch and ctx.arch.split(":")[0] in ("gfx1151", "gfx1150", "gfx1103")),
        "vram_le_8g": 0 < ctx.vram_mib <= 8400,
        "gfx12": bool(ctx.arch and ctx.arch.startswith("gfx12")),
        "windows_amd_kv_stream": ctx.backend == "hip" and sys.platform == "win32" and "--kv-resident" in ctx.base_args,
        "pcie_bound": 0 < ctx.vram_mib < 24000,
        "ram_bound": bool(ctx.ram_gib and ctx.model_gib and ctx.ram_gib - ctx.model_gib < 30),
        "ctx_ge_128k": ctx.context_tokens >= 98304,
        "long_prompts": ctx.context_tokens >= 65536 or ctx.use == "coding",
    }.get(name, False)

def machine_classes(ctx: Context) -> list[str]:
    classes: list[str] = []
    if ctx.family == "qwen36":
        classes.append("D" if ctx.facts.get("hybrid_experts") else "E")
        return classes
    if ctx.backend == "sycl":
        return ["G"]
    if condition_holds("resident_ram", ctx) or (ctx.ram_gib and ctx.model_gib and ctx.ram_gib - ctx.model_gib < 12):
        classes.append("A")
    classes.append("B" if ctx.vram_mib >= 24000 else "C")
    if ctx.hybrid_cpu:
        classes.append("F")
    return classes

def _as_number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def check_setting(args: dict[str, Any], env: dict[str, str | None], ctx: Context) -> list[str]:
    never, bounds = check_setting_parts(args, env, ctx)
    return never + bounds

def keep_warnings(bound_problems: Sequence[str]) -> list[str]:
    return [f"{p.split(': ', 1)[0]}: not tried by the tuner, kept because it is your setting" for p in bound_problems]

def _flags_of(argv: Sequence[str]) -> set[str]:
    return {a for a in argv if isinstance(a, str) and a.startswith("--")}

def answer_class(args: dict[str, Any], env: dict[str, str | None] | None = None,
                 base_args: dict[str, Any] | None = None) -> tuple[str, list[str]]:
    worst, fields = "exact", []
    base_args = base_args or {}
    for flag, value in args.items():
        if base_args.get(flag) == value:
            continue
        cls = ANSWER_OF_FLAG.get(flag)
        if cls:
            fields.append(flag)
            if ANSWER_ORDER.index(cls) > ANSWER_ORDER.index(worst):
                worst = cls
    return worst, fields

def allowed(answer: str, ctx: Context) -> bool:
    return answer == "exact" or (answer == "placement" and ctx.allow_placement) or \
        (answer == "nonrepeatable" and ctx.allow_nonrepeatable)

def dynamic_value(spec: str, ctx: Context) -> Any:
    f = ctx.facts
    workers = f.get("workers")
    if spec == "workers":
        return int(workers) if workers else None
    if spec.startswith("workers-") and workers:
        value = int(workers) - int(spec[len("workers-"):])
        floor = max(2, int(workers) - 1)
        return value if value >= floor else None
    return None

@dataclass
class PlannedArm:
    arm: Arm
    args: dict[str, Any]
    env: dict[str, str | None]

def arm_flags() -> set[str]:
    out: set[str] = set()
    for arm in ARMS:
        out.update(arm.requires_flags())
    return out

def plan_arms(ctx: Context, *, mode: str = "quick", history_bad: set[str] | None = None) -> tuple[list[PlannedArm], list[dict[str, str]]]:
    classes = machine_classes(ctx)
    base_flags = _flags_of(ctx.base_args)
    chosen: list[PlannedArm] = []
    skipped: list[dict[str, str]] = []
    seen: set[str] = set()
    for cls in classes:
        for arm in ARMS:
            if cls not in arm.classes or arm.id in seen:
                continue
            seen.add(arm.id)

            def skip(reason: str) -> None:
                skipped.append({"id": arm.id, "label": arm.label, "reason": reason})

            if ctx.family not in arm.families:
                continue
            if ctx.backend not in arm.backends:
                skip(f"not a {ctx.backend} setting")
                continue
            if arm.deep_only and mode != "thorough":
                skip("only tried in the thorough tune (it was measured as flat)")
                continue
            if ctx.goal not in arm.goals and ctx.use not in arm.goals:
                skip("does not serve what you asked for")
                continue
            if not allowed(arm.answer, ctx):
                skip({"placement": "it can change answers slightly; tick 'allow small answer differences' to try it",
                      "nonrepeatable": "answers would not repeat run to run; tick 'allow settings that are not repeatable' to try it",
                      "quality": "it is a quality setting, never chosen automatically"}.get(arm.answer, "not allowed"))
                continue
            miss = [n for n in arm.needs if not condition_holds(n, ctx)]
            if miss:
                skip("this PC does not match: " + ", ".join(miss).replace("_", " "))
                continue
            args = dict(arm.set_args)
            bad = False
            for flag, spec in arm.dynamic.items():
                v = dynamic_value(spec, ctx)
                if v is None:
                    skip("the engine's current value could not be read")
                    bad = True
                    break
                args[flag] = v
            if bad:
                continue
            if ctx.engine_flags is not None:
                unknown = [f for f in args if f not in ctx.engine_flags]
                if unknown:
                    skip("this engine does not accept " + ", ".join(unknown))
                    continue
            problems = check_setting(args, dict(arm.env), ctx)
            if problems:
                skip("; ".join(problems))
                continue
            if all(_current(ctx.base_args, f) == _norm(v) for f, v in args.items()) and not arm.env:
                skip("already the current setting")
                continue
            sig = signature(args, arm.env)
            if history_bad and (sig in history_bad or arm.id in history_bad):
                skip("did not start on this PC before")
                continue
            chosen.append(PlannedArm(arm, args, dict(arm.env)))
    return chosen, skipped

def _norm(value: Any) -> str | None:
    return None if value is None else ("" if value is True else str(value))

def _current(argv: Sequence[str], flag: str) -> str | None:
    for i, a in enumerate(argv):
        if a == flag:
            if flag in BOOL_FLAGS or i + 1 >= len(argv) or str(argv[i + 1]).startswith("--"):
                return ""
            return " ".join(str(x) for x in argv[i + 1:i + 1 + _value_count(argv, i)])
    return None

def _value_count(argv: Sequence[str], i: int, bool_flags: frozenset[str] = BOOL_FLAGS) -> int:
    flag = argv[i]
    if flag in bool_flags:
        return 0
    n = 0
    while n < user_args.MULTI_VALUE_FLAGS.get(flag, 1) and i + 1 + n < len(argv) and not str(argv[i + 1 + n]).startswith("--"):
        n += 1
    return n

def signature(args: dict[str, Any], env: dict[str, str | None] | None = None) -> str:
    parts = [f"{k}={_norm(v)}" for k, v in sorted(args.items())] + [f"{k}={v}" for k, v in sorted((env or {}).items())]
    return "|".join(parts)

def apply_to_argv(argv: Sequence[str], args: dict[str, Any], bool_flags: frozenset[str] = BOOL_FLAGS) -> list[str]:
    out = list(argv)
    for flag, value in args.items():
        i = 0
        while i < len(out):
            if out[i] == flag:
                del out[i:i + 1 + _value_count(out, i, bool_flags)]
            else:
                i += 1
        if value is None or value is False:
            continue
        if value is True or flag in bool_flags:
            out.append(flag)
        else:
            out.extend([flag, *user_args.value_tokens(flag, value)])
    return out

def apply_to_env(env: dict[str, str], changes: dict[str, str | None]) -> dict[str, str]:
    out = dict(env)
    for k, v in changes.items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = str(v)
    return out
