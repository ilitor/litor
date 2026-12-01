from __future__ import annotations

import re
from dataclasses import dataclass, field

CHUNK_STEPS = (1024, 512, 256)
RESERVE_FLOOR_MIB = 100
AUTO_CHUNK = 2048
MIN_SLOTS = 128
SLOT_MIB = 1.243
MARGIN_MIB = 64
HEAD_MIB = 110
SESSION_FIXED_MIB = 121
KV_BYTES = {"fp16": 2112, "int8": 1056, "q4_0": 576, "k8v4": 816}
KV_MEASURED_FACTOR = 1.054
PROMPT_BASE_MIB = 170
PROMPT_PER_TOKEN_MIB = 0.66
GAP_MIB = {"intel": 471}
GAP_OTHER_MIB = 250
MIN_CARD_GB = 5.0

BASE_MIB = {"gyro-m": 5945, "gyro-s": 4720}
BASE_GENERIC_MIB = 2448

BASE_SLOTTED_MIB = {("intel", "flash-next"): 4500, ("cuda", "flash-next"): 4990,
                    ("hip", "flash-next"): 3900}
SLOT_SLOTTED_MIB = 2.22

WORKING_CACHE_MIB = {"cuda": 263 * 2.54, "hip": 263 * 2.54}
SINGLE_MEASURED_VENDORS = ("cuda", "hip")
HIP_BASE_NOTE = ("measured on an R9700 (gfx1201, p620) squeezed by a memory hog, DFlash2 alone, 128K, --kv-resident 32768: the engine's free VRAM before the expert cache is FREE - 5045 MiB at every "
                 "squeeze from 7000 to 5200 (the CUDA engine: FREE - 6324), so a HIP start holds about 1280 MiB less before the cache; base = 4990 - 879 - the runtime's context, taken as 200 -> 3900 (+-150). "
                 "Starts: 7942 MiB 787 slots 864 MiB free 48-52 tok/s; 7000 439 slots; 6400 273 slots (loan keeps 16); 5800 head moved to the host (31 tok/s); 5200 and 4600 refused (573 / 1171 MiB short).  "
                 "A discrete card only: drafting_vram_mib() gives None for an APU, so fit_start leaves Strix Halo alone")

DRAFTER_DELTA_MIB = {"mtp": 0, "dflash2": -119, "dflash2+mtp": 502, "none": -835}

KNOBS = {"cuda": ("kv_resident",), "hip": ("kv_resident",), "intel": ("chunk", "reserve", "kv_resident"), "other": ("chunk", "reserve")}
NOTE_SLOW = "short of GPU memory: more is read from RAM and the SSD, expect it to be slower"
SLOT_RUN_MIN = 1
KV_RESIDENT_MIN = 4096
KV_RESIDENT_STEPS = (20480, 8192, 4096)
STREAM_EXTRA_BYTES = 1400
SLOTS_MAX = 8

def base_mib(model: str) -> int:
    low = str(model or "").lower().replace("_", "-")
    for key, mib in BASE_MIB.items():
        if key in low:
            return mib
    return BASE_GENERIC_MIB

def slotted_base_mib(model: str, vendor: str = "intel", drafter: str = "mtp") -> int | None:
    low = str(model or "").lower().replace("_", "-")
    for (v, key), mib in BASE_SLOTTED_MIB.items():
        if v == str(vendor or "").lower() and key in low:
            return mib + DRAFTER_DELTA_MIB.get(drafter, 0)
    return None

def known_model(model: str) -> bool:
    low = str(model or "").lower().replace("_", "-")
    return any(k in low for k in BASE_MIB)

def session_mib(ctx: int, kv: str = "int8", kv_resident: int = 0) -> float:
    if kv_resident and 0 < kv_resident < ctx:
        cells = max(int(kv_resident), KV_RESIDENT_MIN)
        if cells < ctx:
            return SESSION_FIXED_MIB + cells * 13 * KV_BYTES.get(kv, 1056) * KV_MEASURED_FACTOR / 2 ** 20 + ctx * STREAM_EXTRA_BYTES / 2 ** 20
    return SESSION_FIXED_MIB + ctx * 13 * KV_BYTES.get(kv, 1056) * KV_MEASURED_FACTOR / 2 ** 20

def chunk_of(prefill) -> int:
    try:
        return max(1, int(str(prefill)))
    except (TypeError, ValueError):
        return AUTO_CHUNK

def measured(model: str, slots: int, vendor: str, drafter: str = "mtp") -> bool:
    if slotted_base_mib(model, vendor, drafter) is None:
        return False
    return slots >= 2 or str(vendor or "").lower() in SINGLE_MEASURED_VENDORS

def slack_mib(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, prefill="auto",
              vendor: str = "intel", slots: int = 0, kv_resident: int = 0, drafter: str = "mtp") -> float:
    gap = GAP_MIB.get(str(vendor or "").lower(), GAP_OTHER_MIB)
    prompt = PROMPT_BASE_MIB + PROMPT_PER_TOKEN_MIB * chunk_of(prefill)
    base = base_mib(model)
    extra = 0.0
    main = session_mib(ctx, kv, 0)
    if measured(model, slots, vendor, drafter):
        base = slotted_base_mib(model, vendor, drafter)
        main = session_mib(ctx, kv, kv_resident)
        if slots >= 2:
            extra = min(int(slots), SLOTS_MAX) * main
    return vram_gb * 1024 - gap - base - main - extra - HEAD_MIB - max(int(reserve_mib), 0) - prompt

def needed_mib(model: str = "", slots: int = 0, vendor: str = "intel", drafter: str = "mtp") -> float:
    if measured(model, slots, vendor, drafter):
        if slots >= 2 and str(vendor or "").lower() in WORKING_CACHE_MIB:
            return WORKING_CACHE_MIB[str(vendor).lower()] + MARGIN_MIB
        return SLOT_RUN_MIN * SLOT_SLOTTED_MIB + MARGIN_MIB
    return MIN_SLOTS * SLOT_MIB + MARGIN_MIB

def fits(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, prefill="auto", vendor: str = "intel", slots: int = 0,
         kv_resident: int = 0, drafter: str = "mtp") -> bool:
    return slack_mib(model, vram_gb, ctx, kv, reserve_mib, prefill, vendor, slots, kv_resident, drafter) >= needed_mib(model, slots, vendor, drafter)

def ctx_label(ctx: int) -> str:
    return f"{ctx // 1024}K" if ctx % 1024 == 0 else f"{ctx} tokens"

@dataclass
class Fit:
    ctx: int
    reserve_mib: int
    prefill: str | None = None
    changed: bool = False
    fits: bool = True
    slack_mib: float = 0.0
    line: str = ""
    changes: list = field(default_factory=list)
    kv_resident: int | None = None
    slots: int = 0

def plan(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, prefill="auto", vendor: str = "intel",
         title: str = "", ctx_fixed: bool = False, reserve_fixed: bool = False, prefill_fixed: bool = False, slots: int = 0, kv_resident: int = 0,
         drafter: str = "mtp", kv_fixed: bool = False) -> Fit:
    ctx = int(ctx)
    reserve_mib = int(reserve_mib)
    slots = int(slots) if slots and int(slots) >= 2 else 0
    keep = Fit(ctx, reserve_mib, None, False, True, 0.0, slots=slots)
    if not vram_gb or vram_gb < MIN_CARD_GB:
        return keep
    if (slots or str(vendor or "").lower() in SINGLE_MEASURED_VENDORS) and not measured(model, slots, vendor, drafter):
        return keep
    need = needed_mib(model, slots, vendor, drafter)
    keep.slack_mib = slack_mib(model, vram_gb, ctx, kv, reserve_mib, prefill, vendor, slots, kv_resident, drafter)
    if keep.slack_mib >= need:
        return keep
    knobs = KNOBS.get(str(vendor or "").lower(), KNOBS["other"])
    kvr, chunk, res = int(kv_resident or 0), prefill, reserve_mib

    def now():
        return slack_mib(model, vram_gb, ctx, kv, res, chunk, vendor, slots, kvr, drafter)

    for knob in knobs:
        if knob == "kv_resident":

            cur = kvr if kvr else ctx
            steps = [w for w in KV_RESIDENT_STEPS if w < cur and w < ctx]
            if kv_fixed or not steps or not measured(model, slots, vendor, drafter):
                continue
        elif knob == "chunk":
            steps = [] if prefill_fixed else [c for c in CHUNK_STEPS if c < chunk_of(chunk)]
        else:
            steps = [] if reserve_fixed or res <= RESERVE_FLOOR_MIB else [RESERVE_FLOOR_MIB]
        for step in steps:
            if knob == "kv_resident":
                kvr = step
            elif knob == "chunk":
                chunk = step
            else:
                res = step
            if now() >= need:
                break
        if now() >= need:
            break
    s = now()
    out = _result(title, vram_gb, ctx, reserve_mib, prefill, kv_resident, res, chunk, kvr, s, s >= need)
    out.slots = slots
    return out

def _result(title, vram_gb, ctx, reserve0, prefill0, kvr0, reserve, chunk, kvr, slack, ok) -> Fit:
    changes = []
    if int(kvr or 0) != int(kvr0 or 0):
        changes.append(f"KV window {kvr} tokens in VRAM, the rest read from RAM")
    if str(chunk) != str(prefill0):
        changes.append(f"prompts read in chunks of {chunk}")
    if reserve != reserve0:
        changes.append(f"memory kept free for other programs {reserve} MiB")
    name = title or "This model"
    line = ""
    if changes or not ok:
        line = f"{name} on this {vram_gb:.0f} GB card: {NOTE_SLOW}" + (" (" + ", ".join(changes) + ")" if changes else "")
    return Fit(ctx, reserve, str(chunk) if str(chunk) != str(prefill0) else None, bool(changes), ok, slack, line, changes,
               kv_resident=int(kvr) if int(kvr or 0) != int(kvr0 or 0) else None)

def drafter_of(args: list) -> str:
    a = [str(x) for x in args]

    def val(f):
        return a[a.index(f) + 1] if f in a[:-1] else None

    if val("--draft") == "dflash2":
        return "dflash2" if val("--draft-fallback") == "none" else "dflash2+mtp"
    return "mtp" if "--mtp" in a[:-1] else "none"

def fit_start(cfg: dict, args: list, vram_mib: float | None, backend: str | None) -> tuple[list, int | None, str]:
    n = cfg.get("parallel")
    n = n if isinstance(n, int) and not isinstance(n, bool) and n >= 2 else 0
    if not vram_mib or backend in (None, "", "metal"):
        return args, None, ""
    if cfg.get("layer_split") or "--layer-split" in args:
        return args, None, ""

    def flag(name):
        return args[args.index(name) + 1] if name in args and args.index(name) + 1 < len(args) else None

    res_s = flag("--kv-resident")
    kv_resident = int(res_s) if res_s and str(res_s).isdigit() else 0
    ctx_s = flag("--max-context")
    ctx = int(ctx_s) if ctx_s and str(ctx_s).isdigit() else 131072
    reserve_s = flag("--vram-reserve-mib")
    reserve = int(reserve_s) if reserve_s and str(reserve_s).isdigit() else 700
    user = [str(a) for a in (cfg.get("user_args") or [])]
    model = str(cfg.get("model_name") or flag("--native") or "")
    vendor = {"sycl": "intel", "cuda": "cuda", "hip": "hip"}.get(str(backend), "other")
    if not n and ("--batch" in args or "--slots" in args):
        b = flag("--batch") or flag("--slots") or "0"
        n = int(b) if str(b).isdigit() and int(b) >= 2 else 0
    pf = flag("--prefill") or "auto"
    fr = plan(model, float(vram_mib) / 1024.0, ctx, flag("--kv") or "int8", reserve, pf, vendor, title=str(cfg.get("model_name") or "This model"),
              ctx_fixed=True, reserve_fixed=(vendor in SINGLE_MEASURED_VENDORS) or ("--vram-reserve-mib" in user),
              prefill_fixed=not str(pf).startswith("auto"), slots=n, kv_resident=kv_resident, drafter=drafter_of(args),
              kv_fixed="--kv-resident" in user)
    if not fr.changed:
        return args, None, fr.line
    out = list(args)
    if fr.kv_resident is not None:
        if "--kv-resident" in out:
            out[out.index("--kv-resident") + 1] = str(fr.kv_resident)
        else:
            out += ["--kv-resident", str(fr.kv_resident)]
    if fr.prefill is not None and "--prefill" in out:
        out[out.index("--prefill") + 1] = fr.prefill
    if fr.reserve_mib != reserve and vendor not in SINGLE_MEASURED_VENDORS:
        if "--vram-reserve-mib" in out:
            out[out.index("--vram-reserve-mib") + 1] = str(fr.reserve_mib)
        else:
            out += ["--vram-reserve-mib", str(fr.reserve_mib)]
    return out, None, fr.line

def fit_context(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, vendor: str = "intel") -> int:
    return int(ctx)

ENGINE_STOP_PATTERNS = (
    re.compile(r"expert cache: no room", re.I),
    re.compile(r"no VRAM is left for the expert cache", re.I),
    re.compile(r"too little free VRAM", re.I),
    re.compile(r"cannot start the prompt path", re.I),
    re.compile(r"device buffers .* do not fit", re.I),
    re.compile(r"weight arena (does not fit|failed)|cudaMalloc\(\d+\) for the weight arena failed", re.I),
    re.compile(r"(session state|head|native dense projections|weights).*(out of memory|does not fit|failed)", re.I),
)
ENGINE_LINE = re.compile(r"^(?:\[litor\]\s*)?litor (?:generate|serve|mtp|dflash2|prefill): ", re.I)

_NOT_A_STOP = re.compile(r"short of GPU memory: |trying a smaller|trying \d+ of \d+ slots|a card this small|LOW: ", re.I)

def engine_stop_reason(lines) -> str | None:
    for raw in reversed([str(x).strip() for x in lines or []]):
        if not ENGINE_LINE.match(raw) or _NOT_A_STOP.search(raw):
            continue
        if any(p.search(raw) for p in ENGINE_STOP_PATTERNS):
            return ENGINE_LINE.sub("", raw, count=1).strip()
    return None
