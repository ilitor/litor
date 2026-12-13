from __future__ import annotations

import subprocess

GIB = 1 << 30
MIB = 1 << 20
_GPU_VRAM_MIB: int | None = None


def gpu_total_mib() -> int:
    global _GPU_VRAM_MIB
    if _GPU_VRAM_MIB is not None:
        return _GPU_VRAM_MIB
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        )
        vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        if vals:
            _GPU_VRAM_MIB = max(vals)
            return _GPU_VRAM_MIB
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    _GPU_VRAM_MIB = 12288
    return _GPU_VRAM_MIB


def qwen35_ctx_limit(
    model_bytes: int = 0,
    gpu_mib: int | None = None,
    parallel: int = 1,
    kv_mode: str = "q8",
) -> int:
    vram_mib = int(gpu_mib) if (isinstance(gpu_mib, (int, float)) and gpu_mib > 0) else gpu_total_mib()
    slots = max(1, min(int(parallel or 1), 8))
    if normalize_kv_mode(kv_mode) == "q4":
        weights_mib = max(6700, min(int(model_bytes) // MIB, 7400)) if model_bytes > 0 else 6800
        kv_avail = vram_mib - weights_mib - 1500 - slots * 420
        per_slot = kv_avail // slots
        if per_slot >= 5200:
            return 262144
        if per_slot >= 2700:
            return 131072
        if per_slot >= 1450:
            return 65536
        if per_slot >= 720:
            return 32768
        if per_slot >= 360:
            return 16384
        if per_slot >= 180:
            return 8192
        return 4096
    weights_mib = (int(model_bytes) // MIB) if model_bytes > 0 else 7600
    kv_avail = vram_mib - weights_mib - 2200 - slots * 165
    per_slot = kv_avail // slots
    if per_slot >= 10000:
        return 262144
    if per_slot >= 5200:
        return 131072
    if per_slot >= 2950:
        return 65536
    if per_slot >= 1400:
        return 32768
    if per_slot >= 620:
        return 16384
    if per_slot >= 300:
        return 8192
    return 4096

PROFILES = {
    "basico": {
        "id": "basico",
        "label": "Básico",
        "tag": "Ligero · deja margen al sistema",
        "pct": 55,
        "vram_reserve_mib": 2048,
        "default_ctx": 65536,
        "conv_cap_mib": 2048,
        "conv_slots": 4,
    },
    "mediano": {
        "id": "mediano",
        "label": "Mediano",
        "tag": "Equilibrado · velocidad y estabilidad",
        "pct": 80,
        "vram_reserve_mib": 640,
        "default_ctx": 131072,
        "conv_cap_mib": 4096,
        "conv_slots": 6,
    },
    "alto": {
        "id": "alto",
        "label": "Alto",
        "tag": "Máximo rendimiento · exprime la GPU",
        "pct": 96,
        "vram_reserve_mib": 224,
        "default_ctx": 262144,
        "conv_cap_mib": 8192,
        "conv_slots": 8,
    },
}

PROFILE_ORDER = ("basico", "mediano", "alto")
CONTEXT_OPTIONS = (32768, 65536, 131072, 262144)
QWEN4_CONTEXT_OPTIONS = (32768, 65536, 131072, 262144, 524288, 1048576)
PARALLEL_OPTIONS = (1, 2, 4, 8)
KV_MODES = ("q8", "q4")
DEFAULT_PARALLEL = 4
TURBO_INKLING_ARGS = ("--attn-quant", "q4_k", "--expert-min", "0.085")
LOSSLESS_INKLING_ENV = {
    "LITOR_INK_CORE_MIN": "0.0",
    "LITOR_INK_EXPERT_RENORM": "0",
    "LITOR_INK_ROUTE_MASS": "1.0",
    "LITOR_INK_COLD_MIN": "0.0",
    "LITOR_INK_COLD_CAP": "0",
    "LITOR_INK_COLD_MASS": "0.0",
    "LITOR_INK_EXP_NVFP4": "0",
    "LITOR_INK_KV_Q4": "0",
    "LITOR_INK_SWA_Q4": "0",
    "LITOR_INK_ROUTER8": "0",
    "LITOR_INK_CTRL8": "0",
    "LITOR_INK_GEMM16": "0",
    "LITOR_INK_HEAD_BITS": "2",
    "LITOR_INK_HEAD_SELECT": "4096",
}
TURBO_INKLING_ENV = {
    **LOSSLESS_INKLING_ENV,
    "LITOR_INK_CORE_MIN": "0.075",
    "LITOR_INK_EXPERT_RENORM": "2",
    "LITOR_INK_ROUTE_MASS": "0.45",
    "LITOR_INK_COLD_MIN": "0.14",
    "LITOR_INK_COLD_CAP": "1",
    "LITOR_INK_COLD_MASS": "0.30",
    "LITOR_INK_EXP_NVFP4": "1",
}
LOSSLESS_QWEN4_ENV = {
    "LITOR_Q4_DRAFT_PROXY": "1",
    "LITOR_Q4_COLD_MIN": "0.0",
    "LITOR_Q4_COLD_CAP": "0",
    "LITOR_Q4_COLD_MASS": "0.0",
    "LITOR_Q4_IQ_MISS_PCT": "75",
    "LITOR_Q4_GPU_MISS_PCT": "75",
    "LITOR_Q4_TURBO": "0",
}
TURBO_QWEN4_ENV = {
    **LOSSLESS_QWEN4_ENV,
    "LITOR_Q4_TURBO": "1",
    "LITOR_Q4_COLD_MIN": "0.085",
    "LITOR_Q4_COLD_CAP": "1",
    "LITOR_Q4_COLD_MASS": "0.22",
    "LITOR_Q4_COLD_PROTECT": "2",
}


def qwen4_prefill_chunk(gpu_mib: int | None = None) -> int:
    vram_mib = int(gpu_mib) if (isinstance(gpu_mib, (int, float)) and gpu_mib > 0) else gpu_total_mib()
    return 3584 if vram_mib >= 10000 else 1024


def normalize_profile(name: str | None) -> str:
    if isinstance(name, str) and name.lower() in PROFILES:
        return name.lower()
    return "mediano"


def normalize_ctx(
    ctx,
    profile: str,
    is_lfm2: bool = False,
    fast_gpu: bool = True,
    is_qwen35: bool = False,
    model_bytes: int = 0,
    gpu_mib: int | None = None,
    parallel: int = 1,
    is_qwen4: bool = False,
    kv_mode: str = "q8",
) -> int:
    if is_qwen4:
        limit = 1048576
        if isinstance(ctx, (int, float)) and not isinstance(ctx, bool) and int(ctx) >= 4096:
            return min(int(ctx), limit)
        p_id = normalize_profile(profile)
        return 32768 if p_id == "basico" else (65536 if p_id == "mediano" else 131072)
    limit = qwen35_ctx_limit(model_bytes, gpu_mib, parallel=parallel, kv_mode=kv_mode) if is_qwen35 else (128000 if is_lfm2 else (262144 if fast_gpu else 172032))
    if isinstance(ctx, (int, float)) and not isinstance(ctx, bool) and int(ctx) >= 4096:
        return min(int(ctx), limit)
    default_ctx = min(32768, limit) if is_qwen35 else PROFILES[normalize_profile(profile)]["default_ctx"]
    return min(default_ctx, limit)


def normalize_parallel(parallel, is_lfm2: bool = False, is_qwen35: bool = False, is_qwen4: bool = False) -> int:
    if is_lfm2 or is_qwen4:
        return 1
    cap = 8 if is_qwen35 else 16
    if isinstance(parallel, (int, float)) and not isinstance(parallel, bool) and int(parallel) >= 1:
        return max(1, min(int(parallel), cap))
    return 1


def strip_parallel_args(args: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in ("--batch", "--slots", "--parallel"):
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def conv_cache_mib(model_bytes: int, profile: str) -> int:
    p = PROFILES[normalize_profile(profile)]
    try:
        import psutil
        total = psutil.virtual_memory().total
    except (ImportError, OSError):
        return 0
    margin = 8 * GIB if p["id"] == "basico" else (6 * GIB if p["id"] == "mediano" else 4 * GIB)
    mib = min(max(total - model_bytes - margin, 0) // 2, p["conv_cap_mib"] * MIB) // MIB
    return int(mib) if mib >= 512 else 0


def apply_runtime_args(
    base_args: list[str],
    model_path: str,
    profile: str,
    ctx: int,
    model_bytes: int,
    is_lfm2: bool = False,
    parallel: int | None = None,
    is_qwen35: bool = False,
    turbo: bool = False,
    is_qwen4: bool = False,
    kv_mode: str = "q8",
) -> list[str]:
    p = PROFILES[normalize_profile(profile)]
    drop_val = {
        "-m", "--model", "--ctx", "--vram-reserve-mib", "--attn-quant",
        "--expert-min", "--conversation-cache-mib", "--conversation-cache-slots",
        "--batch", "--slots", "--parallel", "--spec", "--kv", "--prefill",
    }
    if is_qwen35 or is_qwen4:
        drop_val.add("--embed-swap")
    drop_flag = {"--vision", "--vram-elastic"} if (is_lfm2 or is_qwen35 or is_qwen4) else set()
    kept: list[str] = []
    i = 0
    while i < len(base_args):
        a = base_args[i]
        if a in drop_val:
            i += 2
            continue
        if a in drop_flag:
            i += 1
            continue
        kept.append(a)
        i += 1
    args = ["-m", str(model_path), "--ctx", str(int(ctx))]
    if is_qwen4:
        q4_kv = normalize_kv_mode(kv_mode)
        if int(ctx) > 524288 and gpu_total_mib() <= 18000:
            q4_kv = "q4"
        args += [
            "--spec", "5" if turbo else "4",
            "--kv", q4_kv,
            "--prefill", str(qwen4_prefill_chunk()),
            "--vram-reserve-mib", str(p["vram_reserve_mib"]),
        ]
        if turbo:
            args += ["--expert-min", "0.055"]
        args += kept
        return args
    if is_qwen35:
        q35_kv = normalize_kv_mode(kv_mode)
        args += ["--spec", "5" if turbo else "4", "--kv", q35_kv, "--prefill", "1024"]
        par = normalize_parallel(parallel, is_lfm2=False, is_qwen35=True)
        if par > 1:
            args += ["--batch", str(par)]
        args += kept
        return args
    if not is_lfm2:
        if turbo:
            args += list(TURBO_INKLING_ARGS)
        args += ["--vram-reserve-mib", str(p["vram_reserve_mib"])]
        par = normalize_parallel(parallel, is_lfm2=False)
        if par > 1:
            args += ["--batch", str(par)]
    cache = conv_cache_mib(model_bytes, p["id"])
    if cache:
        args += ["--conversation-cache-mib", str(cache), "--conversation-cache-slots", str(p["conv_slots"])]
    args += kept
    return args


def normalize_kv_mode(mode: str | None) -> str:
    if isinstance(mode, str) and mode.strip().lower() in ("q4", "kv4", "4", "q4_long"):
        return "q4"
    return "q8"


def apply_runtime_env(
    base_env: dict[str, str] | None = None,
    is_lfm2: bool = False,
    is_qwen35: bool = False,
    turbo: bool = False,
    kv_mode: str = "q8",
    is_qwen4: bool = False,
) -> dict[str, str]:
    env = dict(base_env or {})
    if is_qwen4:
        for k in LOSSLESS_INKLING_ENV:
            env.pop(k, None)
        env.update(TURBO_QWEN4_ENV if turbo else LOSSLESS_QWEN4_ENV)
        return env
    if is_lfm2 or is_qwen35:
        for k in LOSSLESS_INKLING_ENV:
            env.pop(k, None)
        for k in LOSSLESS_QWEN4_ENV:
            env.pop(k, None)
        return env
    for k in LOSSLESS_QWEN4_ENV:
        env.pop(k, None)
    env.update(TURBO_INKLING_ENV if turbo else LOSSLESS_INKLING_ENV)
    env["LITOR_INK_KV_Q4"] = "1" if normalize_kv_mode(kv_mode) == "q4" else "0"
    env["LITOR_INK_SWA_Q4"] = "0"
    return env


def detect_kv_mode_from_env(
    env: dict[str, str] | None = None,
    is_lfm2: bool = False,
    is_qwen35: bool = False,
    is_qwen4: bool = False,
    args: list[str] | None = None,
) -> str:
    if is_lfm2:
        return "q8"
    if is_qwen35 or is_qwen4:
        a = list(args or ())
        for i, tok in enumerate(a):
            if tok == "--kv" and i + 1 < len(a):
                return normalize_kv_mode(a[i + 1])
        return "q8"
    return "q4" if str((env or {}).get("LITOR_INK_KV_Q4") or "") == "1" else "q8"


def detect_turbo_from_args(args: list[str], env: dict[str, str] | None = None, is_qwen35: bool = False, is_qwen4: bool = False) -> bool:
    if is_qwen4:
        if "--expert-min" in args:
            return True
        for i, a in enumerate(args):
            if a == "--spec" and i + 1 < len(args):
                try:
                    if int(args[i + 1]) >= 5:
                        return True
                except ValueError:
                    pass
        e = env or {}
        if str(e.get("LITOR_Q4_TURBO") or "") == "1":
            return True
        try:
            if e.get("LITOR_Q4_N_USED") is not None and int(e.get("LITOR_Q4_N_USED") or 8) < 8:
                return True
            if int(e.get("LITOR_Q4_GPU_MISS_PCT") or 75) <= 25:
                return True
            if float(e.get("LITOR_Q4_COLD_MIN") or 0.0) > 0.0 and float(e.get("LITOR_Q4_COLD_MASS") or 0.0) > 0.0:
                return True
        except ValueError:
            pass
        return False
    if is_qwen35:
        for i, a in enumerate(args):
            if a == "--spec" and i + 1 < len(args):
                try:
                    return int(args[i + 1]) >= 5
                except ValueError:
                    return False
        return False
    if "--expert-min" in args or "--attn-quant" in args:
        return True
    e = env or {}
    if str(e.get("LITOR_INK_EXP_NVFP4") or "") == "1":
        return True
    try:
        if float(e.get("LITOR_INK_COLD_MIN") or 0.0) > 0.0:
            return True
    except ValueError:
        pass
    return False


def detect_parallel_from_args(args: list[str]) -> int:
    for i, a in enumerate(args):
        if a in ("--batch", "--slots", "--parallel") and i + 1 < len(args):
            try:
                return max(1, min(int(args[i + 1]), 16))
            except ValueError:
                pass
    return 1


def detect_profile_from_args(args: list[str]) -> tuple[str, int]:
    reserve = None
    ctx = 131072
    for i, a in enumerate(args):
        if a == "--vram-reserve-mib" and i + 1 < len(args):
            try:
                reserve = int(args[i + 1])
            except ValueError:
                pass
        elif a == "--ctx" and i + 1 < len(args):
            try:
                ctx = int(args[i + 1])
            except ValueError:
                pass
    if reserve is None:
        return "alto", ctx
    if reserve >= 1536:
        return "basico", ctx
    if reserve >= 448:
        return "mediano", ctx
    return "alto", ctx
