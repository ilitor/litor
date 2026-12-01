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


def qwen35_ctx_limit(model_bytes: int = 0, gpu_mib: int | None = None) -> int:
    vram_mib = int(gpu_mib) if (isinstance(gpu_mib, (int, float)) and gpu_mib > 0) else gpu_total_mib()
    weights_mib = (int(model_bytes) // MIB) if model_bytes > 0 else 7600
    avail_mib = vram_mib - weights_mib - 2400
    if avail_mib >= 6800:
        return 131072
    if avail_mib >= 3100:
        return 65536
    if avail_mib >= 1300:
        return 32768
    return 16384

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
PARALLEL_OPTIONS = (1, 2, 4, 8)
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
) -> int:
    limit = qwen35_ctx_limit(model_bytes, gpu_mib) if is_qwen35 else (128000 if is_lfm2 else (262144 if fast_gpu else 172032))
    if isinstance(ctx, (int, float)) and not isinstance(ctx, bool) and int(ctx) >= 4096:
        return min(int(ctx), limit)
    default_ctx = min(32768, limit) if is_qwen35 else PROFILES[normalize_profile(profile)]["default_ctx"]
    return min(default_ctx, limit)


def normalize_parallel(parallel, is_lfm2: bool = False, is_qwen35: bool = False) -> int:
    if is_lfm2 or is_qwen35:
        return 1
    if isinstance(parallel, (int, float)) and not isinstance(parallel, bool) and int(parallel) >= 1:
        return max(1, min(int(parallel), 16))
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
