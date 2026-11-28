from __future__ import annotations

GIB = 2 ** 30
BYTES_PER_TOKEN = 11 * 2 * 256 * 2 * 4 + 2 * 256 * 2 * 2
STATE_GIB = 0.07e9 / GIB
BASE_GIB = 8.55
HYBRID_MIN_GIB = {"UD-Q4_K_XL": 1256 / 1024, "UD-Q6_K_XL": 1760 / 1024, "Q8_0": 1760 / 1024}
FAMILY_NAME = "qwen3.6-35b-a3b"
DEFAULT_CONTEXT = 131072
MENU = [8192, 32768, 65536, 131072, 204800, 262144]

def fixed_gib(model: str | None) -> float | None:
    h = HYBRID_MIN_GIB.get(str(model or ""))
    return None if h is None else BASE_GIB + h + STATE_GIB

def inputs(name: str | None, model: str | None) -> dict | None:
    f = fixed_gib(model) if str(name or "").lower() == FAMILY_NAME else None
    return None if f is None else {"bytes_per_token": BYTES_PER_TOKEN, "fixed_gb": round(f, 4)}

def from_model_name(model_name: str | None) -> dict | None:
    low = str(model_name or "").lower()
    if not low.startswith(FAMILY_NAME + "-"):
        return None
    size = low[len(FAMILY_NAME) + 1:]
    return next((inputs(FAMILY_NAME, m) for m in HYBRID_MIN_GIB if m.lower() == size), None)

def cache_gib(ctx: int) -> float:
    return int(ctx) * BYTES_PER_TOKEN / GIB

def need_gib(fit: dict, ctx: int) -> float:
    return float(fit["fixed_gb"]) + int(ctx) * float(fit["bytes_per_token"]) / GIB

def fits(fit: dict, vram_gb: float, ctx: int) -> bool:
    return need_gib(fit, ctx) <= float(vram_gb)

def largest_fit(fit: dict | None, vram_gb: float | None, choices) -> int | None:
    if not fit or not vram_gb or float(vram_gb) <= 0:
        return None
    ok = [int(c) for c in choices if fits(fit, float(vram_gb), int(c))]
    return max(ok) if ok else 0

def recommended(fit: dict | None, vram_gb: float | None, choices, default: int = DEFAULT_CONTEXT) -> int:
    best = largest_fit(fit, vram_gb, choices)
    if best is None:
        return default
    if best == 0:
        return min(int(c) for c in choices)
    return min(best, default)

def label(ctx: int) -> str:
    return f"{ctx // 1024}K" if ctx % 1024 == 0 else f"{ctx:,} tokens"

def warning(fit: dict | None, vram_gb: float | None, ctx: int, choices) -> str | None:
    best = largest_fit(fit, vram_gb, choices)
    if not best or fits(fit, float(vram_gb), int(ctx)):
        return None
    return (f"At {label(int(ctx))}, this model's conversation memory needs about {int(ctx) * float(fit['bytes_per_token']) / GIB:.1f} GB of graphics memory. With the model "
            f"itself that is more than this card's {float(vram_gb):.0f} GB, so it will probably not start. {label(best)} fits on this card: choose "
            f"{label(best)} or less.")
