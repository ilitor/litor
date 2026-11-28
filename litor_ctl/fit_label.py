from __future__ import annotations

FITS = "fits"
SLOWER = "may run slower"

_GB = 1e9
_TABLE_BYTES = {"qwen": 28_800_138_432, "swift": 28_800_138_432, "coder": 28_800_138_432, "unsloth": 28_800_138_432, "nvfp4": 51_200_246_176}
_BIG_UNSLOTH = ("UD-Q5_K_XL", "UD-Q6_K_XL", "Q8_0")
_BIG_TABLE_BYTES = 54_400_261_312
_PACK_GB = {("nvfp4", "NVFP4-QAD"): 76.8}

def table_gb(family: str | None, model: str | None, d: dict) -> float:
    if d.get("mem_total") or family == "gyro":
        return max(0.0, float(d["download_gb"]) - float(d["ram_gb"]))
    if family == "unsloth" and model in _BIG_UNSLOTH:
        return _BIG_TABLE_BYTES / _GB
    return _TABLE_BYTES.get(str(family), 0) / _GB

def files_gb(family: str | None, model: str | None, d: dict) -> float:
    if (family, model) in _PACK_GB:
        return _PACK_GB[(family, model)]
    return round(float(d["download_gb"]) - table_gb(family, model, d), 1)

def card_room_gb(cards: list[dict] | None) -> float:
    best = 0.0
    for c in cards or []:
        gb = float(c.get("dedicated_gb") or 0.0) if c.get("uma") else float(c.get("vram_gb") or 0.0)
        best = max(best, gb)
    return best

def label(size_gb: float, ram_gb: float | None, vram_gb: float | None) -> str:
    return FITS if float(size_gb) <= float(ram_gb or 0.0) + float(vram_gb or 0.0) else SLOWER
