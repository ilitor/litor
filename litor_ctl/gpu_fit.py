from __future__ import annotations

from typing import Any

DENSE_GB = 5.0
SYSTEM_ROOM_GB = 10.0
DENSE_EXTRA_GB = 1.0
SPLIT_CARD_OVERHEAD_GB = 2.0
SPLIT_MIN_VRAM_GB = 8.0
SPLIT_PROMPT_VRAM_GB = 12.0
MIN_CARD_GB = 4.0
FITS_SPARE_RAM_GB = 4.0
SPLIT_PROMPT_GAIN = "about 20% faster"

def _round1(x: float) -> float:
    return round(float(x) * 10) / 10

BACKEND_VENDOR = {"cuda": "nvidia", "hip": "amd", "sycl": "intel", "metal": "apple"}
def vendor_of_backend(backend: str | None) -> str | None:
    return BACKEND_VENDOR.get(str(backend or "").lower())

def _vendor(card: dict) -> str | None:
    v = card.get("vendor")
    return str(v).lower() if v else None

def for_vendor(cards: list[dict], vendor: str | None) -> tuple[list[dict], list[dict]]:
    if not vendor:
        return list(cards or []), []
    mine = [c for c in cards or [] if _vendor(c) in (None, vendor)]
    return mine, [c for c in cards or [] if _vendor(c) not in (None, vendor)]

STRIX_Q4_MODEL = "UD-Q4_K_XL"
STRIX_Q4_NOTE = ("UD-Q4_K_XL on a Ryzen AI Max (Strix Halo) sometimes stopped on the first request after a start in our tests of older engines. "
                 "Engine 0.1.62 did not in our tests (an 8-hour chat run and several starts), but that is too few starts to be sure. If it "
                 "happens, stop the engine and start it again. UD-IQ4_XS is the choice if you want to be sure. Nothing is refused.")

def is_strix_halo_card(card: dict) -> bool:
    if not isinstance(card, dict):
        return False
    text = " ".join(str(card.get(k) or "") for k in ("name", "arch", "gfx")).lower()
    return "gfx1151" in text or "strix halo" in text or any(x in text for x in ("8060s", "8050s", "8040s"))

def memory_needed(variant: dict) -> float:
    if isinstance(variant.get("memory_gb"), (int, float)):
        return float(variant["memory_gb"])
    if variant.get("mem_total") and isinstance(variant.get("ram_needed_gb"), (int, float)):
        return float(variant["ram_needed_gb"])
    return _round1(float(variant.get("experts_gb") or variant.get("ram_needed_gb") or 0) + DENSE_EXTRA_GB)

def verdict(f: dict) -> str:
    if not f.get("known"):
        return "unknown"
    if f["spill_gb"] >= 1.0:
        return "spills"
    return "fits" if f["spare_ram_gb"] >= FITS_SPARE_RAM_GB or f["ram_use_gb"] <= 0 else "tight"

def _shares_memory(c: dict) -> bool:
    return bool(c.get("integrated") or c.get("uma") or c.get("unified_memory") or c.get("unified_gb") or str(c.get("vendor")) == "apple")

def _name(c: dict) -> str:
    n = str(c.get("name") or f"card {c.get('index')}")
    for junk in ("NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD "):
        n = n.replace(junk, "")
    return n + (f" (card {c.get('index')})" if c.get("_dup") else "")

_RANK = {"fits": 0, "tight": 1, "unknown": 2, "spills": 3}

def recommended_cards(memory_gb: float, ram_gb: float | None, cards: list[dict], vendor: str | None = None) -> list[int]:
    res = options(memory_gb, ram_gb, cards, vendor)
    return next((o["cards"] for o in res["options"] if o["recommended"]), [])
