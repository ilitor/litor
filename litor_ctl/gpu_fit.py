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

def fit(memory_gb: float, ram_gb: float | None, vram_gb: float) -> dict[str, Any]:
    vram = float(vram_gb or 0)
    if not ram_gb or ram_gb <= 0:
        return {"vram_use_gb": 0.0, "ram_use_gb": 0.0, "spill_gb": 0.0, "spare_ram_gb": 0.0, "known": False}
    experts = max(0.0, memory_gb - DENSE_EXTRA_GB)
    on_gpu = max(0.0, min(experts, vram - DENSE_GB))
    ram_room = max(0.0, float(ram_gb) - SYSTEM_ROOM_GB)
    spill = max(0.0, experts - on_gpu - ram_room)
    in_ram = max(0.0, experts - on_gpu - spill)
    return {"vram_use_gb": _round1(min(vram, DENSE_GB + on_gpu) if vram > 0 else 0.0),
            "ram_use_gb": _round1(in_ram + (DENSE_EXTRA_GB if vram <= 0 else 0)), "spill_gb": _round1(spill),
            "spare_ram_gb": _round1(max(0.0, ram_room - in_ram)), "known": True}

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

def own_memory_gb(c: dict) -> float:
    if c.get("uma") or c.get("integrated"):
        return float(c.get("dedicated_gb") or 0)
    return float(c.get("vram_gb") or 0)

def _option(key: str, cards: list[dict], memory_gb: float, ram_gb: float | None) -> dict[str, Any]:
    n = len(cards)
    total = sum(own_memory_gb(c) for c in cards)
    eff = total - SPLIT_CARD_OVERHEAD_GB * (n - 1)
    f = fit(memory_gb, ram_gb, eff)
    v = verdict(f)
    names = " + ".join(_name(c) for c in cards)
    label = f"{names} + RAM" if n == 1 else f"{names} + RAM (layer split)"
    have = (eff + max(0.0, float(ram_gb or 0) - SYSTEM_ROOM_GB))
    if v == "unknown":
        words = "memory of this computer unknown"
    elif v == "spills":
        words = f"does not fit in memory: about {f['spill_gb']:.0f} GB is read from the SSD while answering (slower)"
    elif v == "tight":
        words = f"fits, but tight: needs {memory_gb:.0f} GB of the {have:.0f} GB available"
    else:
        words = f"fits: needs {memory_gb:.0f} GB of the {have:.0f} GB available"
    notes = []
    if n >= 2:
        notes.append(f"prompts are read {SPLIT_PROMPT_GAIN}; the cards share the layers (docs/MULTI_GPU.md)")
        small = [c for c in cards[1:] if float(c.get("vram_gb") or 0) < SPLIT_PROMPT_VRAM_GB - 0.5]
        if small and float(cards[0].get("vram_gb") or 0) >= SPLIT_PROMPT_VRAM_GB - 0.5:
            notes.append(f"{_name(small[0])} is small: it can make prompts slower than the first card alone")
    return {"key": key, "cards": [c.get("index") for c in cards], "label": label, "verdict": v, "summary": f"{label}: {words}",
            "words": words, "vram_gb": _round1(total), "spill_gb": f["spill_gb"], "ram_use_gb": f["ram_use_gb"],
            "spare_ram_gb": f["spare_ram_gb"], "notes": notes, "recommended": False}

_RANK = {"fits": 0, "tight": 1, "unknown": 2, "spills": 3}

def recommended_cards(memory_gb: float, ram_gb: float | None, cards: list[dict], vendor: str | None = None) -> list[int]:
    res = options(memory_gb, ram_gb, cards, vendor)
    return next((o["cards"] for o in res["options"] if o["recommended"]), [])
