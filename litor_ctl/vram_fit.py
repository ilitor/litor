from __future__ import annotations

import re
CHUNK_STEPS = (1024, 512, 256)
RESERVE_FLOOR_MIB = 100
AUTO_CHUNK = 2048
MIN_SLOTS = 128
SLOT_MIB = 1.243
MARGIN_MIB = 64
SESSION_FIXED_MIB = 121
KV_BYTES = {"fp16": 2112, "int8": 1056, "q4_0": 576, "k8v4": 816}
KV_MEASURED_FACTOR = 1.054
GAP_MIB = {"intel": 471}
MIN_CARD_GB = 5.0

BASE_MIB = {"gyro-m": 5945, "gyro-s": 4720}
BASE_GENERIC_MIB = 2448

BASE_SLOTTED_MIB = {("intel", "flash-next"): 4500, ("cuda", "flash-next"): 4990,
                    ("hip", "flash-next"): 3900}
SLOT_SLOTTED_MIB = 2.22

WORKING_CACHE_MIB = {"cuda": 263 * 2.54, "hip": 263 * 2.54}
SINGLE_MEASURED_VENDORS = ("cuda", "hip")
DRAFTER_DELTA_MIB = {"mtp": 0, "dflash2": -119, "dflash2+mtp": 502, "none": -835}

KNOBS = {"cuda": ("kv_resident",), "hip": ("kv_resident",), "intel": ("chunk", "reserve", "kv_resident"), "other": ("chunk", "reserve")}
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

def measured(model: str, slots: int, vendor: str, drafter: str = "mtp") -> bool:
    if slotted_base_mib(model, vendor, drafter) is None:
        return False
    return slots >= 2 or str(vendor or "").lower() in SINGLE_MEASURED_VENDORS

def needed_mib(model: str = "", slots: int = 0, vendor: str = "intel", drafter: str = "mtp") -> float:
    if measured(model, slots, vendor, drafter):
        if slots >= 2 and str(vendor or "").lower() in WORKING_CACHE_MIB:
            return WORKING_CACHE_MIB[str(vendor).lower()] + MARGIN_MIB
        return SLOT_RUN_MIN * SLOT_SLOTTED_MIB + MARGIN_MIB
    return MIN_SLOTS * SLOT_MIB + MARGIN_MIB

def ctx_label(ctx: int) -> str:
    return f"{ctx // 1024}K" if ctx % 1024 == 0 else f"{ctx} tokens"

def drafter_of(args: list) -> str:
    a = [str(x) for x in args]

    def val(f):
        return a[a.index(f) + 1] if f in a[:-1] else None

    if val("--draft") == "dflash2":
        return "dflash2" if val("--draft-fallback") == "none" else "dflash2+mtp"
    return "mtp" if "--mtp" in a[:-1] else "none"

ENGINE_LINE = re.compile(r"^(?:\[litor\]\s*)?litor (?:generate|serve|mtp|dflash2|prefill): ", re.I)

