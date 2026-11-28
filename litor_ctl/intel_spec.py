from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import user_args

SETUP_DEFAULT_SPEC = "4"
TWO_CARD_SPEC = "2"

BATTLEMAGE_ID_RANGE = (0xE200, 0xE2FF)

def is_battlemage(driver: str, devid: str) -> bool:
    if driver != "xe":
        return False
    try:
        n = int(str(devid).lower().replace("0x", ""), 16)
    except ValueError:
        return False
    return BATTLEMAGE_ID_RANGE[0] <= n <= BATTLEMAGE_ID_RANGE[1]

def sysfs_cards(drm: str | os.PathLike = "/sys/class/drm") -> list[dict]:
    out = []
    for card in sorted(Path(drm).glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        try:
            vendor = (dev / "vendor").read_text().strip().lower()
            devid = (dev / "device").read_text().strip().lower().replace("0x", "")
            driver = os.path.basename(os.path.realpath(dev / "driver")) if (dev / "driver").exists() else ""
        except OSError:
            continue
        if vendor != "0x8086" or driver not in ("xe", "i915"):
            continue
        if driver == "i915" and not devid.startswith("56"):
            continue
        out.append({"index": len(out), "driver": driver, "devid": devid})
    return out

def exactly_two_battlemage(cards: list[dict]) -> bool:
    return len(cards) == 2 and all(is_battlemage(c.get("driver", ""), c.get("devid", "")) for c in cards)

def _spec_group(args: list[str]) -> int:
    for i, a in enumerate(args):
        if a == "--spec" and i + 1 < len(args):
            return i + 1
    return -1

def apply_to_config(cfg: dict, cards: list[dict]) -> str:
    args, note = plan(cfg.get("args"), cfg.get("user_args"), cards, mtp_off=cfg.get("mtp") is False)
    if not note:
        return ""
    cfg["args"] = args
    written = cfg.get(user_args.WRITTEN_KEY)
    if isinstance(written, list):
        w = [str(a) for a in written]
        i = _spec_group(w)
        if i >= 0 and w[i] == SETUP_DEFAULT_SPEC:
            w[i] = TWO_CARD_SPEC
            cfg[user_args.WRITTEN_KEY] = w
    return note
