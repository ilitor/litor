from __future__ import annotations

import sys

NO_DOWNLOAD = ("Litor can't download models for an Intel Arc card yet. Choose \"Use your own GGUF…\" and pick the folder that holds the model's "
               ".gguf files; Litor prepares them for this card.")

def families() -> tuple:
    from litor_cli.launch import adopt
    return tuple(adopt.FAMILIES)

def can_set_up(family: str, family_def: dict | None = None) -> bool:
    return family in families() or bool((family_def or {}).get("feed"))

def model_files_in(folder, family: str, family_def: dict | None = None) -> list:
    from pathlib import Path
    from litor_cli.launch import adopt
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return adopt.model_files(folder, family, family_def)

def supported_here(platform: str | None = None) -> bool:
    return (platform or sys.platform).startswith("linux")

def arc_cards(root: str = "/sys/class/drm") -> list[dict]:
    from litor_cli.launch.catalog import intel_arc_cards
    return intel_arc_cards(root)

def engine_is_intel() -> bool:
    from litor_ctl import engine_component as ec
    return ec.detect_backend()[0] == "sycl"

def cards_to_add(nvidia: list[dict], amd: list[dict], *, platform: str | None = None, cards=None, intel_engine=None) -> list[dict]:
    if not supported_here(platform):
        return []
    if any(g.get("usable") for g in nvidia) or any(g.get("usable") for g in amd):
        return []
    cards, intel_engine = cards or arc_cards, intel_engine or engine_is_intel
    try:
        found = cards()
        if not found or not intel_engine():
            return []
    except Exception:
        return []
    return [dict(c) for c in found]
