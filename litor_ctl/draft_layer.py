from __future__ import annotations

from typing import Any

MTP_FLAGS = {"--mtp": True, "--spec-min-p": True, "--batch-mtp": False}

def is_off(cfg: dict[str, Any] | None) -> bool:
    return isinstance(cfg, dict) and cfg.get("mtp") is False

def strip(args: list[Any]) -> tuple[list[str], list[str]]:
    out: list[str] = []
    removed: list[str] = []
    items = [str(a) for a in args]
    i = 0
    while i < len(items):
        a = items[i]
        if a in MTP_FLAGS:
            removed.append(a)
            i += 2 if MTP_FLAGS[a] and i + 1 < len(items) and not items[i + 1].startswith("--") else 1
            continue
        out.append(a)
        i += 1
    return out, removed

def apply(cfg: dict[str, Any]) -> list[str]:
    if not is_off(cfg) or not isinstance(cfg.get("args"), list):
        return []
    cfg["args"], removed = strip(cfg["args"])
    return removed
