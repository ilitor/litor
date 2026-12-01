from __future__ import annotations

import threading
from pathlib import Path

FALLBACK = "575.51"
VARIANT = "cuda12"
FEED_SECONDS = 10.0

def major(version: str | None) -> int:
    try:
        return int(str(version or "").strip().split(".")[0])
    except ValueError:
        return 0

def _key(version: str) -> tuple:
    return tuple(int(p) if p.isdigit() else 0 for p in str(version).replace("-", ".").split("."))

def _floor_of(packages, platform: str, variant: str):
    best = None
    for item in packages:
        if item.backend != "cuda" or item.variant != variant or (platform and item.platform != platform):
            continue
        need = (item.min_driver or {}).get("nvidia")
        if not need or not major(need):
            continue
        if best is None or _key(item.version) > _key(best.version):
            best = item
    return None if best is None else str(best.min_driver["nvidia"])

def installed(roots, platform: str, variant: str = VARIANT) -> str | None:
    from litor_ctl import engine_component as ec
    found = []
    for root in roots or ():
        try:
            components, _problems = ec.scan(Path(root))
        except Exception:
            continue
        found.extend(components)
    return _floor_of(found, platform, variant)

def from_feed(source: str, platform: str, variant: str = VARIANT, *, seconds: float = FEED_SECONDS) -> str | None:
    answer: list = []

    def read() -> None:
        try:
            from litor_ctl import feed as feedmod
            from litor_ctl import signing
            loaded = feedmod.fetch(source, signing.load_trusted_keys())
            answer.append(_floor_of(loaded.engine, platform, variant))
        except Exception:
            answer.append(None)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(seconds)
    return answer[0] if answer else None

def cuda12_floor(platform: str, *, roots=(), feed_source: str | None = None) -> tuple[str, str]:
    got = installed(roots, platform)
    if got:
        return got, "as the installed engine package says"
    if feed_source:
        got = from_feed(feed_source, platform)
        if got:
            return got, "as the signed update feed says"
    return FALLBACK, "the figure the published CUDA 12 packages carry"
