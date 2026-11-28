from __future__ import annotations

import importlib.util
import os
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from litor_ctl import acquisition, drafting, transfer
from litor_ctl import feed as feedmod

Progress = Callable[[str, int, int], None]

def _mb(size: int) -> str:
    return f"{size / 1e6:.0f} MB"

def plan(data_dir: str | Path, engine: str | os.PathLike[str] | None = None, *, model_name: str | None = None, backend: str | None = None, archs=None,
         args: list | None = None, vram_mib: float | None = None) -> dict:
    tuned = drafting.tuned_applies(backend, model_name, archs, args=args, vram_mib=vram_mib)
    variant = drafting.tuned_variant(backend, model_name)
    pin = drafting.tuned_pack(variant)
    ready = drafting.tuned_ok(data_dir, variant) if tuned else drafting.pack_ready(data_dir)
    gb = 0.0 if ready else (pin.gb if tuned else drafting.DOWNLOAD_GB)
    if ready:
        text = "The DFlash2 drafter is already on this computer."
    elif tuned:
        text = (f"The DFlash2 drafter is {pin.gb:.2f} GB to download, from Litor's signed update feed, Apache-2.0 (a copy of {drafting.REPO} that Litor tuned). "
                f"It needs about {drafting.vram_gb(data_dir, engine):.1f} GB of graphics memory, less than the MTP's layer, which is not loaded beside it.")
    else:
        text = (f"The DFlash2 drafter is {drafting.DOWNLOAD_GB:.1f} GB to download (it is packed to {drafting.PACK_GB:.2f} GB for the engine and the "
                f"download is removed), from {drafting.REPO}, {drafting.LICENSE}. It needs about {drafting.vram_gb(data_dir, engine):.1f} GB of graphics memory, "
                "less than the MTP's layer, which is not loaded beside it.")
    return {"ready": ready, "gb": gb, "drafter_gb": pin.gb if tuned else drafting.DOWNLOAD_GB, "tuned": tuned, "file": pin.name if tuned else drafting.PACK_NAME,
            "vram_gb": drafting.vram_gb(data_dir, engine), "selq4": drafting.uses_selector_q4(data_dir, engine), "pack": str(drafting.pack_path(data_dir, model_name=model_name, backend=backend)), "repo": drafting.REPO, "revision": drafting.REVISION, "text": text}

REACH_SECONDS = 6.0

def _hub_snapshots() -> list[Path]:
    roots: list[Path] = []
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(name):
            roots.append(Path(os.environ[name]))
    if os.environ.get("HF_HOME"):
        roots.append(Path(os.environ["HF_HOME"]) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return [r / ("models--" + drafting.REPO.replace("/", "--")) / "snapshots" / drafting.REVISION for r in roots]

def _present(folders: list[Path], spec) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for name, size, sha in spec:
        for folder in folders:
            candidate = folder / name
            try:
                if candidate.is_file() and candidate.stat().st_size == size and transfer.sha256_file(candidate) == sha:
                    found[name] = candidate
                    break
            except OSError:
                continue
    return found

FEED_TIMEOUT = 8.0
RETRY_AFTER_S = drafting.RETRY_AFTER_S
MISS_MARK = drafting.MISS_MARK
_recent_miss = drafting.recent_miss

