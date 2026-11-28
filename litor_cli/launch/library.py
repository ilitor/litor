from __future__ import annotations

import os
import sys
from pathlib import Path

DATA_ITEMS = ("models", "packs", "mtp")

def library_gb(folder: Path) -> float:
    total = 0
    for item in DATA_ITEMS:
        for root, _dirs, files in os.walk(folder / item):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    return total / 1e9

def same_place(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))

def same_drive(a: Path, b: Path) -> bool:
    probe = lambda p: next((q for q in (p, *p.parents) if q.exists()), None)
    pa, pb = probe(a), probe(b)
    try:
        return pa is not None and pb is not None and os.stat(pa).st_dev == os.stat(pb).st_dev
    except OSError:
        return False

def movable_library(old: Path | None, new: Path) -> float:
    if old is None or same_place(old, new) or not Path(old).is_dir() or not same_drive(Path(old), new):
        return 0.0
    return library_gb(Path(old))

def ask_move(gb: float, new: Path, *, stdin_tty: bool | None = None, out=None) -> bool:
    out = out or sys.stdout
    tty = sys.stdin.isatty() if stdin_tty is None else stdin_tty
    if not tty:
        return False
    size = f"{gb:.0f} GB" if gb >= 10 else f"{gb:.1f} GB"
    out.write(f"\n[!] Move your {size} of models to {new}, or use the new folder only for new downloads?\n"
              "      k) keep my models where they are; the new folder is for new downloads (default)\n"
              "      m) move my models to the new folder\n")
    out.flush()
    try:
        answer = input("Keep or move? [K/m] ").strip().lower()
    except EOFError:
        return False
    return answer in ("m", "move")
