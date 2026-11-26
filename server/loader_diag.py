from __future__ import annotations

import os
import struct
from pathlib import Path

LOADER_FAILURE_CODES = (0xC0000135,)

def missing_note(rc, exe) -> str:
    if rc is None or (rc & 0xFFFFFFFF) not in LOADER_FAILURE_CODES or not exe:
        return ""
    names = missing_files(exe)
    if not names:
        return ""
    return (f"\n  The engine is missing a file it needs ({', '.join(names)}). Reinstall the engine in Settings > Engine, "
            f"or send us the log.")
