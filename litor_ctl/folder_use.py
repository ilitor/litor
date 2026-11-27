from __future__ import annotations

import os
from pathlib import Path

def in_use(folder) -> bool:
    folder = Path(folder)
    try:
        import psutil
    except ImportError:
        return False
    here = os.path.normcase(os.path.abspath(folder)) + os.sep
    for p in psutil.process_iter(["exe", "cwd"]):
        try:
            for where in (p.info.get("exe"), p.info.get("cwd")):
                if where and os.path.normcase(os.path.abspath(where) + os.sep).startswith(here):
                    return True
        except (psutil.Error, OSError, ValueError):
            continue
    return False
