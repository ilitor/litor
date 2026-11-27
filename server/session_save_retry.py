from __future__ import annotations

import re
SETTLE_SECONDS = 30.0
MAX_RETRIES = 3
POLL_SECONDS = 0.5

def available_mib() -> int | None:
    try:
        import psutil
        available = psutil.virtual_memory().available
        if isinstance(available, bool) or not isinstance(available, int) or available < 0:
            return None
        return available // 2**20
    except (ImportError, OSError, AttributeError, ValueError):
        return None

