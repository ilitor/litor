from __future__ import annotations

import re
SETTLE_SECONDS = 30.0
MAX_RETRIES = 3
POLL_SECONDS = 0.5

def required_mib(error) -> int | None:
    match = re.search(r'^not enough RAM to save the session '
                      r'\((\d+) MiB plus a floor of (\d+) MiB needed,', str(error))

    return sum(map(int, match.groups())) + 2 if match else None

def available_mib() -> int | None:
    try:
        import psutil
        available = psutil.virtual_memory().available
        if isinstance(available, bool) or not isinstance(available, int) or available < 0:
            return None
        return available // 2**20
    except (ImportError, OSError, AttributeError, ValueError):
        return None

def retryable(action, error) -> bool:
    return (action == 'save' and error.kind == 'memory' and not error.published
            and required_mib(error) is not None)

