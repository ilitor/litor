from __future__ import annotations

from typing import Iterable

DEFAULT_CONTEXT = 131072

def pick(sizes: Iterable[int] | None = None) -> int:
    have = sorted(int(s) for s in (sizes or ()) if int(s) > 0)
    under = [s for s in have if s <= DEFAULT_CONTEXT]
    return under[-1] if under else (have[0] if have else DEFAULT_CONTEXT)
