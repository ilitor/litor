from __future__ import annotations

import os
import stat
import sys

def stdin_is_no_keyboard(stream=None) -> bool:
    stream = sys.stdin if stream is None else stream
    try:
        fd = stream.fileno()
        return stat.S_ISCHR(os.fstat(fd).st_mode) and not os.isatty(fd)
    except (AttributeError, OSError, ValueError):
        return False
