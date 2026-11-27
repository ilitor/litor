from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

POSIX = os.name == "posix"
_NOTED: set[str] = set()

def _owner_name(uid: int) -> str:
    try:
        import pwd
        return pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError):
        return f"user {uid}"

