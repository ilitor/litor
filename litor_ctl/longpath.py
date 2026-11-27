from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

PLAIN_LIMIT = 259
_PREFIX = "\\\\?\\"
_UNC_PREFIX = "\\\\?\\UNC\\"

def plain(path) -> str:
    text = str(path)
    if text.startswith(_UNC_PREFIX):
        return "\\\\" + text[len(_UNC_PREFIX):]
    return text[len(_PREFIX):] if text.startswith(_PREFIX) else text

def too_long(path, *, extra: int = 0) -> bool:
    if os.name != "nt":
        return False
    return len(os.path.abspath(plain(path))) + extra > PLAIN_LIMIT

