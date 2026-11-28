from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

PLAIN_LIMIT = 259
_PREFIX = "\\\\?\\"
_UNC_PREFIX = "\\\\?\\UNC\\"

LONGEST_IN_PACKAGE = {"hip": 150}
LONGEST_IN_PACKAGE_DEFAULT = 60

def long_path(path) -> Path:
    p = Path(path)
    if os.name != "nt":
        return p
    text = str(p)
    if text.startswith(_PREFIX):
        return p
    text = os.path.normpath(os.path.abspath(text))
    if text.startswith("\\\\"):
        return Path(_UNC_PREFIX + text[2:])
    return Path(_PREFIX + text)

def plain(path) -> str:
    text = str(path)
    if text.startswith(_UNC_PREFIX):
        return "\\\\" + text[len(_UNC_PREFIX):]
    return text[len(_PREFIX):] if text.startswith(_PREFIX) else text

def same_tree(path: Path, root: Path) -> bool:
    a, b = os.path.normcase(plain(path)), os.path.normcase(plain(root))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)

def too_long(path, *, extra: int = 0) -> bool:
    if os.name != "nt":
        return False
    return len(os.path.abspath(plain(path))) + extra > PLAIN_LIMIT

def plain_long_paths_work(directory: Path) -> bool:
    if os.name != "nt":
        return True
    base = long_path(Path(directory) / f".lp-{uuid.uuid4().hex[:6]}")
    try:
        deep = base / ("a" * 90) / ("b" * 90) / ("c" * 90)
        os.makedirs(deep)
        try:
            return os.path.isdir(plain(deep)) and len(plain(deep)) > PLAIN_LIMIT
        except OSError:
            return False
    except OSError:
        return True
    finally:
        shutil.rmtree(base, ignore_errors=True)

def warning_for(folder: Path, longest_inside: int) -> str | None:
    if os.name != "nt" or not too_long(Path(folder) / ("x" * (longest_inside + 1))):
        return None
    reach = len(plain(folder)) + 1 + longest_inside
    return (f"Litor's folder is deep: some engine files will have paths of about {reach} characters, and Windows stops at 259 unless "
            f"long paths are turned on. The install carries on, but the engine's graphics libraries may fail to load those files. "
            f"To fix it, turn on Windows long paths (Group Policy: Enable Win32 long paths) or put Litor in a shorter folder "
            f"(for example set LITOR_COMPONENTS_DIR to C:\\Litor) and update again.")

def describe_oserror(exc: BaseException) -> str:
    name = getattr(exc, "filename", None) or getattr(exc, "filename2", None)
    kind = type(exc).__name__
    if name is not None:
        shown = plain(os.fsdecode(name))
        if too_long(shown):
            return (f"a file path is longer than Windows allows ({len(os.path.abspath(shown))} characters, the limit is {PLAIN_LIMIT}): "
                    f"{shown}. Windows long paths are off on this PC. Put Litor in a shorter folder (set LITOR_COMPONENTS_DIR "
                    f"to something short like C:\\Litor) or turn on Windows long paths, then try again ({kind})")
        if isinstance(exc, FileNotFoundError):
            return f"Litor could not find or create {shown} ({kind})"
        if isinstance(exc, PermissionError):
            return f"Windows or another program would not let Litor use {shown} ({kind})"
        reason = getattr(exc, "strerror", None)
        return f"Litor could not use {shown}" + (f": {reason}" if reason else "") + f" ({kind})"
    return f"a file operation failed ({kind})"

def file_words(exc: BaseException) -> str:
    return "local file operation failed: " + describe_oserror(exc)
