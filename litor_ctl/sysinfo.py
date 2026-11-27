from __future__ import annotations

import os
import socket
import sys
import platform

_WINDOWS_MACHINES = {"amd64": "AMD64", "x86_64": "AMD64", "arm64": "ARM64", "aarch64": "ARM64", "x86": "x86", "i386": "x86",
                     "i686": "x86", "ia64": "ia64"}

def is_windows() -> bool:
    return sys.platform.startswith("win")

def system() -> str:
    return "Windows" if is_windows() else platform.system()

def machine() -> str:
    return _windows_machine() if is_windows() else platform.machine()

def release() -> str:
    if is_windows():
        info = _windows_version()
        if info is None:
            return ""
        return "11" if info[0] == 10 and info[2] >= 22000 else str(info[0])
    return platform.release()

def version() -> str:
    if is_windows():
        info = _windows_version()
        return "" if info is None else f"{info[0]}.{info[1]}.{info[2]}"
    return platform.version()

def _windows_version() -> tuple[int, int, int] | None:
    try:
        info = sys.getwindowsversion()
        return int(info.major), int(info.minor), int(info.build)
    except Exception:
        return None

def node() -> str:
    if is_windows():
        try:
            return socket.gethostname()
        except OSError:
            return os.environ.get("COMPUTERNAME", "")
    return platform.node()

