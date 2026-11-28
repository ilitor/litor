from __future__ import annotations

import os
import socket
import sys
import platform

_WINDOWS_MACHINES = {"amd64": "AMD64", "x86_64": "AMD64", "arm64": "ARM64", "aarch64": "ARM64", "x86": "x86", "i386": "x86",
                     "i686": "x86", "ia64": "ia64"}

def is_windows() -> bool:
    return sys.platform.startswith("win")

def block_wmi() -> bool:
    if not is_windows():
        return False
    sys.modules["_wmi"] = None

    def _wmi_query(*keys):
        raise OSError("not supported")
    _wmi_query.litor_blocked = True
    current = getattr(platform, "_wmi_query", None)
    if current is not None and not getattr(current, "litor_blocked", False):
        platform._wmi_query = _wmi_query
    return True

def system() -> str:
    return "Windows" if is_windows() else platform.system()

def _windows_machine() -> str:
    for key in ("PROCESSOR_ARCHITEW6432", "PROCESSOR_ARCHITECTURE"):
        value = os.environ.get(key, "").strip()
        if value:
            return _WINDOWS_MACHINES.get(value.lower(), value)
    try:
        import sysconfig
        tag = sysconfig.get_platform().lower()
    except Exception:
        tag = ""
    if "arm64" in tag:
        return "ARM64"
    if "amd64" in tag or "x86_64" in tag:
        return "AMD64"
    return "x86" if tag in ("win32", "") else tag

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

def processor() -> str:
    if is_windows():
        return os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
    return platform.processor()

def node() -> str:
    if is_windows():
        try:
            return socket.gethostname()
        except OSError:
            return os.environ.get("COMPUTERNAME", "")
    return platform.node()

def platform_string() -> str:
    if is_windows():
        return f"Windows-{release()}-{version()}"
    return platform.platform()
