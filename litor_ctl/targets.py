from __future__ import annotations

import platform

from litor_ctl import sysinfo

class ComponentError(RuntimeError):

    def __init__(self, message: str, code: int = 6) -> None:
        super().__init__(message)
        self.code = code

BACKEND_MATRIX: dict[str, tuple[str, ...]] = {
    "metal": ("macos-arm64",),
    "cuda": ("windows-x86_64", "linux-x86_64", "linux-aarch64"),
    "hip": ("windows-x86_64", "linux-x86_64"),
    "sycl": ("linux-x86_64",),
    "cpu": ("macos-arm64", "macos-x86_64", "windows-x86_64", "linux-x86_64"),
}

def host_platform() -> str:

    system = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(sysinfo.system())
    if system is None:
        raise ComponentError(f"unsupported operating system: {sysinfo.system()}")
    machine = sysinfo.machine().lower()
    arch = {"arm64": "arm64", "aarch64": "arm64",
            "x86_64": "x86_64", "amd64": "x86_64"}.get(machine, machine)
    if system == "linux" and arch == "arm64":
        return "linux-aarch64"
    return f"{system}-{arch}"

def backend_supported(backend: str, target: str | None = None) -> tuple[bool, str]:
    target = target or host_platform()
    if backend not in BACKEND_MATRIX:
        return False, f"unknown backend family {backend!r}"
    platforms = BACKEND_MATRIX[backend]
    if target in platforms:
        return True, ""
    return False, (f"{backend} is not a supported combination on {target}; it is supported on "
                   f"{', '.join(platforms)}. Unsupported combinations are not attempted.")
