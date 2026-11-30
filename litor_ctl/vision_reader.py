from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CPU_READER = "litor-vision"
GPU_READER = "litor-vision-hip"
SYCL_READER = "litor-vision-sycl"
GPU_READERS = (GPU_READER, SYCL_READER)

GPU_MIN_VRAM_GB = 23.5

INTEL_GPU_READER_BY_DEFAULT = False

def default_mode(vram_gb: float | None, make: str = "", *, unified: bool = False) -> str:
    if unified:
        return "gpu"
    vram = float(vram_gb or 0.0)
    if make == "intel" and not INTEL_GPU_READER_BY_DEFAULT:
        return "cpu"
    return "cpu" if 0 < vram < GPU_MIN_VRAM_GB else "gpu"

def wanted(asked: str | None, vram_gb: float | None, make: str = "", *, unified: bool = False) -> str:
    a = (asked or "").lower()
    if a in ("no", "none", "off"):
        return "none"
    if a in ("gpu", "cpu"):
        return a
    return default_mode(vram_gb, make, unified=unified)

GFX = re.compile(r"gfx[0-9a-f]+", re.IGNORECASE)

def reader_name(base: str, windows: bool) -> str:
    return base + (".exe" if windows else "")

def find(folder: Path | str, windows: bool, *, mac: bool = False) -> dict:
    folder = Path(folder)
    found = {}
    for key, bases in (("cpu", (CPU_READER,)), ("gpu", GPU_READERS)):
        paths = [folder / reader_name(base, windows) for base in bases]
        found[key] = next((p for p in paths if p.is_file()), None)
    if mac:
        found["gpu"] = found["cpu"]
    return found

def gfx_of(text: object) -> str:
    m = GFX.search(str(text or ""))
    return m.group(0).lower() if m else ""

@dataclass
class Reader:
    mode: str
    exe: Path | None = None
    cpu_exe: Path | None = None
    note: str = ""

MAC_CPU_NOTE = ("the picture reader on the CPU takes about 50 seconds for one picture on a Mac (the GPU reader: under a second): kept as "
                "you chose; --vision gpu reads on the Mac's GPU")

def choose(folder: Path | str, asked: str, *, windows: bool, gpu_arch: str = "", archs: list | None = None, mac: bool = False) -> Reader:
    asked = (asked or "").lower()
    if asked in ("no", "none", "off", ""):
        return Reader("none")
    have = find(folder, windows, mac=mac)
    if mac:
        if have["cpu"] is None:
            return Reader("none", note="this engine has no picture reader: pictures off")
        if asked == "cpu":
            return Reader("cpu", have["cpu"], note=MAC_CPU_NOTE)
        return Reader("gpu", have["gpu"], have["cpu"])
    if asked == "cpu":
        if have["cpu"]:
            return Reader("cpu", have["cpu"])
        return Reader("none", note="this engine has no picture reader: pictures off")

    gfx = gfx_of(gpu_arch)
    built = [gfx_of(a) for a in (archs or []) if gfx_of(a)]
    if have["gpu"] is None:
        if have["cpu"]:
            return Reader("cpu", have["cpu"], note="this engine has no GPU picture reader: pictures are read on the CPU "
                                                    "(a few seconds each)" if asked == "gpu" else "")
        return Reader("none", note="this engine has no picture reader: pictures off")
    if gfx and built and gfx not in built:
        if have["cpu"]:
            return Reader("cpu", have["cpu"], note=f"the GPU picture reader has no code for your card ({gfx}): pictures "
                                                    "are read on the CPU (a few seconds each)")
        return Reader("none", note=f"the GPU picture reader has no code for your card ({gfx}): pictures off")
    return Reader("gpu", have["gpu"], have["cpu"])

def vision_section(reader: Reader, base: dict) -> dict:
    out = dict(base)
    out["exe"] = str(reader.exe)
    out["gpu"] = reader.mode == "gpu"
    if reader.mode == "gpu" and reader.cpu_exe:
        out["cpu_exe"] = str(reader.cpu_exe)
    else:
        out.pop("cpu_exe", None)
    return out

def shared_memory_nvidia_host() -> bool:
    import platform
    import sys
    return sys.platform.startswith("linux") and platform.machine().lower() in ("aarch64", "arm64")

CONTEXT_RETRIES = 12
CONTEXT_RETRY_WAIT_S = 1.0
CONTEXT_RETRY_BUDGET_S = 18.0

def retry_gpu_start(*, linux: bool, arm: bool, hip: bool, text: str, retries_done: int, next_start_s: float = 0.0) -> bool:
    if not linux or not arm or hip or retries_done >= CONTEXT_RETRIES or next_start_s >= CONTEXT_RETRY_BUDGET_S:
        return False
    t = text.lower()
    if "out of memory" not in t or "cudamalloc failed" in t or "failed to allocate" in t:
        return False
    return "ggml_cuda_init" in t or "cudasetdevice" in t or "cannot use gpu" in t

def cpu_fallback(vision_cfg: dict, same_program: bool = False) -> dict | None:
    if not vision_cfg.get("gpu"):
        return None
    cpu = vision_cfg.get("cpu_exe")
    if not cpu and same_program:

        exe = str(vision_cfg.get("exe") or "")
        if Path(exe).name.lower() not in (CPU_READER, CPU_READER + ".exe"):
            return None
        cpu = exe
    if not cpu:
        return None
    out = {k: v for k, v in vision_cfg.items() if k not in ("cpu_exe", "elastic", "elastic_mib", "elastic_idle_s")}
    out["exe"], out["gpu"] = cpu, False
    return out
