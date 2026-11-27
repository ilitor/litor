from __future__ import annotations

import platform
import subprocess
from pathlib import Path

MIN_MACOS = (15, 0)

METAL_Q5_0_DOWN = True
_NO_Q5_0 = {} if METAL_Q5_0_DOWN else {"missing": "the Q5_0 expert kernels"}
RECOMMENDED = ("IQ3_S", "UD-Q4_K_XL")

STREAM_MEASURED = {"Q2_0": "~14 tok/s", "IQ3_XXS": "~10 tok/s"}
STREAM_COPY_GAIN = "decoding about 15%, prompts about 25%"

STREAM_MTP_FROM_GB = 96
STREAM_SPEC = 3

SPEC3_MODELS = ("IQ3_S", "Q2_0", "CODER")
SPEC3_MIN_P = "0.5"

def spec_args(model: str, stream: bool, mtp: bool) -> list[str]:
    if stream and mtp:
        return ["--spec", str(STREAM_SPEC)]
    if mtp and not stream and (model or "").upper() in SPEC3_MODELS:
        return ["--spec", "3", "--spec-min-p", SPEC3_MIN_P]
    return ["--spec", "2"]

OVERHEAD_GB = 12.0 * 1.073741824

GPU_SHARE = 0.75

RESIDENT_LEAVE_SHARE = 0.30
BIG_MAC_GB = 64.0
GIB_GB = 1.073741824
TESTED_CONTEXT = 32768

MIN_STREAM_RAM_GB = 16.0

def macos_tuple(ver: str) -> tuple:
    try:
        return tuple(int(x) for x in ver.split(".")[:2])
    except ValueError:
        return (0, 0)

def mac_problems(info: dict, need_compiler: bool = True) -> list[str]:
    p = []
    if not info["arm64"]:
        p.append(f"this Mac has an Intel CPU ({info['chip']}): the Metal engine needs Apple Silicon (M1 or newer)")
    if macos_tuple(info["macos"]) < MIN_MACOS:
        p.append(f"macOS {info['macos'] or '?'}: the Metal engine needs macOS {MIN_MACOS[0]} or newer (System Settings "
                 "> General > Software Update)")
    if need_compiler and not info["clt"]:
        p.append("the Command Line Tools are missing (the compiler the engine is built with): run "
                 "`xcode-select --install`, then this setup again")
    return p

APP_FAMILIES = ("qwen", "unsloth", "gyro")

FEED_FAMILIES: list = []

def all_families() -> tuple:
    return (*APP_FAMILIES, *FEED_FAMILIES)

REPACK_WORK_GB = 6.0

def install_disk_gb(model: str, download_left_gb: float) -> float:
    return float(download_left_gb) + repacked_gb(model) + REPACK_WORK_GB

def stream_mtp(stream: bool, ram_gb: float) -> bool:
    return (not stream) or ram_gb >= STREAM_MTP_FROM_GB

