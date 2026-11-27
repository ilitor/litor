from __future__ import annotations

import base64
import contextlib
import json
import os
import random
import re
import secrets
import subprocess
import tempfile
import threading
from pathlib import Path

from litor_ctl.childenv import quiet_crash_env

TURBO_SIGMAS = "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"
TURBO_STEPS = 8
MODEL_NAME = "qwen-image-2.1-turbo"
NOISES = ("sdcpp", "litor")

NOISE_MISSING = ("Image generation is set to use Litor's own noise (\"noise\": \"litor\" in the images settings), but "
                 "the image program here was built without it. Run setup again with: --images qwen-image --image-noise on")
VAE_DECODERS = ("sdcpp", "litor")
VAE_DECODER_BACKENDS = ("cuda", "hip")

VAE_MISSING = ("Image generation is set to use Litor's own picture decoder (\"vae_decoder\": \"litor\" in the images "
               "settings), but the image program here was built without it. Run setup again with: --images qwen-image "
               "--image-vae on")
VAE_BACKEND = ("Image generation is set to use Litor's own picture decoder (\"vae_decoder\": \"litor\" in the images "
               "settings), which needs the CUDA (NVIDIA) or ROCm (AMD) build of the image program; this one was built "
               "for {backend}. Set \"vae_decoder\" to \"sdcpp\" in the images settings.")
SIZE_STEP = 32
MIN_SIDE = 256
FILE_NAME = re.compile(r"^[0-9a-f]{32}\.png$")
STEP_LINE = re.compile(r"\|\s*(\d+)/(\d+)\s*-")

class ImageRequestError(ValueError):
    pass

class ImageJobFailed(RuntimeError):
    pass

PNG_SIG = b"\x89PNG\r\n\x1a\n"
FLATTEN_ZLIB_LEVEL = 6

def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    import struct
    import zlib
    if data[:8] != PNG_SIG:
        raise ValueError("not a PNG")
    out, i = [], 8
    while i < len(data):
        if i + 12 > len(data):
            raise ValueError("truncated chunk")
        n = struct.unpack(">I", data[i:i + 4])[0]
        end = i + 12 + n
        if end > len(data):
            raise ValueError("truncated chunk")
        t = data[i + 4:i + 8]
        if struct.unpack(">I", data[end - 4:end])[0] != zlib.crc32(data[i + 4:end - 4]) & 0xFFFFFFFF:
            raise ValueError(f"bad CRC in {t!r}")
        out.append((t, data[i:end]))
        i = end
        if t == b"IEND":
            break
    if not out or out[0][0] != b"IHDR" or out[-1][0] != b"IEND":
        raise ValueError("no IHDR / IEND")
    return out

def png_has_alpha(data: bytes) -> bool:
    return len(data) > 25 and data[:8] == PNG_SIG and data[12:16] == b"IHDR" and data[25] in (4, 6)

TIMING = re.compile(r"(get_learned_condition|sampling|decode_first_stage) completed, taking ([0-9]+(?:\.[0-9]+)?) ?(ms|s)\b")

def log_figures(log: str) -> dict:
    out = {}
    for stage, num, unit in TIMING.findall(log):
        secs = float(num) / 1000 if unit == "ms" else float(num)
        key, val = {"get_learned_condition": ("text_encode_ms", secs * 1000), "sampling": ("sampling_s", secs),
                    "decode_first_stage": ("vae_decode_s", secs)}[stage]
        out[key] = round(val, 3)
    return out

def need_mib(cfg: dict, width: int, height: int) -> int:
    if cfg.get("need_mib"):
        return int(cfg["need_mib"])
    files = 0
    for k in ("diffusion_model", "vae", "llm"):
        try:
            files += Path(cfg[k]).stat().st_size
        except (OSError, KeyError, TypeError):
            pass
    work = (2 << 30) + int(4 * (1 << 30) * width * height / (1024 * 1024))
    return (files + work) >> 20

def engine_elastic(eng) -> bool:
    if not hasattr(eng, "vram"):
        return False
    if (getattr(eng, "info", None) or {}).get("vram_elastic"):
        return True
    spawn = getattr(eng, "spawn", None)
    args = spawn[1] if isinstance(spawn, (list, tuple)) and len(spawn) > 1 else []
    return "--vram-elastic" in (args or [])

def _client_gone(svc) -> Exception:
    import sys
    return getattr(sys.modules.get(type(svc).__module__), "ClientGone", RuntimeError)()

def restore_session(svc) -> None:
    path = getattr(svc, "restore_after_load", None)
    if not path:
        return
    svc.restore_after_load = None
    try:
        r = svc.engine.session_file("restore", path)
        print(f"[litor] the conversation from before the image job is back ({r.get('tokens')} tokens)", flush=True)
    except Exception as e:
        print(f"[litor] the conversation from before the image job was not restored ({e}); the next request "
              "reads its prompt again", flush=True)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)
