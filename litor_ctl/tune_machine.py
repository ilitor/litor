from __future__ import annotations

import hashlib
import json
import os
from litor_ctl import sysinfo
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

MIB = 1024 * 1024

def _run(argv: list[str], timeout: float = 10.0) -> str | None:
    try:
        return subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout).stdout
    except Exception:
        return None

def gpus() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    smi = shutil.which("nvidia-smi")
    if smi:
        text = _run([smi, "--query-gpu=index,name,memory.total,memory.used,driver_version",
                     "--format=csv,noheader,nounits"])
        for line in (text or "").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                try:
                    out.append({"vendor": "nvidia", "index": int(parts[0]), "name": parts[1],
                                "vram_total_mib": int(float(parts[2])), "vram_used_mib": int(float(parts[3])),
                                "driver": parts[4]})
                except ValueError:
                    continue
    if not out and sys.platform.startswith("linux"):
        base = Path("/sys/class/drm")
        if base.is_dir():
            index = 0
            for card in sorted(base.glob("card[0-9]*")):
                dev = card / "device"
                try:
                    vendor = (dev / "vendor").read_text().strip()
                    total = int((dev / "mem_info_vram_total").read_text()) // MIB
                    used = int((dev / "mem_info_vram_used").read_text()) // MIB
                except (OSError, ValueError):
                    continue
                if vendor != "0x1002":
                    continue
                name = None
                try:
                    name = (dev / "product_name").read_text().strip()
                except OSError:
                    pass
                out.append({"vendor": "amd", "index": index, "name": name or f"AMD GPU {index}",
                            "vram_total_mib": total, "vram_used_mib": used, "driver": None})
                index += 1
    return out

def gpu_used_mib(indexes: list[int] | None = None) -> int | None:
    cards = gpus()
    if not cards:
        return None
    vals = [c["vram_used_mib"] for c in cards if c.get("vram_used_mib") is not None
            and (not indexes or c["index"] in indexes)]
    return sum(vals) if vals else None

def _windows_cores() -> tuple[int | None, bool]:
    try:
        import ctypes
        from ctypes import wintypes

        k = ctypes.windll.kernel32
        k.GetLogicalProcessorInformationEx.argtypes = [wintypes.DWORD, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
        size = wintypes.DWORD(0)
        k.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))
        buf = ctypes.create_string_buffer(size.value)
        if not k.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
            return None, False
        raw = bytes(buf.raw[:size.value])
        classes, cores, offset = set(), 0, 0
        while offset + 10 <= len(raw):
            rel_size = int.from_bytes(raw[offset + 4:offset + 8], "little")
            if rel_size <= 0:
                break
            classes.add(raw[offset + 9])
            cores += 1
            offset += rel_size
        return (cores or None), len(classes) > 1
    except Exception:
        return None, False

_last_cpu: tuple[float, int, int] | None = None

def _round_down(value: int | None, step: int) -> int | None:
    return None if value is None else value - value % step

def hardware_identity(*, pcie: str | None = None) -> dict[str, Any]:
    cards = gpus()
    mem = memory()
    c = cpu()
    return {
        "hard": {
            "gpus": [{"name": g["name"], "vram_mib": g["vram_total_mib"]} for g in cards],
            "cpu": c["model"], "logical": c["logical"], "physical": c["physical"], "hybrid": c["hybrid"],
            "ram_gib": _round_down((mem["total_mib"] or 0) // 1024 or None, 2),
            "pcie": pcie, "os": sysinfo.system(),
        },
        "soft": {"driver": sorted({g["driver"] for g in cards if g.get("driver")}), "os_release": sysinfo.release()},
    }

def engine_identity(exe: str | os.PathLike[str]) -> dict[str, Any]:
    folder = Path(exe).resolve().parent
    manifest: dict[str, Any] = {}
    try:
        manifest = json.loads((folder / "engine-component.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    sha = None
    for entry in manifest.get("files") or []:
        if entry.get("path") == manifest.get("entrypoint", Path(exe).name):
            sha = entry.get("sha256")
    return {"version": manifest.get("version"), "backend": manifest.get("backend"),
            "build_id": manifest.get("build_id"), "sha256": sha,
            "tuning_epoch": int(manifest.get("tuning_epoch") or 0), "path": str(exe)}

def model_identity(files: list[str | os.PathLike[str]]) -> dict[str, Any]:
    from litor_ctl import tune_history
    out: list[dict[str, Any]] = []
    for f in files[:2]:
        ident = tune_history.file_identity(Path(f))
        out.append({"name": Path(f).name, "bytes": ident.get("bytes"), "digest": ident.get("digest"),
                    "method": ident.get("method")})
    first = out[0] if out else {}
    return {"files": out, "sha256_shard1": first.get("digest"), "bytes": first.get("bytes")}

def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
