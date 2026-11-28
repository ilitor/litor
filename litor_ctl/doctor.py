from __future__ import annotations

import csv
import io
import json
import os
import platform
from litor_ctl import sysinfo
import re
import shutil
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path

from litor_ctl.profiles import read_run_config

PATH_FLAGS = {
    "--pack": "directory",
    "--native": "file",
    "--ple-gguf": "file",
    "--expert-profile": "file",
    "--mtp": "directory",
    "--control-vector-scaled": "file_with_scale",
}
MONITOR_TEXTUAL_VERSION = "8.2.8"

def _location(raw: str, cfg: dict, config_path: Path) -> Path:
    from litor_ctl import engine_component
    if engine_component.is_reference(raw):
        try:
            return Path(engine_component.expand(raw, cfg, full=False))
        except engine_component.EngineMissing:
            return engine_component.engine_dir() / "(no engine for this PC)"
    value = Path(raw).expanduser()
    if value.is_absolute():
        return value
    cwd = cfg.get("cwd")
    return (Path(cwd) if isinstance(cwd, str) and cwd else config_path.parent) / value

def _engine_integrity_failure(raw: str, cfg: dict) -> tuple[Path | None, str | None]:
    try:
        from litor_ctl import engine_component
        if not engine_component.is_reference(raw):
            return None, None
        try:
            engine_component.expand(raw, cfg, full=False)
        except engine_component.EngineIntegrityError as exc:
            found, _ = engine_component.scan(exc.root)
            folder = max(found, key=lambda item: engine_component._version_key(item.version)).root if found else None
            return folder, str(exc)
    except Exception:
        pass
    return None, None

def _drafter_is_dflash2(cfg: dict) -> bool:
    try:
        from litor_ctl import drafting
        backend, archs = drafting.hardware_for(cfg.get("backend"))
        return cfg.get("mtp") is not False and drafting.choice_of(cfg.get("drafting"), model_name=cfg.get("model_name"), backend=backend, archs=archs) == "dflash2"
    except Exception:
        return False

def _drafter_needs_mtp(cfg: dict) -> bool:
    try:
        from litor_ctl import drafting
        if drafting.normalize(cfg.get("drafting")) == "off":
            return False
    except Exception:
        pass
    return not _drafter_is_dflash2(cfg)

def _item(name: str, path: Path, kind: str, *, required: bool = True) -> dict:
    try:
        if kind == "file":
            valid = path.is_file() and path.stat().st_size > 0
        else:
            valid = path.is_dir()
    except OSError:
        valid = False
    return {"name": name, "status": "ok" if valid else ("missing" if required else "optional_missing"),
            "path": str(path), "kind": kind, "required": required}

def _selected_indices(value: object) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parts: object = value.split(",")
    elif isinstance(value, list):
        parts = value
    else:
        parts = [value]
    if not isinstance(parts, list) or not 1 <= len(parts) <= 64:
        raise ValueError("GPU selection must contain 1..64 numeric device indices")
    result = []
    for part in parts:
        if type(part) is int and 0 <= part <= 1023:
            result.append(part)
        elif isinstance(part, str) and re.fullmatch(r"[0-9]{1,4}", part.strip()) and int(part) <= 1023:
            result.append(int(part))
        else:
            raise ValueError("GPU selection must contain numeric device indices")
    if len(set(result)) != len(result):
        raise ValueError("GPU selection repeats a device index")
    return result

def _live_probe(cfg: dict, backend: str) -> tuple[dict, list[dict]]:
    try:
        selected = _selected_indices(cfg.get("gpu"))
    except ValueError as exc:
        return ({"status": "invalid_selection", "selected_indices": None, "cards": []},
                [{"code": "GPU_SELECTION_INVALID", "severity": "error", "message": str(exc)}])
    if backend == "cpu" and selected is None:
        return {"status": "not_applicable", "selected_indices": None, "cards": []}, []
    if backend not in ("cuda", "cuda_or_cpu_unverified", "cpu"):
        return ({"status": "unverified", "selected_indices": selected, "cards": [],
                 "reason": f"{backend} device numbering needs a qualified live probe"},
                [{"code": "LIVE_GPU_PROBE_UNAVAILABLE", "severity": "error", "message":
                  f"{backend} device/driver verification is not implemented for this command"}])
    cards, reason = _nvidia_cards()
    if cards is None:
        severity = "error" if selected is not None or backend == "cuda" else "warning"
        return ({"status": "unavailable", "selected_indices": selected, "cards": [], "reason": reason},
                [{"code": "LIVE_GPU_PROBE_UNAVAILABLE", "severity": severity, "message": reason}])
    available = {card["index"] for card in cards}
    missing = [index for index in selected or [] if index not in available]
    issues = ([{"code": "GPU_NOT_VISIBLE", "severity": "error", "message":
                "selected NVIDIA device indices are not visible: " + ", ".join(map(str, missing))}]
              if missing else [])
    return ({"status": "missing_selected" if missing else ("ok" if selected is not None else "selection_unverified"),
             "selected_indices": selected, "cards": cards,
             "scope": "host card inventory only; engine execution, CUDA compatibility and topology unverified"}, issues)

def _device_access_issue(backend: str | None, dev_root: str = "/dev") -> dict | None:
    if backend not in ("sycl", "hip") or not sys.platform.startswith("linux"):
        return None
    nodes = sorted(Path(dev_root, "dri").glob("renderD*"))
    if backend == "hip" and Path(dev_root, "kfd").exists():
        nodes.append(Path(dev_root, "kfd"))
    if not nodes or any(os.access(node, os.R_OK | os.W_OK) for node in nodes):
        return None
    return {"code": "GPU_DEVICE_ACCESS", "severity": "warning",
            "message": f"this user cannot open {', '.join(str(n) for n in nodes)}; the {backend} engine will not see the card. "
                       "Add the user to the `render` group (and `video` for some distributions), then log in again"}

AVX512_FULL = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vbmi"}

def _cpu_flags(cpuinfo: str = "/proc/cpuinfo") -> set[str] | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        for line in Path(cpuinfo).read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("flags"):
                return set(line.partition(":")[2].split())
    except OSError:
        return None
    return None

def _cpu_pack_issue(cfg: dict, config_path: Path, cpuinfo: str = "/proc/cpuinfo") -> dict | None:
    args = cfg.get("args") or []
    if "--pack" not in args or args.index("--pack") + 1 >= len(args):
        return None
    pack = _location(args[args.index("--pack") + 1], cfg, config_path)
    if not (pack / "index.txt").is_file() or (pack / "native_experts.txt").exists() or (pack / "ds4.txt").exists():
        return None
    flags = _cpu_flags(cpuinfo)
    if flags is None or AVX512_FULL <= flags:
        return None
    return {"code": "CPU_PACK_NEEDS_AVX512", "severity": "warning",
            "message": f"{pack} is the pack for CPUs with AVX-512 (it has no native_experts.txt), and this CPU has no AVX-512 (Ryzen 3000-5000 and "
                       "Intel Core 12th-14th generation do not): the engine will stop at start. Run `litor setup` again; on this CPU it builds "
                       "the pack that runs on AVX2"}

def _monitor_component() -> dict:
    component = {"name": "monitor_tui", "kind": "python_module", "required": False,
                 "expected_version": MONITOR_TEXTUAL_VERSION}
    try:
        found = util.find_spec("textual")
    except (ImportError, ValueError):
        found = None
    if found is None:
        return {**component, "status": "optional_missing",
                "reason": "install the optional monitor dependency from requirements-monitor.txt"}
    try:
        version = metadata.version("textual")
    except metadata.PackageNotFoundError:
        return {**component, "status": "unverified",
                "reason": "Textual module is present but its installed version is unavailable"}
    if version != MONITOR_TEXTUAL_VERSION:
        return {**component, "status": "unverified", "version": version,
                "reason": f"interactive monitor was qualified with Textual {MONITOR_TEXTUAL_VERSION}"}
    return {**component, "status": "ok", "version": version,
            "check": "package_version_only"}
