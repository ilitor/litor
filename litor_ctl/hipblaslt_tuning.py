from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

SWITCH = "LITOR_HIPBLASLT_TABLE"

AUTO_USES_TABLE = False

AUTO_ARCHS = ("gfx1151",)
ENGINE_VAR = "LITOR_HIPBLASLT_TUNING"
TABLE_DIR = "tuning"
HEADER = "LITOR_HIPBLASLT_TUNING_V1"
OFF_WORDS = ("off", "0", "no", "false", "none", "disable", "disabled")
ON_WORDS = ("on", "1", "yes", "true", "force", "enable", "enabled")
_NAME = re.compile(r"^(gfx[0-9a-f]+)-hipblaslt-(\d+)\.txt$")

def table_name(arch: str, version: int) -> str:
    return f"{arch}-hipblaslt-{version}.txt"

def version_number(major: int, minor: int, patch: int) -> int:
    return major * 100000 + minor * 100 + patch

def version_from_header(rocm_root) -> int | None:
    try:
        text = (Path(rocm_root) / "include" / "hipblaslt" / "hipblaslt-version.h").read_text(encoding="utf-8")
        parts = [int(re.search(rf"#define\s+HIPBLASLT_VERSION_{k}\s+(\d+)", text).group(1)) for k in ("MAJOR", "MINOR", "PATCH")]
    except (OSError, AttributeError, ValueError):
        return None
    return version_number(*parts)

def header_ok(path: Path, arch: str, version: int) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            head = [f.readline().strip(), f.readline().strip()]
    except OSError:
        return False
    return f"{HEADER} {arch} {version}" in head

def tables_in(folder) -> dict[tuple[str, int], Path]:
    found = {}
    try:
        entries = sorted(Path(folder).iterdir())
    except OSError:
        return found
    for path in entries:
        m = _NAME.match(path.name)
        if m and path.is_file():
            found[(m.group(1), int(m.group(2)))] = path
    return found

def stage_tables(stage, archs, version: int | None, source) -> list[str]:
    import shutil
    stage, copied = Path(stage), []
    if version is None:
        return copied
    have = tables_in(source)
    for arch in archs:
        path = have.get((arch, version))
        if path is None:
            continue
        if not header_ok(path, arch, version):
            raise SystemExit(f"{path}: the second line does not say '{HEADER} {arch} {version}'")
        (stage / TABLE_DIR).mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, stage / TABLE_DIR / path.name)
        copied.append(path.name)
    return copied

def missing_report(archs, version: int | None, source) -> dict[str, list[int]]:
    have = tables_in(source)
    return {a: sorted(v for (arch, v) in have if arch == a) for a in archs if version is None or (a, version) not in have}

def check_stage(stage, archs) -> list[str]:
    stage, problems = Path(stage), []
    version = package_version(stage)
    if version is None:
        problems.append("BUILD.json has no hipblaslt_version (packaging/stage_tuning.py writes it): a start could not match a tuning table to this hipBLASLt")
    folder = stage / TABLE_DIR
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            m = _NAME.match(path.name)
            if not m:
                problems.append(f"tuning/{path.name} is not named <arch>-hipblaslt-<version>.txt")
            elif m.group(1) not in archs:
                problems.append(f"tuning/{path.name} is for {m.group(1)}, which this package has no code for")
            elif version is not None and int(m.group(2)) != version:
                problems.append(f"tuning/{path.name} is for hipBLASLt {m.group(2)}, this package carries {version}")
            elif not header_ok(path, m.group(1), int(m.group(2))):
                problems.append(f"tuning/{path.name}: the header line does not say '{HEADER} {m.group(1)} {m.group(2)}'")
    return problems

@dataclass
class Decision:
    path: Path | None
    message: str
    level: str = "info"

def mode(environ=None, cfg: dict | None = None) -> str:
    environ = os.environ if environ is None else environ
    word = str(environ.get(SWITCH, "")).strip().lower()
    if word in OFF_WORDS:
        return "off"
    if word in ON_WORDS:
        return "on"
    if word in ("", "auto"):
        value = (cfg or {}).get("hipblaslt_table")
        return "off" if value is False else "on" if value is True else "auto"
    return "auto"

def switched_off(environ=None, cfg: dict | None = None) -> bool:
    return mode(environ, cfg) == "off"

def package_version(folder) -> int | None:
    try:
        value = json.loads((Path(folder) / "BUILD.json").read_text(encoding="utf-8-sig")).get("hipblaslt_version")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None

def user_choice(environ=None, cfg: dict | None = None) -> str | None:
    environ = os.environ if environ is None else environ
    for source in (environ, (cfg or {}).get("env") or {}):
        value = source.get(ENGINE_VAR)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None

def resolve(folder, archs_present, *, environ=None, cfg: dict | None = None) -> Decision:
    folder = Path(folder)
    if switched_off(environ, cfg):
        return Decision(None, f"hipBLASLt tuning table: off ({SWITCH}=off); the prompt's dense matrix products use plain hipBLAS")
    chosen = user_choice(environ, cfg)
    if chosen:
        return Decision(None, f"hipBLASLt tuning table: {chosen} (set by you; the engine checks it against this GPU and hipBLASLt)")
    tuning = folder / TABLE_DIR
    if not tuning.is_dir():
        return Decision(None, "")
    version = package_version(folder)
    archs = [a for a in archs_present if isinstance(a, str)]
    if version is None:
        return Decision(None, "hipBLASLt tuning table: not used, this engine package does not say which hipBLASLt it carries "
                              "(BUILD.json hipblaslt_version); the prompt's dense matrix products use plain hipBLAS", "warn")
    if not archs:
        return Decision(None, "hipBLASLt tuning table: not used, this PC's AMD GPU architecture could not be read; plain hipBLAS", "warn")
    tables = tables_in(tuning)
    for arch in dict.fromkeys(archs):
        path = tables.get((arch, version))
        if path is None:
            continue
        if not header_ok(path, arch, version):
            return Decision(None, f"hipBLASLt tuning table: {path.name} is not used, its header does not match its name; plain hipBLAS", "warn")
        if mode(environ, cfg) == "auto" and not (AUTO_USES_TABLE or arch in AUTO_ARCHS):
            return Decision(None, f"hipBLASLt tuning table: {path.name} is in this package and not used by default (faster prompts, but answers can differ "
                                  f"in the last digits); {SWITCH}=on uses it")
        return Decision(path, f"hipBLASLt tuning table: {path.name} (faster prompts; {SWITCH}=off turns it off)")
    other = sorted({v for (a, v) in tables if a in archs})
    if other:
        return Decision(None, f"hipBLASLt tuning table: not used, this engine carries hipBLASLt {version} and the tables for {', '.join(dict.fromkeys(archs))} "
                              f"are for {', '.join(str(v) for v in other)} (solution ids are valid for one version only); plain hipBLAS", "warn")
    return Decision(None, f"hipBLASLt tuning table: none for {', '.join(dict.fromkeys(archs))} with hipBLASLt {version}; plain hipBLAS")

def apply(cfg: dict, folder, archs_present=None, *, environ=None, say=print) -> dict:
    if cfg.get("backend") not in (None, "hip"):
        return cfg
    folder = Path(folder)
    if not (folder / TABLE_DIR).is_dir() and package_version(folder) is None:
        return cfg
    if archs_present is None:
        archs_present = present_archs(cfg)
    decision = resolve(folder, archs_present, environ=environ, cfg=cfg)
    if decision.message:
        say(("[litor] " if decision.level == "info" else "[litor] note: ") + decision.message)
    value = cfg.get("hipblaslt_table")
    env_now = os.environ if environ is None else environ
    if isinstance(value, bool) and SWITCH not in (cfg.get("env") or {}) and not str(env_now.get(SWITCH, "")).strip() and not user_choice(environ, cfg):
        out = dict(cfg)
        out["env"] = {**(cfg.get("env") or {}), SWITCH: "on" if value else "off"}
        return out
    return cfg

def present_archs(cfg: dict | None = None) -> list[str]:
    try:
        from litor_ctl import engine_component as ec
        archs = ec.hip_archs_present()
    except Exception:
        return []
    gpu = (cfg or {}).get("gpu")
    picked = gpu if isinstance(gpu, list) else [gpu] if isinstance(gpu, int) and not isinstance(gpu, bool) else []
    chosen = [archs[i] for i in picked if 0 <= i < len(archs)] if os.name != "nt" else []
    return chosen or archs
