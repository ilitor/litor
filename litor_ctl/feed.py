from __future__ import annotations

import dataclasses
import datetime as dt
import json
import logging
import re
from dataclasses import dataclass, field

from litor_ctl import netpolicy, shape_engine, signing, transfer
SCHEMA_VERSION = 1
FEED_NAME = "litor-feed.json"

AARCH64_FEED_NAME = "litor-feed-linux-aarch64.json"
SIGNATURE_SUFFIX = ".sig"
FORMATS = ("tar.gz", "tar.xz", "zip")
PLATFORMS = ("windows-x86_64", "linux-x86_64", "linux-aarch64", "macos-arm64", "macos-x86_64")

TAURI_TARGETS = {"windows-x86_64": "windows-x86_64", "linux-x86_64": "linux-x86_64", "linux-aarch64": "linux-aarch64",
                 "macos-arm64": "darwin-aarch64", "macos-x86_64": "darwin-x86_64"}
_VERSION = re.compile(r"\d+\.\d+\.\d+(?:\.\d+)?")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_log = logging.getLogger("litor.feed")

class FeedError(RuntimeError):

    def __init__(self, message: str, exit_code: int = 5):
        super().__init__(message)
        self.exit_code = exit_code

class FeedUnreachable(FeedError):
    pass

class FeedDowngrade(FeedError):

    sequence: int | None = None
    accepted: int | None = None

def version_key(value: str) -> tuple[int, ...]:
    if not isinstance(value, str) or not _VERSION.fullmatch(value):
        raise FeedError(f"{value!r} is not a version number (expected like 0.1.46 or 0.1.46.1)")
    parts = [int(p) for p in value.split(".")]
    return tuple(parts + [0] * (4 - len(parts)))

def app_version_key(value: str) -> tuple[int, ...]:
    base, dash, pre = str(value).partition("-")
    if dash and not re.fullmatch(r"[0-9A-Za-z.]+", pre):
        raise FeedError(f"{value!r} is not a version number (expected like 0.2.0 or 0.2.0-beta)")
    return version_key(base) + (0 if dash else 1,)

def _need(obj: dict, key: str, kind, where: str):
    value = obj.get(key)
    if not isinstance(value, kind) or isinstance(value, bool) and kind is int:
        raise FeedError(f"the feed's {where} has no valid {key}")
    return value

def _hex(value, where: str) -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value.lower()):
        raise FeedError(f"the feed's {where} has no valid sha256")
    return value.lower()

@dataclass(frozen=True)
class EnginePackage:
    version: str
    platform: str
    backend: str
    variant: str
    archs: tuple[str, ...]
    min_driver: dict
    min_runtime: str | None
    build_id: str
    url: str
    format: str
    size: int
    sha256: str
    manifest_sha256: str
    installed_bytes: int
    notes: str = ""
    shape: str = ""

    @property
    def label(self) -> str:
        return f"{self.version} {self.platform}-{self.backend}" + (f"-{self.variant}" if self.variant else "")

    def to_dict(self) -> dict:
        return {"version": self.version, "platform": self.platform, "backend": self.backend, "variant": self.variant,
                "archs": list(self.archs), "min_driver": dict(self.min_driver), "min_runtime": self.min_runtime,
                "build_id": self.build_id, "size": self.size, "installed_bytes": self.installed_bytes,
                "format": self.format, "url": self.url, "sha256": self.sha256, "manifest_sha256": self.manifest_sha256,
                **({"shape": self.shape} if self.shape else {})}

@dataclass(frozen=True)
class DrafterPackage:
    name: str
    version: str
    url: str
    size: int
    sha256: str
    backends: tuple[str, ...]
    base: str = ""
    licence: str = ""
    notes: str = ""

    @property
    def label(self) -> str:
        return f"drafter {self.name} {self.version}"

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "url": self.url, "size": self.size, "sha256": self.sha256,
                "backends": list(self.backends), "base": self.base, "licence": self.licence, "notes": self.notes}

_MODEL_ID = re.compile(r"[a-z0-9][a-z0-9.-]{1,39}")
_MODEL_FAMILY = re.compile(r"[a-z0-9_]{2,32}")
_MODEL_REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
_MODEL_REVISION = re.compile(r"[0-9a-f]{40}")
_MODEL_QUANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
MODEL_DRAFTERS = ("mtp", "none")

@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str
    path: str = ""

    @property
    def repo_path(self) -> str:
        return self.path or self.name

    def to_dict(self) -> dict:
        out = {"name": self.name, "size": self.size, "sha256": self.sha256}
        if self.path:
            out["path"] = self.path
        return out

@dataclass(frozen=True)
class ModelQuant:
    name: str
    about: str
    ram_gb: float
    arena_gb: float
    files: tuple[ModelFile, ...]

    @property
    def download_bytes(self) -> int:
        return sum(f.size for f in self.files)

    def to_dict(self) -> dict:
        return {"name": self.name, "about": self.about, "ram_gb": self.ram_gb, "arena_gb": self.arena_gb, "files": [f.to_dict() for f in self.files]}

@dataclass(frozen=True)
class FeedModel:
    id: str
    title: str
    by: str
    about: str
    licence: str
    licence_url: str
    family: str
    repo: str
    revision: str
    quants: tuple[ModelQuant, ...]
    mmproj: ModelFile | None = None
    pictures: bool = False
    drafter: str = "none"
    context: int = 0
    min_engine: str = ""
    kv_bytes_per_token: int = 0
    mtp_drafts: int = 0
    state_gb: float = 0.0

    @property
    def label(self) -> str:
        return f"model {self.id}"

    @property
    def shape(self) -> str | None:
        return shape_engine.shape_of_family(self.family)

    def to_dict(self) -> dict:
        out = {"id": self.id, "title": self.title, "by": self.by, "about": self.about, "licence": self.licence, "licence_url": self.licence_url,
               "family": self.family, "repo": self.repo, "revision": self.revision, "quants": [q.to_dict() for q in self.quants],
               "pictures": self.pictures, "drafter": self.drafter, "context": self.context, "min_engine": self.min_engine}
        if self.mmproj:
            out["mmproj"] = self.mmproj.to_dict()
        if self.kv_bytes_per_token:
            out["kv_bytes_per_token"] = self.kv_bytes_per_token
        if self.mtp_drafts:
            out["mtp_drafts"] = self.mtp_drafts
        if self.state_gb:
            out["state_gb"] = self.state_gb
        return out

@dataclass(frozen=True)
class ControlPackage:
    version: str
    platform: str
    url: str
    format: str
    size: int
    sha256: str
    installed_bytes: int
    entry: str = "litor.py"

    @property
    def label(self) -> str:
        return f"control {self.version} {self.platform}"

@dataclass(frozen=True)
class AppRelease:
    version: str
    notes: str
    pub_date: str
    platforms: dict

    def for_platform(self, platform: str) -> dict | None:
        return self.platforms.get(platform)

def _time(value, what: str) -> dt.datetime:
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        raise FeedError(f"the feed's {what} is not a timestamp") from None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)

def _skipping(skipped: list | None, what: str, reason: str) -> None:
    if skipped is None:
        raise FeedError(f"the update feed lists {what}, {reason}")
    skipped.append(f"The update feed lists {what}, {reason}: skipped (a newer Litor may use it).")

def _engine_package(item: dict, skipped: list | None = None) -> EnginePackage | None:
    if not isinstance(item, dict):
        raise FeedError("an engine entry in the feed is not an object")
    where = f"engine entry {item.get('version')!r}"
    version = _need(item, "version", str, where)
    version_key(version)
    platform = _need(item, "platform", str, where)
    backend = _need(item, "backend", str, where)
    label = f"{version} {platform}-{backend}" + (f"-{item['variant']}" if item.get("variant") else "")
    if platform not in PLATFORMS:
        _skipping(skipped, f"engine {label}", f"for a platform this Litor does not know ({platform})")
        return None
    if backend not in BACKEND_MATRIX:
        _skipping(skipped, f"engine {label}", f"for a backend this Litor does not know ({backend})")
        return None
    archs = item.get("archs")
    if not isinstance(archs, list) or not all(isinstance(a, str) and a for a in archs) or (backend != "cpu" and not archs):
        raise FeedError(f"the feed's {where} needs a list of archs")
    driver = item.get("min_driver") or {}
    if not isinstance(driver, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in driver.items()):
        raise FeedError(f"the feed's {where} has an invalid min_driver")
    fmt = _need(item, "format", str, where)
    if fmt not in FORMATS:
        _skipping(skipped, f"engine {label}", f"in an archive format this Litor does not know ({fmt})")
        return None
    size = _need(item, "size", int, where)
    installed = _need(item, "installed_bytes", int, where)
    if size <= 0 or installed <= 0:
        raise FeedError(f"the feed's {where} declares a size that cannot be a real file")
    runtime = item.get("min_runtime")
    if runtime is not None:
        version_key(runtime)
    return EnginePackage(version=version, platform=platform, backend=backend, variant=str(item.get("variant") or ""),
                         archs=tuple(archs), min_driver=dict(driver), min_runtime=runtime,
                         build_id=_need(item, "build_id", str, where), url=_need(item, "url", str, where), format=fmt,
                         size=size, sha256=_hex(item.get("sha256"), where),
                         manifest_sha256=_hex(item.get("manifest_sha256"), where), installed_bytes=installed,
                         notes=str(item.get("notes") or ""))

def _shape_engine_package(item: dict, skipped: list | None = None) -> EnginePackage | None:
    if not isinstance(item, dict):
        raise FeedError("a shape engine entry in the feed is not an object")
    shape = item.get("shape")
    if not shape_engine.valid(shape):
        _skipping(skipped, f"an engine for the model shape {shape!r}", "a shape name this Litor does not accept")
        return None
    pkg = _engine_package(item, skipped)
    return dataclasses.replace(pkg, shape=shape) if pkg is not None else None

def _control_package(item: dict, version: str, skipped: list | None = None) -> ControlPackage | None:
    where = "control entry"
    platform = _need(item, "platform", str, where)
    if platform not in PLATFORMS:
        _skipping(skipped, f"Control {version} {platform}", "for a platform this Litor does not know")
        return None
    fmt = _need(item, "format", str, where)
    if fmt not in FORMATS:
        _skipping(skipped, f"Control {version} {platform}", f"in an archive format this Litor does not know ({fmt})")
        return None
    size, installed = _need(item, "size", int, where), _need(item, "installed_bytes", int, where)
    if size <= 0 or installed <= 0:
        raise FeedError("the feed's control entry declares a size that cannot be a real file")
    return ControlPackage(version=version, platform=platform, url=_need(item, "url", str, where), format=fmt,
                          size=size, sha256=_hex(item.get("sha256"), where), installed_bytes=installed,
                          entry=str(item.get("entry") or "litor.py"))

def _drafter_package(item: dict) -> DrafterPackage:
    if not isinstance(item, dict):
        raise FeedError("a drafter entry in the feed is not an object")
    where = f"drafter entry {item.get('name')!r}"
    name = _need(item, "name", str, where)
    if "/" in name or "\\" in name or name.startswith("."):
        raise FeedError(f"the feed's {where} has a name that is not a plain file name")
    size = _need(item, "size", int, where)
    if size <= 0:
        raise FeedError(f"the feed's {where} declares a size that cannot be a real file")
    backends = item.get("backends")
    if not isinstance(backends, list) or not backends or not all(isinstance(b, str) and b for b in backends):
        raise FeedError(f"the feed's {where} needs a list of backends")
    return DrafterPackage(name=name, version=str(item.get("version") or ""), url=_need(item, "url", str, where), size=size,
                          sha256=_hex(item.get("sha256"), where), backends=tuple(backends), base=str(item.get("base") or ""),
                          licence=str(item.get("licence") or ""), notes=str(item.get("notes") or ""))

def _model_text(item: dict, key: str, where: str, *, limit: int = 400, required: bool = True) -> str:
    value = item.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()) or len(value) > limit or any(ord(c) < 32 for c in value):
        raise FeedError(f"{where} has no valid {key}")
    return value.strip()

def _model_file(item, where: str) -> ModelFile:
    if not isinstance(item, dict):
        raise FeedError(f"{where} lists a file that is not an object")
    name = _need(item, "name", str, where)
    if "/" in name or "\\" in name or name.startswith(".") or not name.lower().endswith(".gguf"):
        raise FeedError(f"{where} has a file name that is not a plain .gguf name")
    size = _need(item, "size", int, where)
    if size <= 0:
        raise FeedError(f"{where} declares a size that cannot be a real file")
    path = item.get("path")
    if path is not None:
        if not isinstance(path, str) or not path or path.startswith(("/", ".")) or "\\" in path or ".." in path.split("/") or path.rsplit("/", 1)[-1] != name:
            raise FeedError(f"{where} has a file path that does not end in the file's name")
    return ModelFile(name=name, size=size, sha256=_hex(item.get("sha256"), where), path=path or "")

def _number(value, low: float, high: float) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high

def _models_member(raw) -> tuple[list[FeedModel], list[str]]:
    dropped: list[str] = []
    if raw is None:
        return [], dropped
    if not isinstance(raw, dict) or not isinstance(raw.get("packages"), list):
        dropped.append("The update feed's models member is not a list of models: ignored.")
        _log.warning(dropped[-1])
        return [], dropped
    out: list[FeedModel] = []
    for item in raw["packages"]:
        try:
            model = _model_entry(item)
        except FeedError as exc:
            label = item.get("id") if isinstance(item, dict) else None
            dropped.append(f"The update feed lists a model ({label!r}) that is not well-formed, so it is skipped: {exc}")
            _log.warning(dropped[-1])
            continue
        if any(m.id == model.id for m in out):
            dropped.append(f"The update feed lists the model {model.id!r} twice: the second one is skipped.")
            _log.warning(dropped[-1])
            continue
        out.append(model)
    return out, dropped

def gfx_covers(archs, present: list[str]) -> bool:
    if not present:
        return True
    return any(a in present for a in archs)

def engine_fit_reasons(pkg: EnginePackage, hardware: dict) -> list[str]:
    from litor_ctl import engine_component as ec
    reasons = []
    if pkg.platform != hardware["platform"]:
        reasons.append(f"{pkg.label} is for {pkg.platform}, this PC is {hardware['platform']}")
        return reasons
    wanted = hardware.get("backend") or "cpu"
    if pkg.backend != wanted:
        reasons.append(f"{pkg.label} is a {pkg.backend} engine, this PC needs {wanted}")
        return reasons
    runtime = hardware.get("runtime")
    if pkg.min_runtime and runtime and ec._version_key(runtime) < ec._version_key(pkg.min_runtime):
        reasons.append(f"{pkg.label} needs control {pkg.min_runtime} or newer, this is {runtime}")
    cuda_archs = tuple(a for a in pkg.archs if a.startswith(("sm_", "compute_")))
    if pkg.backend == "cuda" and cuda_archs and hardware.get("cuda_archs") and not ec.arch_covers(cuda_archs, hardware["cuda_archs"]):
        reasons.append(f"{pkg.label} has code for {', '.join(cuda_archs)}, this PC's GPU is {', '.join(hardware['cuda_archs'])}")
    if pkg.backend == "hip" and not gfx_covers(pkg.archs, hardware.get("gfx") or []):
        reasons.append(f"{pkg.label} has code for {', '.join(pkg.archs)}, this PC's GPU is {', '.join(hardware['gfx'])}")
    need, have = pkg.min_driver.get("nvidia"), hardware.get("nvidia_driver")
    if pkg.backend == "cuda" and need and have and ec._version_key(have) < ec._version_key(need):
        reasons.append(f"{pkg.label} needs NVIDIA driver {need} or newer, this PC has {have}")
    return reasons

def select_engine(packages, hardware: dict) -> tuple[EnginePackage | None, list[str]]:
    from litor_ctl import engine_component as ec
    fitting, reasons = [], []
    for pkg in packages:
        why = engine_fit_reasons(pkg, hardware)
        if why:
            reasons.extend(why)
        else:
            fitting.append(pkg)
    if not fitting:
        return None, reasons
    fitting = _settle_hip_variants(fitting, hardware, reasons)
    if not fitting:
        return None, reasons
    best = max(fitting, key=lambda p: (version_key(p.version), ec._version_key(p.min_driver.get("nvidia", "0")),
                                       ec.hip_preference(p.archs) if p.backend == "hip" else 1,
                                       ec.arch_native(p.archs, hardware.get("cuda_archs") or []) if p.backend == "cuda" else False))
    kept = str(hardware.get("installed_variant") or "")
    if best.backend == "cuda" and kept and best.variant != kept:

        same = [p for p in fitting if p.backend == "cuda" and p.variant == kept and version_key(p.version) == version_key(best.version)]
        if same:
            reasons.append(f"the installed {kept} build is kept; {best.variant} would also fit another card in this PC")
            best = same[0]
    return best, reasons

def _hip_variants(fitting) -> set[str]:
    return {p.variant for p in fitting if p.backend == "hip"}

def _settle_hip_variants(fitting: list, hardware: dict, reasons: list[str]) -> list:
    if hardware.get("backend") != "hip" or hardware.get("gfx"):
        return fitting
    hip = [p for p in fitting if p.backend == "hip"]
    if len({p.variant for p in hip}) < 2:
        return fitting
    from litor_ctl import engine_component as ec
    chosen, why = [], ""
    wanted = str(hardware.get("variant_wanted") or "").lower()
    if wanted:
        chosen = [p for p in hip if p.variant.lower() == wanted]
        why = f"the {wanted} build was asked for"
    if not chosen:
        guesses = {g for g in (ec.gfx_from_name(n) for n in hardware.get("gpu_names") or []) if g}
        chosen = [p for p in hip if any(a in guesses for a in p.archs)]
        why = f"the GPU name ({', '.join(hardware.get('gpu_names') or [])}) is a {', '.join(sorted(guesses))}" if chosen else ""
    if not chosen and hardware.get("installed_variant"):
        chosen = [p for p in hip if p.variant == hardware["installed_variant"]]
        why = f"the installed {hardware['installed_variant']} build is kept, this PC's AMD card could not be identified"
    if not chosen:
        reasons.append("Litor cannot tell which AMD build this PC needs (" + ", ".join(sorted(_hip_variants(hip))) +
                       "); the card was not recognised, so nothing was chosen. Name the build with LITOR_ENGINE_BACKEND=hip-<build>")
        return [p for p in fitting if p.backend != "hip"]
    reasons.append(f"several AMD builds fit; chose {chosen[0].variant}: {why}")
    return [p for p in fitting if p.backend != "hip" or p in chosen]
