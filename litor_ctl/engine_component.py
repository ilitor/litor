from __future__ import annotations

import hashlib
import json
import os
import time
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

from litor_ctl import acquisition, longpath
from litor_ctl.targets import BACKEND_MATRIX, backend_supported, host_platform

SCHEMA_VERSION = 2
READABLE_SCHEMAS = (1, 2)
MANIFEST = "engine-component.json"
COMPONENT_ID = "litor-engine"
ENV_DIR = "LITOR_COMPONENTS_DIR"
ENV_BACKEND = "LITOR_ENGINE_BACKEND"
ENV_REQUIRE_SIGNED = "LITOR_REQUIRE_SIGNED_COMPONENTS"

UPDATE_STATE = Path(".updates") / "state.json"

RUNTIME_VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"

class EngineMissing(acquisition.AcquisitionRefused):

    code = "engine_component_missing"
    exit_code = 5

    def __init__(self, reason: str, root: Path | None = None, *, problems: list[dict] | None = None, notice: str | None = None):
        self.reason = reason
        self.root = root
        self.problems = problems or []
        self.plain_notice = notice
        where = f" in {root}" if root else ""
        RuntimeError.__init__(
            self,
            (f"{notice} (" if notice else "") + f"No engine for this PC was found{where}: {reason}" + (")" if notice else "") + ". The app never downloads an engine while it "
            f"starts or serves. Download the engine for your GPU with Update engine in the app's Settings, or with "
            f"`litor update` (or `litor install`) in the Terminal, or copy an engine package into the component folder.")
        self.what = "the engine component"
        self.command = "litor install"

class EngineIntegrityError(EngineMissing):

    code = "engine_component_integrity"

    def __init__(self, reason: str, root: Path | None = None, *, problems: list[dict] | None = None):
        self.reason = reason
        self.root = root
        self.problems = problems or []
        RuntimeError.__init__(
            self,
            f"The engine package failed its integrity check, so it was not started: {reason}. Repair or reinstall "
            f"the engine component with Update engine in the app's Settings or `litor update` in the Terminal "
            f"(`litor install` also works); the app never downloads one while it runs.")
        self.what = "the engine component"
        self.command = "litor install"

class ComponentProblem(ValueError):
    pass

class IntegrityProblem(ComponentProblem):
    pass

@dataclass
class EngineComponent:
    id: str
    version: str
    platform: str
    backend: str
    entrypoint: str
    files: tuple[tuple[str, str, int], ...]
    root: Path
    min_runtime: str | None = None
    archs: tuple[str, ...] = ()
    notes: str = ""
    min_driver: dict = field(default_factory=dict)
    build_id: str = ""
    variant: str = ""
    signature: dict | None = None
    raw: dict = field(default_factory=dict, repr=False)
    shape: str = ""
    local: bool = False

    @property
    def exe(self) -> Path:
        return self.root / self.entrypoint

    @property
    def cuda_archs(self) -> tuple[str, ...]:
        return tuple(item for item in self.archs if item.startswith(("sm_", "compute_")))

    @property
    def hip_archs(self) -> tuple[str, ...]:
        return tuple(item for item in self.archs if item.startswith("gfx"))

    def to_dict(self) -> dict:
        return {"id": self.id, "version": self.version, "platform": self.platform, "backend": self.backend,
                "entrypoint": self.entrypoint, "exe": str(self.exe), "root": str(self.root),
                "min_runtime": self.min_runtime, "archs": list(self.archs), "min_driver": dict(self.min_driver),
                "build_id": self.build_id, "variant": self.variant, "signed": bool(self.signature), "local": self.local, "file_count": len(self.files), "bytes": sum(item[2] for item in self.files),
                **({"shape": self.shape} if self.shape else {})}

def package_lib_dirs(folder) -> list[str]:
    folder = Path(folder)
    dirs = [str(folder)]
    try:
        names = json.loads((folder / "BUILD.json").read_text(encoding="utf-8-sig")).get("lib_dirs") or []
    except (OSError, ValueError, AttributeError):
        names = []
    for name in names:
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
            continue
        path = folder / name
        if path.is_dir() and str(path) not in dirs:
            dirs.append(str(path))
    return dirs

def components_dir(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    environ = os.environ if environ is None else environ
    explicit = environ.get(ENV_DIR)
    if explicit:
        return Path(explicit)
    windows = os.name == "nt" if windows is None else windows
    home = Path.home() if home is None else home
    if windows:
        return Path(environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")) / "Litor" / "components"
    return Path(environ.get("XDG_DATA_HOME") or str(home / ".local" / "share")) / "litor" / "components"

def engine_dir(root: Path | None = None) -> Path:
    return (root or components_dir()) / "engine"

def newest_installed_version(root: Path | None = None) -> str | None:
    try:
        found, _ = scan(root)
    except Exception:
        return None
    return max((item.version for item in found), key=_version_key, default=None)

def cached_notice(root: Path | None = None) -> str | None:
    offers = cached_offers(root)
    parts = ([f"engine {offers['engine']}"] if offers.get("engine") else []) + ([f"app {offers['app']}"] if offers.get("app") else [])
    return f"update available ({', '.join(parts)}): run `litor update`" if parts else None

def cached_offers(root: Path | None = None) -> dict:
    base = root or components_dir()
    none = {"engine": None, "app": None}
    try:
        last = (json.loads((base / UPDATE_STATE).read_text(encoding="utf-8-sig")).get("last_check") or {})
    except (OSError, ValueError, AttributeError):
        return none
    if not isinstance(last, dict):
        return none
    control = runtime_version()
    if "control" in last and last["control"] != control:
        return none
    engine, app = last.get("engine"), last.get("app")
    installed = newest_installed_version(base)
    if "engine_installed" in last and last["engine_installed"] != installed:
        engine = None
    if engine and installed and _version_key(str(engine)) <= _version_key(installed):
        engine = None
    return {"engine": engine or None, "app": app or None}

def previous_folder(root: Path | None = None) -> str | None:
    base = root or components_dir()
    try:
        value = json.loads((base / UPDATE_STATE).read_text(encoding="utf-8-sig"))["engine"]["previous"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(value, str) and value and "/" not in value and "\\" not in value and (engine_dir(base) / value / MANIFEST).is_file():
        return value
    return None

def pinned_folder(root: Path | None = None) -> str | None:
    try:
        data = json.loads(((root or components_dir()) / UPDATE_STATE).read_text(encoding="utf-8-sig"))
        value = data["engine"]["pinned"]
        return value if isinstance(value, str) and value and "/" not in value and "\\" not in value else None
    except (OSError, ValueError, KeyError, TypeError):
        return None

def _version_key(value: str) -> tuple:
    return tuple(int(part) if part.isdigit() else 0 for part in re.split(r"[.\-+]", value))

def _plain_relative(path: str) -> str:
    if not isinstance(path, str) or not path or "\0" in path:
        raise ComponentProblem("a file path is empty")
    for flavour in (PurePosixPath(path), PureWindowsPath(path)):
        if flavour.is_absolute() or flavour.drive or flavour.root:
            raise ComponentProblem(f"file path {path!r} is absolute")
        if ".." in flavour.parts:
            raise ComponentProblem(f"file path {path!r} leaves the component folder")
    return path.replace("\\", "/")

def read_manifest(folder: Path, component_id: str = COMPONENT_ID) -> EngineComponent:
    path = folder / MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ComponentProblem(f"{MANIFEST} is missing") from None
    except (OSError, ValueError) as exc:
        raise ComponentProblem(f"{MANIFEST} is not valid JSON ({type(exc).__name__})") from None
    if not isinstance(data, dict) or data.get("schema_version") not in READABLE_SCHEMAS:
        raise ComponentProblem(f"{MANIFEST} has an unsupported schema_version")
    schema = data["schema_version"]
    if data.get("id") != component_id or data.get("name", component_id) != component_id:
        raise ComponentProblem(f"{MANIFEST} is not an engine component (id {data.get('id')!r})")
    shape = ""
    if component_id == COMPONENT_ID:
        if data.get("shape"):
            raise ComponentProblem(f"{MANIFEST} is the engine of a model shape, not the Litor engine")
    else:
        from litor_ctl import shape_engine
        shape = str(data.get("shape") or "")
        if not shape or shape_engine.component_id(shape) != component_id:
            raise ComponentProblem(f"{MANIFEST} names the shape {shape!r}, which is not the one of {component_id}")
    for key in ("version", "platform", "backend", "entrypoint"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise ComponentProblem(f"{MANIFEST} has no {key}")
    if schema >= 2 and (not isinstance(data.get("build_id"), str) or not data["build_id"].strip()):
        raise ComponentProblem(f"{MANIFEST} has no build_id")
    if data["backend"] not in BACKEND_MATRIX:
        raise ComponentProblem(f"unknown backend {data['backend']!r}")
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise ComponentProblem(f"{MANIFEST} lists no files")
    parsed = []
    for item in files:
        if not isinstance(item, dict):
            raise ComponentProblem("a file entry is not an object")
        rel = _plain_relative(item.get("path"))
        digest = str(item.get("sha256", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ComponentProblem(f"{rel} has no valid sha256")
        size = item.get("bytes")
        if type(size) is not int or size < 0:
            raise ComponentProblem(f"{rel} has no valid size")
        parsed.append((rel, digest, size))
    entry = _plain_relative(data["entrypoint"])
    if entry not in {item[0] for item in parsed}:
        raise ComponentProblem(f"the entrypoint {entry} is not in the file list")
    if len({item[0] for item in parsed}) != len(parsed):
        raise ComponentProblem(f"{MANIFEST} lists a file twice")
    archs = data.get("archs", data.get("cuda_archs")) or []
    if not isinstance(archs, list) or not all(isinstance(a, str) and a for a in archs):
        raise ComponentProblem("archs must be a list of strings")
    if schema >= 2 and data["backend"] != "cpu" and not archs:
        raise ComponentProblem(f"{MANIFEST} lists no archs for a {data['backend']} engine")
    driver = data.get("min_driver") or {}
    if not isinstance(driver, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in driver.items()):
        raise ComponentProblem("min_driver must map a vendor to a version string")
    signature = data.get("signature")
    if signature is not None and not (isinstance(signature, dict) and isinstance(signature.get("alg"), str)
                                      and isinstance(signature.get("value"), str)):
        raise ComponentProblem("signature must be null or {alg, key_id, value}")
    return EngineComponent(
        id=data["id"], version=data["version"], platform=data["platform"], backend=data["backend"],
        entrypoint=entry, files=tuple(parsed), root=folder, min_runtime=data.get("min_runtime"),
        archs=tuple(archs), notes=str(data.get("notes") or ""), min_driver=dict(driver),
        build_id=str(data.get("build_id") or ""), variant=str(data.get("variant") or ""), signature=signature,
        raw=data, shape=shape, local=data.get("local") is True and not signature)

def read_manifest_any(folder: Path) -> EngineComponent:
    try:
        raw_id = json.loads((folder / MANIFEST).read_text(encoding="utf-8-sig")).get("id")
    except (OSError, ValueError, AttributeError):
        raw_id = None
    if isinstance(raw_id, str) and raw_id != COMPONENT_ID:
        from litor_ctl import shape_engine
        if shape_engine.shape_of_component(raw_id):
            return read_manifest(folder, raw_id)
    return read_manifest(folder)

_verifier: Callable[[bytes, dict, "EngineComponent"], None] | None = None

def register_signature_verifier(fn: Callable[[bytes, dict, "EngineComponent"], None] | None) -> None:
    global _verifier
    _verifier = fn

def signing_payload(manifest: dict) -> bytes:
    body = {key: value for key, value in manifest.items() if key != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

def verify_signature(component: "EngineComponent", environ=None) -> str:
    environ = os.environ if environ is None else environ
    required = environ.get(ENV_REQUIRE_SIGNED, "").strip().lower() in ("1", "true", "yes", "on")
    if not component.signature:
        if required:
            raise IntegrityProblem("the package is not signed and this PC requires signed components")
        return "unsigned"
    if _verifier is None:

        from litor_ctl import signing
        try:
            signing.ensure_component_verifier()
        except signing.SignatureError as exc:
            raise IntegrityProblem(f"this PC's update keys cannot be read ({exc})") from None
    if _verifier is None:
        if required:
            raise IntegrityProblem("the package is signed but this build cannot check signatures yet")
        return "unverified"
    try:
        _verifier(signing_payload(component.raw), component.signature, component)
    except IntegrityProblem:
        raise
    except Exception as exc:
        raise IntegrityProblem(f"the signature does not verify ({type(exc).__name__}: {exc})") from None
    return "verified"

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def _hash_settled(path: Path, digest: str) -> str | None:
    actual = None
    for attempt in range(2):
        try:
            actual = _sha256(path)
        except OSError:
            actual = None
        if actual == digest:
            break
        if attempt == 0:
            time.sleep(0.5)
    return actual

_HASHED_OK: set = set()

def verify(component: EngineComponent, *, full: bool = False) -> None:

    folder = longpath.long_path(component.root)
    root = folder.resolve()
    for rel, digest, size in component.files:
        target = folder / rel
        try:
            info = target.lstat()
        except OSError:
            raise IntegrityProblem(f"{rel} is missing") from None
        if target.is_symlink() or not target.is_file():
            raise IntegrityProblem(f"{rel} is not a regular file")
        if not longpath.same_tree(target.resolve(), root):
            raise IntegrityProblem(f"{rel} resolves outside the component folder")
        if info.st_size != size:
            raise IntegrityProblem(f"{rel} is {info.st_size} bytes, the manifest says {size}")
        if full or rel == component.entrypoint:
            seen = (str(target), info.st_size, info.st_mtime_ns, digest)
            if not full and seen in _HASHED_OK:
                continue
            actual = _hash_settled(target, digest)
            if actual != digest:
                raise IntegrityProblem(f"{rel} does not match its recorded SHA-256 (expected {digest[:12]}, "
                                       f"found {actual[:12] if actual else 'unreadable'})")
            if len(_HASHED_OK) >= 64:
                _HASHED_OK.clear()
            _HASHED_OK.add(seen)
    if os.name != "nt" and not os.access(component.exe, os.X_OK):
        raise IntegrityProblem(f"{component.entrypoint} is not executable")

def runtime_version() -> str | None:
    try:
        return RUNTIME_VERSION_FILE.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None

def split_backend(value) -> tuple[str, str]:
    name = str(value or "").strip().lower()
    if name not in BACKEND_MATRIX and name.startswith("hip-") and len(name) > 4:
        return "hip", name[4:]
    if name not in BACKEND_MATRIX and name in BACKEND_ALIASES:
        return BACKEND_ALIASES[name], ""
    return name, ""

BACKEND_ALIASES = {"nvidia": "cuda", "amd": "hip", "intel": "sycl", "arc": "sycl"}
SAVED_KEY = "engine_backend"

def clean_backend_name(value) -> str:
    name = str(value or "").strip().lower()
    name = BACKEND_ALIASES.get(name, name)
    return name if name in ("cuda", "hip", "sycl") else ""

def saved_backend(environ=None) -> str | None:
    try:
        from litor_ctl import discovery
        value = clean_backend_name(discovery._read_json(discovery.own_settings_file(environ)).get(SAVED_KEY))
    except Exception:
        return None
    if not value:
        return None
    here = gpu_makes_present()
    return value if (not here or value in here) else None

def save_backend(value, environ=None) -> Path | None:
    from litor_ctl import discovery
    path = discovery.own_settings_file(environ)
    data = discovery._read_json(path)
    name = clean_backend_name(value)
    if name:
        data[SAVED_KEY] = name
    else:
        data.pop(SAVED_KEY, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path

def detect_backend(environ=None) -> tuple[str | None, str]:
    environ = os.environ if environ is None else environ
    forced = split_backend(environ.get(ENV_BACKEND, ""))[0]
    if forced:
        if forced not in BACKEND_MATRIX:
            raise ComponentProblem(f"{ENV_BACKEND}={forced!r} is not one of {', '.join(sorted(BACKEND_MATRIX))}")
        return forced, "environment"
    chosen = saved_backend(environ)
    if chosen:
        return chosen, "saved choice"
    if host_platform().startswith("macos"):
        return "metal", "platform"

    adapters = windows_display_adapters() if host_platform().startswith("windows") else []
    present = adapter_makes(adapters)
    if present:
        return _first_make(present), "display adapters"
    probes = (("cuda", ("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")),
              ("hip", ("rocminfo",) if os.name != "nt" else ("hipInfo",)),
              ("sycl", ("sycl-ls",)))
    vendor_of = {"cuda": "10de", "hip": "1002", "sycl": "8086"}

    vendors_here = {a.get("vendor") for a in adapters} & set(vendor_of.values())
    for backend, command in probes:
        if vendors_here and vendor_of[backend] not in vendors_here:
            continue
        tool = nvidia_smi_path() if command[0] == "nvidia-smi" else shutil.which(command[0])
        if not tool:
            continue
        try:
            done = subprocess.run([tool, *command[1:]], capture_output=True, timeout=8, text=True, errors="replace",
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.SubprocessError):
            continue
        if done.returncode == 0 and (done.stdout or "").strip():
            if backend == "hip" and "gfx" not in done.stdout:
                continue
            if backend == "sycl" and "level_zero" not in done.stdout.lower() and "gpu" not in done.stdout.lower():
                continue
            return backend, command[0]
    found = _drm_vendor_backend() if os.name != "nt" else _windows_vendor_backend()
    if found:
        return found, "sysfs pci vendor" if os.name != "nt" else "display adapters"
    return None, "no GPU tool answered"

def _first_make(makes) -> str:
    return next(m for m in ("cuda", "hip", "sycl") if m in makes)

def adapter_makes(adapters: list[dict] | None) -> set[str]:
    makes = set()
    for adapter in adapters or []:
        vendor = adapter.get("vendor")
        if vendor == "10de":
            makes.add("cuda")
        elif vendor == "8086":
            makes.add("sycl")
    if windows_amd_cards(adapters or []):
        makes.add("hip")
    return makes

def gpu_makes_present() -> set[str]:
    if os.name == "nt":
        return adapter_makes(windows_display_adapters())
    return _drm_vendor_makes()

def _drm_vendor_makes(root: str = "/sys/class/drm") -> set[str]:
    vendors = set()
    try:
        for card in sorted(Path(root).glob("card[0-9]*")):
            if "-" not in card.name:
                try:
                    vendors.add((card / "device" / "vendor").read_text().strip().lower())
                except OSError:
                    continue
    except OSError:
        return set()
    return {backend for vendor, backend in (("0x10de", "cuda"), ("0x1002", "hip"), ("0x8086", "sycl")) if vendor in vendors}

def wsl_amd_note(backend: str | None, dev_root: str = "/dev", wsl: bool | None = None) -> str | None:
    if backend != "hip":
        return None
    if wsl is None:
        import platform
        import sys
        wsl = sys.platform.startswith("linux") and "microsoft" in platform.uname().release.lower()
    if not wsl or not Path(dev_root, "dxg").exists() or Path(dev_root, "kfd").exists():
        return None
    return ("The AMD engines do not run under WSL yet: the driver layer WSL uses for the card never finishes a GPU command, so the engine "
            "would hang at its first step. Use the Litor app or Terminal for Windows, which run the AMD engine directly.")

INTEGRATED_MAX_VRAM_MIB = 2048

def _own_vram(card: Path) -> bool | None:
    try:
        total = int((card / "device" / "mem_info_vram_total").read_text().strip())
    except (OSError, ValueError):
        return None
    return total > INTEGRATED_MAX_VRAM_MIB * 1024 * 1024

def _drm_vendor_backend(root: str = "/sys/class/drm") -> str | None:
    if not os.path.isdir(root):
        return None
    cards: dict[str, list[bool | None]] = {}
    try:
        for card in sorted(Path(root).glob("card[0-9]*")):
            if "-" in card.name:
                continue
            try:
                vendor = (card / "device" / "vendor").read_text().strip().lower()
            except OSError:
                continue
            cards.setdefault(vendor, []).append(_own_vram(card))
    except OSError:
        return None
    order = (("0x10de", "cuda"), ("0x1002", "hip"), ("0x8086", "sycl"))
    if not any(v in cards for v, _ in order):
        return None

    decisive = [v for v, _ in order if any(flag is not False for flag in cards.get(v, []))]
    chosen = decisive[0] if decisive else next(v for v, _ in order if v in cards)
    return dict(order)[chosen]

WIN_AMD_DEVICE_ARCH = {0x744C: "gfx1100", 0x7448: "gfx1100", 0x745E: "gfx1100", 0x747E: "gfx1101", 0x7480: "gfx1102",
                       0x7590: "gfx1200", 0x7550: "gfx1201", 0x7551: "gfx1201",
                       0x73BF: "gfx1030", 0x73AF: "gfx1030", 0x73A5: "gfx1030", 0x73A1: "gfx1030", 0x73DF: "gfx1031",
                       0x73FF: "gfx1032", 0x73EF: "gfx1032", 0x73E3: "gfx1032"}
WIN_AMD_UMA_IDS = {0x1586: "gfx1151"}
WIN_AMD_IGPU_IDS = {0x150E, 0x1114, 0x1902, 0x15BF, 0x15C8, 0x164F, 0x1900, 0x1901, 0x1681, 0x1638, 0x1636, 0x15D8, 0x15E7}
_WIN_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"

def gfx_from_name(name: str) -> str:
    text = re.sub(r"\s+", " ", str(name or "")).upper()
    if "AMD" not in text and "RADEON" not in text and "RYZEN" not in text:
        return ""
    if re.search(r"\b(?:8060S|8050S)\b", text) or "RYZEN AI MAX" in text:
        return "gfx1151"
    if re.search(r"\bR9700\b|\bR97\d\d\b|\bAI PRO R97", text) or re.search(r"\bRX 9070\b", text):
        return "gfx1201"
    if re.search(r"\bRX 906\d\b|\bR96\d\d\b|\bAI PRO R96", text):
        return "gfx1200"
    found = re.search(r"\b(?:RX |W)(7[5-9]\d\d)\b", text)
    if found:
        series = int(found.group(1)) // 100
        return {79: "gfx1100", 78: "gfx1101", 77: "gfx1101", 76: "gfx1102", 75: "gfx1102"}[series]
    if re.search(r"\b(?:780M|760M|740M)\b", text):
        return "gfx1103"
    if re.search(r"\b(?:880M|890M)\b", text):
        return "gfx1150"
    if re.search(r"\b860M\b", text):
        return "gfx1152"
    found = re.search(r"\bRX (6\d{3})\b", text)
    if found:
        number = int(found.group(1))
        if number >= 6800:
            return "gfx1030"
        if number in (6700, 6750) or "6700 XT" in text:
            return "gfx1031"
        if 6600 <= number < 6700:
            return "gfx1032"
        if number in (6500, 6400):
            return "gfx1034"
    return ""

_CIM_CACHE: dict = {}
CIM_CACHE_SECONDS = 120.0

def _windows_adapters_cim() -> list[dict]:
    if os.name != "nt":
        return []
    now = time.monotonic()
    hit = _CIM_CACHE.get("adapters")
    if hit is not None and now - hit[0] < CIM_CACHE_SECONDS:
        return [dict(a) for a in hit[1]]
    found = _windows_adapters_cim_query()
    _CIM_CACHE["adapters"] = (now, found)
    return [dict(a) for a in found]

def _windows_adapters_cim_query() -> list[dict]:
    if os.name != "nt":
        return []
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        return []
    try:
        done = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command",
                               "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.Name + '|' + $_.AdapterRAM }"],
                              capture_output=True, text=True, errors="replace", timeout=15, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in (done.stdout or "").splitlines():
        match = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", line, re.I)
        if not match:
            continue
        parts = line.split("|")
        ram = int(parts[2]) if len(parts) > 2 and parts[2].strip().isdigit() else 0
        found.append({"vendor": match.group(1).lower(), "device": int(match.group(2), 16),
                      "name": parts[1].strip() if len(parts) > 1 else "",
                      "vram_gb": (ram / 2 ** 30) if ram > 0 else 0.0})
    return found

def windows_display_adapters() -> list[dict]:
    found = _windows_display_adapters_registry()
    if len({a.get("vendor") for a in found} & {"10de", "1002"}) > 1:

        present = {(a["vendor"], a["device"]) for a in _windows_adapters_cim()}
        now = [a for a in found if (a["vendor"], a["device"]) in present]
        if now:
            return now
    return found or _windows_adapters_cim()

def _windows_display_adapters_registry() -> list[dict]:
    found: list[dict] = []
    try:
        import winreg
        cls = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WIN_DISPLAY_CLASS)
    except (ImportError, OSError):
        return found
    index = 0
    while True:
        try:
            sub = winreg.EnumKey(cls, index)
        except OSError:
            break
        index += 1
        if not sub.isdigit():
            continue
        try:
            key = winreg.OpenKey(cls, sub)
        except OSError:
            continue
        values = {}
        for name in ("DriverDesc", "MatchingDeviceId", "HardwareInformation.qwMemorySize"):
            try:
                values[name] = winreg.QueryValueEx(key, name)[0]
            except OSError:
                pass
        match = re.search(r"VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})", str(values.get("MatchingDeviceId") or ""), re.I)
        if not match:
            continue
        memory = values.get("HardwareInformation.qwMemorySize")
        if isinstance(memory, bytes):
            memory = int.from_bytes(memory[:8], "little")
        found.append({"vendor": match.group(1).lower(), "device": int(match.group(2), 16),
                      "name": str(values.get("DriverDesc") or ""),
                      "vram_gb": (int(memory) / 2 ** 30) if isinstance(memory, int) and memory > 0 else 0.0})
    return found

def windows_amd_cards(adapters: list[dict] | None = None) -> list[dict]:
    cards = []
    for adapter in (windows_display_adapters() if adapters is None else adapters):
        if adapter.get("vendor") != "1002":
            continue
        device = adapter.get("device")
        arch = WIN_AMD_DEVICE_ARCH.get(device) or WIN_AMD_UMA_IDS.get(device) or ""
        if not arch and device not in WIN_AMD_IGPU_IDS:
            guess = gfx_from_name(adapter.get("name", ""))
            if guess in ("gfx1103", "gfx1150", "gfx1152"):
                continue
            arch = guess
        if not arch and (device in WIN_AMD_IGPU_IDS or float(adapter.get("vram_gb") or 0) < 3.0):
            continue
        cards.append({"arch": arch, "name": adapter.get("name", ""), "device": device})
    return cards

def _windows_vendor_backend(adapters: list[dict] | None = None) -> str | None:
    adapters = windows_display_adapters() if adapters is None else adapters
    if any(a.get("vendor") == "10de" for a in adapters):
        return "cuda"
    if windows_amd_cards(adapters):
        return "hip"
    return None

def cuda_archs_present(environ=None) -> list[str]:
    found = []
    for line in _smi_query("compute_cap"):
        match = re.fullmatch(r"(\d+)\.(\d+)", line.strip())
        if match:
            found.append(f"sm_{match.group(1)}{match.group(2)}")
    return found

def hip_archs_present(kfd_root: str | None = None) -> list[str]:
    if kfd_root is None:
        if os.name == "nt":
            return sorted({c["arch"] for c in windows_amd_cards() if c["arch"]})
        kfd_root = "/sys/class/kfd/kfd/topology/nodes"
    found = []
    try:
        nodes = sorted(Path(kfd_root).iterdir())
    except OSError:
        return []
    for node in nodes:
        try:
            for line in (node / "properties").read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition(" ")
                if key == "gfx_target_version" and value.strip().isdigit() and int(value) > 0:
                    number = int(value)
                    found.append(f"gfx{number // 10000}{number // 100 % 100:x}{number % 100:x}")
        except OSError:
            continue
    return found

def hip_archs_from_pci(drm_root: str = "/sys/class/drm", lspci: bool = True) -> list[str]:
    ids: list[int] = []
    try:
        for card in sorted(Path(drm_root).glob("card[0-9]*")):
            if "-" in card.name:
                continue
            try:
                vendor = (card / "device" / "vendor").read_text().strip().lower()
                device = (card / "device" / "device").read_text().strip().lower()
            except OSError:
                continue
            if vendor == "0x1002" and device.startswith("0x"):
                ids.append(int(device, 16))
    except OSError:
        pass
    if not ids and lspci and os.name != "nt":
        tool = shutil.which("lspci")
        if tool:
            try:
                done = subprocess.run([tool, "-nn"], capture_output=True, text=True, errors="replace", timeout=10)
                for line in (done.stdout or "").splitlines():
                    if re.search(r"VGA|Display|3D", line):
                        found = re.search(r"\[1002:([0-9a-f]{4})\]", line, re.I)
                        if found:
                            ids.append(int(found.group(1), 16))
            except (OSError, subprocess.SubprocessError):
                pass
    return sorted({WIN_AMD_DEVICE_ARCH.get(i) or WIN_AMD_UMA_IDS.get(i) or "" for i in ids} - {""})

_SMI_CACHE: dict = {}
SMI_CACHE_SECONDS = 30.0

def _smi_query(field_name: str) -> list[str]:
    now = time.monotonic()
    hit = _SMI_CACHE.get(field_name)
    if hit is not None and now - hit[0] < SMI_CACHE_SECONDS:
        return list(hit[1])
    found = _smi_query_now(field_name)
    _SMI_CACHE[field_name] = (now, found)
    return list(found)

def _driver_store_smi(base: str | None = None) -> str | None:
    import glob
    root = base or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "HostDriverStore", "FileRepository")
    try:
        found = sorted(glob.glob(os.path.join(root, "nv*", "nvidia-smi.exe")), key=os.path.getmtime, reverse=True)
    except OSError:
        return None
    return found[0] if found else None

def nvidia_smi_path() -> str | None:
    tool = shutil.which("nvidia-smi")
    if tool:
        return tool
    return _driver_store_smi() if os.name == "nt" else None

def _smi_query_now(field_name: str) -> list[str]:
    tool = nvidia_smi_path()
    if not tool:
        return []
    try:
        done = subprocess.run([tool, f"--query-gpu={field_name}", "--format=csv,noheader"], capture_output=True,
                              timeout=8, text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in (done.stdout or "").splitlines() if line.strip()] if done.returncode == 0 and done.stdout else []

def nvidia_driver_version() -> str | None:
    versions = _smi_query("driver_version")
    if not versions:
        try:
            found = re.search(r"Kernel Module\s+(\d+(?:\.\d+)+)", Path("/proc/driver/nvidia/version").read_text())
            versions = [found.group(1)] if found else []
        except OSError:
            versions = []
    return min(versions, key=_version_key) if versions else None

def _capability(number: str) -> tuple[int, int]:
    return int(number[:-1] or 0), int(number[-1])

def arch_covers(archs, present: list[str]) -> bool:
    cards = {item[3:] for item in present if item.startswith("sm_") and item[3:].isdigit()}
    if not cards:
        return True
    for arch in archs:
        kind, _, number = arch.partition("_")
        if not number.isdigit():
            continue
        if kind == "sm" and any(number == card or (len(number) > 1 and len(card) > 1 and _capability(card)[0] == _capability(number)[0]
                                                   and _capability(card)[1] >= _capability(number)[1]) for card in cards):
            return True
        if kind == "compute" and any(int(card) >= int(number) for card in cards):
            return True
    return False

def arch_native(archs, present: list[str]) -> bool:
    cards = {item[3:] for item in present if item.startswith("sm_") and item[3:].isdigit()}
    return any(arch.startswith("sm_") and arch[3:] in cards for arch in archs)

def scan(root: Path | None = None, component_id: str = COMPONENT_ID) -> tuple[list[EngineComponent], list[dict]]:
    folder = engine_dir(root)
    found, problems = [], []
    try:
        entries = sorted(item for item in folder.iterdir() if item.is_dir() and not item.name.startswith("."))
    except OSError:
        return [], []
    for entry in entries[:64]:
        try:
            found.append(read_manifest(entry, component_id))
        except ComponentProblem as exc:
            problems.append({"folder": str(entry), "problem": str(exc)})
    return found, problems

def driver_notice(have: str | None, need: str) -> str:
    major = str(need).split(".")[0]
    how = ("download it from nvidia.com/drivers" if os.name == "nt" else
           "on Ubuntu open Software & Updates > Additional Drivers, or run: sudo ubuntu-drivers install")
    return (f"Your NVIDIA graphics driver ({have}) is too old for Litor. Install driver {major} or newer ({how}), "
            "restart the computer and open Litor again.")

HIP_FAMILIES = (("RX 9000", ("gfx1200", "gfx1201")), ("RX 7000", ("gfx1100", "gfx1101", "gfx1102")), ("RX 6000", ("gfx1030", "gfx1031", "gfx1032")),
                ("Ryzen AI Max", ("gfx1151",)))

def hip_family(arch: str) -> str:
    return next((name for name, archs in HIP_FAMILIES if arch in archs), arch)

NO_PACKAGE_HIP: dict[str, str] = {}
NO_PACKAGE_SENTENCE = ("This release has no ready-made Litor engine for the AMD {0} series. Litor can only run on it with an engine built for "
                       "that card (docs/AMD_HIP.md, \"RDNA2\").")

def no_package_note(archs) -> str | None:
    families = sorted({NO_PACKAGE_HIP[a] for a in archs if a in NO_PACKAGE_HIP})
    return NO_PACKAGE_SENTENCE.format(" and ".join(families)) if families else None

def hip_preference(archs) -> int:
    archs = [str(a) for a in archs or ()]
    return 0 if archs and all(a.startswith("gfx103") for a in archs) else 1

def arch_notice(built: tuple[str, ...], here: list[str]) -> str:
    if here and all(a in NO_PACKAGE_HIP for a in here):
        have = sorted({hip_family(a) for a in here})
        return (f"This computer has an AMD {' and '.join(have)} card ({', '.join(sorted(set(here)))}). {no_package_note(here)}")
    built_for = sorted({hip_family(a) for a in built})
    have = sorted({hip_family(a) for a in here})
    make = lambda names: " and ".join(names)
    return (f"This build of Litor is for AMD {make(built_for)} cards. This computer has an AMD {make(have)} card ({', '.join(sorted(set(here)))}). "
            f"Ask for the {make(have)} build.")

RELEASES_URL = "https://github.com/Niko1221/Litor/releases"
MAKE_NAMES = {"cuda": "NVIDIA", "hip": "AMD", "sycl": "Intel"}

def wrong_make_notice(built: str, archs: tuple[str, ...], here: str) -> str:
    families = sorted({hip_family(a) for a in archs if any(a in group for _, group in HIP_FAMILIES)})
    built_for = f"AMD {' and '.join(families)}" if built == "hip" and families else MAKE_NAMES.get(built, built)
    make = MAKE_NAMES.get(here, here)
    return f"This Litor is for {built_for} cards. Your PC has an {make} card: download the {make} version from {RELEASES_URL}"

def resolve(root: Path | None = None, *, backend: str | None = None, target: str | None = None,
            full: bool = False, runtime: str | None = None, component_id: str = COMPONENT_ID) -> EngineComponent:
    base = root or components_dir()
    target = target or host_platform()
    found, problems = scan(base, component_id)
    if not found and not problems:
        raise EngineMissing("the component folder holds no engine package", base)
    wanted = split_backend(backend)[0] or None if backend else backend
    how = "requested"
    if wanted is None:
        wanted, how = detect_backend()
    if wanted is None:

        wanted = "cpu"
    usable, reasons, broken = [], [], []
    compatible, driver_blocked, arch_blocked = 0, [], []
    archs_here = cuda_archs_present() if wanted == "cuda" else []
    driver_here = nvidia_driver_version() if wanted == "cuda" else None
    hip_here = hip_archs_present() if wanted == "hip" else []
    have_runtime = runtime if runtime is not None else runtime_version()
    for item in found:
        label = f"{item.version} {item.platform}-{item.backend}"
        if item.platform != target:
            reasons.append(f"{label} is for {item.platform}, this PC is {target}")
            continue
        ok, why = backend_supported(item.backend, target)
        if not ok:
            reasons.append(f"{label}: {why}")
            continue
        if item.backend != wanted:
            reasons.append(f"{label} is a {item.backend} engine, this PC needs {wanted} ({how})")
            continue
        compatible += 1
        if item.min_runtime and have_runtime and _version_key(have_runtime) < _version_key(item.min_runtime):
            reasons.append(f"{label} needs control {item.min_runtime} or newer, this is {have_runtime}")
            continue
        if item.cuda_archs and archs_here and not arch_covers(item.cuda_archs, archs_here):
            reasons.append(f"{label} has code for {', '.join(item.cuda_archs)}, this PC's GPU is "
                           f"{', '.join(archs_here)}")
            continue
        if item.hip_archs and hip_here and not set(item.hip_archs) & set(hip_here):
            reasons.append(f"{label} has code for {', '.join(item.hip_archs)}, this PC's GPU is "
                           f"{', '.join(hip_here)}")
            arch_blocked.append(item)
            continue
        need = item.min_driver.get("nvidia")
        if need and driver_here and _version_key(driver_here) < _version_key(need):
            reasons.append(f"{label} needs NVIDIA driver {need} or newer, this PC has {driver_here}")
            driver_blocked.append(need)
            continue
        try:
            verify_signature(item)
            verify(item, full=full)
        except ComponentProblem as exc:
            reasons.append(f"{label}: {exc}")
            broken.append(f"{label}: {exc}")
            continue
        usable.append(item)
    if not usable:
        everything = reasons + [p["folder"] + ": " + p["problem"] for p in problems]
        if broken and len(broken) == len(reasons):
            raise EngineIntegrityError("; ".join(broken), base, problems=problems)
        plain = None
        if arch_blocked and len(arch_blocked) == compatible and not broken:
            plain = arch_notice(tuple(sorted({a for item in arch_blocked for a in item.hip_archs})), hip_here)
        if plain is None and not compatible and not broken and wanted in MAKE_NAMES:
            here_target = [item for item in found if item.platform == target]
            other = [item for item in here_target if item.backend in MAKE_NAMES and item.backend != wanted]
            if other and len(other) == len(here_target):
                top = max(other, key=lambda item: _version_key(item.version))
                plain = wrong_make_notice(top.backend, top.archs, wanted)
        missing = EngineMissing("; ".join(everything) or "nothing matched", base, problems=problems, notice=plain)
        if driver_blocked and len(driver_blocked) == compatible and not broken:

            missing.driver_notice = driver_notice(driver_here, min(driver_blocked, key=_version_key))
        raise missing
    pin = pinned_folder(base)
    if pin:
        for item in usable:
            if item.root.name == pin:
                return item

    chosen_only = [item for item in usable if item.local]
    usable = [item for item in usable if not item.local]
    if not usable:
        names = ", ".join(item.root.name for item in chosen_only)
        raise EngineMissing(f"the only engine for this PC is a local build you haven't chosen ({names}): `litor components use {chosen_only[0].root.name}` uses it",
                            base, problems=problems)

    return max(usable, key=lambda item: (_version_key(item.version), _version_key(item.min_driver.get("nvidia", "0")),
                                         hip_preference(item.hip_archs), arch_native(item.cuda_archs, archs_here)))

REFERENCE_PREFIX = "component:"

def is_reference(value: object) -> bool:
    return isinstance(value, str) and value.startswith(REFERENCE_PREFIX)

def expand(value: str, cfg: dict | None = None, *, root: Path | None = None, full: bool = True) -> str:
    if not is_reference(value):
        return value
    name = value[len(REFERENCE_PREFIX):]
    backend = (cfg or {}).get("backend")
    if name not in ("", COMPONENT_ID):
        from litor_ctl import shape_engine
        shape = shape_engine.shape_of_component(name)
        if shape is None:
            raise EngineMissing(f"the run config names an unknown component {name!r}", root or components_dir())
        try:
            return str(resolve(shape_engine.root(shape, root), backend=backend if backend in BACKEND_MATRIX else None, full=full, component_id=name).exe)
        except EngineIntegrityError:
            raise
        except EngineMissing as exc:
            raise shape_engine.ShapeEngineMissing(shape, exc.reason, shape_engine.root(shape, root), problems=exc.problems, title=(cfg or {}).get("shape_title")) from None
    return str(resolve(root, backend=backend if backend in BACKEND_MATRIX else None, full=full).exe)

def status(root: Path | None = None, *, backend: str | None = None, full: bool = False) -> dict:
    base = root or components_dir()
    found, problems = scan(base)
    backend = split_backend(backend)[0] or None if backend else backend
    try:
        detected, how = detect_backend()
    except ComponentProblem as exc:
        detected, how = None, str(exc)
    report = {"schema_version": 1, "components_dir": str(base), "platform": host_platform(),
              "backend": backend or detected, "backend_source": "requested" if backend else how,
              "installed": [item.to_dict() for item in found], "problems": problems,
              "engine": None, "usable": False, "notice": None, "acquires": False,
              "pinned": pinned_folder(base), "previous": previous_folder(base), "update_notice": cached_notice(base),
              "update_available": cached_offers(base)}
    try:
        chosen = resolve(base, backend=backend, full=full)
        report["engine"] = chosen.to_dict()
        report["usable"] = True
    except EngineMissing as exc:
        report["notice"] = getattr(exc, "driver_notice", None) or getattr(exc, "plain_notice", None) or str(exc)
    try:
        from litor_ctl import shape_engine
        shapes = shape_engine.status(root)
        if shapes:
            report["shapes"] = shapes
    except Exception:
        pass
    return report
