from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path, PurePosixPath, PureWindowsPath

from litor_ctl import acquisition, longpath
SCHEMA_VERSION = 2
READABLE_SCHEMAS = (1, 2)
MANIFEST = "engine-component.json"
COMPONENT_ID = "litor-engine"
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

def engine_dir(root: Path | None = None) -> Path:
    return (root or components_dir()) / "engine"

def newest_installed_version(root: Path | None = None) -> str | None:
    try:
        found, _ = scan(root)
    except Exception:
        return None
    return max((item.version for item in found), key=_version_key, default=None)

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

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

_HASHED_OK: set = set()

BACKEND_ALIASES = {"nvidia": "cuda", "amd": "hip", "intel": "sycl", "arc": "sycl"}
SAVED_KEY = "engine_backend"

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

INTEGRATED_MAX_VRAM_MIB = 2048

WIN_AMD_DEVICE_ARCH = {0x744C: "gfx1100", 0x7448: "gfx1100", 0x745E: "gfx1100", 0x747E: "gfx1101", 0x7480: "gfx1102",
                       0x7590: "gfx1200", 0x7550: "gfx1201", 0x7551: "gfx1201",
                       0x73BF: "gfx1030", 0x73AF: "gfx1030", 0x73A5: "gfx1030", 0x73A1: "gfx1030", 0x73DF: "gfx1031",
                       0x73FF: "gfx1032", 0x73EF: "gfx1032", 0x73E3: "gfx1032"}
WIN_AMD_UMA_IDS = {0x1586: "gfx1151"}
WIN_AMD_IGPU_IDS = {0x150E, 0x1114, 0x1902, 0x15BF, 0x15C8, 0x164F, 0x1900, 0x1901, 0x1681, 0x1638, 0x1636, 0x15D8, 0x15E7}
_WIN_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"

_CIM_CACHE: dict = {}
CIM_CACHE_SECONDS = 120.0

def windows_display_adapters() -> list[dict]:
    found = _windows_display_adapters_registry()
    if len({a.get("vendor") for a in found} & {"10de", "1002"}) > 1:

        present = {(a["vendor"], a["device"]) for a in _windows_adapters_cim()}
        now = [a for a in found if (a["vendor"], a["device"]) in present]
        if now:
            return now
    return found or _windows_adapters_cim()

def _windows_vendor_backend(adapters: list[dict] | None = None) -> str | None:
    adapters = windows_display_adapters() if adapters is None else adapters
    if any(a.get("vendor") == "10de" for a in adapters):
        return "cuda"
    if windows_amd_cards(adapters):
        return "hip"
    return None

_SMI_CACHE: dict = {}
SMI_CACHE_SECONDS = 30.0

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

