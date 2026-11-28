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

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

_HASHED_OK: set = set()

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

