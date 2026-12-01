from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODES = ("auto", "mtp", "dflash2", "off")
DEFAULT_MODE = "auto"
LABELS = {"auto": "Auto (recommended)", "mtp": "MTP", "dflash2": "DFlash2", "off": "Off"}
DRAFTERS = ("mtp", "dflash2", "off")

DFLASH2_BACKENDS = ("cuda", "hip", "metal", "sycl")

DRAFTER_MIB = {"dflash2": 890, "dflash2_selq4": 715, "mtp": 1082, "off": 0}
DRAFTER_GB = {name: int(mib / 10 + 0.5) / 100 for name, mib in DRAFTER_MIB.items()}

ARCH_CLASS = (
    (re.compile(r"^gfx1151$"), "strix_halo"),
    (re.compile(r"^gfx120[01]$"), "rdna4"),
    (re.compile(r"^sm_12\d$"), "blackwell"),
    (re.compile(r"^sm_86$"), "ampere"),
)

def card_class(archs: Any) -> str:
    for arch in ([archs] if isinstance(archs, str) else list(archs or [])):
        for pattern, name in ARCH_CLASS:
            if pattern.match(str(arch).strip().lower()):
                return name
    return "other"

EXPLAIN_NUMBERS = ("MTP is the default. DFlash2 is another way to guess the next words ahead, for Qwen3.8-Flash-Next only. On an RTX PRO 5000 it was 7.8% faster than MTP "
                   "on 19 short prompts and 1.1% faster on long thinking, and faster on 21 of 23 prompts. On the short prompts the answers were identical.")
EXPLAIN_LIMITS = "It downloads about 1.2 GB once, works with one graphics card and one request at a time, and uses MTP otherwise."

LINE_TESTED = "On graphics cards like yours, DFlash2 was faster than MTP on some kinds of text and slower on others in our tests."
LINE_SLOWER = "On graphics cards like yours, DFlash2 was slower than MTP in our tests."
LINE_UNTESTED = "DFlash2 has not been tested on your graphics card yet."
LINE_AUTO_MTP = "DFlash2 is off by default on this graphics card for now; choose it in Drafting to use it."
LINE_METAL = "On your Mac, DFlash2 was faster than MTP on this model in our tests."

@dataclass(frozen=True)
class Support:
    can_run: bool
    level: str
    line: str

_TESTED = {("cuda", "sm_120"), ("cuda", "sm_121"), ("hip", "gfx1151"), ("hip", "gfx1201"), ("sycl", "arc_a")}
_SLOWER = {("cuda", "sm_86")}

_HARDWARE: list = []
_HARDWARE_MISS: list = []
HARDWARE_MISS_S = 5.0

_ARC_NAME = re.compile(r"\bArc\b(?:\(TM\))?\s*(Pro\s+)?([AB])\s?(\d{2,3})(?!\d)", re.I)

def sycl_arch_of_name(name: str) -> str:
    m = _ARC_NAME.search(str(name or ""))
    if not m:
        return "intel_igpu"
    pro, letter, number = bool(m.group(1)), m.group(2).upper(), int(m.group(3))
    if letter == "B":
        return "arc_b"
    return "arc_a" if not pro and number >= 300 else "arc_a_pro"

def sycl_arch_of_pci(driver: str, devid: str) -> str:
    try:
        n = int(str(devid).lower().replace("0x", ""), 16)
    except ValueError:
        return "intel_igpu"
    if driver == "xe" and 0xE200 <= n <= 0xE2FF:
        return "arc_b"
    if driver == "i915" and 0x5690 <= n <= 0x56AF:
        return "arc_a"
    if driver == "i915" and 0x56B0 <= n <= 0x56BF:
        return "arc_a_pro"
    return "intel_igpu"

def sycl_archs_present() -> list[str]:
    from litor_ctl import engine_component, intel_spec
    found: list[str] = []
    if os.name == "nt":
        for adapter in engine_component.windows_display_adapters():
            if str(adapter.get("vendor", "")).lower() == "8086":
                found.append(sycl_arch_of_name(adapter.get("name", "")))
    else:
        for card in intel_spec.sysfs_cards():
            found.append(sycl_arch_of_pci(card.get("driver", ""), card.get("devid", "")))
    return found

def detect_hardware() -> tuple[str | None, list[str]]:
    if _HARDWARE:
        return _HARDWARE[0]
    if _HARDWARE_MISS and time.monotonic() - _HARDWARE_MISS[0] < HARDWARE_MISS_S:
        return None, []
    backend: str | None = None
    archs: list[str] = []
    try:
        from litor_ctl import engine_component
        backend = engine_component.detect_backend()[0]
        archs = list(engine_component.cuda_archs_present()) + list(engine_component.hip_archs_present())
        if backend == "sycl" and not archs:
            archs = sycl_archs_present()
    except Exception:
        pass
    if backend is not None:
        _HARDWARE.append((backend, archs))
        _HARDWARE_MISS.clear()
    else:
        _HARDWARE_MISS[:] = [time.monotonic()]
    return backend, archs

_FAMILY_ARCH_PREFIX = {"cuda": "sm_", "hip": "gfx"}

def hardware_for(engine_backend: str | None) -> tuple[str | None, list[str]]:
    backend, archs = detect_hardware()
    want = str(engine_backend or "").strip().lower()
    prefix = _FAMILY_ARCH_PREFIX.get(want)
    if not prefix:
        return backend, archs
    return want, [a for a in archs if str(a).lower().startswith(prefix)]

def hardware_support(backend: str | None, archs: Any = None, model_name: str | None = None) -> Support:
    make = str(backend or "").strip().lower()
    if make not in DFLASH2_BACKENDS:
        return Support(False, "none", "")
    first = ([archs] if isinstance(archs, str) else list(archs or []))
    arch = str(first[0]).strip().lower() if first else ""
    if (make, arch) in AUTO_MTP:
        return Support(True, "tested", LINE_AUTO_MTP)
    if make == "metal":
        entry = default_for(make, model_name)
        if entry is not None and entry.drafter == "dflash2":
            return Support(True, "tested", LINE_METAL)
    if (make, arch) in _TESTED:
        return Support(True, "tested", LINE_TESTED)
    if (make, arch) in _SLOWER and any(k[0] == make and k[1] == set_of(model_name) and v.drafter == "dflash2" for k, v in CLASS_DEFAULTS.items()):
        return Support(True, "tested", LINE_TESTED)
    if (make, arch) in _SLOWER:
        return Support(True, "slower", LINE_SLOWER)
    return Support(True, "untested", LINE_UNTESTED)

REPO = "incoai/Qwen3.8-Flash-Next-DFlash2"
REVISION = "a22a1744e85c17364dcc54a6a420af7135d4c7f6"
LICENSE = "Apache-2.0"
BASE_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"

HF_DEFAULT = "https://huggingface.co"

def base_url(endpoint: str | None = None) -> str:
    base = (endpoint if endpoint is not None else (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or HF_DEFAULT)
    return f"{base}/{REPO}/resolve/{REVISION}/"
FILES = (
    ("config.json", 1236, "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9"),
    ("model.safetensors", 1206140008, "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f"),
)
DOWNLOAD_GB = 1.2
PACK_GB = 0.52
PACK_NAME = "qwen3.8-flash-next-dflash2.q4_0.pack"
PACK_BYTES = 522458112
PACK_SHA256 = "cda40d62d0eb8f37ed6e272142641a1d2f0de4a32f9e14d0416e7a71534849f1"

CONVERTED_NAME = "qwen3.8-flash-next-dflash2.q4_0-selq4.pack"
CONVERTED_BYTES = 339694592
CONVERTED_SHA256 = "4a42b98220ea7880664002c8edda1563aecbae754b762a2e2f31b2b91ee93ecd"
_MARK_SELQ4 = b"selector codebooks: Q4_0 rows"

TUNED_NAME = "qwen3.8-flash-next-dflash2.litor1.q4_0-selq4.pack"
TUNED_BYTES = 339694592
TUNED_SHA256 = "4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c"
TUNED_GB = 0.34

TUNED_BF16_NAME = "qwen3.8-flash-next-dflash2.litor1.q4_0-bf16sel.pack"
TUNED_BF16_BYTES = 522458112
TUNED_BF16_SHA256 = "34ca17fee701ff088b6069acc35a26661d237953f5d114be0a3f7dae3ec5cda9"
TUNED_BF16_GB = 0.52

TUNED_FEED_MEMBER = "drafters"
TUNED_BACKEND = "metal"
TUNED_URL_ENV = "LITOR_DFLASH2_TUNED_URL"
TUNED_LICENCE_FOLDER = "data/dflash2-tuned"
TUNED_BASE = "incoai/Qwen3.8-Flash-Next-DFlash2 revision a22a1744e85c17364dcc54a6a420af7135d4c7f6"
LEGACY_PACK_NAME = "qwen3.8-flash-next-dflash2.q8.pack"
VRAM_GB = DRAFTER_GB["dflash2"]
FOLDER = "dflash2"
SPEC_WINDOW = 6
WIDE_WINDOW = 8
MTP_WINDOW = 4
DRAFT_CONF = 0.35

CONF_STEPS = ((12000, 0.35), (7500, 0.5), (3000, 0.7), (0, 0.8))
EXPERT_CACHE_SLOTS_PER_N = 1.3
MAX_SLOTS = 24576

BACKEND_CONF = {"sycl": 0.6, "metal": 0.5}

BIG_CARD_BYTES = 48_000_000_000

@dataclass(frozen=True)
class TunedPack:
    key: str
    name: str
    size: int
    sha256: str
    gb: float
    selector_q4: bool

def tuned_pack(variant: str | None = None) -> TunedPack:
    if variant == "bf16sel":
        return TunedPack("bf16sel", TUNED_BF16_NAME, TUNED_BF16_BYTES, TUNED_BF16_SHA256, TUNED_BF16_GB, False)
    return TunedPack("selq4", TUNED_NAME, TUNED_BYTES, TUNED_SHA256, TUNED_GB, True)

@dataclass(frozen=True)
class SetDefault:
    drafter: str
    tuned: bool = False
    tuned_conf: float | None = None
    where: str = ""
    pack: str = "selq4"
    big_blackwell_conf: float | None = None

SET_DEFAULTS = {
    ("metal", "unsloth-ud-q4_k_xl"): SetDefault("dflash2", True, 0.7),
    ("metal", "unsloth-ud-iq4_xs-v31"): SetDefault("dflash2", True, 0.7),
    ("metal", "iq3_s"): SetDefault("mtp"),
    ("cuda", "iq3_s"): SetDefault("dflash2", True, None, "resident", big_blackwell_conf=0.55),
    ("cuda", "unsloth-ud-iq4_xs-v31"): SetDefault("dflash2", True, None, "resident"),
    ("hip", "iq3_s"): SetDefault("dflash2", True, None, "gfx1151"),
    ("hip", "unsloth-ud-q4_k_xl"): SetDefault("dflash2", True, None, "gfx1151"),
    ("hip", "unsloth-ud-iq4_xs"): SetDefault("dflash2", True, None, "gfx1151"),
    ("hip", "unsloth-ud-iq4_xs-v31"): SetDefault("dflash2", True, None, "gfx1151"),
    ("sycl", "iq3_xxs"): SetDefault("dflash2", True, None, "arc_a", "bf16sel"),
}

CLASS_DEFAULTS = {
    ("cuda", "iq3_s", "streaming"): SetDefault("mtp", where="streaming"),
    ("cuda", "unsloth-ud-iq4_xs-v31", "streaming"): SetDefault("dflash2", True, None, "streaming"),
}
MODEL_PREFIX = "qwen3.8-flash-next-"

AUTO_MTP = {("hip", "gfx1201"): "the DFlash2 prompt stall (11 of 50 engines on 0.2.11); PE-RDNA4's fix is pending"}

def set_of(model_name: str | None) -> str:
    name = str(model_name or "").strip().lower()
    return name[len(MODEL_PREFIX):] if name.startswith(MODEL_PREFIX) else name

def default_for(backend: str | None, model_name: str | None) -> SetDefault | None:
    return SET_DEFAULTS.get((str(backend or "").strip().lower(), set_of(model_name)))

def tuned_entry(backend: str | None, model_name: str | None) -> SetDefault | None:
    entry = default_for(backend, model_name)
    return entry if entry is not None and entry.drafter == "dflash2" and entry.tuned else None

def tuned_variant(backend: str | None, model_name: str | None) -> str | None:
    entry = tuned_entry(backend, model_name)
    return entry.pack if entry is not None else None

def tuned_conf_for(backend: str | None, model_name: str | None) -> float | None:
    entry = tuned_entry(backend, model_name)
    return entry.tuned_conf if entry is not None else None

def first_arch(archs: Any) -> str:
    first = [archs] if isinstance(archs, str) else list(archs or [])
    return str(first[0]).strip().lower() if first else ""

def streaming_class(backend: str | None, archs: Any = None, *, args: list[Any] | None = None, vram_mib: float | None = None) -> bool:
    if str(backend or "").strip().lower() != "cuda" or first_arch(archs) == "sm_121":
        return False
    slots = slots_of(list(args or []), vram_mib)
    return slots is not None and slots < CONF_STEPS[-2][0]

def class_entry(backend: str | None, model_name: str | None, archs: Any = None, *, args: list[Any] | None = None, vram_mib: float | None = None) -> SetDefault | None:
    key = (str(backend or "").strip().lower(), set_of(model_name), "streaming")
    entry = CLASS_DEFAULTS.get(key)
    if entry is not None and streaming_class(backend, archs, args=args, vram_mib=vram_mib):
        return entry
    return None

def auto_mtp_only(backend: str | None, archs: Any = None) -> bool:
    return (str(backend or "").strip().lower(), first_arch(archs)) in AUTO_MTP

def tuned_applies(backend: str | None, model_name: str | None, archs: Any = None, *, args: list[Any] | None = None, vram_mib: float | None = None) -> bool:
    klass = class_entry(backend, model_name, archs, args=args, vram_mib=vram_mib)
    if klass is not None:
        return klass.drafter == "dflash2" and klass.tuned
    entry = tuned_entry(backend, model_name)
    if entry is None:
        return False
    if entry.where == "":
        return True
    arch = first_arch(archs)
    if entry.where == "gfx1151":
        return arch == "gfx1151"
    if entry.where == "arc_a":
        return arch == "arc_a"
    if entry.where == "resident":
        if arch == "sm_121":
            return True
        slots = slots_of(list(args or []), vram_mib)
        return slots is not None and slots >= CONF_STEPS[0][0]
    return False

SLOT_MIB = 1.95
SLOT_BASE_MIB = 3800

SLOT_RESERVE_MIB = 700
DEFAULT_CONTEXT = 131072

SUPPORTED_FAMILIES = ("qwen", "gyro", "unsloth")

_SUPPORTED_NAME = re.compile(r"^qwen3\.8-flash-next(-gyro-[a-z0-9._-]+|-unsloth-[a-z0-9._-]+|-(q|iq|tq)\d[a-z0-9_.]*)?$", re.IGNORECASE)

NAMED_ONLY_FAMILIES = ("coder",)
_NAMED_ONLY_NAME = re.compile(r"^qwen3\.8-flash-next-coder-[a-z0-9._-]+$", re.IGNORECASE)

def supported_model(model_name: str | None = None, family: str | None = None, *, named: bool = False) -> bool:
    if family is not None:
        return family.lower() in SUPPORTED_FAMILIES or (named and family.lower() in NAMED_ONLY_FAMILIES)
    return bool(model_name and (_SUPPORTED_NAME.match(str(model_name)) or (named and _NAMED_ONLY_NAME.match(str(model_name)))))

TARGET_ARCH = "qwen4exp"

PACK_TARGET = {"hidden": 2560, "vocab": 248320, "taps": (5, 15, 25, 35, 45)}

FILE_FITS_AS = "qwen3.8-flash-next"

_EXCLUDED_NAME = re.compile(r"coder|nvfp4|swift", re.IGNORECASE)
_GGUF_HEAD = 1 << 20
_PACK_HEAD = 1 << 16
_GGUF_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def gguf_facts(path: Any) -> dict[str, Any] | None:
    try:
        with open(path, "rb") as f:
            head = f.read(_GGUF_HEAD)
    except (OSError, TypeError, ValueError):
        return None
    if len(head) < 24 or head[:4] != b"GGUF":
        return None
    facts: dict[str, Any] = {"arch": None, "layers": None, "hidden": None, "vocab": None}
    try:
        pos = 16
        (n_kv,) = struct.unpack_from("<Q", head, pos)
        pos += 8
        for _ in range(min(n_kv, 4096)):
            (klen,) = struct.unpack_from("<Q", head, pos)
            pos += 8
            key = head[pos:pos + klen].decode("utf-8", "replace")
            pos += klen
            (vtype,) = struct.unpack_from("<I", head, pos)
            pos += 4
            if vtype == 8:
                (slen,) = struct.unpack_from("<Q", head, pos)
                pos += 8
                if key == "general.architecture":
                    facts["arch"] = head[pos:pos + slen].decode("utf-8", "replace")
                pos += slen
            elif vtype in (4, 5) and (key.endswith(".block_count") or key.endswith(".embedding_length")):
                (value,) = struct.unpack_from("<I" if vtype == 4 else "<i", head, pos)
                facts["layers" if key.endswith(".block_count") else "hidden"] = value
                pos += 4
            elif vtype in _GGUF_SCALAR:
                pos += _GGUF_SCALAR[vtype]
            elif vtype == 9:
                etype, count = struct.unpack_from("<IQ", head, pos)
                pos += 12
                if key == "tokenizer.ggml.tokens":
                    facts["vocab"] = count
                    break
                if etype in _GGUF_SCALAR:
                    pos += count * _GGUF_SCALAR[etype]
                else:
                    break
            else:
                break
            if pos > len(head):
                break
    except (struct.error, ValueError, OverflowError, MemoryError):
        return None
    return facts if facts["arch"] else None

_SET_NAME_PREFIX = {"qwen": "qwen3.8-flash-next", "unsloth": "qwen3.8-flash-next-unsloth", "gyro": "qwen3.8-flash-next-gyro"}
_known_names: dict[tuple[str, int, int], str | None] = {}

def known_name_of_file(args: list[Any]) -> str | None:
    path = _flag_value(args, "--native")
    if not path:
        return None
    try:
        stat = Path(path).stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in _known_names:
            from litor_ctl import models
            found = models.known_set_by_header(path)
            prefix = _SET_NAME_PREFIX.get(found.split("/", 1)[0]) if found else None
            name = f"{prefix}-{found.split('/', 1)[1].lower()}" if prefix and found else None
            _known_names[key] = name if name and supported_model(name) else None
        return _known_names[key]
    except Exception:
        return None

def pack_target(data_dir: str | Path | None = None) -> dict[str, Any]:
    want = dict(PACK_TARGET)
    if data_dir:
        base = Path(data_dir) / FOLDER
        for name in (TUNED_NAME, TUNED_BF16_NAME, CONVERTED_NAME, PACK_NAME):
            try:
                with open(base / name, "rb") as f:
                    head = f.read(_PACK_HEAD)
            except OSError:
                continue
            if len(head) < 12 or head[:4] != b"DF2P":
                continue
            (n,) = struct.unpack_from("<I", head, 8)
            for ln in head[12:12 + n].decode("utf-8", "replace").splitlines():
                parts = ln.split()
                if len(parts) >= 3 and parts[0] == "cfg":
                    try:
                        if parts[1] in ("hidden", "vocab"):
                            want[parts[1]] = int(parts[2])
                        elif parts[1] == "taps":
                            want["taps"] = tuple(int(x) for x in parts[2].split(","))
                    except ValueError:
                        pass
            break
    return want

def file_fit(args: list[Any], data_dir: str | Path | None = None) -> str:
    path = _flag_value(args, "--native")
    facts = gguf_facts(path) if path else None
    if not facts:
        return "unknown"
    if facts["arch"] != TARGET_ARCH:
        return "other"
    want = pack_target(data_dir)
    if facts["hidden"] == want["hidden"] and (facts["layers"] or 0) > max(want["taps"]) and facts["vocab"] in (None, want["vocab"]):
        return "fits"
    return "family"

def _here(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > (1 << 20)
    except OSError:
        return False

def target_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / FOLDER / PACK_NAME

def converted_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / FOLDER / CONVERTED_NAME

def tuned_path(data_dir: str | Path, variant: str | None = None) -> Path:
    return Path(data_dir) / FOLDER / tuned_pack(variant).name

def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()

def converted_ok(data_dir: str | Path | None, *, size: int | None = None, sha256: str | None = None, name: str | None = None) -> bool:
    if not data_dir:
        return False
    want_size = CONVERTED_BYTES if size is None else size
    want_sha = CONVERTED_SHA256 if sha256 is None else sha256
    path = Path(data_dir) / FOLDER / (name or CONVERTED_NAME)
    try:
        stat = path.stat()
        if not path.is_file() or stat.st_size != want_size:
            return False
        marker = path.with_name(path.name + ".ok")
        try:
            known = json.loads(marker.read_text(encoding="utf-8"))
            if known.get("size") == stat.st_size and known.get("mtime_ns") == stat.st_mtime_ns and known.get("sha256") == want_sha:
                return True
        except (OSError, ValueError):
            pass
        if sha256_of(path) != want_sha:
            return False
        try:
            marker.write_text(json.dumps({"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": want_sha}), encoding="utf-8")
        except OSError:
            pass
        return True
    except OSError:
        return False

def tuned_ok(data_dir: str | Path | None, variant: str | None = None) -> bool:
    pin = tuned_pack(variant)
    return converted_ok(data_dir, size=pin.size, sha256=pin.sha256, name=pin.name)

def uses_tuned(backend: str | None, model_name: str | None) -> bool:
    return tuned_entry(backend, model_name) is not None

_selq4: dict[tuple[str, int, int], bool] = {}

def engine_reads_selector_q4(exe: str | os.PathLike[str] | None) -> bool:
    if not exe:
        return False
    try:
        path = Path(exe)
        stat = path.stat()
    except (OSError, ValueError):
        return False
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _selq4:
        try:
            with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                _selq4[key] = data.find(_MARK_SELQ4) >= 0
        except (OSError, ValueError):
            _selq4[key] = False
    return _selq4[key]

def uses_selector_q4(data_dir: str | Path | None, engine: str | os.PathLike[str] | None = None) -> bool:
    if not engine or not engine_reads_selector_q4(engine):
        return False
    if data_dir and not _here(Path(data_dir) / FOLDER / PACK_NAME) and _here(Path(data_dir) / FOLDER / LEGACY_PACK_NAME):
        return False
    return True

def engine_has_selector_q4() -> bool:
    return engine_reads_selector_q4(installed_engine_exe())

def vram_gb(data_dir: str | Path | None = None, engine: str | os.PathLike[str] | None = None) -> float:
    return DRAFTER_GB["dflash2_selq4" if uses_selector_q4(data_dir, engine) else "dflash2"]

def installed_engine_exe(backend: str | None = None) -> Path | None:
    try:
        from litor_ctl import engine_component as ec
        found, _ = ec.scan(None)
        backend = (backend or detect_hardware()[0] or "").lower()
        best = [c for c in found if not backend or str(c.backend).split(":")[0].lower() == backend] or list(found)
        best.sort(key=lambda c: ec._version_key(c.version), reverse=True)
        return best[0].exe if best and best[0].exe.is_file() else None
    except Exception:
        return None

def pack_path(data_dir: str | Path, engine: str | os.PathLike[str] | None = None, *, model_name: str | None = None, backend: str | None = None, tuned: bool | None = None) -> Path:
    if tuned is None:
        tuned = uses_tuned(backend, model_name)
    variant = tuned_variant(backend, model_name) or "selq4"
    if tuned and variant == "bf16sel" and tuned_ok(data_dir, variant):
        return tuned_path(data_dir, variant)
    if engine is not None and tuned and variant == "selq4" and tuned_ok(data_dir) and engine_reads_selector_q4(engine):
        return tuned_path(data_dir)
    if engine is not None and converted_ok(data_dir) and engine_reads_selector_q4(engine):
        return converted_path(data_dir)
    for name in (PACK_NAME, LEGACY_PACK_NAME):
        if _here(Path(data_dir) / FOLDER / name):
            return Path(data_dir) / FOLDER / name

    if engine is None and converted_ok(data_dir) and engine_has_selector_q4():
        return converted_path(data_dir)
    return target_path(data_dir)

def pack_ready(data_dir: str | Path | None) -> bool:
    try:
        return bool(data_dir) and _here(pack_path(data_dir))
    except OSError:
        return False

IGPU_ARCHS = ("gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx90c")

def card_vram_mib(cfg: dict[str, Any], backend: str | None, archs: Any = None) -> float | None:
    try:
        arch = first_arch(archs)
        if arch == "sm_121" or arch in IGPU_ARCHS:
            return None
        from litor_ctl import gpu_roles
        roles, _ = gpu_roles.saved_roles(cfg)
        raw = cfg.get("gpu")
        numbers = [int(str(x).strip()) for x in (raw if isinstance(raw, (list, tuple)) else str(raw).split(",")) if raw not in (None, "") and str(x).strip() != ""]
        indices = numbers if (roles is None or numbers) else list(gpu_roles.engine_order(roles))
        if len(indices) > 1:
            return None
        from server.telemetry import gpu_reader
        reader = gpu_reader((indices or [0])[0], amd=(backend == "hip"))
        if not reader.ok():
            return None
        from server import telemetry as _tm
        if isinstance(reader, _tm._Metal):
            total = _tm.metal_working_set()
            return float(int(total) >> 20) if total else None
        total = reader.read().get("mem_total")
        return float(int(total) >> 20) if total else None
    except Exception:
        return None

def drafter_ready(data_dir: str | Path | None, model_name: str | None = None, backend: str | None = None) -> bool:
    try:
        return pack_ready(data_dir) or (bool(data_dir) and uses_tuned(backend, model_name) and tuned_ok(data_dir, tuned_variant(backend, model_name)))
    except OSError:
        return False

@dataclass
class Decision:
    asked: str
    drafter: str
    note: str = ""
    flags: tuple[str, ...] = ()
    vocab: str = ""

def normalize(value: Any) -> str:
    text = str(value if value is not None else DEFAULT_MODE).strip().lower()
    return text if text in MODES else DEFAULT_MODE

ENGINE_SERVES_DFLASH2 = True

DIDNT_FIT = "DFlash2 didn't fit"
NOT_HERE = "DFlash2 isn't available in this mode"
NOT_SUPPORTED = "DFlash2 is for Qwen3.8-Flash-Next only"
NOT_DOWNLOADED = "the DFlash2 drafter isn't downloaded yet"
NOT_THIS_CARD = "DFlash2 isn't available on this graphics card"
NO_MTP = "the MTP drafter isn't downloaded yet"
NONE_HERE = "no drafter is downloaded yet"
FETCH_HINT = "Run litor drafting fetch to get the DFlash2 drafter now."
DIDNT_START = "DFlash2 didn't start"
NOT_SERVED = NOT_HERE
SHORT_OF_VRAM = "the cards were short of memory"

NONE_IN_SLOTS = "none in parallel slots (one token per request and step); a single request still drafts"
REASONS = (DIDNT_FIT, NOT_HERE, NOT_SUPPORTED, NOT_DOWNLOADED, NOT_THIS_CARD, NO_MTP, NONE_HERE, DIDNT_START, SHORT_OF_VRAM, NONE_IN_SLOTS)

SLOT_DRAFTS_LINE = "Drafting: DFlash2, one guess window per request slot (spare rows only)"

def line(drafter: str, reason: str = "") -> str:
    if reason == NONE_IN_SLOTS:
        return f"Drafting: {NONE_IN_SLOTS}"
    word = {"mtp": "MTP", "dflash2": "DFlash2", "off": "off"}.get(drafter, drafter)
    return f"Drafting: {word} ({reason})" if reason else f"Drafting: {word}"

def merged_args(cfg: dict[str, Any]) -> list[str]:
    args = [str(a) for a in cfg.get("args") or []]
    if cfg.get("user_args"):
        from litor_ctl import user_args
        args = user_args.merge(args, cfg["user_args"])
    return args

def slots_draft_nothing(args: list[Any], slots: int | float | None = 0) -> bool:
    items = [str(a) for a in args or []]
    if request_count(items, slots) < 2 or "--batch-mtp" in items or "--pipeline-windows" in items:
        return False
    return os.environ.get("LITOR_BATCH_MTP", "0") in ("", "0")

def batch_mtp_dropped(args: list[Any], slots: int | float | None = 0, stages: int = 1) -> bool:
    items = [str(a) for a in args or []]
    if "--batch-mtp" not in items and os.environ.get("LITOR_BATCH_MTP", "0") in ("", "0"):
        return False
    n = request_count(items, slots)
    if stages < 2 or n < 2 or "--pipeline-windows" in items:
        return False
    if os.environ.get("LITOR_PIPED_MTP", "") not in ("", "0"):
        return False
    given = _flag_value(items, "--batch-groups")
    if given is not None:
        return given.strip().lower() != "1"
    if max([d for d in range(2, min(stages, n) + 1) if n % d == 0] or [1]) < 2:
        return False
    if os.environ.get("LITOR_BATCH_MTP_SERIAL", "0") not in ("", "0") or _flag_value(items, "--adapt-async") == "1":
        return False
    return True

def slot_drafts_run(args: list[Any], slots: int | float | None = 0, split: bool = False) -> bool:
    items = [str(a) for a in args or []]
    if split or request_count(items, slots) < 2 or "--layer-split" in items or "--pipeline-windows" in items:
        return False
    return os.environ.get("LITOR_BATCH_DF2", "") != "0"

def mtp_line(reason: str) -> str:
    return line("mtp", reason)

FORM_FILE = "vocab-file"
FORM_DIR = "mtp-dir"
FORM_NONE = "unsupported"

_MARK_FILE = b"--mtp-draft-vocab FILE (or --mtp DIR"
_MARK_DIR = b"--spec 2 or more and --mtp DIR (for DIR/draft_vocab.bin)"
_MARK_FALLBACK = b"--draft-fallback"
_forms: dict[tuple[str, int, int], str | None] = {}

def engine_form(exe: str | os.PathLike[str] | None) -> str | None:
    if not exe:
        return None
    try:
        path = Path(exe)
        stat = path.stat()
    except (OSError, ValueError):
        return None
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _forms:
        _forms[key] = _read_form(path)
    return _forms[key]

def _read_form(path: Path) -> str | None:
    try:
        with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if data.find(_MARK_FILE) >= 0:
                return FORM_FILE
            if data.find(_MARK_DIR) >= 0:
                return FORM_DIR
            return None if data.find(_MARK_FALLBACK) >= 0 else FORM_NONE
    except (OSError, ValueError):
        return None

def engine_flags(pack: str | Path, vocab: str | Path | None = None, form: str | None = None) -> tuple[str, ...]:
    where: tuple[str, ...] = ()
    if vocab:
        where = ("--mtp", str(Path(vocab).parent)) if form == FORM_DIR else ("--mtp-draft-vocab", str(vocab))
    return ("--draft", "dflash2", "--draft-model", str(pack), "--draft-fallback", "none", *where, "--spec", str(SPEC_WINDOW), "--draft-conf", f"{DRAFT_CONF:g}")

def big_blackwell(backend: str | None, archs: Any = None, vram_mib: float | None = None, slots: int | float | None = None) -> bool:
    if str(backend or "").strip().lower() != "cuda" or first_arch(archs) != "sm_120" or not vram_mib or slots is None:
        return False
    return vram_mib * 1048576 >= BIG_CARD_BYTES and slots >= CONF_STEPS[0][0]

def big_blackwell_conf_for(backend: str | None, model_name: str | None, archs: Any = None, vram_mib: float | None = None, slots: int | float | None = None) -> float | None:
    entry = tuned_entry(backend, model_name)
    return entry.big_blackwell_conf if entry is not None and big_blackwell(backend, archs, vram_mib, slots) else None

def window_for(backend: str | None, archs: Any = None, vram_mib: float | None = None, slots: int | float | None = None) -> int:
    if str(backend or "").strip().lower() == "hip" and first_arch(archs) == "gfx1151":
        return WIDE_WINDOW
    return WIDE_WINDOW if big_blackwell(backend, archs, vram_mib, slots) else SPEC_WINDOW

def conf_for(backend: str | None, slots: int | float | None) -> float:
    own = BACKEND_CONF.get(str(backend or "").strip().lower())
    return own if own is not None else conf_for_slots(slots)

def conf_for_slots(slots: int | float | None) -> float:
    if slots is None:
        return DRAFT_CONF
    for at_least, conf in CONF_STEPS:
        if slots >= at_least:
            return conf
    return CONF_STEPS[-1][1]

def expected_slots(vram_mib: float, args: list[Any]) -> int:
    from litor_ctl import vram_fit
    ctx = _flag_value(args, "--max-context")
    ctx = int(ctx) if ctx and ctx.isdigit() else DEFAULT_CONTEXT
    kv = _flag_value(args, "--kv") or "int8"
    reserve = _flag_value(args, "--vram-reserve-mib")
    reserve = int(reserve) if reserve and reserve.isdigit() else SLOT_RESERVE_MIB
    prefill = _flag_value(args, "--prefill")

    chunk = vram_fit.chunk_of(prefill if prefill else "auto")

    free = (float(vram_mib) - vram_fit.GAP_OTHER_MIB - SLOT_BASE_MIB - vram_fit.session_mib(ctx, kv) - vram_fit.HEAD_MIB - reserve
            - (vram_fit.PROMPT_BASE_MIB + vram_fit.PROMPT_PER_TOKEN_MIB * chunk))
    return max(0, min(MAX_SLOTS, int(free / pack_slot_mib(args))))

_NATIVE_TOTAL = re.compile(r"\bn_expert (\d+), total (\d+)")

def pack_slot_mib(args: list[Any]) -> float:
    pack = _flag_value(args, "--pack")
    try:
        lines = (Path(pack) / "native_experts.txt").read_text(encoding="utf-8", errors="replace").splitlines() if pack else []
    except OSError:
        lines = []
    head = _NATIVE_TOTAL.search(lines[0]) if lines else None
    layers = sum(1 for line in lines[1:] if line.strip() and not line.startswith("#"))
    if head is None or not layers or not int(head.group(1)):
        return SLOT_MIB
    return max(SLOT_MIB, int(head.group(2)) / (int(head.group(1)) * layers) / 2 ** 20)

def slots_of(args: list[Any], vram_mib: float | None = None) -> int | None:
    given = _flag_value(args, "--expert-cache")
    if given is not None and given.isdigit():
        return min(MAX_SLOTS, int(int(given) * EXPERT_CACHE_SLOTS_PER_N))
    if vram_mib:
        return expected_slots(vram_mib, args)
    return None

SLOT_DRAFT_REQUESTS = (2,)

def request_count(args: list[Any], slots: int | float | None = 0) -> int:
    n = int(slots) if isinstance(slots, (int, float)) and not isinstance(slots, bool) else 0
    for flag in ("--batch", "--slots", "--parallel"):
        value = _flag_value(args, flag)
        if value is not None and value.isdigit():
            n = max(n, int(value))
    return n

def slot_drafts_by_default(mode: Any, *, backend: str | None, archs: Any = None, vram_mib: float | None = None, args: list[Any] | None = None, slots: int | float | None = 0,
                           split: bool = False, drafter_here: bool = True) -> bool:
    if normalize(mode) != "auto" or split or not drafter_here:
        return False
    items = [str(a) for a in args or []]
    if any(a in items for a in ("--layer-split", "--batch-mtp", "--pipeline-windows")):
        return False
    if os.environ.get("LITOR_BATCH_MTP", "0") not in ("", "0") or os.environ.get("LITOR_BATCH_DF2", "") == "0":
        return False
    if request_count(items, slots) not in SLOT_DRAFT_REQUESTS:
        return False
    return big_blackwell(backend, archs, vram_mib, slots_of(strip_mtp_flags(strip_draft_flags(items)), vram_mib))

def blocked_by(args: list[Any], *, split: bool = False, slots: int = 0, named: bool = False, backend: str | None = None, slot_drafts: bool = False) -> bool:
    items = [str(a) for a in args or []]
    if str(backend or "").lower().split(":")[0] == "sycl":

        return bool(split or slots > 1 or any(a in items for a in ("--batch", "--slots", "--parallel", "--pipeline-windows",
                                                                     "--layer-split", "--split-device")))
    if (named or slot_drafts) and str(backend or "").lower() != "metal":
        return "--pipeline-windows" in items
    return bool(slots > 1 or any(a in items for a in ("--batch", "--slots", "--pipeline-windows", "--parallel")))

def _sycl_host_path(value: str) -> Path:
    folder = Path(value)
    if value.startswith("/work/") and not folder.exists():
        rest = value[len("/work/"):]
        checkout = Path(__file__).resolve().parents[1].parent
        roots = [Path(os.environ["LITOR_SYCL_ROOT"])] if os.environ.get("LITOR_SYCL_ROOT") else []
        roots += [checkout, checkout.parent]
        for root in roots:
            try:
                if (root / rest).exists():
                    return root / rest
            except OSError:
                continue
        return roots[0] / rest
    return folder

def mtp_ready(args: list[Any]) -> bool | None:
    items = [str(a) for a in args or []]
    if "--mtp" not in items:
        return None
    value = _flag_value(args, "--mtp")
    if value is None or value.isdigit():
        return None
    folder = _sycl_host_path(value)
    try:
        return (folder / "experts.bin").is_file() or (folder.parent / "mtp-q2_0.gguf").is_file()
    except OSError:
        return False

VOCAB_NAME = "draft_vocab.bin"

VOCAB_FILES = {"cjk": VOCAB_NAME, "en": "draft_vocab_en.bin", "cyrillic": "draft_vocab_cyrillic.bin", "fr": "draft_vocab_fr.bin", "latin": "draft_vocab_latin.bin"}

OLD_VOCAB_SHA256 = {"369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25"}

def shipped_vocab(choice: str | None = None) -> Path:
    return Path(__file__).resolve().parents[1] / "data" / VOCAB_FILES.get(choice or "cjk", VOCAB_NAME)

_CJK_LANGS = frozenset("zh ja ko yue cmn wuu hak nan gan lzh".split())
_CYRILLIC_LANGS = frozenset("ru uk be bg mk sr kk ky tg mn tt ba cv ce os sah ab av kv udm".split())
_LATIN_LANGS = frozenset(("de fr es pt it nl pl cs sk sl hr bs ro hu sv da nb nn no fi et lv lt tr vi id ms ca gl eu af sq is ga cy mt fil tl sw "
                          "lb fo gd br oc rm eo la uz az tk hsb dsb ast an co fy sc se smn nds wa ln zu xh st tn yo ig ha so mg haw mi sm to").split())
_CJK_SCRIPTS = frozenset("hans hant hani jpan kore hang hira kana bopo".split())

def script_of_language(tag: Any) -> str:
    text = str(tag or "").strip()
    if not text:
        return ""
    low = text.lower()
    if low in ("c", "posix") or low.startswith(("c.", "posix.")):
        return ""
    modifier = ""
    if "@" in low:
        low, modifier = low.split("@", 1)
    low = low.split(".", 1)[0]
    parts = [p for p in low.replace("_", "-").split("-") if p]
    if not parts:
        return ""
    lang, scripts = parts[0], parts[1:]
    if any(p in _CJK_SCRIPTS for p in scripts) or lang in _CJK_LANGS:
        return "cjk"
    if "cyrl" in scripts or modifier == "cyrillic":
        return "cyrillic"
    if "latn" in scripts or modifier == "latin":
        return "" if lang == "en" else "latin"
    if lang in _CYRILLIC_LANGS:
        return "cyrillic"
    if lang in _LATIN_LANGS:
        return "latin"
    return ""

def vocab_for_languages(ui: Any = (), region: Any = (), keyboards: Any = ()) -> tuple[str, str]:
    groups = [[(script_of_language(t), str(t)) for t in (g or ())] for g in (ui, region, keyboards)]
    seen = {s for g in groups for s, _ in g if s}
    if not seen or "cjk" in seen:
        return "cjk", ""
    for g in groups:
        for script, tag in g:
            if script:
                return script, tag.replace("_", "-").split(".", 1)[0].split("@", 1)[0].split("-", 1)[0].lower()
    return "cjk", ""

def _windows_names(call) -> list[str]:
    try:
        return [x for x in call() if x]
    except Exception:
        return []

def os_language_signals(env: Any = None, system: str | None = None) -> dict[str, list[str]]:
    from litor_ctl import sysinfo
    env = os.environ if env is None else env
    system = system or sysinfo.system()
    ui: list[str] = []
    region: list[str] = []
    keyboards: list[str] = []
    try:
        ui += [x for x in str(env.get("LANGUAGE", "")).split(":") if x]
        ui += [str(env.get(k, "")) for k in ("LC_ALL", "LC_MESSAGES", "LANG") if env.get(k)]
        region += [str(env.get(k, "")) for k in ("LC_CTYPE", "LC_TIME", "LC_NUMERIC", "LC_MONETARY") if env.get(k)]
    except Exception:
        pass
    if system == "Windows":
        ui_w, region_w, kb_w = _windows_languages()
        ui, region, keyboards = ui_w + ui, region_w + region, kb_w
    elif system == "Darwin":
        try:
            import plistlib
            with open(Path.home() / "Library" / "Preferences" / ".GlobalPreferences.plist", "rb") as fh:
                prefs = plistlib.load(fh)
            ui = [str(x) for x in prefs.get("AppleLanguages") or []] + ui
            if prefs.get("AppleLocale"):
                region = [str(prefs["AppleLocale"])] + region
        except Exception:
            pass
    return {"ui": ui, "region": region, "keyboards": keyboards}

def computer_language_signals() -> dict[str, list[str]]:
    return os_language_signals()

def _windows_languages() -> tuple[list[str], list[str], list[str]]:
    ui: list[str] = []
    region: list[str] = []
    keyboards: list[str] = []
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
    except Exception:
        return ui, region, keyboards

    def locale_name(langid: int) -> str:
        buf = ctypes.create_unicode_buffer(85)
        return buf.value if k32.LCIDToLocaleName(langid & 0xFFFF, buf, 85, 0) > 0 else ""

    try:
        count = wintypes.ULONG(0)
        size = wintypes.ULONG(0)
        if k32.GetUserPreferredUILanguages(0x8, ctypes.byref(count), None, ctypes.byref(size)) and size.value:
            raw = ctypes.create_unicode_buffer(size.value)
            if k32.GetUserPreferredUILanguages(0x8, ctypes.byref(count), raw, ctypes.byref(size)):
                ui = [x for x in ctypes.wstring_at(ctypes.addressof(raw), size.value).split("\x00") if x]
    except Exception:
        pass
    if not ui:
        try:
            ui = [x for x in (locale_name(k32.GetUserDefaultUILanguage()),) if x]
        except Exception:
            pass
    try:
        buf = ctypes.create_unicode_buffer(85)
        if k32.GetUserDefaultLocaleName(buf, 85) > 0 and buf.value:
            region = [buf.value]
    except Exception:
        pass
    try:
        u32 = ctypes.windll.user32
        u32.GetKeyboardLayoutList.restype = ctypes.c_int
        n = u32.GetKeyboardLayoutList(0, None)
        if 0 < n <= 64:
            layouts = (ctypes.c_void_p * n)()
            got = u32.GetKeyboardLayoutList(n, layouts)
            keyboards = [x for x in (locale_name(int(layouts[i] or 0) & 0xFFFF) for i in range(max(0, got))) if x]
    except Exception:
        pass
    return ui, region, keyboards

def vocab_ids_fit(path: Path, n_vocab: int | None = None) -> bool:
    import array
    try:
        data = Path(path).read_bytes()
    except OSError:
        return False
    if not data or len(data) % 4:
        return False
    ids = array.array("i")
    ids.frombytes(data)
    if sys.byteorder == "big":
        ids.byteswap()
    return min(ids) >= 0 and max(ids) < (n_vocab or PACK_TARGET["vocab"])

def auto_vocab(cfg: dict, args: list[str], current: Path | None, form: str | None, data_dir: str | Path | None = None,
               signals: dict[str, list[str]] | None = None) -> tuple[Path | None, str]:
    name = lambda p: Path(p).name if p else "none"
    saved = cfg.get("draft_vocab")
    if saved or _flag_value(args, "--mtp-draft-vocab") or _flag_value(cfg.get("user_args") or [], "--mtp-draft-vocab"):
        return current, f"draft vocabulary: {name(current)} (set by you)"
    if form not in (None, FORM_FILE) or current is None:
        return current, f"draft vocabulary: {name(current)} (the default)"
    try:
        sig = signals if signals is not None else computer_language_signals()
        choice, language = vocab_for_languages(sig.get("ui"), sig.get("region"), sig.get("keyboards"))
    except Exception:
        choice, language = "cjk", ""
    if choice != "cjk":
        picked = shipped_vocab(choice)
        if picked.is_file() and vocab_ids_fit(picked, pack_target(data_dir)["vocab"]):
            return picked, f"draft vocabulary: {picked.name} (by this computer's language: {language})"
    return current, f"draft vocabulary: {name(current)} (the default)"

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def vocab_target(data_dir: str | Path) -> Path:
    return Path(data_dir) / FOLDER / VOCAB_NAME

def refresh_vocab(data_dir: str | Path | None, choice: str = "cjk") -> Path | None:
    if not data_dir:
        return None
    target = vocab_target(data_dir)
    try:
        new = shipped_vocab(choice)
        if not new.is_file():
            return provide_vocab(data_dir)
        if target.is_file() and target.stat().st_size > 0:
            old = _sha256(target)
            shipped_hashes = OLD_VOCAB_SHA256 | {_sha256(shipped_vocab(c)) for c in VOCAB_FILES if shipped_vocab(c).is_file()}
            if old == _sha256(new) or old not in shipped_hashes:
                return target
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(new.read_bytes())
        tmp.replace(target)
        return target
    except OSError:
        return None

def provide_vocab(data_dir: str | Path | None, choice: str | None = None) -> Path | None:
    if not data_dir:
        return None
    if choice is not None:
        return refresh_vocab(data_dir, choice)
    target = vocab_target(data_dir)
    try:
        if target.is_file() and target.stat().st_size > 0:
            return target
        source = shipped_vocab()
        if not source.is_file():
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(source.read_bytes())
        tmp.replace(target)
        return target
    except OSError:
        return None

def vocab_path(args: list[Any], data_dir: str | Path | None = None) -> Path | None:
    given = _flag_value(args, "--mtp-draft-vocab")
    if given and Path(given).is_file():
        return Path(given)
    folder = _flag_value(args, "--mtp")
    if folder and not folder.isdigit() and (Path(folder) / VOCAB_NAME).is_file():
        return Path(folder) / VOCAB_NAME
    if data_dir and vocab_target(data_dir).is_file():
        return vocab_target(data_dir)
    shipped = shipped_vocab()
    return shipped if shipped.is_file() else None

def can_run_dflash2(model_name: str | None, family: str | None, backend: str | None, archs: Any = None, *, named: bool = False) -> bool:
    return bool(supported_model(model_name, family, named=named) and ENGINE_SERVES_DFLASH2 and backend is not None and hardware_support(backend, archs).can_run)

def choice_of(mode: Any, *, model_name: str | None = None, family: str | None = None, backend: str | None = None, archs: Any = None,
              args: list[Any] | None = None, vram_mib: float | None = None) -> str:
    asked = normalize(mode)
    if asked == "off":
        return "off"
    if asked == "mtp":
        return "mtp"
    entry = default_for(backend, model_name)
    if asked == "auto" and entry is not None and entry.drafter == "mtp":
        return "mtp"
    if asked == "auto" and auto_mtp_only(backend, archs):
        return "mtp"
    klass = class_entry(backend, model_name, archs, args=args, vram_mib=vram_mib)
    if asked == "auto" and klass is not None and klass.drafter == "mtp":
        return "mtp"
    return "dflash2" if can_run_dflash2(model_name, family, backend, archs, named=asked == "dflash2") else "mtp"

def decide(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
           backend: str | None = None, archs: Any = None, mtp_here: bool | None = None, blocked: bool = False, vocab_here: bool = True,
           args: list[Any] | None = None, vram_mib: float | None = None, slots_none: bool = False, pack: str | Path | None = None,
           mtp_dropped: bool = False) -> Decision:
    asked = normalize(mode)
    if asked == "off":
        return Decision(asked, "off")
    want = choice_of(asked, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib)
    have_mtp = mtp_here is not False

    runnable = can_run_dflash2(model_name, family, backend, archs, named=asked == "dflash2") and not (asked != "dflash2" and auto_mtp_only(backend, archs))

    if want == "dflash2":
        ready = _here(Path(pack)) if pack is not None else drafter_ready(data_dir, model_name, backend)
        reason = NOT_HERE if (blocked or not vocab_here) else NOT_DOWNLOADED if not ready else ""
        if reason == NOT_HERE and (slots_none or mtp_dropped):
            reason = NONE_IN_SLOTS
        if not reason:
            return Decision(asked, "dflash2", flags=engine_flags(pack if pack is not None else pack_path(data_dir)))
        return Decision(asked, "mtp", reason) if have_mtp else Decision(asked, "off", NONE_HERE)

    if have_mtp:
        why = ""
        if asked == "dflash2":
            why = NOT_SUPPORTED if not supported_model(model_name, family, named=True) else NOT_SERVED if not ENGINE_SERVES_DFLASH2 else NOT_THIS_CARD
        elif mtp_dropped:
            why = NONE_IN_SLOTS
        return Decision(asked, "mtp", why)

    if runnable and not blocked and vocab_here and (_here(Path(pack)) if pack is not None else drafter_ready(data_dir, model_name, backend)):
        return Decision(asked, "dflash2", NO_MTP, engine_flags(pack if pack is not None else pack_path(data_dir)))
    return Decision(asked, "off", NONE_HERE)

ONE_REQUEST_NOTE = "DFlash2 answers one request at a time, so Litor set this model to one request at a time."

MTP_OFFLINE_NOTE = "There is no internet connection, so the draft layer can't be downloaded now. The model starts without it."

def wants_one_request(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, backend: str | None = None,
                      archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None, **_ignored: Any) -> bool:
    return choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "dflash2"

def needs_conversion(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
                     backend: str | None = None, archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None, **_ignored: Any) -> bool:
    return (choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "dflash2" and bool(data_dir)
            and _here(Path(data_dir) / FOLDER / PACK_NAME) and not converted_ok(data_dir))

def needs_pack(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
               backend: str | None = None, archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None, **_ignored: Any) -> bool:
    return choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "dflash2" and not drafter_ready(data_dir, model_name, backend)

def needs_tuned(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, data_dir: str | Path | None = None,
                backend: str | None = None, archs: Any = None, args: list[Any] | None = None, vram_mib: float | None = None, **_ignored: Any) -> bool:
    return (choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "dflash2"
            and tuned_applies(backend, model_name, archs, args=args, vram_mib=vram_mib) and bool(data_dir) and not tuned_ok(data_dir, tuned_variant(backend, model_name)))

def needs_mtp(mode: Any, *, klass: str = "other", model_name: str | None = None, family: str | None = None, backend: str | None = None,
              archs: Any = None, mtp_here: bool | None = None, args: list[Any] | None = None, vram_mib: float | None = None, **_ignored: Any) -> bool:
    return choice_of(mode, model_name=model_name, family=family, backend=backend, archs=archs, args=args, vram_mib=vram_mib) == "mtp" and mtp_here is False

DRAFT_FLAGS = {"--draft": True, "--draft-model": True, "--draft-conf": True, "--draft-mtp-spec": True, "--draft-fallback": True, "--draft-cap": True,
               "--draft-rule": True, "--draft-mtp-min-p": True}

MTP_ONLY_FLAGS = {"--mtp": True, "--mtp-q4": True, "--mtp-hnorm": True, "--mtp-window": True, "--mtp-draft-vocab": True, "--spec-min-p": True, "--batch-mtp": False}

def _strip(args: list[Any], table: dict[str, bool]) -> list[str]:
    out: list[str] = []
    items = [str(a) for a in args]
    i = 0
    while i < len(items):
        if items[i] in table:
            i += 2 if table[items[i]] and i + 1 < len(items) and not items[i + 1].startswith("--") else 1
            continue
        out.append(items[i])
        i += 1
    return out

def strip_draft_flags(args: list[Any]) -> list[str]:
    return _strip(args, DRAFT_FLAGS)

def strip_mtp_flags(args: list[Any]) -> list[str]:
    return _strip(args, MTP_ONLY_FLAGS)

def data_dir_of(args: list[Any]) -> Path | None:
    items = [str(a) for a in args]
    for flag, up in (("--pack", 2), ("--mtp", 2)):
        if flag in items and items.index(flag) + 1 < len(items):
            path = Path(items[items.index(flag) + 1])
            if flag == "--mtp" and path.name.isdigit():
                continue
            return path.parents[up - 1] if len(path.parents) >= up else None
    return None

def _flag_value(args: list[Any], flag: str) -> str | None:
    items = [str(a) for a in args or []]
    return items[items.index(flag) + 1] if flag in items and items.index(flag) + 1 < len(items) else None

def _without_flag(args: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
            continue
        out.append(args[i])
        i += 1
    return out

def apply(cfg: dict[str, Any], *, klass: str = "other", data_dir: str | Path | None = None, family: str | None = None,
          backend: str | None = None, archs: Any = None, vram_mib: float | None = None, split: bool = False, slots: int = 0,
          engine: str | os.PathLike[str] | None = None, stages: int = 1) -> Decision:
    args = [str(a) for a in cfg.get("args") or []]
    if cfg.get("split_engine_note") and _flag_value(args, "--draft") == "dflash2":
        return Decision("dflash2", "dflash2")
    name = cfg.get("model_name")
    fit = ""
    if not supported_model(name, family):

        fit = file_fit(args, data_dir) if family is None and not _EXCLUDED_NAME.search(str(name or "")) else ""
        if fit == "fits":
            name = known_name_of_file(args) or FILE_FITS_AS
    if not supported_model(name, family, named=normalize(cfg.get("drafting")) == "dflash2"):
        asked = normalize(cfg.get("drafting"))
        if asked == "off" or cfg.get("mtp") is False:

            cfg["args"] = strip_draft_flags(args) if cfg.get("mtp") is False else strip_mtp_flags(strip_draft_flags(args))
            return Decision(asked, "off")
        if asked == "dflash2":
            cfg["args"] = strip_draft_flags(args)
            return Decision(asked, "mtp", NOT_SUPPORTED)
        if fit == "family":
            cfg["args"] = strip_draft_flags(args)
            return Decision(asked, "mtp", NOT_SUPPORTED)
        return Decision(asked, "mtp")
    mtp_here = mtp_ready(args)
    vocab = vocab_path(args, data_dir)
    form = engine_form(engine)
    if form == FORM_DIR and vocab is not None and vocab.name != VOCAB_NAME:
        vocab = None
    mode = cfg.get("drafting")
    if cfg.get("mtp") is False and normalize(mode) == "auto":
        mode = "off"
    mine = cfg.get("user_args") or []
    pinned_pack = _flag_value(mine, "--draft-model")
    slot_drafts = slot_drafts_by_default(mode, backend=backend, archs=archs, vram_mib=vram_mib, args=args, slots=slots, split=split,
                                         drafter_here=vocab is not None and form != FORM_NONE and (_here(Path(pinned_pack)) if pinned_pack is not None else drafter_ready(data_dir, name, backend)))
    decision = decide(mode, model_name=name, family=family, data_dir=data_dir, backend=backend, archs=archs,
                      mtp_here=mtp_here, blocked=blocked_by(strip_draft_flags(args), split=split, slots=slots, named=normalize(mode) == "dflash2", backend=backend, slot_drafts=slot_drafts) or form == FORM_NONE,
                      vocab_here=vocab is not None, args=strip_mtp_flags(strip_draft_flags(args)), vram_mib=vram_mib,
                      slots_none=slots_draft_nothing(args, slots), pack=pinned_pack,
                      mtp_dropped=batch_mtp_dropped(args, slots, stages))
    pack = None
    fallback_tuned = False
    if decision.drafter == "dflash2":
        qualifies = tuned_applies(backend, name, archs, args=strip_mtp_flags(strip_draft_flags(args)), vram_mib=vram_mib)
        pack = pinned_pack if pinned_pack is not None else pack_path(data_dir, engine, model_name=name, backend=backend, tuned=qualifies)
        if pinned_pack is None and not qualifies and Path(pack) != tuned_path(data_dir, tuned_variant(backend, name)) and not pack_ready(data_dir):

            other = pack_path(data_dir, engine, model_name=name, backend=backend, tuned=True)
            if Path(other) == tuned_path(data_dir, tuned_variant(backend, name)):
                pack, fallback_tuned = other, True
        if pinned_pack is None and Path(pack) != tuned_path(data_dir, tuned_variant(backend, name)) and not pack_ready(data_dir):
            decision = Decision(decision.asked, "mtp", NOT_DOWNLOADED) if mtp_here is not False else Decision(decision.asked, "off", NONE_HERE)
    if decision.drafter == "off":
        cfg["args"] = strip_mtp_flags(strip_draft_flags(args))
        cfg["mtp"] = False
    elif decision.drafter == "mtp":
        cfg["args"] = strip_draft_flags(args)
        if cfg.get("drafting") is not None and normalize(cfg.get("drafting")) != "off" and cfg.get("mtp") is False:
            cfg["mtp"] = True
    else:
        base = strip_mtp_flags(strip_draft_flags(args))
        vocab, vocab_line = auto_vocab(cfg, args, vocab, form, data_dir)
        decision.vocab = vocab_line
        flags = list(engine_flags(pack, vocab, form))
        kept_conf = _flag_value(mine, "--draft-conf")
        tuned_conf = tuned_conf_for(backend, name) if Path(pack) == tuned_path(data_dir, tuned_variant(backend, name)) and not fallback_tuned else None
        held = slots_of(base, vram_mib)
        tuned_here = Path(pack) == tuned_path(data_dir, tuned_variant(backend, name)) and not fallback_tuned
        card_conf = big_blackwell_conf_for(backend, name, archs, vram_mib, held) if tuned_here else None
        flags[flags.index("--draft-conf") + 1] = kept_conf if kept_conf is not None else f"{tuned_conf if tuned_conf is not None else card_conf if card_conf is not None else conf_for(backend, held):g}"
        flags[flags.index("--spec") + 1] = str(window_for(backend, archs, vram_mib, held))
        if _flag_value(mine, "--spec") is None:
            base = _without_flag(base, "--spec")
        else:
            i = flags.index("--spec")
            del flags[i:i + 2]
        cfg["args"] = base + flags
    return decision

_ON = re.compile(r"DFlash2 drafter on\b|sfnx: DFlash2 on card 0\b")

def fallback_note(log_text: str) -> str:
    text = str(log_text or "")
    if _ON.search(text):
        return ""
    if "--draft dflash2" not in text:
        return ""
    low = text.lower()
    if "it is for one card and the cli run" in low or "needs a native pack" in low or "it needs --mtp" in low:
        reason = NOT_HERE
    else:
        reason = DIDNT_FIT
    return mtp_line(reason)

RETRY_AFTER_S = 12 * 3600
MISS_MARK = ".tuned-feed-miss"

def recent_miss(data_dir: str | Path) -> bool:
    try:
        return time.time() - (Path(data_dir) / FOLDER / MISS_MARK).stat().st_mtime < RETRY_AFTER_S
    except OSError:
        return False

def fetch_hint(decision: Decision, *, model_name: str | None, backend: str | None, archs: Any = None, data_dir: str | Path | None, args: list[Any] | None = None,
               vram_mib: float | None = None) -> str:
    if decision.drafter != "off" or decision.note != NONE_HERE or normalize(decision.asked) not in ("auto", "dflash2") or not data_dir:
        return ""
    if not tuned_applies(backend, model_name, archs, args=args, vram_mib=vram_mib) or not recent_miss(data_dir):
        return ""
    return FETCH_HINT

def summary_line(decision: Decision, engine_note: str = "") -> str:
    if engine_note:
        return engine_note
    if decision.note:
        return line(decision.drafter, decision.note)
    return f"Drafting: {LABELS.get(decision.drafter, decision.drafter) if decision.drafter != 'mtp' else 'MTP'}"

_pending_note = ""

def remember_note(note: str) -> None:
    global _pending_note
    _pending_note = note or ""

def take_note() -> str:
    global _pending_note
    note, _pending_note = _pending_note, ""
    return note

def engine_info(args: list[Any], log_text: str = "", note: str = "") -> dict[str, str]:
    items = [str(a) for a in args]
    asked_dflash2 = any(items[i] == "--draft" and i + 1 < len(items) and items[i + 1] == "dflash2" for i in range(len(items)))
    fell_back = fallback_note(log_text) if asked_dflash2 else ""
    drafter = "mtp" if "--mtp" in items else "off"
    if asked_dflash2 and not fell_back:
        drafter = "dflash2"
    text = fell_back or (line(drafter, note) if note else "")
    return {"drafting": drafter, "drafting_note": text}
