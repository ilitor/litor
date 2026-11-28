from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

_FAMILY_ARCH_PREFIX = {"cuda": "sm_", "hip": "gfx"}

def hardware_for(engine_backend: str | None) -> tuple[str | None, list[str]]:
    backend, archs = detect_hardware()
    want = str(engine_backend or "").strip().lower()
    prefix = _FAMILY_ARCH_PREFIX.get(want)
    if not prefix:
        return backend, archs
    return want, [a for a in archs if str(a).lower().startswith(prefix)]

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
AUTO_MTP = {("hip", "gfx1201"): "the DFlash2 prompt stall (11 of 50 engines on 0.2.11); PE-RDNA4's fix is pending"}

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

_SUPPORTED_NAME = re.compile(r"^qwen3\.8-flash-next(-gyro-[a-z0-9._-]+|-unsloth-[a-z0-9._-]+|-(q|iq|tq)\d[a-z0-9_.]*)?$", re.IGNORECASE)

NAMED_ONLY_FAMILIES = ("coder",)
_NAMED_ONLY_NAME = re.compile(r"^qwen3\.8-flash-next-coder-[a-z0-9._-]+$", re.IGNORECASE)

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

def vram_gb(data_dir: str | Path | None = None, engine: str | os.PathLike[str] | None = None) -> float:
    return DRAFTER_GB["dflash2_selq4" if uses_selector_q4(data_dir, engine) else "dflash2"]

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

_NATIVE_TOTAL = re.compile(r"\bn_expert (\d+), total (\d+)")

def slots_of(args: list[Any], vram_mib: float | None = None) -> int | None:
    given = _flag_value(args, "--expert-cache")
    if given is not None and given.isdigit():
        return min(MAX_SLOTS, int(int(given) * EXPERT_CACHE_SLOTS_PER_N))
    if vram_mib:
        return expected_slots(vram_mib, args)
    return None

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

DRAFT_FLAGS = {"--draft": True, "--draft-model": True, "--draft-conf": True, "--draft-mtp-spec": True, "--draft-fallback": True, "--draft-cap": True,
               "--draft-rule": True, "--draft-mtp-min-p": True}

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

_ON = re.compile(r"DFlash2 drafter on\b|sfnx: DFlash2 on card 0\b")

RETRY_AFTER_S = 12 * 3600
MISS_MARK = ".tuned-feed-miss"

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
