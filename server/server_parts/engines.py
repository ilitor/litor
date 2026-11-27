from __future__ import annotations

import json
import os
import platform
import re
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import unicodedata
from pathlib import Path
from typing import Iterator, Protocol
from litor_ctl import engine_component
from litor_ctl import reader_room
from litor_ctl import gpu_roles

from server.server_parts.base import ENGINE_SILENCE_S

class EngineDied(RuntimeError):
    restarts = True

class EngineClosing(EngineDied):
    restarts = False

def died_note(e: Exception) -> str:
    return f"{e}; the next request restarts it" if getattr(e, "restarts", True) else str(e)

class EngineStarting(RuntimeError):
    pass

class ClientGone(Exception):
    pass

class ServerStopping(RuntimeError):
    pass

class ModelBusy(RuntimeError):
    pass

class QueueWaitExpired(RuntimeError):
    pass

class QueueCancelled(RuntimeError):
    pass

class EngineSilent(EngineDied):
    pass

class EngineNonFinite(ValueError):
    pass

class EngineStuck(RuntimeError):
    pass

HOOK_REASON_MAX = 300

def hook_text(output) -> str:
    if not isinstance(output, bytes):
        return output or ""
    try:
        return output.decode("utf-8")
    except UnicodeDecodeError:
        import locale
        return output.decode(locale.getpreferredencoding(False) or "utf-8", "replace")

def hook_echo(output, stream=None) -> None:
    if not output:
        return
    lines = hook_text(output).splitlines()
    if lines:
        print("\n".join(lines), file=stream or sys.stdout, flush=True)

class GpuBusy(RuntimeError):

    def __init__(self, message="", retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after

ENGINE_REQUEST = re.compile(

    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)")

_echoing: set[str] = set()

DRAFT_HEAD_FAIL = "the draft head does not fit"

def start_log_text(log: str | None, offset: int, limit: int = 1 << 20) -> str:
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, offset))
            return f.read(limit).decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""

_WIN_CRASH = {0xC000001D: "illegal instruction (the CPU lacks an instruction the program uses)",
              0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast-fail",
              0xC0000135: "a DLL the program needs was not found", 0xC0000139: "entry point not found in a DLL",
              0xC0000142: "a DLL failed to initialize", 0xC000007B: "bad image (32-bit / 64-bit mix-up)",
              0xC00000FD: "stack overflow", 0xC0000094: "integer division by zero", 0xC0000096: "privileged instruction"}

def engine_exit_words(rc: int | None) -> str:
    if rc is None:
        return ""
    if rc < 0 and os.name != "nt":
        try:
            sig = signal.Signals(-rc)
            return f"killed by signal {-rc} ({sig.name}, {signal.strsignal(sig) or sig.name})"
        except (ValueError, AttributeError):
            return f"killed by signal {-rc}"
    code = rc & 0xFFFFFFFF
    if code in _WIN_CRASH:
        return f"exit code 0x{code:08X}: {_WIN_CRASH[code]}"
    if 0xC0000000 <= code < 0xD0000000:
        return f"exit code 0x{code:08X} (a system error status)"
    return f"exit code {rc}"

def engine_crashed(rc: int | None) -> bool:
    if rc is None:
        return False
    if rc < 0 and os.name != "nt":
        return -rc in {int(getattr(signal, n)) for n in ("SIGILL", "SIGSEGV", "SIGBUS", "SIGFPE", "SIGKILL")
                       if hasattr(signal, n)}
    return 0xC0000000 <= (rc & 0xFFFFFFFF) < 0xD0000000

def start_log_marks(log: str | None, offset: int) -> list:
    if not log:
        return []
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return []
    return [m for m in TRANSIENT_START_MARKS if m in text]

TRANSIENT_START_MARKS = ("hsa_exception", "HSA_STATUS_ERROR", "hsaKmt")

def experts_loading_words(args: list, size: str) -> str:
    if "--resident-budget-gib" in args:
        try:
            n = f"up to {float(args[args.index('--resident-budget-gib') + 1]):g} GiB"
        except (IndexError, ValueError):
            n = "a RAM budget"
        return (f"loading the most-used experts into RAM ({n}; the rest are read from the model files as needed) "
                "and locking part of them for the GPU.")
    if "--resident-experts" in args:
        return (f"loading the experts the GPU does not hold into RAM (of {size}) and locking part of them for the "
                "GPU.")
    if "--mmap-experts" in args:
        return (f"mapping the experts from the model files ({size}, --mmap-experts): they are not loaded into RAM - "
                "the OS file cache reads them as the GPU's expert cache fills and as requests need them.")
    return f"loading the experts into RAM ({size}) and locking part of them for the GPU."

def conversation_slots(engine) -> int | None:
    args = engine.spawn[1] if hasattr(engine, "spawn") else []
    if "--conversation-cache-slots" in args[:-1]:
        try:
            return int(args[args.index("--conversation-cache-slots") + 1])
        except ValueError:
            pass
    slots = (getattr(engine, "info", None) or {}).get("conversation_cache_slots")
    return slots if isinstance(slots, int) else None

def conversation_cache_view(info: dict, hist: list, totals: dict, parked: dict) -> dict:
    mib = info.get("conversation_cache_mib")
    last = hist[-1] if hist else None
    return {"enabled": isinstance(mib, int) and mib > 0, "budget_mib": mib if isinstance(mib, int) else None,
            "slots": info.get("conversation_cache_slots"), **parked,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None,
            "last_prompt": last.get("prompt_tokens") if last else None}

_BTRACE = bool(os.environ.get("LITOR_BATCH_TRACE"))

def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)

FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished",
                  "ERR verify: the GPU stopped waiting")

def visible_device_order(env: dict | None, backend: str | None) -> list[int]:
    if backend not in (None, "cuda", "hip"):
        return []
    if backend != "hip" and (env or {}).get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        return []
    name = "HIP_VISIBLE_DEVICES" if backend == "hip" else "CUDA_VISIBLE_DEVICES"
    value = (env or {}).get(name)
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,5}(?:,[0-9]{1,5}){0,15}", value):
        return []
    devices = [int(part) for part in value.split(",")]
    return devices if all(0 <= device <= 65535 for device in devices) and len(set(devices)) == len(devices) else []

def monitored_gpu(cards: list[int], env: dict | None, backend: str | None) -> int:
    if cards:
        return cards[0]
    order = visible_device_order(env, backend)
    return order[0] if order else 0

class _RequestOwned:

    def __init__(self, default=None):
        self.default = default

    def __set_name__(self, owner, name):
        self.name = name

    def _store(self, obj):
        d = obj.__dict__
        if d.get("batch"):
            return d.setdefault("_own_tl", threading.local()).__dict__
        return d.setdefault("_own_plain", {})

    def __get__(self, obj, owner=None):
        if obj is None:
            return self
        return self._store(obj).get(self.name, self.default)

    def __set__(self, obj, value):
        self._store(obj)[self.name] = value

def network_path(path: str) -> bool:
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")

def vision_log_size(log=None) -> int:
    try:
        name = getattr(log, "name", None)
        return os.path.getsize(name) if name else 0
    except (OSError, TypeError):
        return 0

def vision_log_tail(log=None, limit: int = 16384, since: int = 0) -> str:
    try:
        name = getattr(log, "name", None)
        if name:
            with open(name, "rb") as f:
                f.seek(0, 2)
                f.seek(max(since, f.tell() - limit))
                return f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    return ""

_VISION_ARCH_SIGNS = ("device kernel image is invalid", "no kernel image is available", "im2col failed",
                      "unsupported gpu architecture", "invalid device function", "unknown gpu architecture")

class VisionNoRoom(RuntimeError):

    def __init__(self, message: str, room):
        super().__init__(message)
        self.room = room

def gpu_list(cfg: dict) -> list[int]:
    roles, _ = gpu_roles.saved_roles(cfg)
    if roles is not None:
        legacy = _gpu_numbers(cfg.get("gpu"))
        return legacy if legacy else gpu_roles.engine_order(roles)
    return _gpu_numbers(cfg.get("gpu"))

def gpu_roles_active(cfg: dict) -> bool:
    return gpu_roles.saved_roles(cfg)[0] is not None

def gpu_all_off(cfg: dict) -> bool:
    roles, _ = gpu_roles.saved_roles(cfg)
    return roles is not None and not any(r != "off" for r in roles.values())

def card_roles_lines(cfg: dict) -> list[str]:
    roles, problem = gpu_roles.saved_roles(cfg)
    out = [f"[litor] {problem}"] if problem else []
    if roles is None:
        return out
    if gpu_all_off(cfg):
        if cfg.get("backend") in ("cpu", "metal") or sys.platform == "darwin":
            out.append("[litor] every graphics card is Off: " + gpu_roles.CPU_ONLY_LINE)
            return out
        raise SystemExit("[litor] every graphics card is set to Off, and this engine cannot start without one. Turn a card on "
                         "(Main or Helper) in the app or with litor launch --gpu-roles.")
    word = {"main": "Main", "helper": "Helper", "off": "Off"}
    out.append("[litor] card roles: " + ", ".join(f"{word[r]} GPU {i}" for r in ("main", "helper", "off")
                                                    for i in sorted(roles) if roles[i] == r) + " (numbers as nvidia-smi gives them)")
    return out

def engine_binary(exe: str, cfg: dict | None = None) -> str:
    p = Path(exe)
    if p.name == "litor-sycl.sh":
        rel = ((cfg or {}).get("env") or {}).get("LITOR_SYCL_BIN") or os.environ.get("LITOR_SYCL_BIN") \
            or "build-sycl-aot/litor"
        b = p.resolve().parents[2] / rel
        if b.is_file():
            return str(b)
    return exe

def layer_split_of(cfg: dict) -> bool:
    return len(gpu_list(cfg)) > 1 and "--peer-device" not in cfg["args"]

def own_path_context_warning(cfg: dict, args: list, vram_mib: float | None) -> str | None:
    try:
        from litor_ctl import own_path_fit
        fit = own_path_fit.from_model_name(cfg.get("model_name"))
        if not fit or not vram_mib or "--max-context" not in args:
            return None
        ctx = int(args[args.index("--max-context") + 1])
        return own_path_fit.warning(fit, float(vram_mib) / 1024, ctx, own_path_fit.MENU)
    except Exception:
        return None

PARALLEL_MAX = 16

SPLIT_MAX_LANES = 8

def parallel_flag_conflicts(cfg: dict) -> bool:
    args = cfg.get("args", [])
    return ("--batch" in args or "--slots" in args) and not cfg.get("split_engine_note")

_POOL_CORES_OK = re.compile(r"^[0-9]+(-[0-9]+(:[0-9]+)?)?(,[0-9]+(-[0-9]+(:[0-9]+)?)?)*$")

def pool_cores_args(cfg: dict, args: list[str]) -> list[str]:
    value = cfg.get("pool_cores")
    if value is None or value is False or value == "" or value == []:
        return []
    if "--pool-cores" in args:
        return []
    if isinstance(value, list) and value and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in value):
        text = ",".join(str(v) for v in value)
    elif isinstance(value, str):
        text = value.replace(" ", "")
    else:
        text = ""
    if not _POOL_CORES_OK.match(text):
        print(f'[litor] "pool_cores" must be logical processor numbers like "0,2,4,6" or "2-14:2", not {value!r}: ignored '
              "(the CPU workers keep their default placement)", flush=True)
        return []
    return ["--pool-cores", text]

def profile_shape(path: str) -> tuple[int, int] | None:
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            size = os.fstat(f.fileno()).st_size
    except OSError:
        return None
    if len(head) < 24 or head[:4] != b"STRP":
        return None
    _, nl, ne, _, n = struct.unpack("<5I", head[4:])
    return (nl, ne) if size >= 24 + 4 * n else None

DRAFT_COSTS_DEFAULT_PLATFORMS = ("darwin",)

def draft_costs_default(platform: str | None = None) -> bool:
    return (platform or sys.platform) in DRAFT_COSTS_DEFAULT_PLATFORMS

_engine_texts: dict = {}

def engine_has_text(exe: str, needle: bytes) -> bool | None:
    import mmap
    try:
        st = os.stat(exe)
    except (OSError, ValueError):
        return None
    key = (str(exe), st.st_size, st.st_mtime_ns, needle)
    if key not in _engine_texts:
        try:
            with open(exe, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                _engine_texts[key] = data.find(needle) >= 0
        except (OSError, ValueError):
            _engine_texts[key] = None
    return _engine_texts[key]

def draft_costs_dir() -> Path:
    explicit = os.environ.get("LITOR_DRAFT_COSTS_DIR")
    if explicit:
        return Path(explicit).expanduser()
    from litor_ctl import profiles
    return profiles.profile_dir().parent / "draft-costs"

def igpu_cards(indices: list[int], archs: dict[int, str] | None) -> set[int]:
    return {i for i in indices if archs and archs.get(i) in HIP_IGPU_ARCHS}

HIP_IGPU_ARCHS = ("gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx90c")

def parallel_slots(cfg: dict) -> int:
    args = list(cfg.get("args") or [])
    for k in ("--batch", "--slots"):
        if k in args:
            try:
                return int(args[args.index(k) + 1])
            except (IndexError, ValueError):
                return 0
    n = cfg.get("parallel")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 1 else 0

def _dir_writable(p: str) -> bool:
    try:
        with tempfile.TemporaryFile(dir=p):
            return True
    except OSError:
        return False

class ByteTokenizer:
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    ALWAYS = ()

    @property
    def max_special_len(self):
        return max(len(s) for s in self.SPECIALS)

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=()):
        return self.encode_marked(text, parse_special, plain)[0]

    def encode_marked(self, text, parse_special=False, plain=()):
        out, marks, i = [], [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    marks.append((i, len(out)))
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out, marks

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)
