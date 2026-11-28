from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any

SCHEMA = "litor.launch/1"

FALLBACK_CONTEXTS = (8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288)

ACCESS_KINDS = ("local", "lan", "address", "cloudflare", "tailscale")
ACCESS_WORDS = {"local": "This computer only", "lan": "My local network", "address": "One address only", "cloudflare": "Cloudflare tunnel",
                "tailscale": "Tailscale"}
TUNE_MODES = ("quick", "thorough", "skip")
VISION_MODES = ("off", "on", "gpu", "cpu")
MTP_MODES = ("on", "off")

SPLIT_MODES = ("auto", "on", "off")

DRAFTING_MODES = ("auto", "mtp", "dflash2", "off")

DRAFT_VOCAB_MODES = ("cjk", "en", "cyrillic", "fr", "latin")
KV_MODES = ("int8", "q4_0", "k8v4", "fp16")
DEFAULT_PORT = 8080

PARALLEL_BY_VRAM = ((32.0, 4), (24.0, 3), (20.0, 2), (0.0, 1))

def fit_parallel(vram_gb: float | None) -> int:
    gb = float(vram_gb or 0.0)
    for floor, n in PARALLEL_BY_VRAM:
        if gb >= floor - 0.5:
            return n
    return 1

def parse_context(text: Any) -> int:
    raw = str(text).strip().lower().replace(" ", "").replace("_", "").replace(",", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(k|m)?", raw)
    if not m:
        raise ValueError(f"'{text}' is not a context size. Use a number of tokens or a size such as 32k, 64k, 128k, 256k.")
    value = float(m.group(1)) * {"k": 1024, "m": 1024 * 1024, None: 1}[m.group(2)]
    n = int(round(value))
    if n < 1024:
        raise ValueError(f"A context of {n} tokens is too small to be useful; the smallest size offered is 8k.")
    return n

def context_label(tokens: int | None) -> str:
    if not tokens:
        return "default"
    if tokens >= 1048576 and tokens % 1048576 == 0:
        return f"{tokens // 1048576}M"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    if tokens >= 1000:
        return f"{tokens / 1000:g}K"
    return str(tokens)

def words_for(tokens: int) -> str:
    words = tokens * 0.75
    mag = 10 ** max(0, len(str(int(words))) - 2)
    return f"about {int(round(words / mag) * mag):,} words"

@dataclass
class LaunchSettings:

    name: str | None = None
    family: str | None = None
    model: str | None = None
    model_path: str | None = None
    data_dir: str | None = None
    gpus: list[int] | None = None
    gpu_roles: dict[str, str] | None = None
    context: int | None = None
    kv: str | None = None
    vision: str | None = None
    parallel: int | None = None
    drafting: str | None = None
    draft_vocab: str | None = None
    split_engine: str | None = None
    mtp: str | None = None
    tune: str = "skip"
    tune_allow_small: bool = False
    access: str = "local"
    listen: str | None = None
    port: int = DEFAULT_PORT
    api_key: str | None = None
    no_key: bool = False
    extra: dict[str, str] = field(default_factory=dict)

    tuned_preset: str | None = None
    tuned_at: str | None = None
    last_used: str | None = None
    created: str | None = None

    @property
    def is_tuned(self) -> bool:
        return bool(self.tuned_preset or self.tuned_at)

    def to_dict(self, *, with_key: bool = True) -> dict[str, Any]:
        d = {"schema": SCHEMA, **asdict(self)}
        if not with_key:
            d["api_key"] = "set" if self.api_key else None
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LaunchSettings":
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in (data or {}).items() if k in known}
        if isinstance(clean.get("extra"), dict):
            clean["extra"] = {str(k): str(v) for k, v in clean["extra"].items()}
        else:
            clean.pop("extra", None)
        return cls(**clean)

    def copy(self, **changes: Any) -> "LaunchSettings":
        d = asdict(self)
        d.update(changes)
        return LaunchSettings.from_dict(d)

@dataclass
class Notice:
    level: str
    text: str
    next: str = ""
    after_write: bool = False

    def line(self) -> str:
        return self.text + (f" {self.next}" if self.next else "")

def closest(word: str, options: list[str]) -> str | None:
    hit = difflib.get_close_matches(word.lower(), [o.lower() for o in options], n=1, cutoff=0.5)
    if not hit:
        return None
    return next(o for o in options if o.lower() == hit[0])

def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    import socket
    try:
        with socket.create_connection((host, int(port)), timeout=0.5):
            return True
    except OSError:
        return False

def next_free_port(port: int, host: str = "127.0.0.1", tries: int = 50) -> int | None:
    import socket
    for p in range(int(port) + 1, min(65535, int(port) + tries) + 1):
        if port_in_use(p, host):
            continue
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind((host if host not in ("", "0.0.0.0") else "127.0.0.1", p))
        except OSError:
            continue
        return p
    return None

def check_port(port: Any) -> Notice | None:
    try:
        p = int(port)
    except (TypeError, ValueError):
        return Notice("error", f"'{port}' is not a port number.", "Use a number from 1 to 65535, for example 8080.")
    if not 1 <= p <= 65535:
        return Notice("error", f"Port {p} does not exist.", "Use a number from 1 to 65535, for example 8080.")
    if p < 1024:
        return Notice("warn", f"Port {p} is below 1024; on many computers only an administrator can use it.",
                      "8080 works without special rights.")
    return None

NO_KEY_NETWORK = "No API key: anyone who can reach this port can use the model and its tools (they can read and change files on this computer)."
NO_KEY_PUBLIC = ("No API key on a public address: anyone on the internet who finds it can use the model and its tools "
                 "(they can read and change files on this computer).")

def check_access(s: LaunchSettings) -> list[Notice]:
    out: list[Notice] = []
    if s.access not in ACCESS_KINDS:
        near = closest(s.access, list(ACCESS_KINDS))
        out.append(Notice("error", f"'{s.access}' is not a way to share Litor.",
                          f"Choose one of: {', '.join(ACCESS_KINDS)}." + (f" Did you mean '{near}'?" if near else "")))
        return out
    port = check_port(s.port)
    if port:
        out.append(port)
    if s.access != "local" and not s.api_key:
        if s.access == "cloudflare":
            out.append(Notice("warn", NO_KEY_PUBLIC, "Leave --no-api-key out to get a key."))
        elif s.no_key:
            out.append(Notice("warn", NO_KEY_NETWORK, "Leave --no-api-key out to get a key."))
        else:
            out.append(Notice("warn", f"{ACCESS_WORDS[s.access]} without an API key lets anyone who can reach it use your computer's model.",
                              "Add an API key (Litor makes one for you in the Access step)."))
    return out

def check_parallel(s: LaunchSettings, *, vram_gb: float | None, fitted: int | None = None) -> list[Notice]:
    out: list[Notice] = []
    if s.parallel is None:
        return out
    if not 1 <= int(s.parallel) <= 8:
        out.append(Notice("error", f"{s.parallel} requests at once is outside what the engine can do (1 to 8).",
                          "Pick a number from 1 to 8."))
        return out
    fitted = fit_parallel(vram_gb) if fitted is None else fitted
    if vram_gb and s.parallel > fitted:
        out.append(Notice("warn", f"{s.parallel} requests at once is more than a {vram_gb:.0f} GB card usually holds "
                                  f"(it fits {fitted}).",
                          "It can still start; the engine keeps less of the model in graphics memory, so each answer is slower."))
    return out

def check_context(s: LaunchSettings, *, max_fit_tokens: int | None = None) -> list[Notice]:
    out: list[Notice] = []
    if s.context is not None and s.context > 262144:
        out.append(Notice("warn", f"{context_label(s.context)} is more than the model was trained on (256K).",
                          "Setup adds rope scaling for it (experimental); answers may get less reliable."))
    if max_fit_tokens and s.context and s.context > max_fit_tokens:
        out.append(Notice("warn", f"{context_label(s.context)} is bigger than this computer's memory comfortably holds.",
                          f"{context_label(max_fit_tokens)} is the recommended size."))
    return out

_ENV_NAME = re.compile(r"^(?=[A-Za-z0-9_]*[A-Z])[A-Za-z_][A-Za-z0-9_]*$")
_FLAG_NAME = re.compile(r"^[a-z][a-z0-9-]*$")

def split_setting(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    key = key.strip()
    if not key:
        raise ValueError("an empty setting name")
    if _ENV_NAME.match(key):
        return key, value.strip()
    flag = key[2:] if key.startswith("--") else key
    flag = flag.replace("_", "-")
    if not _FLAG_NAME.match(flag):
        raise ValueError(f"'{text}' is not a setting name. Write it like prefill=65536 or LITOR_PIN_BY_NEED=1.")
    return "--" + flag, value.strip()

def settings_from_pairs(pairs: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in pairs or []:
        k, v = split_setting(p)
        out[k] = v
    return out

WORD_VALUE_FLAGS: frozenset[str] = frozenset()

def as_argv_changes(extra: dict[str, str], bool_flags: frozenset[str],
                    word_flags: frozenset[str] = WORD_VALUE_FLAGS) -> tuple[dict[str, Any], dict[str, str | None]]:
    args: dict[str, Any] = {}
    env: dict[str, str | None] = {}
    for key, value in extra.items():
        if key.startswith("--"):
            low = value.lower()
            if key in word_flags and key not in bool_flags:
                if low:
                    args[key] = low
                continue
            if low == "" and key not in bool_flags:
                continue
            if key in bool_flags or low in ("on", "true", "yes", ""):
                args[key] = None if low in ("off", "false", "no", "none") else True
            elif low in ("off", "false", "no", "none"):
                args[key] = None
            else:
                args[key] = value
        else:
            env[key] = None if value.lower() in ("off", "unset", "none") else value
    return args, env

def flags_text(s: LaunchSettings, *, preset: str | None = None) -> str:
    parts = ["litor launch"]
    if preset:
        parts.append(f'--preset "{preset}"')
    else:
        if s.model_path:
            parts.append(f'--model-path "{s.model_path}"')
        if s.model:
            parts.append(f"--model {s.model.lower()}" + (f" --family {s.family}" if s.family and s.family != "qwen" else ""))
        if s.data_dir:
            parts.append(f'--data-dir "{s.data_dir}"')
        if s.context:
            parts.append(f"--context {context_label(s.context).lower()}")
        if s.kv:
            parts.append(f"--kv {s.kv}")
        if s.vision:
            parts.append(f"--vision {s.vision}")
        if s.parallel:
            parts.append(f"--parallel {s.parallel}")
        if s.mtp:
            parts.append(f"--mtp {s.mtp}")
        if s.drafting:
            parts.append(f"--drafting {s.drafting}")
        if s.draft_vocab:
            parts.append(f"--draft-vocab {s.draft_vocab}")
        if s.split_engine:
            parts.append(f"--split-engine {s.split_engine}")
        parts.append(f"--tune {s.tune}")
        if s.tune_allow_small:
            parts.append("--tune-allow-small")
        parts.append(f"--listen {s.listen}" if s.access == "address" and s.listen else f"--access {s.access}")
        parts.append(f"--port {s.port}")
        if s.gpu_roles:
            parts.append("--gpu-roles " + ",".join(f"{k}={v}" for k, v in sorted(s.gpu_roles.items(), key=lambda kv: int(kv[0]))))
        elif s.gpus:
            parts.append("--gpu " + ",".join(str(g) for g in s.gpus))
    for k, v in sorted(s.extra.items()):
        parts.append(f"--set {k[2:] if k.startswith('--') else k}={v}" if v else f"--set {k[2:] if k.startswith('--') else k}")
    return " ".join(parts)

def slug(name: str) -> str:
    text = re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9_-]+", "-", name.lower())).strip("-_") or "launch"
    if not text[0].isalpha():
        text = "l" + text
    return text[:48]
