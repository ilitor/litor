from __future__ import annotations

import dataclasses
import pathlib
import re

TESTED = {"nvidia": {"sm_86": (2,), "sm_120": (2,)}, "amd": {"gfx1201": (2, 3, 4)}}

BUILT_ARCHS = {"nvidia": ("sm_86", "sm_120"), "amd": ("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1200", "gfx1201")}
TESTED_CARD_COUNTS = (2,)
TESTED_ARCHS = (86, 120)

AUTO_SPLIT_BEATS_DFLASH2 = (86, 120)

AUTO_SPLIT_AMD_ARCHS: tuple = ("gfx1201",)

AUTO_SPLIT_AMD_CARD_COUNTS: tuple = (4,)

AUTO_SPLIT_AMD_EXPERT_TYPES: frozenset = frozenset({"Q4_K", "Q5_K", "Q5_1", "Q8_0", "Q2_0", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL"})
TESTED_CONTEXT = 131072
MAX_CARDS = 4
LAYERS, EXPERTS = 48, 512
EXPERT_TYPES = {"Q4_K", "Q5_K", "Q5_1", "Q8_0", "Q4_0",
                "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL",
                "Q2_0"}

CONVERT_TRIGGERS = {"IQ2_S", "IQ3_XXS", "IQ3_S", "Q2_0"}

CONVERTED_FROM = {"Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL", "BF16", "F16", "F32"}
PLE_TYPES = {"IQ4_NL", "Q8_0"}

CARD_OVERHEAD_GIB = 9.0

FREE_RESERVE_MIB = 700
RAM_SPARE_GIB = 8.0
RAM_PINNED_BUFFERS_GIB = 3.0
CONVERSATION_CACHE_MIB = 4096
DEFAULT_LANES = 6

AMD_DEFAULT_LANES = 8
MAX_LANES = 8

@dataclasses.dataclass
class Card:
    index: int
    name: str
    vram_mib: int
    cc: int
    vendor: str = "nvidia"
    arch: str = ""
    free_mib: int | None = None

    @property
    def room_mib(self) -> int:
        if self.free_mib is None:
            return self.vram_mib
        return max(0, min(self.vram_mib, self.free_mib) - FREE_RESERVE_MIB)

    @property
    def arch_name(self) -> str:
        return self.arch or (f"sm_{self.cc}" if self.vendor == "nvidia" else "?")

@dataclasses.dataclass
class ModelFacts:
    routed_types: dict[str, int]
    routed_bytes: int
    embd_type: str | None
    shexp_types: dict[str, int]
    embd_ram_bytes: int
    layers: int
    experts: int
    ple_type: str | None = "IQ4_NL"
    output_type: str | None = "Q8_0"

GIB = 1 << 30

def split_config(base: dict, decision: Decision, *, exe: str, native: str, mtp_dir: str | None, draft_vocab: str, context: int,
                 lanes: int = DEFAULT_LANES, vision: bool = False, cache_mib: int = CONVERSATION_CACHE_MIB, dflash2_pack: str | None = None) -> dict:
    if not decision.use_split:
        raise ValueError("split_config: the decision is not to use the split engine")
    cfg = {k: v for k, v in base.items() if k not in ("exe", "args", "env", "layer_split", "replicas", "user_args", "drafting")}
    cfg["exe"] = exe

    drafter = ["--draft", "dflash2", "--draft-model", dflash2_pack] if dflash2_pack else ["--mtp", mtp_dir]
    cfg["args"] = ["--native", native, *drafter, "--draft-vocab", draft_vocab, "--max-context", str(context),
                   "--spec", "6", "--lookup", "15", "--conversation-cache-mib", str(cache_mib), "--batch", str(min(MAX_LANES, max(lanes, 1)))]
    if vision:
        cfg["args"].append("--vision")

    cfg["env"] = {**(base.get("env") or {}), "FNX_ARENA": "0", "FNX_EXPERT_RAM_GIB": "off"}
    cfg["split_fallback"] = {k: base[k] for k in ("exe", "args", "env", "layer_split", "replicas", "user_args", "drafting", "cwd") if k in base}

    cfg["drafting"] = "dflash2" if dflash2_pack else "mtp"
    cfg["split_engine_note"] = decision.line
    return cfg

def probe_amd_cards(indexes: list[int] | None = None, root: str = "/sys") -> list[Card]:
    import pathlib

    nodes = pathlib.Path(root) / "class/kfd/kfd/topology/nodes"
    cards: list[Card] = []
    try:
        dirs = sorted((d for d in nodes.iterdir() if d.name.isdigit()), key=lambda d: int(d.name))
    except OSError:
        return []
    idx = 0
    for d in dirs:
        try:
            props = dict(line.split(None, 1) for line in (d / "properties").read_text().splitlines() if line.strip())
            if int(props.get("simd_count", "0")) <= 0:
                continue
            gv = int(props.get("gfx_target_version", "0"))
            arch = f"gfx{gv // 10000}{(gv // 100) % 100:x}{gv % 100:x}" if gv else "?"
            name = props.get("marketing_name", "").strip() or "AMD GPU"
            mem = 0
            bank = d / "mem_banks/0/properties"
            if bank.is_file():
                bp = dict(line.split(None, 1) for line in bank.read_text().splitlines() if line.strip())
                mem = int(bp.get("size_in_bytes", "0")) >> 20
        except (OSError, ValueError):
            continue
        free = None
        try:
            minor = int(props.get("drm_render_minor", "0"))
            if minor > 0 and mem:
                used = int((pathlib.Path(root) / f"class/drm/renderD{minor}/device/mem_info_vram_used").read_text()) >> 20
                free = max(0, mem - used)
        except (OSError, ValueError):
            free = None
        cards.append(Card(idx, name, mem, 0, "amd", arch, free_mib=free))
        idx += 1
    return _named_or_visible(cards, indexes)

def probe_nvidia_cards(indexes: list[int] | None = None) -> list[Card]:
    import subprocess

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) not in (4, 5):
            continue
        try:
            idx, mem = int(parts[0]), int(float(parts[2]))
            cc = int(round(float(parts[3]) * 10))
        except ValueError:
            continue
        try:
            free = int(float(parts[4])) if len(parts) == 5 else None
        except ValueError:
            free = None
        cards.append(Card(idx, parts[1], mem, cc, free_mib=free))
    return _named_or_visible(cards, indexes)

def _named_or_visible(cards: list[Card], indexes: list[int] | None) -> list[Card]:
    if indexes is not None:
        return [c for c in cards if c.index in indexes]
    if not cards:
        return cards
    from litor_ctl import gpu_roles
    vis = gpu_roles.env_visible([c.index for c in cards], cards[0].vendor, alike=len({(c.name, c.vram_mib) for c in cards}) == 1)
    return cards if vis is None else [c for c in cards if c.index in vis]

def ram_gib() -> tuple[float, float]:
    from litor_ctl import cgroup_memory
    total, available = cgroup_memory.ram_bytes()
    return (total or 0) / (1 << 30), (available or 0) / (1 << 30)

def _flag(args: list, name: str) -> str | None:
    return str(args[args.index(name) + 1]) if name in args and args.index(name) + 1 < len(args) else None

def wanted(cfg: dict, environ: dict | None = None) -> bool:
    return mode(cfg, environ) != "off"

ASSUMED_MODEL = ModelFacts(routed_types={"Q4_K": 1}, routed_bytes=0, embd_type="Q8_0", shexp_types={"Q8_0": 1}, embd_ram_bytes=0, layers=LAYERS, experts=EXPERTS)

def auto_rule(d: Decision) -> dict | None:
    if not d.arch or "/" in d.arch or not d.arch.startswith("gfx"):
        return None
    return {"architecture": d.arch in AUTO_SPLIT_AMD_ARCHS, "card_count": d.cards in AUTO_SPLIT_AMD_CARD_COUNTS,
            "expert_types": bool(d.routed_types) and set(d.routed_types) <= AUTO_SPLIT_AMD_EXPERT_TYPES}

NO_DF2_PACK = "the DFlash2 drafter isn't downloaded yet"

_MARK_SPLIT_DF2 = b"--draft dflash2 needs --native, --draft-model PACK"
_split_df2: dict[tuple[str, int, int], bool] = {}

def exe_takes_dflash2(exe) -> bool:
    import mmap

    if not exe:
        return False
    try:
        path = pathlib.Path(exe)
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
        if key not in _split_df2:
            with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                _split_df2[key] = data.find(_MARK_SPLIT_DF2) >= 0
        return _split_df2[key]
    except (OSError, ValueError):
        return False

