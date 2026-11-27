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

