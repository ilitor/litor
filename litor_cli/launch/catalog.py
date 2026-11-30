from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from litor_cli.launch import settings as S

class CatalogUnavailable(RuntimeError):
    pass

DENSE_GB = 5.0
SYSTEM_ROOM_GB = 10.0
DENSE_EXTRA_GB = 1.0

def _round1(n: float) -> float:
    return round(n * 10) / 10

def memory_needed(v: dict) -> float:
    if isinstance(v.get("memory_gb"), (int, float)):
        return float(v["memory_gb"])
    if v.get("mem_total") and isinstance(v.get("ram_needed_gb"), (int, float)):
        return float(v["ram_needed_gb"])
    return _round1(float(v.get("experts_gb") or v.get("ram_needed_gb") or 0) + DENSE_EXTRA_GB)

def fit_on(v: dict, ram_gb: float | None, vram_gb: float | None) -> dict[str, Any]:
    memory = memory_needed(v)
    vram = float(vram_gb or 0)
    if not ram_gb or ram_gb <= 0:
        return {"memoryGb": memory, "vramUseGb": 0.0, "ramUseGb": 0.0, "spillGb": 0.0, "known": False}
    experts = max(0.0, memory - DENSE_EXTRA_GB)
    on_gpu = max(0.0, min(experts, vram - DENSE_GB))
    ram_room = max(0.0, float(ram_gb) - SYSTEM_ROOM_GB)
    spill = max(0.0, experts - on_gpu - ram_room)
    in_ram = max(0.0, experts - on_gpu - spill)
    vram_use = min(vram, DENSE_GB + on_gpu) if vram > 0 else 0.0
    return {"memoryGb": memory, "vramUseGb": _round1(vram_use),
            "ramUseGb": _round1(in_ram + (DENSE_EXTRA_GB if vram <= 0 else 0)), "spillGb": _round1(spill), "known": True}

FITS, SLOWER, TIGHT, NO = "fits", "slower", "tight", "no"
DISK = "disk"
DISK_ROOM_GB = 8.0

def verdict(on_this_pc: str | None) -> tuple[str, str]:
    text = (on_this_pc or "").strip()
    low = text.lower()
    if not text:
        return TIGHT, "not checked (this computer's memory could not be read)"
    if low.startswith("does not fit"):
        return SLOWER, "may run slower"
    if low == "may run slower":
        return SLOWER, "may run slower"
    if low == "fits":
        return FITS, "fits"
    if low.startswith("tight"):
        return TIGHT, "tight: close other programs"
    return TIGHT, text

@dataclass
class ModelRow:
    family: str
    family_title: str
    model: str
    id: str
    about: str
    download_gb: float
    need_vram_gb: float
    need_ram_gb: float
    spill_gb: float
    verdict: str
    words: str
    experimental: bool
    images: bool
    installed: bool
    recommended: bool = False
    mem_total: bool = False
    memory_gb: float = 0.0
    fit_gb: float = 0.0
    disk_need_gb: float = 0.0
    disk_free_gb: float | None = None
    mem_verdict: str = ""
    mem_words: str = ""

    @property
    def title(self) -> str:
        return f"{self.family_title} {self.model}"

    def without_disk(self) -> "ModelRow":
        if not self.mem_verdict:
            return self
        import dataclasses
        return dataclasses.replace(self, verdict=self.mem_verdict, words=self.mem_words, mem_verdict="", mem_words="", disk_need_gb=0.0, disk_free_gb=None)

    @property
    def sentence(self) -> str:
        if self.verdict == DISK and self.disk_free_gb is not None:
            text = (f"Not enough disk space: about {self.disk_need_gb:.0f} GB needed, {self.disk_free_gb:.0f} GB free. "
                    "Pick a bigger drive on the Folder step, or a smaller model")
            if self.mem_verdict == SLOWER:
                text += ". It may also run slower on this computer, because it is more than the memory holds"
            return text
        return self.words

@dataclass
class Computer:
    ram_gb: float | None = None
    gpus: list[dict] = field(default_factory=list)
    disk_free_gb: float | None = None
    os: str = ""
    avx2: bool | None = None
    raw: dict = field(default_factory=dict)
    engine_vendor: str | None = None

    @property
    def usable_gpus(self) -> list[dict]:
        from litor_ctl import gpu_fit
        return gpu_fit.usable_cards(gpu_fit.for_vendor(self.gpus, self.engine_vendor)[0])[0]

    @property
    def ignored_gpus(self) -> list[dict]:
        from litor_ctl import gpu_fit
        mine, others = gpu_fit.for_vendor(self.gpus, self.engine_vendor)
        return gpu_fit.usable_cards(mine)[1] + [{**c, "why_ignored": "another make of card than this engine drives"} for c in others]

    @property
    def other_vendor_note(self) -> str | None:
        from litor_ctl import gpu_fit
        return gpu_fit.other_vendor_note(self.gpus, self.engine_vendor)

    @property
    def new_card_note(self) -> tuple[str, str] | None:
        import re
        from litor_ctl import gpu_fit
        for c in gpu_fit.usable_cards(gpu_fit.for_vendor(self.gpus, self.engine_vendor)[0])[0]:
            if c.get("vendor") == "intel" and re.search(r"Arc (?:Pro )?B\d", str(c.get("name", ""))):
                return (f"The {str(c['name']).replace('Intel ', '')} is a B-series Arc card. It is new to Litor and we have not tested it ourselves, so pictures or long answers may fail on it.",
                        "If something fails, start again with --vision off to turn pictures off, and tell us at https://github.com/Niko1221/Litor/issues (say it is a B-series card and attach the engine log).")
        return None

    @property
    def main_vram_gb(self) -> float:
        return max((float(g.get("vram_gb") or 0) for g in self.usable_gpus), default=0.0)

    def line(self, data_dir: str | None = None, width: int | None = None) -> str:
        g = self.usable_gpus
        if g and g[0].get("unified_gb"):
            disk = f"{self.disk_free_gb:,.0f} GB free" if self.disk_free_gb is not None else ""
            rest = " · ".join(x for x in (f"{self.ram_gb:.0f} GB unified memory" if self.ram_gb else "memory unknown", disk) if x)
            return " · ".join((self._fit_name(g[0].get("name", "Apple silicon"), "", rest, width), rest))
        name = g[0].get('name', 'GPU').replace('NVIDIA GeForce ', '').replace('AMD Radeon ', '') if g else "no usable graphics card found"
        tail = (f" {g[0].get('vram_gb', 0):.0f} GB" + (f" x{len(g)}" if len(g) > 1 else "")) if g else ""
        ram = f"{self.ram_gb:.0f} GB RAM" if self.ram_gb else "RAM unknown"
        disk = f"{self.disk_free_gb:,.0f} GB free" if self.disk_free_gb is not None else ""
        rest = " · ".join(x for x in (ram, disk) if x)
        return " · ".join(x for x in (self._fit_name(name, tail, rest, width) + tail, rest) if x)

    @staticmethod
    def _fit_name(name: str, tail: str, rest: str, width: int | None) -> str:
        if width is None or len(name) + len(tail) + 3 + len(rest) <= width:
            return name
        name = name.replace("(TM)", "").replace("(R)", "")
        if len(name) + len(tail) + 3 + len(rest) <= width:
            return name
        room = width - len(tail) - 3 - len(rest)
        return name if room < 6 else name[:room - 1].rstrip() + "…"

def installer_folder(explicit: str | os.PathLike | None = None) -> Path:
    if explicit:
        return Path(explicit)
    return Path(__file__).resolve().parents[2]

def install_places(explicit: str | os.PathLike | None = None, src: str | os.PathLike | None = None) -> list:
    from litor_ctl import discovery
    return discovery.places(here=installer_folder(src), explicit=explicit)

def install_root(explicit: str | os.PathLike | None = None, src: str | os.PathLike | None = None) -> Path:
    from litor_ctl import discovery
    if explicit:
        return Path(explicit)
    env = os.environ.get("LITOR_INSTALL_DIR")
    if env:
        return Path(env)
    return discovery.find_install(here=installer_folder(src))[0]

INTEL_ARC = {"0x56a1": ("Arc A750", 8.0), "0x56a2": ("Arc A580", 8.0), "0x56a0": ("Arc A770", 8.0), "0x56a5": ("Arc A380", 6.0),
             "0x56a6": ("Arc A310", 4.0), "0x5690": ("Arc A770M", 16.0), "0xe20b": ("Arc B580", 12.0), "0xe20c": ("Arc B570", 10.0),
             "0xe223": ("Arc Pro B70", 32.0), "0xe222": ("Arc Pro B65", 32.0), "0xe221": ("Arc Pro B60", 24.0), "0xe211": ("Arc Pro B60", 24.0),
             "0xe212": ("Arc B50", 16.0)}

INTEL_ARC_FAMILIES = ((0x5690, 0x56c1, 8.0), (0xe200, 0xe2ff, 10.0))

def _arc_entry(did: str) -> tuple[str, float] | None:
    if did in INTEL_ARC:
        return INTEL_ARC[did]
    try:
        value = int(did, 16)
    except ValueError:
        return None
    for low, high, gb in INTEL_ARC_FAMILIES:
        if low <= value <= high:
            return "Arc", gb
    return None

ARC_VRAM_FILES = ("device/tile0/physical_vram_size_bytes", "lmem_total_bytes", "device/lmem_total_bytes")
_PCI_ADDRESS = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
_SYSMAN_TOTAL: dict[str, int | None] = {}

def _sysman_total(pci: str) -> int | None:
    if pci not in _SYSMAN_TOTAL:
        try:
            from server.telemetry import _Zes
            _SYSMAN_TOTAL[pci] = _Zes(pci).read()[1]
        except Exception:
            _SYSMAN_TOTAL[pci] = None
    return _SYSMAN_TOTAL[pci]

def arc_vram_gb(card: Path) -> float | None:
    size = None
    for rel in ARC_VRAM_FILES:
        try:
            size = int((card / rel).read_text().strip(), 0)
        except (OSError, ValueError):
            continue
        if size > 0:
            break
        size = None
    if size is None:
        try:
            pci = os.path.basename(os.path.realpath(card / "device")).lower()
        except OSError:
            pci = ""
        size = _sysman_total(pci) if _PCI_ADDRESS.fullmatch(pci) else None
    return round(size / 2**30, 1) if size and size > 0 else None

def intel_arc_cards(root: str = "/sys/class/drm") -> list[dict]:
    cards: list[dict] = []
    try:
        entries = sorted(Path(root).glob("card[0-9]*"), key=lambda p: (len(p.name), p.name))
    except OSError:
        return cards
    for card in entries:
        if "-" in card.name:
            continue
        dev = card / "device"
        try:
            if (dev / "vendor").read_text().strip().lower() != "0x8086":
                continue
            did = (dev / "device").read_text().strip().lower()
        except OSError:
            continue
        entry = _arc_entry(did)
        if entry is None:
            continue
        name, gb = entry
        gb = arc_vram_gb(card) or gb
        cards.append({"vendor": "intel", "name": "Intel " + name, "vram_gb": gb, "usable": True, "index": len(cards)})
    return cards

