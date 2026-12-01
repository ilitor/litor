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

class Catalog:

    def __init__(self, src: str | os.PathLike | None = None, root: str | os.PathLike | None = None,
                 hardware: dict | None = None):
        self.src = installer_folder(src)
        self.places = install_places(root, self.src)
        self.root = Path(root) if root else (self.places[0].path if self.places else install_root(None, self.src))
        mcp = self.src / "tools" / "litor_mcp.py"
        if not mcp.is_file() or not (self.src / "setup.py").is_file():
            raise CatalogUnavailable(
                "This Terminal does not carry the model list. Install it again with the one-line installer, "
                "or run `litor launch` from a full Litor folder (the folder with setup.py).")
        self.root.mkdir(parents=True, exist_ok=True)
        name = "litor_mcp_for_launch"
        mod = sys.modules.get(name)
        if mod is None:
            if str(self.src) not in sys.path:
                sys.path.insert(0, str(self.src))
            spec = importlib.util.spec_from_file_location(name, mcp)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            real = sys.stdout
            sys.stdout = sys.stderr
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.stdout = real
        self.mcp = mod
        self.litor = mod.Litor(self.root, self.src)
        self._mcp_data_dir = self.litor.data_dir
        self.litor.data_dir = self.data_dir
        self._hardware_override = hardware

    def hardware(self, fresh: bool = False) -> dict:
        if self._hardware_override is not None:
            hw = dict(self._hardware_override)
            hw.setdefault("disk_free_gb", self.litor.disk_free(self.litor.data_dir()))
            return hw
        hw = dict(self.litor.hardware(fresh=fresh))
        hw["gpus"] = self._admit_old_nvidia(list(hw.get("gpus") or []))
        if not str(hw.get("os", "")).startswith("Windows"):
            arc = intel_arc_cards()
            have = list(hw.get("gpus") or [])
            if arc and not any(g.get("vendor") == "intel" for g in have):

                hw["gpus"] = have + arc
        return hw

    @staticmethod
    def _admit_old_nvidia(gpus: list[dict]) -> list[dict]:
        def arch(g: dict) -> int:
            try:
                return int(g.get("arch"))
            except (TypeError, ValueError):
                return 0
        old = [g for g in gpus if g.get("vendor") == "nvidia" and 60 <= arch(g) <= 70 and not g.get("usable", True)]
        if not old:
            return gpus
        if any(g.get("usable", True) for g in gpus):
            return gpus
        return [({**g, "usable": True, "problem": None,
                  "note": "experimental: the CUDA 12 engine (docs/OLDER_GPUS.md)"} if g in old else g) for g in gpus]

    def computer(self, fresh: bool = False) -> Computer:
        hw = self.hardware(fresh)
        return Computer(ram_gb=hw.get("ram_gb"), gpus=list(hw.get("gpus") or []), disk_free_gb=hw.get("disk_free_gb"),
                        os=str(hw.get("os") or ""), avx2=(hw.get("cpu") or {}).get("avx2"), raw=hw,
                        engine_vendor=self.engine_vendor(hw))

    def installed_backend(self) -> str | None:
        try:
            from litor_ctl import engine_component as ec
            rep = ec.status()
            if rep.get("usable"):
                return (rep.get("engine") or {}).get("backend")
        except Exception:
            pass
        return None

    def engine_vendor(self, hw: dict | None = None) -> str | None:
        from litor_ctl import engine_component as ec, gpu_fit
        hw = hw if hw is not None else self.hardware()
        chosen = None
        try:
            backend, how = ec.detect_backend()
            if how in ("environment", "saved choice"):
                chosen = backend
        except Exception:
            pass
        return gpu_fit.pick_vendor(list(hw.get("gpus") or []), chosen or self.installed_backend())

    def tables(self):
        models, families, contexts, source = self.litor.tables()
        return models, families, list(contexts), source

    def contexts(self) -> list[int]:
        return [int(c) for c in self.tables()[2]]

    def contexts_for(self, family: str | None, model: str | None = None) -> list[int]:
        return self.contexts()

    def recommendation(self, hw: dict | None = None) -> dict:
        return self.litor.recommend(hw or self.hardware())

    def rows(self, hw: dict | None = None, own: tuple[str, str] | None = None) -> list[ModelRow]:
        hw = hw or self.hardware()
        comp = Computer(ram_gb=hw.get("ram_gb"), gpus=list(hw.get("gpus") or []), engine_vendor=self.engine_vendor(hw))
        vram = comp.main_vram_gb
        rec = self.recommendation(hw)
        out: list[ModelRow] = []

        for fam in self.litor.model_table(hw):
            for size in fam["sizes"]:
                f = fit_on(size, hw.get("ram_gb"), vram)
                cat, words = verdict(size.get("on_this_pc"))
                out.append(ModelRow(
                    family=fam["family"], family_title=fam["title"], model=size["model"], id=size["id"],
                    about=size["about"], download_gb=float(size["download_gb"]), need_vram_gb=f["vramUseGb"],
                    need_ram_gb=f["ramUseGb"], spill_gb=f["spillGb"], verdict=cat, words=words,
                    experimental=bool(size.get("experimental") or fam.get("experimental")), images=bool(size.get("images")),
                    installed=self.installed_with_files(str(size["id"])), mem_total=bool(size.get("mem_total")),
                    memory_gb=float(size.get("memory_gb") or 0), fit_gb=float(size.get("fit_gb") or size.get("memory_gb") or 0),
                    recommended=(rec.get("family") == fam["family"] and rec.get("model") == size["model"])))
        self.apply_disk(out, hw, own)
        return out

    def apply_disk(self, rows: list[ModelRow], hw: dict, own: tuple[str, str] | None = None) -> None:
        for r in rows:
            if r.mem_verdict:
                r.verdict, r.words, r.mem_verdict, r.mem_words = r.mem_verdict, r.mem_words, "", ""
                r.disk_need_gb, r.disk_free_gb = 0.0, None
        free = hw.get("disk_free_gb")
        if free is None:
            return
        try:
            base = Path(self.data_dir())
        except Exception:
            base = None
        for r in rows:
            if r.installed or r.verdict in (NO, DISK) or (own is not None and (r.family, r.model) == tuple(own)):
                continue
            got = 0.0
            if base is not None:
                try:
                    got = sum(f.stat().st_size for f in self.model_folder(base, r.family, r.model).glob("*.gguf")
                              if not f.name.lower().startswith("mmproj")) / 1e9
                except OSError:
                    got = 0.0
            need = max(r.download_gb - got, 0.0) + DISK_ROOM_GB
            if need > float(free):
                r.mem_verdict, r.mem_words = r.verdict, r.words
                r.verdict = DISK
                r.words = "not enough disk space"
                r.disk_need_gb, r.disk_free_gb = need, float(free)

    def unavailable(self, hw: dict | None = None) -> list[tuple[str, str]]:
        try:
            return [(f["title"], f["unavailable_reason"]) for f in self.litor.model_table(hw or self.hardware()) if f.get("available") is False]
        except Exception:
            return []

    def resolve(self, model: str, family: str | None = None) -> tuple[str, str]:
        models, families, _ctx, _src = self.tables()
        names = list(models)
        match = next((n for n in names if n.lower() == model.lower()), None)
        if match is None:
            near = S.closest(model, names)
            raise ValueError(f"There is no model called '{model}'." + (f" Did you mean '{near}'?" if near else "")
                             + " Models: " + ", ".join(names) + ".")
        if family is not None and family not in families:
            near = S.closest(family, list(families))
            raise ValueError(f"There is no model family called '{family}'." + (f" Did you mean '{near}'?" if near else "")
                             + " Families: " + ", ".join(families) + ".")
        offered = [f for f in families if match in self.litor.sizes_of(models, f)]
        if family is not None:
            if family not in offered:
                raise ValueError(f"{families[family]['title']} has no size {match}. It offers: "
                                 + ", ".join(self.litor.sizes_of(models, family)) + ".")
            return family, match
        if not offered:
            raise ValueError(f"{match} is not offered by any model family here.")
        return ("qwen" if "qwen" in offered else offered[0]), match

    def model_name_of(self, family: str | None, model: str | None) -> str | None:
        if not family or not model:
            return None
        fam = self.tables()[1].get(family) or {}
        return f"{fam.get('name', family)}-{model.lower()}"

    def tag_of(self, family: str, model: str) -> str:
        _m, families, _c, _s = self.tables()
        return (families[family].get("tag", "") + model).lower()

    def model_folder(self, base: Path, family: str, model: str) -> Path:
        return self.model_folder_trace(base, family, model)["folder"]

    def model_folder_trace(self, base: Path, family: str, model: str) -> dict:
        _m, families, _c, _s = self.tables()
        models = Path(base) / "models"
        own = models / (families[family].get("tag", "") + model)
        lower = models / self.tag_of(family, model)
        tried = []
        for candidate, rule in ((own, "exact"), (lower, "lower")):
            if any(t["path"] == candidate for t in tried):
                continue
            try:
                here = candidate.is_dir()
            except OSError:
                here = False
            tried.append({"path": candidate, "rule": rule, "exists": here})
            if here:
                return {"folder": candidate, "rule": rule, "tried": tried}
        try:
            for entry in models.iterdir():
                if entry.name.lower() == lower.name and entry.is_dir():
                    tried.append({"path": entry, "rule": "case", "exists": True})
                    return {"folder": entry, "rule": "case", "tried": tried}
        except OSError:
            pass
        return {"folder": own, "rule": "fallback", "tried": tried}

    def kv_gb(self, tokens: int, kv: str = "int8") -> float:
        mod = self.litor.setup_module()
        table = getattr(mod, "UD_FIT_KV_BYTES", None) or {"fp16": 2112, "int8": 1056, "q4_0": 576, "k8v4": 816}
        return tokens * 13 * table.get(kv, 1056) / 1e9

    def max_context(self, family: str, model: str, hw: dict | None = None) -> int | None:
        from litor_ctl import default_context
        hw = hw or self.hardware()
        if hw.get("mac") and hw.get("ram_gb"):
            mac = self.litor.mac()
            if mac is not None:
                return int(mac.recommend_context(float(hw["ram_gb"])))
        return default_context.pick(self.contexts_for(family, model))

    def engine_backend(self) -> str | None:
        installed = self.installed_backend()
        if installed:
            return installed
        for g in self.computer().usable_gpus:
            v = str(g.get("vendor") or "").lower()
            if g.get("unified_gb") or v == "apple":
                return "metal"
            return {"nvidia": "cuda", "amd": "hip", "intel": "sycl"}.get(v)
        return None

    def reader_state(self) -> str:
        try:
            from litor_ctl import engine_component as ec
            rep = ec.status()
            exe = (rep.get("engine") or {}).get("exe") if rep.get("usable") else None
        except Exception:
            exe = None
        if not exe:
            return "unknown"
        from litor_ctl import vision_reader as VR
        found = VR.find(Path(str(exe)).parent, os.name == "nt")
        return "present" if (found["cpu"] or found["gpu"]) else "missing"

    def picture_default(self, images: bool) -> str:
        from litor_ctl import vision_reader as VR
        if not images or self.reader_state() == "missing" or self.pictures_not_on_card():
            return "off"
        if self.is_mac():
            return VR.default_mode(None, unified=True)
        comp = self.computer()
        vram = comp.main_vram_gb
        return VR.default_mode(vram, "intel" if comp.engine_vendor == "intel" else "") if vram > 0 else "cpu"

    def pictures_not_on_card(self) -> bool:
        if not sys.platform.startswith("linux"):
            return False
        try:
            return self.engine_backend() == "sycl" and self.reader_state() != "present"
        except Exception:
            return False

    def is_mac(self) -> bool:
        return self.engine_backend() == "metal"

    def installed_configs(self) -> list[dict]:
        out, seen = [], set()
        for path in self.litor.configs():
            seen.add(path.name)
            d = self.litor.describe_config(path)
            d["path"] = str(path)
            out.append(d)
        for place in self.places:
            if place.path == self.root:
                continue
            from litor_ctl import discovery
            for path in discovery.config_files(place.path):
                if path.name in seen:
                    continue
                seen.add(path.name)
                d = self.litor.describe_config(path)
                d["path"] = str(path)
                out.append(d)
        return out

    def installed_config(self, tag: str) -> Path | None:
        name = f"litor-{tag.lower()}.json"
        for folder in [self.root, *[p.path for p in self.places if p.path != self.root]]:
            p = folder / name
            if p.is_file():
                return p
        return None

    def installed_with_files(self, tag: str) -> bool:
        path = self.installed_config(tag)
        if path is None:
            return False
        try:
            from litor_ctl import discovery
            cfg = json.loads(path.read_text(encoding="utf-8"))
            gone = {m.kind for m in discovery.footprint(cfg, path).missing()}
        except (OSError, ValueError, AttributeError, TypeError):
            return True
        return not (gone & {"weights", "pack"})

    def data_dir_choice(self) -> tuple[Path, str]:
        from litor_ctl import discovery
        return discovery.data_dir(Path(self._mcp_data_dir()))

    def data_dir(self) -> Path:
        return self.data_dir_choice()[0]

    def data_dir_for(self, family: str | None, model: str | None) -> Path:
        if family and model:
            path = self.installed_config(self.tag_of(family, model))
            if path is not None:
                try:
                    from litor_ctl import discovery
                    found = discovery.footprint(json.loads(path.read_text(encoding="utf-8-sig")), path).data_dir
                    if found is not None:
                        return found
                except (OSError, ValueError):
                    pass
        return self.data_dir()

    def disk_free(self, path: str | os.PathLike) -> float | None:
        return self.litor.disk_free(Path(path))
