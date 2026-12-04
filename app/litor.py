from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
DATA = HOME / "data"
MODELS = HOME / "models"
SAVED = DATA / "litor.json"
CONFIG = DATA / "engine.json"
LOG = DATA / "litor.log"
PORT = 8095
PORTS = range(PORT, PORT + 10)
GIB = 1 << 30
MIB = 1 << 20

sys.path[:0] = [str(HOME)]

from server.gguf_reader import GGUFFile
from server import litor_tokenizer
from server import models as mdl
from server import runtime_profiles as rp
from server import updater as upd

EXPERT_TYPES = {6, 7, 8, 12, 13, 16, 17, 18, 19, 20, 22, 39, 40, 42}
LFM2_MATS = {0, 1, 2, 6, 8, 11, 12, 13, 14, 20, 23, 30}
LFM2_EXPERTS = {8, 12, 13, 14}
QWEN35_MATS = {0, 2, 42, 142, 143}
QWEN35_EMBD = {0, 1, 2, 8, 12, 14, 30, 42, 142, 143}
CLIPSTRAL_TYPES = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42}
HELPERS = {"dflash"}
MMPROJ_FILE = "mmproj-F16.gguf"

DOWNLOAD_CATALOG = [
    (
        "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
        "~6.2 GB · Qwen3.5 27B ternario PTQ1_0 compacto + MTP (256K en 16 GB con KV Q4)",
        "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
    ),
    (
        "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
        "~7.9 GB · Qwen3.5 27B ternario lossless (~130 tok/s decode, 1400+ tok/s prefill)",
        "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
    ),
    (
        "Inkling-2-Mini-UD-Q2_K_XL.gguf",
        "~9.1 GB · Inkling-2-Mini lossless (~100+ tok/s decode, 1400+ tok/s prefill)",
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q2_K_XL.gguf",
    ),
    (
        "Inkling-2-Mini-UD-IQ3_XXS.gguf",
        "~10.8 GB · Equilibrado calidad/velocidad lossless",
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ3_XXS.gguf",
    ),
    (
        "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "~16.4 GB · Alta precisión 4-bit lossless",
        "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_XL.gguf",
    ),
]
MMPROJ_URL = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/mmproj-F16.gguf"

RST = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
ACCENT = "\x1b[38;2;232;122;62m"
OK = "\x1b[38;2;56;184;124m"
WARN = "\x1b[38;2;224;166;59m"
ERR = "\x1b[38;2;224;90;90m"
MUTED = "\x1b[38;2;130;140;156m"
BG_SEL = "\x1b[48;2;36;41;52m"


def enable_ansi() -> None:
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-11)
            mode = ctypes.c_uint32()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)
        except Exception:
            pass


def clear_screen() -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()


def read_key() -> str:
    if not sys.stdin.isatty():
        return "ENTER"
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ext = msvcrt.getwch()
            return {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(ext, "")
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\x1b":
            return "ESC"
        if ch == "\x03":
            raise KeyboardInterrupt
        return ch.lower()
    return input().strip().lower() or "ENTER"


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def gpus() -> list[dict]:
    fields = "index,name,memory.total,memory.used,driver_version"
    for query in (fields + ",compute_cap", fields):
        try:
            r = subprocess.run(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        if r.returncode == 0 and r.stdout.strip():
            break
    else:
        return []
    cards = []
    for line in r.stdout.splitlines():
        f = [x.strip() for x in line.split(",")]
        try:
            card = dict(index=int(f[0]), name=f[1], vram=int(f[2]), used=int(f[3]), driver=f[4])
        except (ValueError, IndexError):
            continue
        try:
            card["cc"] = float(f[5])
        except (ValueError, IndexError):
            card["cc"] = cc_from_name(f[1])
        cards.append(card)
    return cards


def cc_from_name(name: str) -> float:
    up = name.upper()
    for series, cc in (
        ("RTX 50", 12.0), ("RTX 40", 8.9), ("RTX 30", 8.6), ("RTX 20", 7.5),
        ("GTX 16", 7.5), ("GTX 10", 6.1), ("A40", 8.6), ("A10", 8.6), ("L4", 8.9),
    ):
        if series in up:
            return cc
    return 6.1


def shell_folder(guid: str, fallback: Path) -> Path:
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders",
        ) as k:
            return Path(winreg.QueryValueEx(k, guid)[0])
    except OSError:
        return fallback


def model_folders():
    h = Path.home()
    yield "Litor", MODELS
    for src, p in mdl.auto_model_dirs():
        yield src, p
    for p in mdl.load_custom_model_dirs(DATA):
        yield "Personalizada", Path(p)
    yield "Descargas", shell_folder("{374DE290-123F-4565-9164-39C4925E467B}", h / "Downloads")
    yield "Escritorio", shell_folder("Desktop", h / "Desktop")


def ggufs(root: Path, depth: int = 5):
    if not root.is_dir():
        return
    base = len(root.parts)
    skip = {"node_modules", "__pycache__", "venv", "llama.cpp", "build", "dist", "blobs"}
    for d, dirs, files in os.walk(root):
        if len(Path(d).parts) - base >= depth:
            dirs[:] = []
        dirs[:] = [x for x in dirs if not x.startswith((".", "$")) and x.lower() not in skip]
        for f in files:
            if f.lower().endswith(".gguf"):
                yield Path(d) / f


def quick_arch(path: Path):
    with open(path, "rb") as f:
        head = f.read(4096)
    if head[:4] != b"GGUF":
        return None
    key = b"general.architecture"
    at = head.find(key)
    if at < 0 or head[at + len(key):at + len(key) + 4] != b"\x08\x00\x00\x00":
        return GGUFFile(path).metadata.get("general.architecture", "?")
    n = int.from_bytes(head[at + len(key) + 4:at + len(key) + 12], "little")
    return head[at + len(key) + 12:at + len(key) + 12 + n].decode("utf-8", "replace")


def classify(path: Path):
    sno, stot, _, siblings = mdl.split_info(path)
    if stot > 1 and sno != 1:
        return None
    try:
        arch = quick_arch(path)
        if arch is None or arch in HELPERS:
            return None
        if arch not in ("inkling2", "inkling2_loop", "lfm2moe", "lfm2", "qwen35", "qwen4exp", "mistral_contrastive", "clip"):
            return dict(kind="model", ok=False, why=f"arquitectura no soportada ({arch})")
        g = GGUFFile(path)
    except (OSError, ValueError) as e:
        return dict(kind="model", ok=False, why=f"no se puede leer ({e})")
    meta = g.metadata
    if arch == "clip":
        return dict(kind="mmproj", ok="inkling" in str(meta.get("clip.vision.projector_type", "")))
    if arch == "mistral_contrastive":
        bad = sorted({t.type_name for t in g.tensors if t.type_id not in CLIPSTRAL_TYPES})
        if bad:
            return dict(kind="embed", ok=False, why=f"cuantización no soportada ({', '.join(bad)})", arch=arch)
        return dict(kind="embed", ok=True, iq3=False, arch=arch)
    if stot > 1:
        if arch != "qwen4exp":
            return dict(kind="model", ok=False, why=f"dividido en {stot} archivos")
        missing = [s.name for s in siblings if not s.is_file()]
        if missing:
            return dict(kind="model", ok=False, why=f"falta parte {', '.join(missing)}", arch=arch)
    elif int(meta.get("split.count", 1) or 1) > 1 and arch != "qwen4exp":
        return dict(kind="model", ok=False, why=f"dividido en {meta['split.count']} archivos")
    if arch == "qwen4exp":
        tensors = list(g.tensors)
        if stot > 1:
            for sib in siblings[1:]:
                try:
                    tensors.extend(GGUFFile(sib).tensors)
                except (OSError, ValueError) as e:
                    return dict(kind="model", ok=False, why=f"no se puede leer {sib.name} ({e})", arch=arch)
        err = mdl.qwen4_check_tensors(tensors)
        if err:
            return dict(kind="model", ok=False, why=err, arch=arch)
        return dict(kind="model", ok=True, iq3=False, arch=arch)
    if arch == "qwen35":
        bad_m = sorted({
            t.type_name for t in g.tensors
            if len(t.shape) == 2 and t.name != "token_embd.weight" and t.type_id not in QWEN35_MATS
        })
        embd_t = next((t for t in g.tensors if t.name == "token_embd.weight"), None)
        if (meta.get("qwen35.attention.key_length"), meta.get("qwen35.ssm.state_size"), meta.get("qwen35.ssm.conv_kernel")) != (256, 128, 4):
            return dict(kind="model", ok=False, why="geometría qwen35 no soportada")
        if bad_m or (embd_t is not None and embd_t.type_id not in QWEN35_EMBD):
            return dict(kind="model", ok=False, why=f"cuantización no soportada ({', '.join(bad_m) or embd_t.type_name})")
        return dict(kind="model", ok=True, iq3=False, arch=arch)
    if arch in ("lfm2moe", "lfm2"):
        bad_m = sorted({t.type_name for t in g.tensors if len(t.shape) == 2 and t.type_id not in LFM2_MATS})
        experts = [t for t in g.tensors if t.name.endswith("_exps.weight") and len(t.shape) == 3]
        bad_e = sorted({t.type_name for t in experts if t.type_id not in LFM2_EXPERTS})
        if bad_m or bad_e:
            return dict(kind="model", ok=False, why=f"cuantización no soportada ({', '.join(bad_m + bad_e)})")
        return dict(kind="model", ok=True, iq3=False, arch=arch)
    experts = [t for t in g.tensors if t.name.endswith("_exps.weight") and len(t.shape) == 3]
    bad = sorted({t.type_name for t in experts if t.type_id not in EXPERT_TYPES})
    if not experts or bad:
        return dict(kind="model", ok=False, why=f"expertos en {', '.join(bad) or '?'}")
    return dict(kind="model", ok=True, iq3=any(t.type_id == 18 for t in experts), arch=arch)


def scan():
    seen, models, projectors = set(), [], []
    for where, root in model_folders():
        candidates = [(None, p) for p in ggufs(root)] + [(lbl, p) for lbl, p in mdl.ollama_ggufs(root)]
        for label, p in candidates:
            key = os.path.normcase(str(p.resolve()))
            if key in seen:
                continue
            seen.add(key)
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if sz < 100 * MIB:
                continue
            c = classify(p)
            if not c:
                continue
            if c["kind"] == "mmproj":
                if c["ok"]:
                    projectors.append(p)
                continue
            if c["kind"] == "embed":
                continue
            sno, stot, stem, siblings = mdl.split_info(p)
            if stot > 1 and sno != 1:
                continue
            tot_sz = sum(s.stat().st_size for s in siblings if s.is_file()) if stot > 1 else sz
            models.append(dict(c, path=p, name=label or (stem if stot > 1 else p.name), where=where, size=tot_sz))
    return models, projectors


def projector_for(model: Path, projectors: list[Path]):
    near = [p for p in projectors if p.parent == model.parent]
    return (near or projectors or [None])[0]


def quant_tag(name: str) -> str:
    m = re.search(r"(UD-[A-Z0-9_]+|AD-[A-Z0-9_]+|IQ[0-9]_[A-Z0-9]+|Q[0-9]_[A-Z0-9_]+)", name, re.I)
    return m.group(1).upper() if m else "GGUF"


def download_file(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "litor"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        r = urllib.request.urlopen(req, timeout=60, context=ssl.create_default_context())
    except OSError as e:
        print(f"  {ERR}Error de descarga: {e}{RST}")
        return False
    with r:
        if have and r.status != 206:
            have = 0
        total = have + int(r.headers.get("Content-Length", 0))
        free = shutil.disk_usage(dest.parent).free
        if total - have > free:
            print(f"  {ERR}Espacio insuficiente: faltan {(total - have) / GIB:.1f} GB (libres: {free / GIB:.1f} GB){RST}")
            return False
        t0, done, last = time.time(), have, 0.0
        try:
            with open(part, "ab" if have else "wb") as f:
                while chunk := r.read(4 * MIB):
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last > 0.35 or done == total:
                        last = now
                        rate = (done - have) / max(now - t0, 1e-3)
                        pct = (done / total * 100.0) if total else 0.0
                        bar_n = int(pct // 4)
                        bar = "█" * bar_n + "░" * (25 - bar_n)
                        print(f"\r  {ACCENT}{bar}{RST} {pct:5.1f}%  {done / GIB:.2f}/{total / GIB:.2f} GB  {rate / MIB:.0f} MB/s   ", end="", flush=True)
        except OSError as e:
            print(f"\n  {ERR}Descarga interrumpida ({e}). Reintentá para continuar.{RST}")
            return False
    print(flush=True)
    if total and done < total:
        return False
    part.replace(dest)
    return True


def draw_header(card: dict, subtitle: str) -> None:
    clear_screen()
    ram_txt = ""
    try:
        import psutil
        ram_txt = f" · RAM {psutil.virtual_memory().total / GIB:.0f} GB"
    except Exception:
        pass
    ver = upd.current_version(HOME)
    print(f"\n  {ACCENT}{BOLD}LITOR v{ver}{RST}  {MUTED}Inferencia GPU local · Sin telemetría{RST}")
    print(f"  {MUTED}──────────────────────────────────────────────────────────────{RST}")
    print(f"  {BOLD}GPU:{RST} {card['name']} ({card['vram'] / 1024:.0f} GB VRAM){ram_txt}")
    print(f"  {ACCENT}{BOLD}{subtitle}{RST}\n")


def tui_menu(card: dict, title: str, items: list[tuple[str, str]], initial: int = 0, footer: str = "") -> int:
    idx = max(0, min(initial, len(items) - 1))
    if not sys.stdin.isatty():
        return idx
    while True:
        draw_header(card, title)
        for i, (label, desc) in enumerate(items):
            if i == idx:
                print(f"  {BG_SEL}{ACCENT}{BOLD} ▸ {i + 1}. {label}{RST}{BG_SEL}  {RST}")
                if desc:
                    print(f"       {DIM}{desc}{RST}")
            else:
                print(f"     {MUTED}{i + 1}.{RST} {label}")
                if desc:
                    print(f"       {MUTED}{desc}{RST}")
        print(f"\n  {MUTED}──────────────────────────────────────────────────────────────{RST}")
        print(f"  {MUTED}↑/↓ Mover · Enter Confirmar · 1-{len(items)} Selección rápida · Esc Salir{RST}")
        if footer:
            print(f"  {MUTED}{footer}{RST}")
        k = read_key()
        if k == "UP":
            idx = (idx - 1) % len(items)
        elif k == "DOWN":
            idx = (idx + 1) % len(items)
        elif k == "ENTER":
            return idx
        elif k == "ESC":
            raise KeyboardInterrupt
        elif k.isdigit() and 1 <= int(k) <= len(items):
            return int(k) - 1


def find_engine_exe(card: dict) -> Path | None:
    fast = card["cc"] >= 8.6
    arch_dir = "sm86" if fast else "sm61"
    candidates = [
        HOME / "engine" / "litor-engine.exe",
        HOME / "engine" / arch_dir / "litor-engine.exe",
        HOME / "build" / arch_dir / "bin" / "litor-engine.exe",
        HOME / "build" / "sm86" / "bin" / "litor-engine.exe",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def find_vcvars64() -> Path | None:
    roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        for year in ("2022", "2026", "2019"):
            for ed in ("BuildTools", "Community", "Professional", "Enterprise"):
                cand = root / year / ed / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.is_file():
                    return cand
    return None


def build_engine(card: dict) -> Path | None:
    src = HOME / "engine"
    if not (src / "CMakeLists.txt").is_file():
        return None
    arch_num = int(round(card["cc"] * 10))
    arch_dir = "sm86" if card["cc"] >= 8.6 else "sm61"
    bdir = HOME / "build" / arch_dir
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    nvcc = shutil.which("nvcc")
    vcvars = find_vcvars64()
    if not cmake or not nvcc:
        print(f"\n  {ERR}Falta litor-engine.exe y no se encontró CMake/CUDA Toolkit en PATH.{RST}")
        print(f"  {MUTED}Instalá Visual Studio 2022 (C++), CMake, Ninja y CUDA Toolkit 12.x+, o bajá un release con engine/.{RST}")
        return None
    draw_header(card, f"Compilando litor-engine para SM{arch_num} (primera vez)")
    gen = ["-G", "Ninja"] if ninja else []
    cfg_cmd = f'"{cmake}" -S "{src}" -B "{bdir}" ' + (" ".join(gen) + " " if gen else "") + (
        f'-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={arch_num}'
    )
    bld_cmd = f'"{cmake}" --build "{bdir}" --target litor-engine'
    full = f'call "{vcvars}" && {cfg_cmd} && {bld_cmd}' if vcvars else f"{cfg_cmd} && {bld_cmd}"
    r = subprocess.call(["cmd", "/c", full], cwd=str(HOME))
    if r != 0:
        return None
    return find_engine_exe(card)


def find_vision_exe() -> Path | None:
    for p in (HOME / "engine" / "litor-vision.exe", HOME / "build" / "vision" / "bin" / "litor-vision.exe"):
        if p.is_file():
            return p
    return None


def engine_config(card: dict, model: Path, info: dict, mmproj: Path | None, profile: str, ctx: int, parallel: int = rp.DEFAULT_PARALLEL, turbo: bool = False, kv_mode: str = "q8"):
    exe = find_engine_exe(card)
    if exe is None:
        return None, None, 0
    arch = info.get("arch") or "inkling2"
    is_lfm2 = arch in ("lfm2moe", "lfm2")
    is_qwen35 = arch == "qwen35"
    is_qwen4 = arch == "qwen4exp"
    fast = card["cc"] >= 8.6
    gpu_mib = int(card["vram"] // rp.MIB) if card.get("vram") else None
    eff_par = rp.normalize_parallel(parallel, is_lfm2=is_lfm2, is_qwen35=is_qwen35, is_qwen4=is_qwen4)
    eff_ctx = rp.normalize_ctx(
        ctx, profile, is_lfm2=is_lfm2, fast_gpu=fast, is_qwen35=is_qwen35,
        model_bytes=model.stat().st_size, gpu_mib=gpu_mib, parallel=eff_par, is_qwen4=is_qwen4,
        kv_mode=kv_mode,
    )
    base_args = []
    if mmproj and not is_lfm2 and not is_qwen35 and not is_qwen4:
        base_args.append("--vision")
    if not is_qwen35 and not is_qwen4:
        base_args += ["--embed-swap", str(DATA / "palabras.txt")]
    args = rp.apply_runtime_args(
        base_args, str(model), profile, eff_ctx, model.stat().st_size,
        is_lfm2=is_lfm2, parallel=eff_par, is_qwen35=is_qwen35, turbo=turbo, is_qwen4=is_qwen4,
        kv_mode=kv_mode,
    )
    cache = 0 if (is_qwen35 or is_qwen4) else rp.conv_cache_mib(model.stat().st_size, profile)
    clean_stem = mdl.split_info(model)[2]
    tok = DATA / "tokenizer" / f"{clean_stem}-{model.stat().st_size}"
    lib_dirs = [str(exe.parent)]
    if (HOME / "engine").is_dir():
        lib_dirs.append(str(HOME / "engine"))
    cfg = {
        "exe": str(exe),
        "args": rp.strip_parallel_args(args),
        "env": rp.apply_runtime_env(
            {"CUDA_CACHE_MAXSIZE": "4294967296", "CUDA_VISIBLE_DEVICES": str(card["index"])},
            is_lfm2=is_lfm2, is_qwen35=is_qwen35, turbo=turbo, kv_mode=kv_mode, is_qwen4=is_qwen4,
        ),
        "cwd": str(DATA),
        "tokenizer": str(tok / "tokenizer"),
        "model_name": clean_stem if (is_lfm2 or is_qwen35 or is_qwen4) else "inkling-2-mini",
        "arch": arch,
        "fit_max_tokens": True,
        "answer_room": False,
        "log": str(LOG),
        "lib_dirs": lib_dirs,
        "vram_elastic": not is_lfm2 and not is_qwen35 and not is_qwen4,
        "model_dirs": [str(p) for _, p in model_folders()],
        "switch_on_request": False,
        "remember_model_in": str(SAVED),
    }
    if eff_par > 1:
        cfg["parallel"] = eff_par
    vis_exe = find_vision_exe()
    if mmproj and vis_exe and not is_lfm2 and not is_qwen35 and not is_qwen4:
        cfg["vision"] = {
            "exe": str(vis_exe),
            "mmproj": str(mmproj),
            "model": str(model),
            "gpu": True,
            "elastic": True,
            "elastic_idle_s": 120,
            "max_tokens": 1024,
            "elastic_mib": 1024,
        }
    return cfg, tok, cache


def running_port() -> int:
    for port in PORTS:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if json.loads(r.read()).get("service") == "litor":
                    return port
        except (OSError, ValueError):
            continue
    return 0


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def ensure_tokenizer(model: Path, tok: Path) -> None:
    if (tok / "tokenizer" / "tokenizer.json").is_file():
        return
    print(f"  {MUTED}Extrayendo tokenizador del GGUF (solo primera vez)...{RST}", flush=True)
    litor_tokenizer.extract(str(model), str(tok))


def choose_interactive(card: dict, saved: dict, argv: list[str]):
    extra_dirs: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--models-dir" and i + 1 < len(argv):
            p = os.path.abspath(os.path.expanduser(os.path.expandvars(argv[i + 1])))
            if Path(p).is_dir():
                extra_dirs.append(p)
            i += 2
            continue
        i += 1
    if extra_dirs:
        mdl.save_custom_model_dirs(DATA, mdl.load_custom_model_dirs(DATA) + extra_dirs)
    dropped = next((Path(a) for a in argv if a.lower().endswith(".gguf") and Path(a).is_file()), None)
    models, projectors = scan()
    good = sorted((m for m in models if m["ok"]), key=lambda m: (str(m["path"]) != saved.get("model"), m["size"]))

    if dropped:
        c = classify(dropped)
        if not c or c["kind"] != "model" or not c["ok"]:
            raise SystemExit(f"[LITOR] Modelo no compatible: {dropped.name}")
        model_path, info = dropped, c
    elif "--rapido" in argv and saved.get("model") and Path(saved["model"]).is_file():
        model_path = Path(saved["model"])
        info = classify(model_path) or saved.get("info") or {"arch": "inkling2"}
    elif "--rapido" in argv and good:
        model_path = good[0]["path"]
        info = {k: good[0][k] for k in ("kind", "ok", "iq3", "arch") if k in good[0]}
    else:
        while True:
            items = [
                (f"{m['name']}  [{quant_tag(m['name'])}]", f"{m['size'] / GIB:.1f} GB · {m['where']}")
                for m in good
            ]
            items.append(("Agregar carpeta de modelos personalizada", "Escanea cualquier ruta local (Unsloth, LM Studio, Ollama, disco D:, etc.)"))
            items.append(("Descargar modelo desde Hugging Face", "Ternary-Bonsai-2.5-27B · Inkling-2-Mini (UD-Q2_K_XL / UD-IQ3_XXS / UD-Q4_K_XL)"))
            init_idx = 0
            for idx_m, m in enumerate(good):
                if str(m["path"]) == saved.get("model"):
                    init_idx = idx_m
                    break
            pick = tui_menu(card, "Paso 1/2 · Elegí el modelo a ejecutar", items, initial=init_idx)
            if pick == len(good):
                clear_screen()
                draw_header(card, "Agregar carpeta de modelos personalizada")
                raw = input(f"  {BOLD}Ruta de carpeta:{RST} ").strip().strip('"')
                if raw:
                    cand = os.path.abspath(os.path.expanduser(os.path.expandvars(raw)))
                    if Path(cand).is_dir():
                        mdl.save_custom_model_dirs(DATA, mdl.load_custom_model_dirs(DATA) + [cand])
                        models, projectors = scan()
                        good = sorted((m for m in models if m["ok"]), key=lambda m: (str(m["path"]) != saved.get("model"), m["size"]))
                    else:
                        print(f"\n  {ERR}Carpeta no encontrada: {cand}{RST}")
                        time.sleep(1.5)
                continue
            if pick == len(good) + 1:
                dl_items = [(n, desc) for n, desc, _ in DOWNLOAD_CATALOG]
                d_idx = tui_menu(card, "Descargar modelo desde Hugging Face", dl_items, initial=0)
                fn, _, url = DOWNLOAD_CATALOG[d_idx]
                dest = MODELS / fn
                clear_screen()
                print(f"\n  {ACCENT}{BOLD}Descargando {fn}{RST}\n")
                if not download_file(url, dest):
                    raise SystemExit(1)
                if "inkling" in fn.lower() and not (MODELS / MMPROJ_FILE).is_file():
                    download_file(MMPROJ_URL, MODELS / MMPROJ_FILE)
                    if (MODELS / MMPROJ_FILE).is_file():
                        projectors.append(MODELS / MMPROJ_FILE)
                model_path = dest
                info = classify(dest) or {"arch": "inkling2", "ok": True, "kind": "model"}
                break
            model_path = good[pick]["path"]
            info = {k: good[pick][k] for k in ("kind", "ok", "iq3", "arch") if k in good[pick]}
            break

    saved_prof = rp.normalize_profile(saved.get("profile"))
    if "--rapido" in argv:
        profile = saved_prof
    else:
        prof_items = [
            (
                f"{rp.PROFILES[k]['label']} ({rp.PROFILES[k]['pct']}% del sistema)",
                f"{rp.PROFILES[k]['tag']} · Reserva VRAM {rp.PROFILES[k]['vram_reserve_mib']} MiB · Contexto {rp.PROFILES[k]['default_ctx'] // 1024}K",
            )
            for k in rp.PROFILE_ORDER
        ]
        init_p = rp.PROFILE_ORDER.index(saved_prof)
        p_idx = tui_menu(
            card,
            "Paso 2/2 · ¿Cuánto rendimiento del sistema entregar a LITOR?",
            prof_items,
            initial=init_p,
            footer="Podés cambiar modelo, perfil y ventana de contexto en vivo desde el panel web.",
        )
        profile = rp.PROFILE_ORDER[p_idx]

    arch_sel = info.get("arch") or ""
    is_lfm2 = arch_sel in ("lfm2moe", "lfm2")
    is_qwen35 = arch_sel == "qwen35"
    is_qwen4 = arch_sel == "qwen4exp"
    gpu_mib = int(card["vram"] // rp.MIB) if card.get("vram") else None
    par_hint = rp.normalize_parallel(saved.get("parallel", 2 if is_qwen35 else rp.DEFAULT_PARALLEL), is_lfm2=is_lfm2, is_qwen35=is_qwen35, is_qwen4=is_qwen4)
    kv_hint = "q4" if "--kv-q4" in argv else ("q8" if "--kv-q8" in argv else None)
    if kv_hint is None:
        for i in range(len(argv) - 1):
            if argv[i] == "--kv":
                kv_hint = rp.normalize_kv_mode(argv[i + 1])
                break
    if kv_hint is None:
        kv_hint = rp.normalize_kv_mode(saved.get("kv_mode"))
    ctx = rp.normalize_ctx(
        saved.get("ctx") if saved.get("profile") == profile else None,
        profile,
        is_lfm2=is_lfm2,
        fast_gpu=card["cc"] >= 8.6,
        is_qwen35=is_qwen35,
        model_bytes=model_path.stat().st_size if model_path.is_file() else 0,
        gpu_mib=gpu_mib,
        parallel=par_hint,
        is_qwen4=is_qwen4,
        kv_mode=kv_hint,
    )
    mmproj = None if (is_lfm2 or is_qwen35 or is_qwen4) else projector_for(model_path, projectors)
    return model_path, info, mmproj, profile, ctx


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
    if "-h" in argv or "--help" in argv:
        print("Usage: LITOR.bat [model.gguf] [--models-dir <dir>] [--rapido] [--red] [--turbo | --lossless] [--kv-q4 | --kv-q8] [--no-update-check] [--no-browser]")
        return 0
    enable_ansi()
    no_browser = bool(os.environ.get("LITOR_NO_BROWSER")) or ("--no-browser" in argv)
    DATA.mkdir(parents=True, exist_ok=True)
    if port := running_port():
        print(f"\n  {OK}LITOR ya está corriendo en http://127.0.0.1:{port}/{RST}")
        if not no_browser:
            webbrowser.open(f"http://127.0.0.1:{port}/")
        return 0
    cards = gpus()
    if not cards:
        print(f"\n  {ERR}No se detectó GPU NVIDIA o falta el driver.{RST}")
        return 1
    card = max(cards, key=lambda c: c["vram"])
    if card["cc"] < 6.1:
        print(f"\n  {ERR}GPU {card['name']} no soportada (requiere compute capability >= 6.1).{RST}")
        return 1
    if find_engine_exe(card) is None:
        if build_engine(card) is None:
            print(f"\n  {ERR}No se pudo preparar litor-engine.exe.{RST}")
            return 1
    if "--no-update-check" not in argv and os.environ.get("LITOR_NO_UPDATE_CHECK", "").strip() not in ("1", "true", "yes"):
        try:
            mgr = upd.UpdateManager(HOME, DATA)
            if mgr.status()["auto_check"]:
                ust = mgr.check(force=False, timeout=2.0)
                if ust["available"] and not ust["skipped"]:
                    if "--rapido" in argv or not sys.stdin.isatty():
                        print(f"\n  {WARN}Nueva versión disponible: {ust['latest_tag']} (actual v{ust['current']}) -> {ust['release_url']}{RST}")
                    else:
                        draw_header(card, f"Actualización disponible: {ust['latest_tag']} (actual v{ust['current']})")
                        sz = f" ({ust['asset_size'] / MIB:.0f} MB)" if ust["asset_size"] else ""
                        print(f"  {MUTED}Release:{RST} {ust['release_url']}{sz}")
                        print(f"  {MUTED}Tus chats (data/) y modelos (models/) NO se borran.{RST}\n")
                        ans = input(f"  {BOLD}¿Actualizar ahora? [s/N/i=ignorar versión]:{RST} ").strip().lower()
                        if ans == "i":
                            mgr.set_prefs(skip_version=ust["latest"])
                        elif ans in ("s", "si", "sí", "y", "yes"):
                            if ust["can_auto_update"]:
                                print(f"\n  {ACCENT}Descargando {ust['asset_name']}...{RST}")
                                mgr.start_download()
                                while True:
                                    cur_u = mgr.status()
                                    st_u = cur_u["state"]
                                    if st_u == "downloading":
                                        print(f"\r  {cur_u['pct']:5.1f}%  {cur_u['bytes_done'] / MIB:.1f}/{cur_u['bytes_total'] / MIB:.1f} MB  {cur_u['speed_bps'] / MIB:.1f} MB/s   ", end="", flush=True)
                                    elif st_u in ("verifying", "extracting"):
                                        print(f"\r  {st_u}...                                              ", end="", flush=True)
                                    elif st_u == "ready":
                                        print(f"\n  {OK}Actualización verificada. Aplicando y reiniciando...{RST}")
                                        extra = [a for a in ("--red", "--no-browser") if a in argv]
                                        mgr.apply_staged(os.getpid(), extra)
                                        return 0
                                    elif st_u == "error":
                                        print(f"\n  {ERR}Error actualizando: {cur_u['error']}{RST}")
                                        time.sleep(2.0)
                                        break
                                    else:
                                        break
                                    time.sleep(0.4)
                            elif ust["can_git_pull"]:
                                try:
                                    res_g = mgr.git_pull_update()
                                    print(f"\n  {OK}Repositorio actualizado ({res_g.get('message') or 'ok'}).{RST}")
                                    time.sleep(1.5)
                                except Exception as e:
                                    print(f"\n  {ERR}No se pudo actualizar vía git: {e}{RST}")
                                    time.sleep(2.0)
                            else:
                                webbrowser.open(ust["release_url"])
        except Exception:
            pass
    saved = load_json(SAVED, {})
    try:
        model, info, mmproj, profile, ctx = choose_interactive(card, saved, argv)
    except KeyboardInterrupt:
        print(f"\n  {MUTED}Cancelado.{RST}")
        return 0

    arch_sel = info.get("arch") or ""
    is_lfm2 = arch_sel in ("lfm2moe", "lfm2")
    is_qwen35 = arch_sel == "qwen35"
    is_qwen4 = arch_sel == "qwen4exp"
    parallel = rp.normalize_parallel(saved.get("parallel", 2 if is_qwen35 else rp.DEFAULT_PARALLEL), is_lfm2=is_lfm2, is_qwen35=is_qwen35, is_qwen4=is_qwen4)
    turbo = True if "--turbo" in argv else (False if "--lossless" in argv else bool(saved.get("turbo", False)))
    kv_arg = "q4" if "--kv-q4" in argv else ("q8" if "--kv-q8" in argv else None)
    if kv_arg is None:
        for i in range(len(argv) - 1):
            if argv[i] == "--kv":
                kv_arg = rp.normalize_kv_mode(argv[i + 1])
                break
    kv_mode = "q8" if is_lfm2 else (kv_arg if kv_arg is not None else rp.normalize_kv_mode(saved.get("kv_mode")))
    if is_qwen4 and int(ctx) > 524288 and (card.get("vram", 0) // rp.MIB) <= 18000:
        kv_mode = "q4"
    saved.update(
        model=str(model),
        info=info,
        mmproj=str(mmproj) if mmproj else None,
        profile=profile,
        ctx=ctx,
        parallel=parallel,
        turbo=turbo,
        kv_mode=kv_mode,
    )
    SAVED.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    cfg, tok, cache = engine_config(card, model, info, mmproj, profile, ctx, parallel, turbo=turbo, kv_mode=kv_mode)
    if cfg is None:
        print(f"\n  {ERR}Falta el binario litor-engine.exe. Compilá engine/ o usá un release completo.{RST}")
        return 1
    ensure_tokenizer(model, tok)
    CONFIG.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    port = next((p for p in PORTS if port_free(p)), 0)
    if not port:
        print(f"\n  {ERR}No hay puertos libres entre {PORT} y {PORT + 9}.{RST}")
        return 1
    host = "0.0.0.0" if "--red" in argv else "127.0.0.1"
    p_info = rp.PROFILES[profile]
    draw_header(card, "Iniciando motor LITOR")
    print(f"  {BOLD}Modelo:{RST}   {model.name} [{quant_tag(model.name)}]")
    print(f"  {BOLD}Perfil:{RST}   {p_info['label']} ({p_info['pct']}% · reserva VRAM {p_info['vram_reserve_mib']} MiB)")
    print(f"  {BOLD}Contexto:{RST} {ctx // 1024}K tokens · {parallel} paralelo(s)")
    if cache:
        print(f"  {BOLD}Caché:{RST}    {cache / 1024:.1f} GB RAM")
    print(f"  {BOLD}URL:{RST}      {ACCENT}http://{('127.0.0.1' if host == '0.0.0.0' else host)}:{port}/{RST}\n")
    print(f"  {MUTED}Cargando pesos en la GPU... cerrá esta ventana para apagar LITOR.{RST}\n", flush=True)

    env = dict(os.environ, PYTHONUTF8="1", CUDA_CACHE_MAXSIZE="4294967296", PYTHONPATH=str(HOME))
    cmd = [
        sys.executable,
        str(HOME / "server" / "server.py"),
        "--engine", "litor",
        "--config", str(CONFIG),
        "--port", str(port),
        "--host", host,
    ] + ([] if no_browser else ["--open"])
    try:
        return subprocess.call(cmd, cwd=str(HOME), env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
