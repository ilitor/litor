from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Iterable, Mapping

FAMILY = "deepseek41"
ENGINE_NAMES = ("litor-dsv41", "litor-dsv41.exe")

MODEL_NAMES = frozenset({"ist-das-2.00bpw", "ist-das-2.25bpw", "ist-das-1.75bpw", "ista-das-coder", "ud-q8_k_xl",
                         "deepseek-v4.1-flash", "deepseek41", "deepseek"})

TAG = "deepseek-v4.1-flash"

_FILE = re.compile(r"^(?:dspark-)?DeepSeek-V4[._]?1-Flash[-_].*\.gguf$", re.I)
_DIR_ENTRIES = 200
_GGUF_HEAD = 1 << 20

REFUSED = "{name} is a DeepSeek model. This version of Litor no longer runs DeepSeek models, so it was not started."
FILES_STAY = "Its files are still on this computer: {size} in {folder}. Nothing was changed or deleted."
NEXT = ("Choose a Qwen model to run instead. If you no longer need the DeepSeek files, you can delete that folder "
        "to free the space.")

ROW = "DeepSeek - no longer supported."
ROW_FILES = "DeepSeek - no longer supported. {size} in {folder}."

NOT_OFFERED = "Litor no longer offers DeepSeek models. Run `litor launch` to choose one of the Qwen models."

OWN_FILES = ("These are DeepSeek model files ({size} in {folder}). This version of Litor no longer runs DeepSeek models; "
             "nothing in the folder was changed. Choose a Qwen model instead.")
OWN_FILES_NOSIZE = ("These are DeepSeek model files (in {folder}). This version of Litor no longer runs DeepSeek models; "
                    "nothing in the folder was changed. Choose a Qwen model instead.")

SERVER = ("[litor] this config runs a DeepSeek model ({why}). This version of Litor no longer runs DeepSeek models, so the "
          "server stops here. The model files were not changed.")

LEFT_AS_IS = "{name}: a DeepSeek model, left as it is (this version of Litor no longer runs DeepSeek models)."

WHY = {"arch": "arch deepseek41", "engine": "engine litor-dsv41", "tokenizer": "DeepSeek tokenizer", "gguf": "DeepSeek model file",
       "name": "DeepSeek model name"}

def is_name(word: Any) -> bool:
    if not isinstance(word, str) or not word.strip():
        return False
    w = word.strip().lower()
    return w in MODEL_NAMES or w.startswith(TAG) or w.startswith("deepseek-v4")

def is_file_name(name: Any) -> bool:
    return isinstance(name, str) and bool(_FILE.match(Path(name).name))

def gguf_arch(path: Any) -> str | None:
    try:
        with open(path, "rb") as f:
            head = f.read(_GGUF_HEAD)
    except (OSError, TypeError, ValueError):
        return None
    if len(head) < 24 or head[:4] != b"GGUF":
        return None
    try:
        pos = 8 + 8
        (n_kv,) = struct.unpack_from("<Q", head, pos)
        pos += 8
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        for _ in range(min(n_kv, 64)):
            (klen,) = struct.unpack_from("<Q", head, pos)
            pos += 8
            key = head[pos:pos + klen].decode("utf-8", "replace")
            pos += klen
            (vtype,) = struct.unpack_from("<I", head, pos)
            pos += 4
            if vtype == 8:
                (slen,) = struct.unpack_from("<Q", head, pos)
                pos += 8
                value = head[pos:pos + slen].decode("utf-8", "replace")
                pos += slen
                if key == "general.architecture":
                    return value
            elif vtype in sizes:
                pos += sizes[vtype]
            else:
                return None
            if pos > len(head):
                return None
    except (struct.error, ValueError):
        return None
    return None

def _tokenizer_pre(cfg: Mapping) -> str | None:
    tok = cfg.get("tokenizer")
    if not isinstance(tok, str) or not tok:
        return None
    try:
        with open(Path(tok) / "tokenizer.json", "rb") as f:
            data = f.read(_GGUF_HEAD)
        pre = json.loads(data.decode("utf-8")).get("pre")
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    return pre if isinstance(pre, str) else None

def config_reason(cfg: Any) -> str | None:
    if not isinstance(cfg, Mapping):
        return None
    arch = cfg.get("arch")
    if isinstance(arch, str) and arch.strip().lower().startswith("deepseek"):
        return "arch"
    exe = cfg.get("exe")
    if isinstance(exe, str) and re.split(r"[\\/]", exe)[-1].lower() in ENGINE_NAMES:
        return "engine"
    if isinstance(cfg.get("model_name"), str) and is_name(cfg["model_name"]):
        return "name"
    if not arch:
        pre = _tokenizer_pre(cfg)
        if pre and pre.lower().startswith("deepseek"):
            return "tokenizer"
    return None

def read_config(path: Any) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None

def config_file_reason(path: Any) -> str | None:
    stem = Path(str(path)).stem.lower() if path else ""
    if stem.startswith("litor-" + TAG):
        return "name"
    return config_reason(read_config(path))

def folder_reason(path: Any) -> str | None:
    try:
        p = Path(path)
        if p.is_file():
            if is_file_name(p.name):
                return "name"
            arch = gguf_arch(p)
            return "gguf" if arch and arch.lower().startswith("deepseek") else None
        if not p.is_dir():
            return None
        first = None
        with os.scandir(p) as it:
            for i, entry in enumerate(it):
                if i >= _DIR_ENTRIES:
                    break
                if is_file_name(entry.name):
                    return "name"
                if first is None and entry.name.lower().endswith(".gguf") and entry.is_file():
                    first = entry.path
        if first:
            arch = gguf_arch(first)
            return "gguf" if arch and arch.lower().startswith("deepseek") else None
    except OSError:
        return None
    return None

def _top_files(folder: Path) -> tuple[int, int]:
    total = count = 0
    try:
        with os.scandir(folder) as it:
            for i, entry in enumerate(it):
                if i >= _DIR_ENTRIES:
                    break
                try:
                    if entry.is_file():
                        total += entry.stat().st_size
                        count += 1
                except OSError:
                    continue
    except OSError:
        pass
    return total, count

def _pack_model_dir(pack: Path) -> Path | None:
    try:
        with open(pack / "ds4.txt", "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i > 400:
                    break
                if line.startswith("model_dir "):
                    return Path(line[len("model_dir "):].strip())
    except OSError:
        return None
    return None

def config_folders(cfg: Mapping) -> list[Path]:
    args = [str(x) for x in (cfg.get("args") or []) if isinstance(x, (str, int, float))]
    out: list[Path] = []
    for flag in ("--pack", "--model"):
        if flag in args and args.index(flag) + 1 < len(args):
            p = Path(args[args.index(flag) + 1])
            model_dir = _pack_model_dir(p) if flag == "--pack" else None
            for q in (model_dir, p if p.is_dir() else p.parent if p.is_file() else None):
                if q is not None and q.is_dir() and q not in out:
                    out.append(q)
    return out

def where(folders: Iterable[Path]) -> tuple[str, int] | None:
    folders = list(folders)
    total, names = 0, []
    for f in folders:
        size, count = _top_files(f)
        if count:
            total += size
            names.append(str(f))
    return (" and ".join(names), total) if names else None

def size_words(n: int) -> str:
    gb = max(n, 0) / 1e9
    return f"{gb:.0f} GB" if gb >= 10 else f"{gb:.1f} GB"

_LABELS = {"ist-das-2.00bpw": "ISTA-DAS 2.00 bpw", "ist-das-2.25bpw": "ISTA-DAS 2.25 bpw", "ist-das-1.75bpw": "ISTA-DAS 1.75 bpw",
           "ista-das-coder": "ISTA-DAS Coder", "ud-q8_k_xl": "Unsloth UD-Q8_K_XL", "ud-iq1_s": "Unsloth UD-IQ1_S", "ud-iq1_m": "Unsloth UD-IQ1_M"}

def title(cfg: Mapping | None = None, path: Any = None) -> str:
    stem = Path(str(path)).stem.lower() if path else ""
    head = "litor-" + TAG + "-"
    if stem.startswith(head):
        size = stem[len(head):]
        return "DeepSeek-V4.1-Flash " + _LABELS.get(size, size.upper())
    return "DeepSeek-V4.1-Flash"

def refusal(cfg: Mapping | None, name: str | None = None) -> str:
    title = name or (cfg or {}).get("model_name") or "This model"
    lines = [REFUSED.format(name=title)]
    found = where(config_folders(cfg)) if isinstance(cfg, Mapping) else None
    if found:
        lines.append(FILES_STAY.format(size=size_words(found[1]), folder=found[0]))
    lines.append(NEXT)
    return " ".join(lines)

def row_line(cfg: Mapping | None) -> str:
    found = where(config_folders(cfg)) if isinstance(cfg, Mapping) else None
    return ROW_FILES.format(size=size_words(found[1]), folder=found[0]) if found else ROW

def own_files(path: Any) -> str:
    p = Path(path)
    folder = p if p.is_dir() else p.parent
    found = where([folder])
    return OWN_FILES.format(size=size_words(found[1]), folder=found[0]) if found else OWN_FILES_NOSIZE.format(folder=folder)

def server_line(reason: str) -> str:
    return SERVER.format(why=WHY.get(reason, reason))

def left_as_is(name: str) -> str:
    return LEFT_AS_IS.format(name=name)
