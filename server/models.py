from __future__ import annotations

import json
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

RUNS = {"F32", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q5_0", "Q8_0", "IQ4_NL", "IQ4_XS"}
EMBEDS = {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q5_0", "Q5_1", "Q8_0", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
          "IQ3_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "BF16"}
SPLIT = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
DEPTH = 5

INKLING_EXPERTS = {6, 7, 8, 12, 13, 16, 17, 18, 19, 20, 22, 39, 40, 42}
LFM2_MATS = {0, 1, 2, 6, 8, 11, 12, 13, 14, 20, 23, 30}
LFM2_EXPERTS = {8, 12, 13, 14}
CLIPSTRAL_TYPES = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42}

def hf_hub_dir() -> Path | None:
    env = os.environ.get
    p = env("HF_HUB_CACHE") or (Path(env("HF_HOME")) / "hub" if env("HF_HOME") else Path.home() / ".cache" / "huggingface" / "hub")
    p = Path(p)
    return p if p.is_dir() else None

def inkling_args(iq3: bool) -> list[str]:
    del iq3
    return []

@dataclass
class Model:
    id: str
    path: Path
    size: int
    arch: str = ""
    kind: str = "chat"
    mtp: bool = False
    vocab: int = 0
    embd: int = 0
    why: str = ""
    iq3: bool = False

def lmstudio_dir() -> Path | None:
    home = Path.home() / ".lmstudio"
    try:
        folder = json.loads((home / "settings.json").read_text(encoding="utf-8")).get("downloadsFolder")
    except (OSError, ValueError, AttributeError):
        folder = None
    path = Path(folder) if folder else home / "models"
    return path if path.is_dir() else None

