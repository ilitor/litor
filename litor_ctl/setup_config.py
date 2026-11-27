from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UMA_WIN_RESERVE_MIB = 700

@dataclass
class SetupInputs:
    a: Any = None
    adopted: Any = None
    chosen: Any = None
    cuda_tk: Any = None
    draft_vocab: Any = None
    eng: Any = None
    engine_ver: Any = None
    esp: Any = None
    fam: Any = None
    family: Any = None
    gpu: Any = None
    hip: Any = None
    in_budget: Any = None
    lib_dirs: Any = None
    low_ram: Any = None
    meta: Any = None
    mmproj: Any = None
    model: Any = None
    model_args: Any = None
    models_dir: Any = None
    multi: Any = None
    pack: Any = None
    ple: Any = None
    port: Any = None
    q4_split: Any = None
    ram: Any = None
    reader: Any = None
    ready: Any = None
    rope_scale: Any = None
    rt: Any = None
    scaling: Any = None
    shards: Any = None
    tag: Any = None
    vision: Any = None
    ctx: Any = None
    kv: Any = None
    resident: Any = None
    budget: Any = None
    GGUFFile: Any = None

@dataclass
class SetupConfig:
    cfg: dict
    cfg_path: Path
    cal: Any
    args: list
    ctx: int
    kv: str
    resident: bool

