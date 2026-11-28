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

def neutral_profile_if_other_shape(shipped, first_shard, pack, GGUFFile, say=print):
    import struct
    try:
        meta = GGUFFile(first_shard).metadata
        n_layer = next(int(v) for k, v in meta.items() if k.endswith(".block_count"))
        n_expert = next(int(v) for k, v in meta.items() if k.endswith(".expert_count"))
        blob = Path(shipped).read_bytes()[:24]
        _ver, have_l, have_e, _slots, _n = struct.unpack_from("<5I", blob, 4)
        if blob[:4] == b"STRP" and (have_l, have_e) == (n_layer, n_expert):
            return Path(shipped)
        out = Path(pack) / f"expert-profile-{n_layer}x{n_expert}.bin"
        if not out.exists():
            ranked = [(layer, e) for e in range(n_expert) for layer in range(n_layer)]
            table = [[-1] * n_expert for _ in range(n_layer)]
            for slot, (layer, e) in enumerate(ranked):
                table[layer][e] = slot
            with open(out, "wb") as f:
                f.write(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
                for layer, e in ranked:
                    f.write(struct.pack("<HH", layer, e))
                for layer in range(n_layer):
                    f.write(struct.pack("<%di" % n_expert, *table[layer]))
        say("  This model's shape differs from Flash-Next, so a neutral expert profile is used.")
        return out
    except (OSError, ValueError, StopIteration, struct.error):
        return Path(shipped)

