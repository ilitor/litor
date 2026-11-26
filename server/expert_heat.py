from __future__ import annotations

import os
import struct

MAX_LAYERS = 512
MAX_EXPERTS = 4096
MAX_PAIRS = 1 << 20
DEFAULT_EVERY_MIN = 10

_cache: dict = {}

def parse(blob: bytes) -> dict | None:
    if len(blob) < 24 or blob[:4] != b"STRP":
        return None
    _, nl, ne, _, n = struct.unpack_from("<5I", blob, 4)
    if not (0 < nl <= MAX_LAYERS and 0 < ne <= MAX_EXPERTS and n <= min(MAX_PAIRS, nl * ne)) or len(blob) < 24 + 4 * n:
        return None
    rank = [-1] * (nl * ne)
    ranked = 0
    for layer, expert in struct.iter_unpack("<HH", blob[24:24 + 4 * n]):
        if layer < nl and expert < ne and rank[layer * ne + expert] < 0:
            rank[layer * ne + expert] = ranked
            ranked += 1
    return {"layers": nl, "experts": ne, "ranked": ranked, "rank": rank}

