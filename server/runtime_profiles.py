from __future__ import annotations

import subprocess

GIB = 1 << 30
MIB = 1 << 20
_GPU_VRAM_MIB: int | None = None


