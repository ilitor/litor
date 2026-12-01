from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Union

PathLike = Union[str, "os.PathLike[str]"]

PATIENCE_S = 5.0
STEP_S = 0.02

def replace(src: PathLike, dst: PathLike, *, patience: float = PATIENCE_S, sleep=time.sleep, clock=time.monotonic) -> None:
    deadline = clock() + patience
    step = STEP_S
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or clock() >= deadline:
                raise
            sleep(step)
            step = min(step * 1.5, 0.25)

def write_text(path: PathLike, text: str, *, encoding: str = "utf-8") -> None:
    target = Path(path)
    tmp = target.with_suffix(target.suffix + ".tmp") if target.suffix else target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    replace(tmp, target)
