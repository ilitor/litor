from __future__ import annotations

import os
from pathlib import Path
from typing import Union

PathLike = Union[str, "os.PathLike[str]"]

PATIENCE_S = 5.0
STEP_S = 0.02

def write_text(path: PathLike, text: str, *, encoding: str = "utf-8") -> None:
    target = Path(path)
    tmp = target.with_suffix(target.suffix + ".tmp") if target.suffix else target.with_name(target.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    replace(tmp, target)
