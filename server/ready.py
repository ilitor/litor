from __future__ import annotations

import json
import os
from pathlib import Path

def remove_if_owned(path: Path, instance_id: str) -> None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("instance_id") == instance_id and data.get("pid") == os.getpid():
            path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass
