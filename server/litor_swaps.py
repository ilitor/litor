from __future__ import annotations

import json
from pathlib import Path

FORMS = (lambda w: w, lambda w: " " + w, lambda w: w[:1].upper() + w[1:], lambda w: " " + w[:1].upper() + w[1:],
         str.upper, lambda w: " " + w.upper())
MAX_PAIRS = 50

def load(path: Path) -> dict:
    try:
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"pairs": [], "report": [], "rows": 0}

