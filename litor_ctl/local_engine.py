from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from litor_ctl import engine_component as ec
ADD_TIMEOUT_S = 10.0
LOCAL_SUFFIX = "-local"

_LIB = re.compile(r"\.(so(\.\d+)*|dll|dylib)$", re.IGNORECASE)
_HELPERS = ("litor-vision", "litor-vision.exe", "litor-vision-hip", "litor-vision-hip.exe", "litor-vision-sycl", "litor-vision-sycl.exe")

def _build_record(folder: Path) -> dict:
    try:
        data = json.loads((folder / "BUILD.json").read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

