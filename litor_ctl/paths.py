from __future__ import annotations

import os
from pathlib import Path

def state_base(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    environ = os.environ if environ is None else environ
    windows = os.name == "nt" if windows is None else windows
    home = Path.home() if home is None else home
    if windows:
        local = environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        return Path(local) / "Litor"
    return Path(environ.get("XDG_STATE_HOME") or str(home / ".local" / "state")) / "litor"
