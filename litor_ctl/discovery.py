from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path

def _windows(windows: bool | None) -> bool:
    return os.name == "nt" if windows is None else windows

def _home(home: Path | None) -> Path:
    return Path.home() if home is None else Path(home)

def components_dir(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    from litor_ctl import engine_component
    return engine_component.components_dir(environ, windows=windows, home=home)

def app_install_dir(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    return components_dir(environ, windows=windows, home=home).parent / "install"

def app_settings_file(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    return components_dir(environ, windows=windows, home=home).parent / "app-settings.json"

def in_app_mode(environ=None) -> bool:
    return bool((os.environ if environ is None else environ).get("LITOR_SETTINGS_FILE"))

def documents_dirs(environ=None, *, windows: bool | None = None, home: Path | None = None) -> list[Path]:
    environ = os.environ if environ is None else environ
    home = _home(home)
    out: list[Path] = []
    explicit = environ.get("LITOR_DOCUMENTS_DIR")
    if explicit:
        out.append(Path(explicit))
    if _windows(windows):
        user = Path(environ.get("USERPROFILE") or str(home))
        out += [user / "Documents"]
        for key in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
            if environ.get(key):
                out.append(Path(environ[key]) / "Documents")
    else:
        xdg = environ.get("XDG_DOCUMENTS_DIR")
        if xdg:
            out.append(Path(xdg))
        out.append(home / "Documents")
    found: list[Path] = []
    for d in out:
        if d not in found:
            found.append(d)
    return found

def _read_json(path: Path) -> dict:
    try:
        with path.open("rb") as stream:
            data = json.loads(stream.read(1024 * 1024).decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}

def in_trash(path: str | os.PathLike) -> bool:
    parts = [x.lower() for p in Path(path).parts for x in str(p).split("\\")]
    for i, x in enumerate(parts):
        if x in (".trash", "$recycle.bin", "recycler", "$recycle.bin.old") or x.startswith(".trash-"):
            return True
        if x == "trash" and i + 1 < len(parts) and parts[i + 1] in ("files", "info", "expunged"):
            return True
    return False

def _installs_in(settings: dict) -> list[Path]:
    items = settings.get("installs")
    found: list[Path] = []
    for raw in (items if isinstance(items, list) else [])[:20]:
        if isinstance(raw, str) and raw:
            p = Path(raw).expanduser()
            if p.is_absolute() and p not in found and not in_trash(p):
                found.append(p)
    return found

def own_settings_file(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    environ = os.environ if environ is None else environ
    if environ.get("LITOR_SETTINGS_FILE"):
        return Path(environ["LITOR_SETTINGS_FILE"])
    home = _home(home)
    if _windows(windows):
        return Path(environ.get("APPDATA") or str(home / "AppData" / "Roaming")) / "Litor" / "settings.json"
    return Path(environ.get("XDG_CONFIG_HOME") or str(home / ".config")) / "litor" / "settings.json"

def has_configs(directory: Path) -> bool:
    try:
        return directory.is_dir() and any(_is_config(p) for p in directory.iterdir())
    except OSError:
        return False

def _is_config(path: Path) -> bool:
    n = path.name
    return n.startswith("litor-") and n.endswith(".json") and not n.endswith(".shared-settings.json") and len(n) > len("litor-.json")

def config_files(directory: Path) -> list[Path]:
    try:
        return sorted(p for p in directory.iterdir() if _is_config(p))
    except OSError:
        return []

def _data_dir_entry(file: Path) -> tuple[str, float] | None:
    data = _read_json(file)
    folder = data.get("data_dir")
    if not isinstance(folder, str) or not folder:
        return None
    at = data.get("data_dir_at")
    if isinstance(at, bool) or not isinstance(at, (int, float)) or at <= 0:
        try:
            at = file.stat().st_mtime
        except OSError:
            at = 0.0
    return folder, float(at)

def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))

def _write_data_dir(file: Path, folder: str, at: float) -> bool:
    try:
        current = _read_json(file)
        current["data_dir"], current["data_dir_at"] = folder, at
        file.parent.mkdir(parents=True, exist_ok=True)
        temp = file.with_name(f"{file.name}.{os.getpid()}.tmp")
        temp.write_text(json.dumps(current, indent=1), encoding="utf-8")
        os.replace(temp, file)
        return True
    except OSError:
        return False

def data_dir_choices(*, environ=None, windows: bool | None = None, home: Path | None = None) -> list[tuple[Path, str]]:
    environ = os.environ if environ is None else environ
    out: list[tuple[Path, str]] = []
    own = _data_dir_entry(own_settings_file(environ, windows=windows, home=home))
    app = None if in_app_mode(environ) else _data_dir_entry(app_settings_file(environ, windows=windows, home=home))
    entries = [(Path(e[0]), src, e[1]) for e, src in ((own, "settings"), (app, "app")) if e]
    entries.sort(key=lambda x: -x[2])
    out.extend((p, src) for p, src, _ in entries)
    if not in_app_mode(environ):
        for d in documents_dirs(environ, windows=windows, home=home):
            out.append((d / "Litor", "documents"))
    return out

def _holds_models(folder: Path) -> bool:
    try:
        return any((folder / sub).is_dir() and any((folder / sub).iterdir()) for sub in ("Models", "models", "packs"))
    except OSError:
        return False

def _flag_value(args: list[str], flag: str) -> str | None:
    try:
        i = args.index(flag)
    except ValueError:
        return None
    return args[i + 1] if i + 1 < len(args) else None

@dataclass
class Missing:
    kind: str
    label: str
    path: Path
    gb: float | None

def _mtp_ready(path: Path) -> bool:
    return (path / "experts.bin").exists() or (path.is_file() and path.exists())

def _models_chain(first: Path) -> tuple[Path, list[Path]]:
    chain = [first]
    while chain[-1].parent != chain[-1] and chain[-1].parent.name.lower() == "models" and len(chain) < 512:
        chain.append(chain[-1].parent)
    if len(chain) == 1:
        return first.parent, chain
    for i, models in enumerate(chain):
        data = models.parent
        if (data / "packs").is_dir() or (data / "mtp").is_dir():
            return data, chain[:i + 1]
    return chain[-1].parent, chain

def data_dir_of(fp: Footprint) -> Path | None:
    if fp.pack is not None:
        if fp.pack.parent.name.lower() != "packs":
            for parent in fp.pack.parents:
                if parent.name.lower() == "models":
                    return _models_chain(parent)[0]
        return fp.pack.parent.parent
    if fp.mtp is not None and fp.mtp.name.lower() == "rt":
        return fp.mtp.parent.parent
    for w in fp.weights:
        for parent in w.parents:
            if parent.name.lower() == "models":
                return _models_chain(parent)[0]
    return None

