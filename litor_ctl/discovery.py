from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

MTP_FETCH_GB = 5.2
MMPROJ_GB = 0.9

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

@dataclass
class Place:
    path: Path
    source: str
    configs: int = 0

def places(*, here: Path | None = None, explicit: str | os.PathLike | None = None, environ=None, windows: bool | None = None,
           home: Path | None = None) -> list[Place]:
    environ = os.environ if environ is None else environ
    raw = explicit if explicit is not None else environ.get("LITOR_INSTALL_DIR")
    if raw is not None:
        p = Path(raw).expanduser()
        return [Place(p, "explicit", len(config_files(p)))]
    cands: list[tuple[Path, str]] = []
    data_root = environ.get("LITOR_DATA_DIR")
    if data_root:
        cands.append((Path(data_root).expanduser() / "install", "datadir"))
    if here is not None:
        cands.append((Path(here), "here"))
    own = own_settings_file(environ, windows=windows, home=home)
    cands += [(p, "remembered") for p in _installs_in(_read_json(own))]
    cands += [(app_install_dir(environ, windows=windows, home=home), "app")]
    if not in_app_mode(environ):
        cands += [(p, "app") for p in _installs_in(_read_json(app_settings_file(environ, windows=windows, home=home)))]
    out: list[Place] = []
    seen: set[str] = set()
    for path, source in cands:
        try:
            key = os.path.normcase(str(path.resolve()))
        except OSError:
            key = os.path.normcase(str(path))
        if key in seen:
            continue
        seen.add(key)
        n = len(config_files(path))
        if n:
            out.append(Place(path if source == "here" else (path.resolve() if path.exists() else path), source, n))
    return out

def find_install(*, here: Path | None = None, explicit: str | os.PathLike | None = None, environ=None, windows: bool | None = None,
                 home: Path | None = None) -> tuple[Path, str]:
    found = places(here=here, explicit=explicit, environ=environ, windows=windows, home=home)
    if found:
        return found[0].path, found[0].source
    environ = os.environ if environ is None else environ
    return app_install_dir(environ, windows=windows, home=home), "default"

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

def sync_data_dir(*, environ=None, windows: bool | None = None, home: Path | None = None) -> tuple[Path, str] | None:
    environ = os.environ if environ is None else environ
    if in_app_mode(environ):
        return None
    mine_file = own_settings_file(environ, windows=windows, home=home)
    app_file = app_settings_file(environ, windows=windows, home=home)
    mine, app = _data_dir_entry(mine_file), _data_dir_entry(app_file)
    if mine and app and not _same(mine[0], app[0]):
        newer, older_file, source = (mine, app_file, "settings") if mine[1] >= app[1] else (app, mine_file, "app")
        if source == "app" and not Path(app[0]).is_dir():
            return Path(mine[0]), "settings"
        _write_data_dir(older_file, newer[0], newer[1])
        return Path(newer[0]), source
    if mine:
        return Path(mine[0]), "settings"
    return (Path(app[0]), "app") if app else None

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

def data_dir(default: Path, *, environ=None, windows: bool | None = None, home: Path | None = None) -> tuple[Path, str]:
    sync_data_dir(environ=environ, windows=windows, home=home)
    choices = data_dir_choices(environ=environ, windows=windows, home=home)
    for path, source in choices:
        if source == "settings":
            return path, source
        if source == "app" and path.is_dir():
            return path, source
        if source == "documents" and _holds_models(path):
            return path, source
    return default, "default"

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
class Footprint:

    config: Path | None = None
    weights: list[Path] = field(default_factory=list)
    pack: Path | None = None
    mtp: Path | None = None
    mmproj: Path | None = None
    pictures_wanted: bool = False
    data_dir: Path | None = None

    def missing(self) -> list["Missing"]:
        out: list[Missing] = []
        gone = [p for p in self.weights if not p.exists()]
        if gone:
            out.append(Missing("weights", "the model's weights", gone[0], None))
        if self.pack is not None and not self.pack.exists():
            out.append(Missing("pack", "the prepared model data", self.pack, 0.0))
        if self.mtp is not None and not _mtp_ready(self.mtp):
            out.append(Missing("mtp", "the draft layer (makes answers faster)", self.mtp, MTP_FETCH_GB))
        if self.pictures_wanted and self.mmproj is not None and not self.mmproj.exists():
            out.append(Missing("mmproj", "the picture reader", self.mmproj, MMPROJ_GB))
        return out

@dataclass
class Missing:
    kind: str
    label: str
    path: Path
    gb: float | None

def _mtp_ready(path: Path) -> bool:
    return (path / "experts.bin").exists() or (path.is_file() and path.exists())

def footprint(cfg: dict, config: Path | None = None) -> Footprint:
    args = [str(a) for a in cfg.get("args") or []]
    fp = Footprint(config=config)
    for flag in ("--native", "--model", "--gguf", "--ple-gguf"):
        v = _flag_value(args, flag)
        if v and v.lower().endswith(".gguf") and Path(v) not in fp.weights and flag != "--ple-gguf":
            fp.weights.append(Path(v))
    if not fp.weights:
        fp.weights = [Path(a) for a in args if a.lower().endswith(".gguf")][:1]
    pack = _flag_value(args, "--pack")
    fp.pack = Path(pack) if pack else None
    mtp = _flag_value(args, "--mtp")
    fp.mtp = Path(mtp) if mtp and not mtp.isdigit() else None
    vision = cfg.get("vision")
    if isinstance(vision, dict) and vision.get("mmproj"):
        fp.mmproj = Path(str(vision["mmproj"]))
        fp.pictures_wanted = True
    elif "--vision" in args:
        fp.pictures_wanted = True
    fp.data_dir = data_dir_of(fp)
    return fp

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

def remembered_data_dirs(*, environ=None, windows: bool | None = None, home: Path | None = None) -> list[Path]:
    try:
        return [p for p, source in data_dir_choices(environ=environ, windows=windows, home=home) if source in ("settings", "app") and p.is_dir()]
    except OSError:
        return []

def mtp_layer_in(*folders: "str | os.PathLike[str] | None") -> Path | None:
    for folder in folders:
        if not folder:
            continue
        try:
            rt = Path(folder) / "mtp" / "rt"
            if (rt / "experts.bin").is_file():
                return rt
        except OSError:
            continue
    return None

def in_hf_cache(path: str | os.PathLike[str], environ=None) -> bool:
    environ = os.environ if environ is None else environ
    p = Path(path).expanduser()
    try:
        p = p.resolve()
    except OSError:
        pass
    if any(part.lower().startswith("models--") for part in p.parts):
        return True
    roots = [environ.get("HF_HUB_CACHE"), environ.get("HUGGINGFACE_HUB_CACHE"), environ.get("HF_HOME"),
             str(Path("~/.cache/huggingface").expanduser())]
    for r in roots:
        if not r:
            continue
        try:
            root = Path(r).expanduser().resolve()
        except OSError:
            continue
        if p == root or root in p.parents:
            return True
    try:
        return p.is_dir() and any(c.name.lower().startswith("models--") for c in p.iterdir())
    except OSError:
        return False

def writable_beside(gguf: Path | None) -> Path | None:
    if gguf is None:
        return None
    found = prepared_beside(gguf)["data_dir"]
    if found is None:
        return None
    found = Path(found)
    if in_hf_cache(found) or in_hf_cache(found / "models"):
        return None
    from litor_ctl import folders
    return None if folders.problem(str(found)) else found

def prepared_beside(gguf: Path, data_dirs: Iterable[str | os.PathLike[str] | None] = ()) -> dict:
    gguf = Path(gguf)
    folder = gguf.parent
    out: dict = {"data_dir": None, "pack": None, "mtp": None, "mmproj": None}
    for parent in folder.parents:
        if parent.name.lower() == "models":
            data, levels = _models_chain(parent)
            out["data_dir"] = data
            tag = folder.name.lower() if folder not in levels else ""
            if tag and (data / "packs" / tag).is_dir():
                out["pack"] = data / "packs" / tag
            if (data / "mtp" / "rt" / "experts.bin").is_file():
                out["mtp"] = data / "mtp" / "rt"

            for cand in [c for level in levels for c in sorted(level.glob("mmproj*.gguf"))] + sorted(folder.glob("mmproj*.gguf")):
                out["mmproj"] = cand
                break
            break
    others = [Path(d) for d in data_dirs if d]
    if out["mtp"] is None:
        out["mtp"] = mtp_layer_in(*others)
    if out["pack"] is None and folder.name:
        tag = folder.name.lower()
        for d in others:
            try:
                if (d / "packs" / tag).is_dir():
                    out["pack"] = d / "packs" / tag
                    break
            except OSError:
                continue
    if out["mmproj"] is None:
        for d in others:
            try:
                found = next(iter(sorted(p for sub in ("models", "Models") for p in (d / sub).glob("mmproj*.gguf"))), None)
            except OSError:
                found = None
            if found is not None:
                out["mmproj"] = found
                break
    return out

def run_config_for(gguf: Path, install_places: list[Place]) -> Path | None:
    want = os.path.normcase(str(Path(gguf)))
    for place in install_places:
        for cfg_path in config_files(place.path):
            data = _read_json(cfg_path)
            args = [str(a) for a in data.get("args") or []]
            if any(os.path.normcase(a) == want for a in args if a.lower().endswith(".gguf")):
                return cfg_path
    return None
