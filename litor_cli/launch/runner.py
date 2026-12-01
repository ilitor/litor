from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from litor_ctl import vram_fit
from litor_ctl.childenv import quiet_crash_env
from litor_ctl import reader_room
from litor_ctl import atomic as _atomic_mod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from litor_cli.launch import access as acc
from litor_cli.launch import modelstate
from litor_cli.launch import settings as S
from litor_cli.launch.catalog import Catalog, CatalogUnavailable

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"

def install_isolation_words(catalog, data_dir: str | os.PathLike | None = None) -> list[str]:
    chosen = data_dir or os.environ.get("LITOR_DATA_DIR")
    places = getattr(catalog, "places", None) or []
    if not chosen or not places or places[0].source == "explicit":
        return []
    main = Path(places[0].path)
    try:
        inside = os.path.commonpath([os.path.abspath(main), os.path.abspath(chosen)]) == os.path.abspath(chosen)
    except ValueError:
        inside = False
    if inside:
        return []
    return [f"Litor is using the earlier install in {main} ({places[0].configs} saved model setting(s) and its engine settings), not a clean one in "
            f"{chosen}: the data folder only says where model files are kept. To test from scratch, use a new user account or remove the earlier install first."]

GYRO_METAL_ENGINE = (0, 1, 47)

def version_tuple(version: str | None) -> tuple[int, ...]:
    m = re.match(r"\d+(?:\.\d+)*", str(version or "").strip())
    return tuple(int(x) for x in m.group(0).split(".")) if m else ()

def python_failure(lines: list[str]) -> str | None:
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].startswith("Traceback (most recent call last)"):
            for line in lines[i + 1:]:
                if line.strip() and not line[:1].isspace():
                    return line.strip()[:300]
            return None
    return None

def argparse_failure(lines: list[str]) -> str:
    for line in reversed(lines):
        found = re.match(r"\s*(?:setup|litor)(?:\.py)?: error: (.+)", line)
        if found:
            return found.group(1).strip()[:300]
    return ""

def missing_file(failure: str) -> bool:
    return failure.startswith(("ModuleNotFoundError", "ImportError", "FileNotFoundError"))

def capital(text: str) -> str:
    first = text.split(" ", 1)[0]
    if "." in first.strip(".") and re.fullmatch(r"[a-z0-9.-]+", first.rstrip(".")):
        return text
    return text[:1].upper() + text[1:]

class LaunchError(RuntimeError):

    def __init__(self, text: str, next: str = "", code: int = 6):
        super().__init__((text + " " + next).strip())
        self.text, self.next, self.code = text, next, code

MAC_FIRST_ANSWER = " The first answer on this Mac takes about 10 seconds longer, because it prepares its graphics code once."

PICTURES_WAY_ON = (" To start now without it, turn pictures off (the Pictures step, or --vision off). "
                   "Or put the picture reader file (mmproj) next to your model files.")

def setup_failure(lines: list[str], err: str, hint: str, details: str | None, own_files: bool) -> LaunchError:
    err = err or argparse_failure(lines)
    crashed = python_failure(lines) if not err else None
    if crashed:
        where = f" The whole setup output is in {details}." if details else ""
        if missing_file(crashed):
            return LaunchError(f"The model could not be installed. A file that setup needs is missing from this Litor install ({crashed}).",
                               "Update Litor (`litor update`) and run it again." + where, 6)
        if crashed.startswith("PermissionError"):
            folder = re.findall(r"'([^']+)'", crashed)
            shown = folder[-1] if folder else None
            try:
                shown = str(Path(shown).parent) if shown and Path(shown).name in ("models", "packs", "mtp") else shown
            except (OSError, ValueError):
                pass
            return LaunchError("The model could not be installed. " + (f"Windows would not let Litor write to {shown}" if shown else
                               "Windows would not let Litor write to a folder") + " (access denied).",
                               "Pick a folder you own for the model files (the Folder step, or --data-dir D:\\Litor-models) and start again. "
                               "Nothing was downloaded." + where, 6)
        return LaunchError(f"The model could not be installed. Setup stopped with an error ({crashed}).", "Run it again." + where, 6)
    way_on = PICTURES_WAY_ON if "picture reader" in err.lower() else ""
    return LaunchError("The model could not be installed." + (f" {capital(err.rstrip('.'))}." if err else ""),
                       (hint or ("Run it again: finished steps are skipped." if own_files else
                                 "Run it again: finished steps are skipped and a download continues where it stopped."))
                       + way_on + (f" Details: {details}" if details else ""), 6)

class Cancelled(LaunchError):
    def __init__(self):
        super().__init__("Stopped. Nothing was changed on your computer beyond files already downloaded.", "", 130)

@dataclass
class Event:
    stage: str
    text: str
    pct: float | None = None
    level: str = "info"
    data: dict = field(default_factory=dict)

def _on_linux() -> bool:
    return sys.platform.startswith("linux")

@dataclass
class Result:
    profile: str
    urls: list[str]
    key: str | None
    tune_word: str | None
    notices: list[str]
    config: str
    tunnel: str | None = None
    serving: bool = True
    engine_problem: str | None = None
    final_text: str = ""
    reused: bool = False
    last_run: str = ""

NO_ENGINE_NEXT = ("Update Litor (`litor update`) and run `litor launch` again. Nothing was downloaded, and any model files you already have are kept.")

STAGES = ("engine", "model", "config", "tune", "start", "access")

NO_ENGINE_STEP = ("run `litor update` to get the newest engines and start again; if this stays, your graphics card is not one Litor supports yet, "
                  "and the model files stay on this computer for when it is")

NO_GPU_PREFIX = "no graphics card that Litor can use was found"
NO_GPU_STEP = ("Litor needs an NVIDIA or AMD graphics card, an Intel Arc card or an Apple Silicon Mac, and there is no CPU-only engine for this "
                "computer. Run Litor on a computer that has one; the model files stay here")

def no_gpu_words(names: list[str] | None = None) -> str:
    names = [n for n in (names or []) if n]
    if names:
        return f"{NO_GPU_PREFIX}; this computer has {', '.join(names[:3])}"
    return NO_GPU_PREFIX

def _step_for(reason: str) -> str:
    return NO_GPU_STEP if reason.startswith(NO_GPU_PREFIX) else NO_ENGINE_STEP

def no_engine_warning(reason: str) -> str:
    reason = reason.strip().rstrip(".")
    if reason.startswith(NO_GPU_PREFIX):
        return (f"Litor can't run on this computer: {reason}. The model will download, but it will not run here "
                f"(next step: {NO_GPU_STEP}).")
    return (f"Litor couldn't find an engine for this computer ({reason}). The model will download, but it may not run until you install "
            f"the right engine (next step: {NO_ENGINE_STEP}).")

def no_engine_final(reason: str, name: str = "") -> str:
    reason = reason.strip().rstrip(".")
    if reason.startswith(NO_GPU_PREFIX):
        return f"The model is ready, but Litor can't start it on this computer: {reason}. Next step: {NO_GPU_STEP}."
    return (f"The model is ready, but Litor can't start it yet: it couldn't find an engine for this computer ({reason}). "
            f"Next step: {NO_ENGINE_STEP}. The model files stay on this computer.")

def tune_words(result: dict | None, code: int | None = None) -> tuple[str, str]:
    if not result:
        return "failed", "The tuner did not finish, so the standard settings run. Nothing was changed."
    out = result.get("outcome")
    if out == "improved":
        gain = result.get("gain_pct")
        return "faster", (f"Done: answers are about {gain:.0f}% faster with the tuned settings." if isinstance(gain, (int, float))
                          else "Done: the tuned settings are faster.")
    if out == "default_confirmed" and result.get("not_tried"):
        n = int(result["not_tried"])
        return "some not tried", f"{n} setting{'s' if n != 1 else ''} could not be tried: not enough free memory"
    if out == "default_confirmed":
        return "already fastest", "Your computer already runs at its best with the standard settings. Nothing needed changing."
    if out == "inconclusive":
        return "busy PC", ("The computer was too busy to tell a real gain from noise, so the standard settings run. "
                           "Close other programs and tune again later (litor tune auto).")
    if out == "cancelled":
        return "stopped", "Tuning was stopped. Your settings were not changed."
    return "failed", (result.get("message") or "Tuning could not run here.") + " The standard settings run."

def runtime_max_wait() -> int:
    from litor_ctl import runtime
    return int(runtime.MAX_START_WAIT)

def read_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def desc_matches(desc: dict, s: S.LaunchSettings) -> bool:
    if s.context and desc.get("context") != s.context:
        return False
    want_kv = s.kv or ("int8" if (s.context or 32768) > 8192 else "fp16")
    if desc.get("kv") not in (None, want_kv) and (s.context or 32768) > 8192:
        return False
    images = desc.get("images") or "off"
    if s.vision is None:
        return True
    if (s.vision == "off") != (images == "off"):
        return False
    if s.vision in ("gpu", "cpu") and images != s.vision:
        return False
    return True

def _inside(path: Path, folder: Path) -> bool:
    a, b = os.path.normcase(str(path)), os.path.normcase(str(folder))
    return a == b or a.startswith(b.rstrip("\\/") + os.sep)

def files_present(cfg: dict) -> list[str]:
    missing = []
    for tok in cfg.get("args") or []:
        if isinstance(tok, str) and tok.lower().endswith(".gguf") and not Path(tok).exists():
            missing.append(tok)
    for flag in ("--pack", "--mtp"):
        args = [str(a) for a in cfg.get("args") or []]
        if flag == "--mtp" and flag in args and args.index(flag) + 1 < len(args) and args[args.index(flag) + 1].isdigit():
            continue
        if flag in args and args.index(flag) + 1 < len(args) and not Path(args[args.index(flag) + 1]).exists():
            missing.append(args[args.index(flag) + 1])
    vision = cfg.get("vision")
    if isinstance(vision, dict) and vision.get("mmproj") and not Path(str(vision["mmproj"])).exists():
        missing.append(str(vision["mmproj"]))
    return missing

def apply_choices(cfg: dict, s: S.LaunchSettings) -> dict:
    import copy
    cfg = copy.deepcopy(cfg)
    args = [str(a) for a in cfg.get("args") or []]

    def put(flag: str, value: str) -> None:
        if flag in args:
            i = args.index(flag)
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                args[i + 1] = value
                return
            args.insert(i + 1, value)
        else:
            args.extend([flag, value])

    if s.context:
        put("--max-context", str(int(s.context)))
    kv = s.kv or ("int8" if (s.context or 32768) > 8192 else "fp16")
    if "--kv" in args or s.kv:
        put("--kv", kv)
    if s.vision == "off":
        args = [a for a in args if a != "--vision"]
        cfg.pop("vision", None)
    elif s.vision and "--vision" not in args:
        args.append("--vision")
    cfg["args"] = args
    return cfg

def as_started(cfg: dict) -> dict:
    try:
        from server import server as _server
        return _server.apply_vision_defaults(json.loads(json.dumps(cfg)))
    except Exception:
        return cfg

def card_signals(cfg: dict, gpus: Any, want: dict) -> dict:
    try:
        from litor_ctl import drafting, user_args
        cfg = as_started(cfg)
        args = [str(a) for a in cfg.get("args") or []]
        if cfg.get("user_args"):
            args = user_args.merge(args, cfg["user_args"])
        run = {**cfg, "gpu": [int(g) for g in gpus] if gpus else cfg.get("gpu")}
        return {"args": args, "vram_mib": drafting.card_vram_mib(run, want.get("backend"), want.get("archs"))}
    except Exception:
        return {"args": [], "vram_mib": None}

def auto_signals(catalog, s: S.LaunchSettings, family: str | None) -> dict:
    try:
        from litor_ctl import drafting
        path = catalog.installed_config(catalog.tag_of(s.family, s.model))
        cfg = apply_choices(read_config(path) if path is not None else {}, s)
        backend, archs = drafting.hardware_for(cfg.get("backend"))
        return {"model_name": cfg.get("model_name") or catalog.model_name_of(family, s.model), "engine_backend": cfg.get("backend"),
                **card_signals(cfg, s.gpus, {"backend": backend, "archs": archs})}
    except Exception:
        return {}

def apply_cards(cfg: dict, gpus: "list[int] | dict | None") -> None:
    if isinstance(gpus, dict):
        for k in ("gpu", "gpu_order", "gpu_none", "gpu_roles", "gpu_cards"):
            cfg.pop(k, None)
        cfg.update(gpus)
        cfg["gpus_asked"] = True
        cfg.pop("hip_ordinal", None)
        on = gpus.get("gpu")
        if isinstance(on, list) and len(on) > 1:
            cfg["layer_split"] = cfg.get("layer_split") or "auto"
        else:
            cfg.pop("layer_split", None)
        return
    if not gpus:
        return
    for k in ("gpu_roles", "gpu_cards", "gpu_none", "gpu_order"):
        cfg.pop(k, None)
    gpus = [int(g) for g in gpus]
    cfg["gpu"] = gpus[0] if len(gpus) == 1 else gpus
    cfg["gpus_asked"] = True
    cfg.pop("hip_ordinal", None)
    if len(gpus) > 1:
        cfg["layer_split"] = cfg.get("layer_split") or "auto"
    else:
        cfg.pop("layer_split", None)

def installed_cards(base: dict | None, usable: list[dict] | None = None) -> list[int] | None:
    if not isinstance(base, dict) or not (base.get("gpus_asked") or base.get("gpu_roles")):
        return None
    if not base.get("gpu_roles") and base.get("gpus_by") == "setup":
        return None
    g = base.get("gpu")
    if g is None or g == "":
        return None
    try:
        cards = [int(str(x).strip()) for x in (g if isinstance(g, (list, tuple)) else str(g).split(",")) if str(x).strip() != ""]
    except ValueError:
        return None
    return cards or None

def fit_parallel_for(catalog, s: S.LaunchSettings, vram_gb: float | None) -> int:
    table = S.fit_parallel(vram_gb)
    try:
        setup = catalog.litor.setup_module()
        fam = (getattr(setup, "OWN_PATH_FAMILIES", None) or {}).get(s.family) if setup is not None else None
        if fam is None or not s.model:
            return table
        rec = setup.own_path_parallel_recommend(fam, str(s.model), float(vram_gb or 0.0), int(s.context or 32768))
    except Exception:
        return table
    return max(1, min(table, rec or 1))

def cards_for_launch(s: S.LaunchSettings, catalog, ram_gb: float | None = None, base: dict | None = None) -> "list[int] | dict | None":
    if s.gpu_roles:
        try:
            from litor_ctl import gpu_roles
            comp = catalog.computer()
            cards = gpu_roles.rows(comp.gpus, comp.engine_vendor)
            named = {int(k): v for k, v in s.gpu_roles.items()}
            roles = gpu_roles.normalize({int(c.get("index", 0)): named.get(int(c.get("index", 0)), "off") for c in cards}, cards)
            return gpu_roles.mirror(roles, cards)
        except Exception:
            return None
    if s.gpus:
        return [int(g) for g in s.gpus]
    try:
        usable_now = catalog.computer().usable_gpus
    except Exception:
        usable_now = None
    if installed_cards(base, usable_now) or (isinstance(base, dict) and base.get("gpu_roles")):
        return None
    try:
        from litor_ctl import gpu_roles
        comp = catalog.computer()
        if len(comp.usable_gpus) < 2:
            return None
        cards = gpu_roles.rows(comp.gpus, comp.engine_vendor)
        rec = gpu_roles.recommend(cards, comp.engine_vendor)["roles"]
        return gpu_roles.order(rec, cards) or None
    except Exception:
        return None

def used_cards(computer, s: "S.LaunchSettings") -> list:
    cards = list(computer.usable_gpus)
    chosen = None
    if s.gpu_roles:
        chosen = {int(k) for k, v in s.gpu_roles.items() if str(v) != "off"}
    elif s.gpus:
        chosen = {int(g) for g in s.gpus}
    if chosen is not None:
        cards = [c for c in cards if int(c.get("index", 0)) in chosen]
    return cards

def uses_integrated_gpu(computer, s: "S.LaunchSettings") -> bool:
    for c in used_cards(computer, s):
        if str(c.get("vendor")) == "apple" or c.get("unified_gb"):
            continue
        if c.get("integrated") or c.get("uma") or c.get("unified_memory"):
            return True
    return False

_SETUP_LOG_NAME = re.compile(r"^litor-[A-Za-z0-9_.-]+\.log$")

def own_log_path(base: dict) -> str | None:
    value = base.get("log")
    if not isinstance(value, str) or not value.strip():
        return None
    return None if _SETUP_LOG_NAME.match(Path(value.replace("\\", "/")).name) else value

WEB_SETTINGS_KEYS = ("reasoning_budget_tokens", "fit_max_tokens", "anthropic_thinking", "effort_position",
                     "aliases", "idle_unload_s", "lazy_load", "engine_silence_s", "api_monitor")
WEB_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p")

SERVER_CONFIG_OPTIONS = {"--idle-unload": "idle_unload_s"}

def take_server_options(a_changes: dict) -> dict:
    out: dict[str, float | None] = {}
    for flag, key in SERVER_CONFIG_OPTIONS.items():
        if flag not in a_changes:
            continue
        value = a_changes.pop(flag)
        if value is None:
            out[key] = None
            continue
        try:
            number = float(str(value))
        except ValueError:
            raise LaunchError(f"idle-unload={value} is not a number of seconds.",
                              "Use 0 or 'off' to never unload, or a number of seconds such as 300.")
        out[key] = int(number) if number.is_integer() else number
    return out

USER_DEFAULTS_FILE = "run-defaults.json"
USER_DEFAULTS_KEY = "user_defaults"
_DEFAULTS_NOT = ("mtp", "open_browser", "vram_reserve_mib")

def user_defaults_path() -> Path:
    from litor_ctl import profiles
    return profiles.profile_dir().parent / USER_DEFAULTS_FILE

def read_user_defaults(path: Path | None = None) -> tuple[dict, list[str]]:
    from server import runconfig
    path = Path(path) if path is not None else user_defaults_path()
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}, []
    except OSError as exc:
        return {}, [f"{path} is skipped: {exc.strerror or exc}."]
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return {}, [f"{path} is skipped: it is not valid JSON ({exc})."]
    if not isinstance(data, dict):
        return {}, [f"{path} is skipped: it must hold one JSON object of settings."]
    out, notes = {}, []
    for key, value in data.items():
        flat = {f"sampling.{k}": v for k, v in value.items()} if key == "sampling" and isinstance(value, dict) else {key: value}
        for name, v in flat.items():
            try:
                if name == "undeclared_tool_calls":
                    if v not in ("text", "call"):
                        raise ValueError('expected "text" or "call"')
                    checked = v
                elif name in runconfig.SPEC and name not in _DEFAULTS_NOT:
                    checked = runconfig.check(name, v, {})
                else:
                    raise ValueError("not a setting this file can hold")
            except ValueError as exc:
                notes.append(f"{path}: {name} is skipped ({exc}).")
                continue
            if checked is not None:
                out[name] = checked
    return out, notes

def _has_setting(cfg: dict, key: str) -> bool:
    if key.startswith("sampling."):
        return isinstance(cfg.get("sampling"), dict) and key.split(".", 1)[1] in cfg["sampling"]
    return key in cfg

def _setting_of(cfg: dict, key: str):
    if key.startswith("sampling."):
        return (cfg.get("sampling") or {}).get(key.split(".", 1)[1]) if isinstance(cfg.get("sampling"), dict) else None
    return cfg.get(key)

def apply_user_defaults(cfg: dict, base: dict, defaults: dict) -> dict:
    applied = {}
    for key, value in (defaults or {}).items():
        if _has_setting(base, key):
            continue
        if key.startswith("sampling."):
            merged = dict(cfg["sampling"]) if isinstance(cfg.get("sampling"), dict) else {}
            merged[key.split(".", 1)[1]] = value
            cfg["sampling"] = merged
        elif key == "lazy_load" and value and cfg.get("vision"):
            continue
        else:
            cfg[key] = value
        applied[key] = value
    if applied:
        cfg[USER_DEFAULTS_KEY] = applied
    else:
        cfg.pop(USER_DEFAULTS_KEY, None)
    return applied

def carry_settings(cfg: dict, prev: dict | None) -> None:
    if not prev:
        return
    from_defaults = prev.get(USER_DEFAULTS_KEY) if isinstance(prev.get(USER_DEFAULTS_KEY), dict) else {}

    def untouched_default(key: str) -> bool:
        return key in from_defaults and _setting_of(prev, key) == from_defaults[key]

    for key in WEB_SETTINGS_KEYS:
        if key not in prev or untouched_default(key):
            continue
        if key == "lazy_load" and prev[key] and cfg.get("vision"):
            continue
        cfg[key] = prev[key]
    sampling = prev.get("sampling")
    if isinstance(sampling, dict):
        keep = {k: v for k, v in sampling.items() if k in WEB_SAMPLING_KEYS and not untouched_default(f"sampling.{k}")}
        if keep:
            merged = dict(cfg["sampling"]) if isinstance(cfg.get("sampling"), dict) else {}
            merged.update(keep)
            cfg["sampling"] = merged

def derive_config(base: dict, s: S.LaunchSettings, *, bool_flags: frozenset[str], log: str | None = None, gpus: "list[int] | dict | None" = None,
                  prev: dict | None = None, defaults: dict | None = None) -> dict:
    from litor_ctl import arg_layers, tune_knobs
    cfg = json.loads(json.dumps(base))
    cfg["host"] = acc.host_for(s.access, s.listen)
    cfg["port"] = int(s.port)
    if s.api_key:
        cfg["api_key"] = s.api_key
    elif s.no_key and s.access != "local":
        cfg["api_key"] = "none"
    else:
        cfg.pop("api_key", None)
    chosen = s.drafting
    if chosen:
        cfg["drafting"] = chosen
    if s.split_engine:
        cfg["split_engine"] = s.split_engine
    cfg.setdefault("exe", "component:litor-engine")
    cfg["open_browser"] = False
    if isinstance(cfg.get("args"), list):
        cfg["args"] = [a for a in cfg["args"] if a != "--open"]
    if log and not own_log_path(base):
        cfg["log"] = log
    apply_cards(cfg, gpus)
    from litor_ctl import drafting as _drafting
    drafting_off = _drafting.normalize(chosen if chosen is not None else cfg.get("drafting")) == "off"
    if s.mtp == "off" or drafting_off:
        from litor_ctl import draft_layer
        cfg["mtp"] = False
        draft_layer.apply(cfg)
    elif s.mtp == "on":
        cfg["mtp"] = True
    if cfg.get("backend") == "sycl":
        from litor_ctl import intel_spec
        intel_spec.apply_for_launch(cfg)
    word_flags = S.WORD_VALUE_FLAGS
    a_changes, e_changes = S.as_argv_changes(s.extra, bool_flags, word_flags) if s.extra else ({}, {})
    server_set = take_server_options(a_changes)
    arg_layers.layer(cfg, a_changes, prev, bool_flags)
    if e_changes:
        cfg["env"] = tune_knobs.apply_to_env(dict(cfg.get("env") or {}), e_changes)
    from litor_ctl import draft_layer
    draft_layer.apply(cfg)
    apply_user_defaults(cfg, base, defaults or {})
    carry_settings(cfg, prev)
    for key, value in server_set.items():
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    return cfg

def write_private(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".launch-cfg-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write((json.dumps(data, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        _atomic_mod.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    if WINDOWS:
        try:
            from litor_ctl import private_files
            private_files.restrict_to_current_user(path, directory=False)
        except Exception:
            pass

def launch_dir() -> Path:
    from litor_ctl import paths
    d = paths.state_base() / "launch"
    d.mkdir(parents=True, exist_ok=True)
    return d

def launch_name_of(s) -> str:
    return S.slug(s.name or (s.model or "model") + "-" + S.context_label(s.context).lower())

def saved_launch_word(name: str) -> str | None:
    try:
        from litor_ctl import drafting
        prev = read_config(launch_dir() / f"{name}.json")
        word = prev.get("drafting") if isinstance(prev, dict) else None
        word = word.strip().lower() if isinstance(word, str) else None
        return word if word in drafting.MODES else None
    except Exception:
        return None

def is_reader_file(name: object) -> bool:
    return any(w in str(name or "").lower() for w in ("vision", "picture", "mmproj"))

def download_text(dl: dict, already: bool, label: str | None = None) -> str:
    if already:
        return f"The model files are already on this computer ({dl['total_gb']:.1f} GB); checking them"
    return f"{label}: {dl['done_gb']:.1f} of {dl['total_gb']:.1f} GB" if label else f"Downloading {dl['done_gb']:.1f} of {dl['total_gb']:.1f} GB"

class DownloadPace:

    WINDOW_S = 90.0
    END_GB = 1.0
    END_FRACTION = 0.05

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.samples: list[tuple[float, float]] = []

    def add(self, done_gb: float) -> None:
        now = self.clock()
        self.samples.append((now, float(done_gb)))
        self.samples = [s for s in self.samples if now - s[0] <= self.WINDOW_S]

    def mb_per_s(self) -> float | None:
        now = self.clock()
        recent = [s for s in self.samples if now - s[0] <= self.WINDOW_S]
        if not recent or now - recent[0][0] < 5.0:
            return None
        (t0, d0), d1 = recent[0], recent[-1][1]
        return max(0.0, (d1 - d0) * 1000.0 / (now - t0))

    def finishing(self, dl: dict) -> str:
        total, done = float(dl.get("total_gb") or 0), float(dl.get("done_gb") or 0)
        left = total - done
        if total <= 0 or left <= 0 or not (left <= self.END_GB or left <= total * self.END_FRACTION) or float(dl.get("percent") or 0) < 90:
            return ""
        speed = self.mb_per_s()
        pace = "" if speed is None else (f", {speed:.1f} MB/s" if speed >= 0.05 else ", waiting for data")
        size = f"{left * 1000:.0f} MB" if left < 10 else f"{left:.1f} GB"
        return f" Finishing the last pieces ({size} left{pace})."

class SteadyBar:

    def __init__(self) -> None:
        self.high = 0.0
        self.last: dict | None = None

    def apply(self, phase: str | None, dl: dict, already: bool, text: str) -> tuple[str, float]:
        pct = float(dl["percent"])
        if phase == "download" and not already:
            self.last = dl
            self.high = max(self.high, pct)
            return text, self.high
        if phase == "verify" and not already and self.last is not None and self.high > 0:
            done, total = float(self.last.get("done_gb") or 0), float(self.last.get("total_gb") or 0)
            return f"Checking the files downloaded so far ({done:.1f} of {total:.1f} GB); the download goes on after it", self.high
        if phase not in ("download", "verify"):
            self.high, self.last = 0.0, None
        return text, pct

_END = object()

def _elapsed(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds} s" if seconds < 90 else f"{seconds // 60} min"

class Runner:
    def __init__(self, s: S.LaunchSettings, *, catalog: Catalog | None = None, emit: Callable[[Event], None] | None = None,
                 cancel: threading.Event | None = None, feed: str | None = None, python: str | None = None,
                 components_dir: str | None = None, hardware: dict | None = None,
                 confirm: Callable[[str, str], bool] | None = None, assume_yes: bool = False, move_data: bool = False,
                 retune: bool = False, restart: bool = False, confirm_restart: Callable[[str, str], bool] | None = None,
                 after_check: Callable[[], None] | None = None):
        self.s = s
        self.after_check = after_check
        self.restart = restart
        self.confirm_restart = confirm_restart
        self._stop_first: list[str] = []
        self._stop_own: str | None = None
        self.retune = retune
        self.move_data = move_data
        self.confirm = confirm
        self.assume_yes = assume_yes
        self.engine_problem: str | None = None
        self.engine_fresh = False
        self.key_written_notice: str | None = None
        self.key_written = False
        self._catalog = catalog
        self.emit_cb = emit or (lambda e: None)
        self.cancel = cancel or threading.Event()
        self.feed = feed
        self.python = python or sys.executable
        self.components_dir = components_dir
        self.hardware_override = hardware
        self.children: list[subprocess.Popen] = []
        self.notices: list[str] = []
        self.identity_notes: list[str] = []
        self.tune_result: dict | None = None
        self.config_path: Path | None = None
        self._own_checked = False
        self.look_up_feed = False
        self.tuned_offered: dict = {}
        self.tuned_wanted: tuple | None = None

    def emit(self, stage: str, text: str, pct: float | None = None, level: str = "info", **data: Any) -> None:
        self.emit_cb(Event(stage, text, pct, level, data))

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    @property
    def catalog(self) -> Catalog:
        if self._catalog is None:
            try:
                self._catalog = Catalog(hardware=self.hardware_override)
            except CatalogUnavailable as e:
                raise LaunchError(str(e), "", 5) from None
        return self._catalog

    @property
    def name(self) -> str:
        return launch_name_of(self.s)

    @property
    def profile(self) -> str:
        return "launch-" + self.name

    def _env(self) -> dict[str, str]:
        env = quiet_crash_env(dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
        env.pop("LITOR_NO_ACQUIRE", None)
        if self.components_dir:
            env["LITOR_COMPONENTS_DIR"] = self.components_dir
        return env

    def _spawn(self, argv: list[str], *, env: dict | None = None, cwd: str | None = None) -> subprocess.Popen:
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env=env or self._env(), cwd=cwd, bufsize=1, **kw)
        self.children.append(p)
        return p

    def _stop_children(self) -> None:
        for p in self.children:
            if p.poll() is None:
                try:
                    p.terminate()
                    p.wait(timeout=15)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass

    def _cli(self, *args: str) -> list[str]:
        return [self.python, str(ROOT / "litor.py"), *args]

    def warn_wsl_amd(self) -> None:
        try:
            from litor_ctl import engine_component as ec
            note = ec.wsl_amd_note("hip") and ec.wsl_amd_note(ec.detect_backend()[0])
        except Exception:
            return
        if note:
            self.emit("engine", note, level="warn")
            if note not in self.notices:
                self.notices.append(note)

    def ensure_engine(self) -> None:
        self.warn_wsl_amd()
        shape = self.model_shape()
        if shape:
            self.ensure_shape_engine(shape)
            return
        self.emit("engine", "Checking the engine for this computer…")
        from litor_ctl import engine_component as ec
        root = Path(self.components_dir) if self.components_dir else None
        report = ec.status(root)
        stale = None
        if report.get("usable"):
            eng = report["engine"]
            stale = self.stale_engine(eng.get("version"))
            if not stale:
                self.emit("engine", f"Engine {eng['version']} ({eng['backend']}) is installed.", 100)
                return
        feed = self.feed or os.environ.get("LITOR_UPDATE_FEED")
        if stale:
            blocked = self.stale_update_blocked(stale)
            if blocked:
                self.notices.append(blocked)
                self.emit("engine", blocked, 100, level="warn")
                return
            self.emit("engine", stale + " Looking for a newer one…", 0, level="warn")
        else:
            self.emit("engine", "No engine is installed yet. Getting the one for your graphics card…", 0)
        argv = self._cli("update", "--no-control", "--output", "jsonl")
        if feed:
            argv += ["--feed", feed]
        if self.components_dir:
            argv += ["--components-dir", self.components_dir]
        env = self._env()
        for key, value in self.s.extra.items():
            if not key.startswith("--") and value.lower() not in ("off", "unset", "none"):
                env[key] = value
        p = self._spawn(argv, env=env)
        last = None
        tail: list[str] = []
        for line in p.stdout:
            self.check_cancel()
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                tail.append(line)
                continue
            if ev.get("event") == "progress":
                self.emit("engine", f"Downloading the engine… {ev.get('percent', 0)}%", float(ev.get("percent", 0)))
            elif ev.get("event") in ("phase", "waiting"):
                if ev.get("phase") == "warn":
                    self.emit("engine", str(ev.get("message") or ""), level="warn")
                else:
                    self.emit("engine", str(ev.get("message") or ""))
            last = ev
        code = p.wait()
        if stale:

            after = ec.status(root)
            now = (after.get("engine") or {}).get("version") if after.get("usable") else None
            still = self.stale_engine(now) if now else stale
            if still:
                self.notices.append(still + " Run `litor update`, then start it again.")
                self.emit("engine", still + (" The update did not bring a newer one." if code == 0 else " The update did not finish.") +
                          " Run `litor update`, then start it again.", 100, level="warn")
            else:
                self.emit("engine", f"Engine {now} is installed.", 100)
            return
        if code == 0:

            after = ec.status(root)
            if not after.get("usable"):
                self.no_engine(self._no_engine_words(last, after))
                return
        if code != 0:
            why = ""
            if isinstance(last, dict):
                why = str((last.get("error") or {}).get("message") or last.get("message") or "")
                if not why:
                    for res in last.get("results") or []:
                        if isinstance(res, dict) and res.get("status") == "failed" and res.get("error"):
                            why = str(res["error"])
                            break
            why = why or (tail[-1] if tail else "")
            why = capital(why)
            raise LaunchError("The engine could not be installed." + (f" {why}" if why else ""),
                              "Check your internet connection, or point Litor at an update source with --feed, then try again.", 6)
        self.engine_fresh = True
        self.emit("engine", "The engine is installed.", 100)

    def stale_update_blocked(self, stale: str) -> str | None:
        from litor_ctl import engine_update, updater
        try:
            models = engine_update.running_models(updater.serving_now())
        except Exception:
            models = []
        if models:
            names = ", ".join(m.label for m in models)
            return (f"{stale} {names} {'is' if len(models) == 1 else 'are'} running, so Litor did not update the engine. "
                    "Stop it (`litor launch --stop`), run `litor update`, then start again.")
        if self.assume_yes:
            return None
        if self.confirm is not None and self.confirm("Update the engine?", stale + " Update it now? Nothing else is changed; your models are kept."):
            return None
        return stale + " Litor did not update it. Run `litor update` (or start with --yes) and start again."

    def model_shape(self) -> str | None:
        try:
            fam = (getattr(self.catalog.litor.setup_module(), "FAMILIES", None) or {}).get(self.s.family) or {}
            shape = fam.get("shape")
            return shape if isinstance(shape, str) and shape else None
        except Exception:
            return None

    def model_title(self) -> str | None:
        try:
            title = ((getattr(self.catalog.litor.setup_module(), "FAMILIES", None) or {}).get(self.s.family) or {}).get("title")
            return title if isinstance(title, str) and title else None
        except Exception:
            return None

    def ensure_shape_engine(self, shape: str) -> None:
        import argparse
        from litor_cli import update_cmd
        from litor_ctl import engine_component as ec, shape_engine
        root = Path(self.components_dir) if self.components_dir else None
        title = self.model_title()
        name = shape_engine.shown(shape, title)
        self.emit("engine", shape_engine.WORDS["checking"].format(model=name))
        source = update_cmd._feed_source(argparse.Namespace(feed=self.feed or os.environ.get("LITOR_UPDATE_FEED")), root or ec.components_dir())
        said: list[str] = []
        exe = shape_engine.ensure(shape, source, components=root, emit=lambda m: (said.append(m), self.emit("engine", m, 0)), title=title,
                                  automatic=True)
        if exe is None:
            self.no_engine(said[-1] if said else shape_engine.WORDS["fetch_failed"].format(model=name, why="nothing was fetched"))
            return
        found = shape_engine.find(shape, root, full=False, title=title)
        self.emit("engine", shape_engine.WORDS["ready"].format(model=name, version=found.version, backend=found.backend), 100)

    def needed_engine(self) -> tuple[int, ...] | None:
        try:
            mod = self.catalog.litor.setup_module()
            need = tuple(getattr(mod, "MIN_ENGINE", ()) or ())
            if self.s.family == "gyro":
                need = max(need, tuple(getattr(mod, "GYRO_ENGINE", ()) or ()))
                if sys.platform == "darwin":
                    need = max(need, GYRO_METAL_ENGINE)
            return need or None
        except Exception:
            return None

    def stale_engine(self, version: str | None) -> str | None:
        have = version_tuple(version)
        need = self.needed_engine()
        if not have or not need or have >= need:
            return None
        return f"The engine installed here ({version}) is older than this model needs ({'.'.join(map(str, need))} or newer)."

    def no_engine(self, reason: str) -> None:
        self.engine_problem = reason
        warning = no_engine_warning(reason)
        self.emit("engine", warning, 100, level="warn")
        if self.assume_yes or self.confirm is None:
            return
        try:
            gb = self.download_gb()
        except Exception:
            gb = 0.0
        if gb < 0.05:
            return
        if not self.confirm("No engine for this computer yet", warning + f" Download the model now (about {gb:.0f} GB)?"):
            raise LaunchError("Stopped. Nothing was downloaded.", "Install the engine first, or run this again and answer yes.", 130)

    @staticmethod
    def _no_engine_words(last: object, report: dict) -> str:
        note = ""
        if isinstance(last, dict):
            for res in last.get("results") or []:
                if isinstance(res, dict) and res.get("component") == "engine":
                    note = str(res.get("note") or "").strip()
        if not note:
            note = str(report.get("notice") or "").strip()
        if "backend" in report and report["backend"] is None:
            names = []
            try:
                from litor_ctl import engine_component as ec
                names = [a.get("name", "") for a in ec.windows_display_adapters()] if os.name == "nt" else []
            except Exception:
                pass
            return no_gpu_words(names)
        if not note or note.startswith("No engine for this PC was found"):
            note = "There is no engine for this computer's graphics card in the update source."
        return note

    def resolved_vision(self) -> str:
        s = self.s
        if s.vision is None:
            row = next((r for r in self.catalog.rows() if (r.family, r.model) == (s.family, s.model)), None)
            s.vision = self.catalog.picture_default(bool(row.images) if row is not None else False)
        return s.vision

    def vision_word(self) -> str:
        s = self.s
        self.resolved_vision()
        if s.vision == "off":
            return "no"
        return "yes" if s.vision == "on" else s.vision

    def check_pictures(self, path: Path) -> None:
        s = self.s
        if s.vision == "off":
            return
        try:
            desc = self.catalog.litor.describe_config(path)
        except Exception:
            return
        if (desc or {}).get("images") in (None, "off"):
            note = ("Pictures could not be switched on: this engine does not carry the picture reader, or this model cannot read pictures, "
                    "so it will answer text only.")
            self.notices.append(note)
            self.emit("model", note, 100, level="warn")

    def setup_args(self) -> list[str]:
        cat, s = self.catalog, self.s
        fam, model = s.family, s.model
        try:
            fam, model = cat.resolve(str(model), None if fam is None else str(fam))
        except Exception:
            pass
        args = ["--yes", "--no-start", "--family", str(fam), "--model", str(model)]
        ctx = s.context
        if ctx:
            args += ["--context", str(ctx)]
        args += ["--vision", self.vision_word()]
        if s.kv:
            args += ["--kv", s.kv]
        if fam in ("qwen", "coder"):
            args += ["--experimental-speed-projection", "off"]
        if s.draft_vocab and fam in modelstate.HELPER_FAMILIES:
            args += ["--draft-vocab", s.draft_vocab]
        layer_fetch = getattr(self, "_layer_fetch", False)
        resolved = "mtp" if layer_fetch else self.resolved_drafting(fam)
        mtp_word = s.mtp if resolved != "off" else "off"
        if mtp_word is None and (layer_fetch or self.layer_back()):
            mtp_word = "on"
        if mtp_word in ("on", "off") and fam in modelstate.HELPER_FAMILIES:
            args += ["--mtp", mtp_word]
        if resolved == "dflash2" and fam in modelstate.HELPER_FAMILIES and mtp_word != "off":
            args += ["--drafter", "dflash2"]
        data = s.data_dir or self.existing_data_dir()
        if data:
            args += ["--data-dir", str(data)]
            if self.move_data and s.data_dir:
                args.append("--move-data")
            if s.data_dir:
                args.append("--set-default-data-dir")
        if s.model_path:
            p = Path(s.model_path)
            args += ["--gguf-dir", str(p if p.is_dir() else p.parent)]
        if self.feed:
            args += ["--feed", str(self.feed)]
        if s.gpu_roles:
            args += ["--gpu-roles", ",".join(f"{k}={v}" for k, v in sorted(s.gpu_roles.items(), key=lambda kv: int(kv[0])))]
        elif s.gpus:
            args += ["--gpus", ",".join(str(g) for g in s.gpus)] if len(s.gpus) > 1 else ["--gpu", str(s.gpus[0])]
        else:
            args += self.installed_card_args()
        if sys.platform == "darwin":

            keep = {"--yes", "--no-start", "--family", "--model", "--context", "--vision", "--data-dir", "--gguf-dir", "--move-data",
                    "--set-default-data-dir", "--feed", "--drafter", "--mtp", "--draft-vocab"}

            flags = ("--yes", "--no-start", "--move-data", "--set-default-data-dir")
            out, i = [], 0
            while i < len(args):
                if args[i] in keep:
                    out.append(args[i])
                    if args[i] not in flags and i + 1 < len(args):
                        out.append(args[i + 1])
                    i += 2 if args[i] not in flags else 1
                else:
                    i += 2 if i + 1 < len(args) and not args[i + 1].startswith("--") else 1
            args = out
        return args

    def installed_card_args(self) -> list[str]:
        try:
            path, _desc = self.installed_state()
            base = read_config(path) if path is not None else None
            if not isinstance(base, dict):
                return []
            roles = base.get("gpu_roles")
            if isinstance(roles, dict) and roles:
                return ["--gpu-roles", ",".join(f"{k}={v}" for k, v in sorted(roles.items(), key=lambda kv: int(kv[0])))]
            try:
                usable_now = self.catalog.computer().usable_gpus
            except Exception:
                usable_now = None
            cards = installed_cards(base, usable_now)
            if cards:
                return ["--gpus", ",".join(str(g) for g in cards)] if len(cards) > 1 else ["--gpu", str(cards[0])]
        except Exception:
            pass
        return []

    def installed_state(self) -> tuple[Path | None, dict | None]:
        tag = self.catalog.tag_of(self.s.family, self.s.model)
        path = self.catalog.installed_config(tag)
        if path is None:
            return None, None
        desc = self.catalog.litor.describe_config(path)
        return path, desc

    def layer_back(self, path: Path | None = None) -> bool:
        s = self.s
        if s.mtp is not None or s.drafting is None or s.family not in modelstate.HELPER_FAMILIES:
            return False
        from litor_ctl import drafting
        if drafting.normalize(s.drafting) == "off" or self.resolved_drafting(s.family) == "off":
            return False
        try:
            if path is None:
                path = self.catalog.installed_config(self.catalog.tag_of(s.family, s.model))
            return path is not None and read_config(path).get("mtp") is False
        except Exception:
            return False

    def installed_serves_request(self, path: Path) -> bool:
        s = self.s
        if not (s.model_path or s.data_dir):
            return True
        try:
            cfg = read_config(path)
            args = [str(a) for a in cfg.get("args") or []]
            if s.model_path:
                want = Path(s.model_path).expanduser().resolve()
                folder = want if want.is_dir() else want.parent
                ggufs = [Path(a) for a in args if a.lower().endswith(".gguf")]
                if not ggufs or not all(_inside(g.resolve(), folder) for g in ggufs):
                    return False
                if s.data_dir:
                    packs = [Path(args[i + 1]) for i, a in enumerate(args[:-1]) if a == "--pack"]
                    return all(_inside(pk.resolve(), Path(s.data_dir).expanduser().resolve()) for pk in packs)
                return True
            from litor_ctl import discovery
            found = discovery.footprint(cfg, path).data_dir
            return found is not None and os.path.normcase(str(Path(found).resolve())) == os.path.normcase(str(Path(s.data_dir).expanduser().resolve()))
        except Exception:
            return False

    def existing_data_dir(self) -> Path | None:
        s = self.s
        try:
            if s.model_path:
                from litor_ctl import discovery

                found = discovery.writable_beside(self._first_own_gguf())
                return Path(found) if found else None
            if s.family and s.model:
                path = self.catalog.installed_config(self.catalog.tag_of(s.family, s.model))
                if path is not None:
                    from litor_ctl import discovery
                    found = discovery.footprint(read_config(path), path).data_dir
                    if found is not None:
                        return found
            found, source = self.catalog.data_dir_choice()
            return found if source != "default" else None
        except Exception:
            return None

    def _first_own_gguf(self) -> Path | None:
        s = self.s
        if not s.model_path:
            return None
        try:
            p = Path(s.model_path)
            return next(iter(sorted(p.glob("*.gguf"))), None) if p.is_dir() else p
        except OSError:
            return None

    def beside_refused(self) -> Path | None:
        s = self.s
        if not s.model_path or s.data_dir:
            return None
        try:
            from litor_ctl import discovery
            first = self._first_own_gguf()
            found = discovery.prepared_beside(first)["data_dir"] if first else None
            if found is None or discovery.writable_beside(first) is not None:
                return None
            return Path(found)
        except Exception:
            return None

    def model_state(self):
        from litor_cli.launch import modelstate
        s = self.s
        self.resolved_vision()
        path, desc = (None, None)
        installed = True
        if s.family and s.model and not s.model_path:
            path, desc = self.installed_state()
            if path is not None and self.other_copy() is not None:

                path, desc, installed = None, None, False
        return modelstate.assess(self.catalog, s.family, s.model, vision=s.vision, model_path=s.model_path, data_dir=s.data_dir,
                                 config=path, desc=desc, mtp=s.mtp, drafting=self.resolved_drafting(s.family), use_installed=installed)

    def other_copy(self) -> Path | None:
        s = self.s
        if not (s.family and s.model and s.data_dir) or s.model_path:
            return None
        try:
            path, _desc = self.installed_state()
            if path is None or self.installed_serves_request(path):
                return None
            from litor_ctl import discovery
            found = discovery.footprint(read_config(path), path).data_dir
            if found is None:
                return None
            here = Path(found).resolve()
            for source in (self.catalog.data_dir(), Path(self.catalog.root)):
                try:
                    src = Path(source).resolve()
                except (OSError, TypeError):
                    continue
                if here == src or here == src / "Litor-data":
                    return None
            return found
        except Exception:
            return None

    def download_gb(self) -> float:
        s = self.s
        if not (s.family and s.model) and not s.model_path:
            return 0.0
        try:
            return float(self.model_state().remaining_gb)
        except Exception:
            return 0.0

    def start_wait(self) -> int:
        gb = 0.0
        try:
            row = next((r for r in self.catalog.rows() if r.family == self.s.family and r.model == self.s.model), None)
            gb = float(getattr(row, "download_gb", 0) or 0)
        except Exception:
            gb = 0.0
        return int(min(runtime_max_wait(), max(600, 600 + (gb - 40.0) * 8.0)))

    def download_question(self) -> tuple[str, str]:
        return self.model_state().question()

    HEARTBEAT_S = 30.0

    def _read_lines(self, p: subprocess.Popen):
        import queue
        q: queue.Queue = queue.Queue()

        def pump() -> None:
            try:
                for ln in p.stdout:
                    q.put(ln)
            finally:
                q.put(_END)
        threading.Thread(target=pump, daemon=True).start()
        while True:
            try:
                ln = q.get(timeout=min(1.0, max(0.05, self.HEARTBEAT_S / 2)))
            except queue.Empty:
                yield None
                continue
            if ln is _END:
                return
            yield ln

    def progress_job(self) -> dict:
        s, cat = self.s, self.catalog
        data = Path(s.data_dir) if s.data_dir else (self.existing_data_dir() or cat.data_dir())
        models_dir = data / "models"
        job = {"folder": str(cat.model_folder(data, s.family, s.model)),
               "total_gb": float(next((r.download_gb for r in cat.rows() if r.family == s.family and r.model == s.model), 0) or 0)}
        try:
            setup_module = cat.litor.setup_module()
            if setup_module is not None and not s.model_path:
                job["files"] = cat.mcp.expected_files(setup_module, str(s.family), str(s.model), models_dir, self.vision_word() != "no")
                first = next((f for f in job["files"] if f.get("role") == "model"), None)
                if first:
                    job["folder"] = str(Path(first["path"]).parent)
        except Exception:
            pass
        return job

    def ensure_model(self) -> Path:
        s, cat = self.s, self.catalog
        self.check_own_files()
        self.resolved_vision()
        if not (s.family and s.model):
            raise LaunchError("No model was chosen.", "Choose a model, or use --model NAME (litor launch --help lists them).", 2)
        path, desc = self.installed_state()
        if path is not None and desc is not None and desc_matches(desc, s) and not files_present(read_config(path)) and not self.layer_back(path) \
                and not getattr(self, "_layer_fetch", False):
            if self.installed_serves_request(path):
                self.emit("model", f"{s.family} {s.model} is already installed with these choices.", 100)
                return path
            self.emit("model", "The model already installed here is somewhere else than the folder you gave, so Litor uses the folder you gave "
                               "and points this launch at it.", 0)
        title = f"{s.family} {s.model}"
        try:
            title = next((r.title for r in self.catalog.rows() if r.family == s.family and r.model == s.model), title)
        except Exception:
            pass
        if sys.platform == "darwin" and not (cat.src / "litor_ctl" / "mac_fit.py").is_file():

            adopted = self.adopt_prepared_files("no Mac model installer in this Terminal")
            if adopted is not None:
                return adopted
        if self.intel_chosen():
            adopted = self.adopt_prepared_files("", chosen=True)
            if adopted is not None:
                return adopted
        self.emit("model", f"Preparing {title} from your model files…" if s.model_path else
                  f"Getting {title} ready (a download may be large; it continues where it stopped if interrupted)…", 0)
        refused = self.beside_refused()
        if refused is not None:
            from litor_ctl import discovery
            why = (f"{refused} is a Hugging Face download folder, so Litor" if discovery.in_hf_cache(refused) or discovery.in_hf_cache(refused / "models")
                   else f"Litor can't write in {refused}, so it")
            note = (f"Your model files are used where they are. {why} keeps its own files (the prepared data and "
                    f"the picture reader) in {cat.data_dir()}.")
            self.notices.append(note)
            self.emit("model", note, None)
        argv = [self.python, str(cat.src / "setup.py"), *self.setup_args()]
        env = self._env()
        env.update(LITOR_CONTROL_INSTALL="1", LITOR_INSTALL_DIR=str(cat.root), PYTHONNOUSERSITE="1")
        env.pop("LITOR_NEED_ENGINE", None)
        if self.engine_problem:
            env["LITOR_ALLOW_NO_ENGINE"] = "1"
        else:
            env["LITOR_NEED_ENGINE"] = "1"
        for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(k, None)
        env["PYTHONPATH"] = str(cat.src)
        p = self._spawn(argv, env=env, cwd=str(cat.src))
        lines: list[str] = []
        already: bool | None = None
        job = self.progress_job()
        pace, last_dl = DownloadPace(), None
        steady = SteadyBar()
        step_seen, step_since, quiet_since, said = None, time.monotonic(), time.monotonic(), None
        for line in self._read_lines(p):
            if self.cancel.is_set():
                self._stop_children()
                self.keep_setup_output(lines + [f"(you stopped it{': ' + said[0] if said else ''})"])
                raise Cancelled()
            if line is None:
                if said and time.monotonic() - quiet_since >= self.HEARTBEAT_S:
                    quiet_since = time.monotonic()
                    ending = pace.finishing(last_dl) if last_dl is not None and said[1] == "download" else ""
                    self.emit("model", f"{said[0]} (still working, {_elapsed(time.monotonic() - step_since)} so far)" + ending, None, step=step_seen)
                continue
            quiet_since = time.monotonic()
            line = line.rstrip()
            if not line:
                continue
            lines.append(line)
            lines[:] = lines[-1500:]
            prog = cat.mcp.install_progress(lines)
            prog = cat.mcp.combined_progress(prog, job)
            dl, phase, label = prog.get("download"), prog.get("phase"), prog.get("label")
            if prog.get("step") != step_seen:
                step_seen, step_since = prog.get("step"), time.monotonic()
            said = (label, phase) if label else None
            if phase == "waiting":
                self.emit("model", label, None, step=prog.get("step"))
            elif phase == "pictures" and dl and not is_reader_file(dl.get("file")):

                from litor_ctl.discovery import MMPROJ_GB
                self.emit("model", f"{label} ({MMPROJ_GB:.1f} GB)", None, step=prog.get("step"))
            elif dl and dl.get("total_gb", 0) >= 0.05 and not (s.model_path and phase == "download"):
                if phase == "download" and already is None:
                    already = float(dl["percent"]) >= 99.5
                text = download_text(dl, bool(already) and phase == "download", label)
                if phase == "download" and not already:
                    pace.add(float(dl.get("done_gb") or 0))
                    last_dl = dl
                    text += pace.finishing(dl)
                text, pct = steady.apply(phase, dl, bool(already), text)
                self.emit("model", text, pct, step=prog.get("step"))
            elif label:
                self.emit("model", label, None, step=prog.get("step"))
            elif prog.get("step"):
                self.emit("model", f"Setup step {prog['step']}", None, step=prog.get("step"))
        code = p.wait()
        self.note_setup_lines(lines)
        if code != 0:
            err = ""
            for line in reversed(lines):
                if line.strip().startswith("[X]"):
                    err = line.strip()[3:].strip()
                    break
            hint = ""
            if err:
                for i, line in enumerate(lines):
                    if err in line and i + 1 < len(lines) and lines[i + 1].startswith("       "):
                        hint = lines[i + 1].strip()
            adopted = self.adopt_prepared_files(err)
            if adopted is not None:
                return adopted
            raise setup_failure(lines, err, hint, self.keep_setup_output(lines), bool(s.model_path))
        path, _desc = self.installed_state()
        if path is None:
            raise LaunchError("Setup finished but no run config was written for this model.",
                              "Run `litor launch` again; if it repeats, the setup output above says why.", 6)
        self.emit("model", f"{title} is ready.", 100)
        self.say_reused_data(path)
        self.check_pictures(path)
        return path

    def say_reused_data(self, path: Path) -> None:
        s = self.s
        if not (s.model_path and s.data_dir):
            return
        try:
            args = [str(a) for a in read_config(path).get("args") or []]
            want = Path(s.data_dir).expanduser().resolve()
            elsewhere = []
            for flag, label in (("--pack", "the model's prepared data"), ("--mtp", "the draft layer")):
                if flag in args and args.index(flag) + 1 < len(args):
                    value = args[args.index(flag) + 1]
                    if value.isdigit():
                        continue
                    place = Path(value).expanduser().resolve()
                    if not _inside(place, want):
                        elsewhere.append((label, place))
            if elsewhere:
                folders = sorted({str(pl.parent.parent if pl.parent.name in ("packs", "mtp") else pl.parent) for _l, pl in elsewhere})

                text = (f"{' and '.join(l for l, _p in elsewhere).capitalize()} {'is' if len(elsewhere) == 1 else 'are'} already stored in "
                        f"{', '.join(folders)}, so {'it is' if len(elsewhere) == 1 else 'they are'} used from there, not from {want} (the folder you named). Nothing was copied.")
                self.notices.append(text)
                self.emit("model", text, 100)
        except (OSError, ValueError):
            pass

    def keep_setup_output(self, lines: list[str]) -> str | None:
        try:
            folder = launch_dir()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{self.name}.setup.log"
            path.write_text("\n".join(lines[-400:]) + "\n", encoding="utf-8", errors="replace")
            return str(path)
        except (OSError, ValueError):
            return None

    def intel_chosen(self) -> bool:
        if sys.platform == "darwin" or WINDOWS:
            return False
        try:
            from litor_ctl import engine_component
            return engine_component.detect_backend()[0] == "sycl"
        except Exception:
            return False

    def prepare_pack(self, model_dir: Path, pack: Path, shards: list) -> None:
        cat = self.catalog
        fam, model = self.s.family, self.s.model
        try:
            fam, model = cat.resolve(str(model), None if fam is None else str(fam))
        except Exception:
            pass
        self.emit("model", "Preparing the model files for this graphics card (once, a few minutes; nothing is downloaded)…", 0)
        argv = [self.python, str(cat.src / "setup.py"), "--prepare-pack", str(pack), "--gguf-dir", str(model_dir),
                "--family", str(fam), "--model", str(model)]
        env = self._env()
        env.update(LITOR_CONTROL_INSTALL="1", LITOR_INSTALL_DIR=str(cat.root), PYTHONNOUSERSITE="1")
        for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
            env.pop(k, None)
        env["PYTHONPATH"] = str(cat.src)
        p = self._spawn(argv, env=env, cwd=str(cat.src))
        lines: list[str] = []
        for line in self._read_lines(p):
            if self.cancel.is_set():
                self._stop_children()
                raise Cancelled()
            if line is None:
                continue
            line = line.rstrip()
            if line:
                lines.append(line)
                lines[:] = lines[-400:]
        if p.wait() != 0:
            err = next((ln.strip()[3:].strip() for ln in reversed(lines) if ln.strip().startswith("[X]")), "")
            raise LaunchError("Litor could not prepare the model files for this graphics card" + (f": {err}" if err else "."),
                              "The last lines of the preparation are in " + (self.keep_setup_output(lines) or "the launch log")
                              + ".", 5)

    def adopt_prepared_files(self, setup_error: str, chosen: bool = False) -> Path | None:
        from litor_cli.launch import adopt
        from litor_ctl import engine_component
        s, cat = self.s, self.catalog
        if not chosen and not adopt.setup_cannot_handle_this_card(setup_error):
            return None
        _models, families, _ctx, _src = cat.tables()
        fam = families.get(s.family or "", {})
        tag = cat.tag_of(s.family, s.model)
        data_dir = Path(s.data_dir) if s.data_dir else cat.data_dir()
        model_dir = Path(s.model_path) if s.model_path else data_dir / "models" / (fam.get("tag", "") + s.model)
        if model_dir.is_file():
            model_dir = model_dir.parent
        try:
            backend = engine_component.detect_backend()[0]
        except Exception:
            backend = None
        pack_dir = data_dir / "packs" / tag.lower()
        files = adopt.model_files(model_dir, s.family or "", fam) if fam.get("feed") else adopt.find_shards(model_dir)
        if backend == "sycl" and files and not (pack_dir / "experts.bin").exists() and not (
                (pack_dir / "index.txt").exists() and (pack_dir / "tokenizer" / "vocab.json").exists()):
            self.prepare_pack(model_dir, pack_dir, files)
        cfg, problems = adopt.plan(family=s.family, model=s.model, model_dir=model_dir, data_dir=data_dir, src=cat.src,
                                   context=s.context or 32768, kv=s.kv, model_name=f"{fam.get('name', s.family)}-{s.model.lower()}", family_def=fam,
                                   log=cat.root / f"litor-{tag}.log", backend=backend,
                                   vram_gb=float(cat.computer().main_vram_gb or 0), notes=self.notices, pack_name=tag.lower())
        if cfg is None:
            if backend == "sycl":
                raise LaunchError("Litor cannot start this model on the Intel Arc card yet: " + "; ".join(problems) + ".",
                                  "Give the folder that holds the model's .gguf files with --model-path (Litor prepares them itself). "
                                  "Intel cards do not download models yet; see docs/INTEL_ARC.md.", 5)
            raise LaunchError("The installer cannot set up this graphics card yet, and the files Litor would need to write the settings itself are not all there: "
                              + "; ".join(problems) + ".",
                              "Use model files that were prepared on this computer already (folder + pack): for an Intel Arc card the steps are in docs/INTEL_ARC.md (the Terminal carries tools/iq_pack.py for the pack). Or install on a computer with an NVIDIA or AMD card.", 5)
        path = cat.root / f"litor-{tag}.json"
        adopt.write(path, cfg)
        self.notices.append("The downloader built into this Terminal sets up NVIDIA and AMD cards only (Intel Arc cards have a separate installer), so Litor wrote the "
                            f"run settings itself from the prepared model files already on this computer ({path.name}). No model files were downloaded.")
        self.emit("model", f"Used your prepared model files and wrote the run settings ({path.name}); this card is not one the built-in downloader sets up.", 100, level="warn")
        return path

    def check_own_files(self) -> None:
        if self.s.model_path and not self._own_checked:
            self.resolve_own_files()
            self._own_checked = True

    def resolve_own_files(self) -> None:
        from litor_ctl import models
        s = self.s
        problem = models.own_path_problem(s.model_path)
        if problem:
            raise LaunchError(problem[0], problem[1], 2)
        from litor_ctl import retired
        if retired.folder_reason(models.absolute(s.model_path)):
            raise LaunchError(retired.own_files(models.absolute(s.model_path)), "", 2)
        given = bool(s.family and s.model)
        try:
            plan = models.plan_import(models.absolute(s.model_path))
        except Exception as e:
            if given:
                return
            raise LaunchError(f"These model files cannot be used: {e}.", "Pick the folder with every shard of one model, or a .gguf file of it.", 5) from None
        if given:
            sel = plan.get("candidate_selection") or {}
            if sel.get("family") and sel.get("model") and (sel["family"], sel["model"]) != (s.family, s.model):

                words = (f"These files look like {sel['family']} {sel['model']} (by the file headers), not {s.family} {s.model}. "
                         f"Setup will look for {s.family} {s.model} files in that folder and may stop; to use these files, leave out --family and --model.")
                self.identity_notes.append(words)
                self.notices.append(words)
            hold = [h for h in plan.get("folder_holds") or [] if (h.get("family"), h.get("model")) == (s.family, s.model)]
            if len(hold) == 1 and hold[0].get("folder"):
                s.model_path = hold[0]["folder"]
            elif not plan.get("issues"):
                s.model_path = models.import_target(s.model_path, plan)
            return
        sel = plan.get("candidate_selection") or {}
        fam, model = sel.get("family"), sel.get("model")
        if not (fam and model) or plan.get("issues"):
            issues = models.problem_words(plan.get("issues") or [], missing=plan.get("missing_shards")) or "they are not a model Litor knows"
            more = " " + next((m for m in plan.get("messages") or [] if "holds" in m), "")
            raise LaunchError(f"These files cannot be used as they are ({issues}).{more.rstrip()}",
                              "Choose the matching model in the list, or check that every shard is in the folder.", 5)
        s.family, s.model = fam, model
        s.model_path = models.import_target(s.model_path, plan)
        self.emit("model", f"These files are {fam} {model}.", None)

    def resolved_drafting(self, family: str | None) -> str:
        from litor_ctl import drafting
        if self.feed_without_draft_layer(family):
            return "off"
        r = modelstate.resolved_drafting(self.s.drafting, family, **auto_signals(self.catalog, self.s, family))
        if r == "dflash2" and drafting.normalize(self.s.drafting) == "auto" and self.split_expected():
            return "mtp"
        return r

    def card_probe(self):
        try:
            mine = any(r["profile"] == self.profile or r["port"] == int(self.s.port) for r in self.serving_launches())
        except Exception:
            mine = False
        if not mine:
            return None
        import dataclasses
        from litor_ctl import split_engine as SE
        return lambda indexes: [dataclasses.replace(c, free_mib=None) for c in SE.probe_cards(indexes)]

    def split_expected(self, cfg: dict | None = None) -> bool:
        cached = getattr(self, "_split_expected", None)
        if cached is not None:
            return cached
        got = False
        try:
            from litor_ctl import split_engine as SE
            s = self.s
            if s.family in modelstate.HELPER_FAMILIES and not self.intel_chosen():
                base = dict(cfg or {})
                if s.split_engine:
                    base["split_engine"] = s.split_engine
                base["drafting"] = s.drafting if s.drafting is not None else base.get("drafting")
                native = None
                if s.model_path:
                    p = Path(s.model_path)
                    shards = sorted(p.glob("*-00001-of-*.gguf")) or sorted(p.glob("*.gguf")) if p.is_dir() else [p]
                    native = str(shards[0]) if shards else None
                else:
                    native = next((str(a2) for a1, a2 in zip(base.get("args") or [], (base.get("args") or [])[1:]) if a1 == "--native"), None)
                if native is None and s.family not in ("qwen", "unsloth"):
                    got = False
                else:
                    cards = [int(g) for g in s.gpus] if s.gpus else None
                    got = SE.expected(base, indexes=cards, native=native, context=int(s.context or SE.TESTED_CONTEXT),
                                      kv=next((str(a2) for a1, a2 in zip(base.get("args") or [], (base.get("args") or [])[1:]) if a1 == "--kv"), None),
                                      allow_untested=os.environ.get("LITOR_SPLIT_ALLOW_UNTESTED") == "1", probe=self.card_probe())
        except Exception:
            got = False
        self._split_expected = got
        return got

    def drafting_inputs(self, cfg: dict) -> dict:
        from litor_ctl import drafting
        backend, archs = drafting.hardware_for(cfg.get("backend"))
        mode = self.s.drafting if self.s.drafting is not None else cfg.get("drafting")
        args = cfg.get("args") or []
        if cfg.get("mtp") is False and drafting.normalize(mode) == "auto":
            mode = "off"
        elif drafting.normalize(mode) == "auto" and self.split_expected(cfg):
            mode = "mtp"
        name = cfg.get("model_name")
        if not name:
            try:
                name = self.catalog.model_name_of(self.s.family, self.s.model)
            except Exception:
                name = None
        split = bool(self.s.gpus and len(self.s.gpus) > 1)
        slot_drafts = False
        if str(backend or "").lower() == "cuda" and drafting.request_count(args, int(self.s.parallel or 0)) in drafting.SLOT_DRAFT_REQUESTS:
            sig = self.drafting_signals(cfg, {"backend": backend, "archs": archs})
            slot_drafts = drafting.slot_drafts_by_default(mode, backend=backend, archs=archs, vram_mib=sig["vram_mib"], args=sig["args"], slots=int(self.s.parallel or 0), split=split)
        return {"mode": mode, "klass": drafting.card_class(archs), "model_name": name, "family": self.s.family,
                "data_dir": drafting.data_dir_of(args) or (Path(self.s.data_dir) if self.s.data_dir else None),
                "backend": backend, "archs": archs, "mtp_here": drafting.mtp_ready(args) if cfg else None,
                "blocked": drafting.blocked_by(args, split=split, slots=int(self.s.parallel or 0), named=drafting.normalize(mode) == "dflash2", backend=backend, slot_drafts=slot_drafts),
                "slots_none": drafting.slots_draft_nothing(drafting.merged_args(cfg), int(self.s.parallel or 0)),
                "mtp_dropped": drafting.batch_mtp_dropped(drafting.merged_args(cfg), int(self.s.parallel or 0), len(self.s.gpus) if split else 1)}

    def drafting_signals(self, cfg: dict, want: dict) -> dict:
        return card_signals(cfg, self.s.gpus, want)

    def one_request_for_dflash2(self, config: Path) -> bool:
        try:
            from litor_ctl import drafting
            cfg = read_config(config)
            want = self.drafting_inputs(cfg)
            sig = self.drafting_signals(cfg, want)
            if not drafting.wants_one_request(**want, **sig) or not drafting.drafter_ready(want["data_dir"], want["model_name"], want["backend"]):
                return False
        except Exception:
            return False
        if not getattr(self, "_one_request_said", False):
            self._one_request_said = True
            self.notices.append(drafting.ONE_REQUEST_NOTE)
        return True

    def ensure_drafter(self, base_path: Path) -> None:
        from litor_ctl import drafting, drafting_fetch
        want: dict = {}
        try:
            cfg = read_config(base_path)
            want = self.drafting_inputs(cfg)
            sig = self.drafting_signals(cfg, want)
            if want["data_dir"] is not None and drafting.needs_conversion(**want) and drafting.engine_has_selector_q4():
                drafting_fetch.convert_selector(want["data_dir"])
            if want["data_dir"] is None or not (drafting.needs_pack(**want, **sig) or drafting.needs_tuned(**want, **sig)):
                return
            tuned = drafting.tuned_applies(want["backend"], want["model_name"], want["archs"], **sig)
            if drafting.needs_pack(**want, **sig):
                self.emit("model", f"Downloading the DFlash2 drafter ({drafting.tuned_pack(drafting.tuned_variant(want['backend'], want['model_name'])).gb if tuned else drafting.DOWNLOAD_GB:g} GB, once)…", 0)
            else:
                self.emit("model", "The DFlash2 drafter is ready.", 100)

            def show(step: str, done: int, total: int) -> None:
                self.check_cancel()
                self.emit("model", f"{step} {done / 1e9:.2f} of {total / 1e9:.2f} GB" if total > 1 and done < total else step,
                          100.0 * done / total if total > 0 else None)
            got = drafting_fetch.ensure_for(want["data_dir"], model_name=want["model_name"], backend=want["backend"], progress=show, cancel=self.cancel, throttle=True,
                                            archs=want["archs"], **sig)
            if drafting.drafter_ready(want["data_dir"], want["model_name"], want["backend"]):
                self.emit("model", "The DFlash2 drafter is ready.", 100)
            elif got is None and drafting.needs_pack(**want, **sig):

                self.say_drafter_offline(want, sig)
        except Cancelled:
            raise
        except Exception as e:
            then = "starts with the draft layer instead" if want.get("mtp_here") is not False else "starts without a drafter"
            text = f"{e} The model {then}." if isinstance(e, drafting_fetch.DraftingError) else \
                f"The DFlash2 drafter could not be downloaded. The model {then}."
            if isinstance(e, drafting_fetch.OfflineError) and getattr(e, "files_note", ""):
                text = text.replace("starts without a drafter", "starts without it") + " " + e.files_note
                self._df2_offline = text
            self.notices.append(text)
            self.emit("model", text, None, level="warn")

    def say_drafter_offline(self, want: dict, sig: dict) -> None:
        from litor_ctl import drafting, drafting_fetch
        then = "starts with the draft layer instead" if want.get("mtp_here") is not False else "starts without it"
        tuned = drafting.tuned_applies(want["backend"], want["model_name"], want["archs"], **sig)
        note = drafting_fetch.offline_files_note(want["data_dir"], tuned=tuned, variant=drafting.tuned_variant(want["backend"], want["model_name"]),
                                                 engine_reads_q4=want["backend"] != "sycl")
        text = f"There is no internet connection, so the DFlash2 drafter can't be downloaded now. The model {then}. {note}"
        self._df2_offline = text
        self.notices.append(text)
        self.emit("model", text, None, level="warn")

    def check_saved_state_readable(self) -> None:
        from litor_ctl import profiles
        try:
            profiles.load(self.profile)
        except profiles.ProfileError as exc:
            path = profiles._path(self.profile)
            if path.exists() or path.is_symlink():
                try:
                    path.read_bytes()
                    reason = str(exc)
                except OSError as os_error:
                    reason = os_error.strerror or type(os_error).__name__
                raise profiles.ProfileError(f"The profile of this launch ({path}) cannot be read ({reason}). "
                                            "Fix its permissions or move it away, then run the launch again.")
        existing = launch_dir() / f"{self.name}.json"
        try:
            existing.read_bytes()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise LaunchError(f"The saved settings of this launch ({existing}) cannot be read ({exc.strerror or type(exc).__name__}).",
                              "Fix its permissions or move it away, then run the launch again: writing a new one would drop its API key and your changes.")

    def announce_key_written(self) -> None:
        if self.key_written_notice and not self.key_written:
            self.key_written = True
            self.emit("config", self.key_written_notice, None, level="warn")

    def build_config(self, base_path: Path) -> Path:
        from litor_ctl import tune_knobs
        base = read_config(base_path)
        try:
            previous = read_config(launch_dir() / f"{self.name}.json")
        except (OSError, ValueError):
            previous = None
        if not isinstance(previous, dict):
            previous = None
        defaults, notes = read_user_defaults()
        for note in notes:
            self.emit("config", note, None, level="warn")
        cfg = derive_config(base, self.s, bool_flags=tune_knobs.BOOL_FLAGS,
                            log=str(launch_dir() / f"{self.name}.engine.log"), gpus=cards_for_launch(self.s, self.catalog, base=base),
                            prev=previous, defaults=defaults)
        used = {k: _setting_of(cfg, k) for k in (cfg.get(USER_DEFAULTS_KEY) or {}) if _setting_of(cfg, k) == cfg[USER_DEFAULTS_KEY][k]}
        if used:
            self.emit("config", f"Using your defaults from {user_defaults_path()}: " + ", ".join(f"{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in used.items()) +
                      " (a model's own settings and this launch's choices take priority).", None)
        self.say_remembered_cards(base)
        self.apply_four_card(cfg)
        self.apply_split_engine(cfg)
        wait = self.start_wait()
        if wait > 600 and not cfg.get("engine_ready_s"):
            cfg["engine_ready_s"] = wait + 60
        out = launch_dir() / f"{self.name}.json"
        from litor_ctl import arg_layers
        arg_layers.stamp(cfg)
        write_private(out, cfg)
        self.config_path = out
        return out

    def apply_split_engine(self, cfg: dict) -> None:
        from litor_ctl import split_engine as SE
        if SE.mode(cfg) == "off":
            return
        exe_for = SE.exe_finder(cfg)

        mtp_dir = next((str(cfg["args"][i + 1]) for i, a in enumerate(cfg.get("args") or []) if a == "--mtp" and i + 1 < len(cfg["args"])), None)
        df2_split = str(cfg.get("drafting") or "").lower() == "dflash2" and SE.mode(cfg) == "on"
        if mtp_dir and not df2_split and not self.draft_layer_present(mtp_dir):
            if SE.mode(cfg) == "on":
                text = ("The all-cards split engine needs the model's draft layer (the MTP), which is not downloaded. Add --drafting mtp to fetch it; "
                        "using the normal layer split.")
                self.notices.append(text)
                self.emit("config", text, None, level="warn")
            return

        lanes_added = bool(self.s.parallel) and not cfg.get("parallel")
        if lanes_added:
            cfg["parallel"] = int(self.s.parallel)
        try:
            decision = SE.apply_to_config(cfg, exe_for_cards=exe_for, allow_untested=os.environ.get("LITOR_SPLIT_ALLOW_UNTESTED") == "1", probe=self.card_probe())
        except Exception as e:
            if lanes_added:
                cfg.pop("parallel", None)
            if SE.mode(cfg) == "on":
                text = f"The all-cards split engine was left out ({type(e).__name__}). Using the normal layer split."
                self.notices.append(text)
                self.emit("config", text, None, level="warn")
            return
        if lanes_added and not decision.use_split:
            cfg.pop("parallel", None)
        if decision.quiet:
            return
        line = decision.line + (" Turn it off with: litor launch --split-engine off." if decision.use_split else "")
        self.notices.append(line)
        self.emit("config", line, None)

    def say_remembered_cards(self, base: dict) -> None:
        s = self.s
        if s.gpus or s.gpu_roles:
            return
        try:
            usable = [int(g.get("index", 0)) for g in self.catalog.computer().usable_gpus]
            kept = installed_cards(base, self.catalog.computer().usable_gpus)
        except Exception:
            return
        if not kept or len(usable) <= len(set(kept) & set(usable)):
            return
        where = f"card {kept[0]}" if len(kept) == 1 else "cards " + ", ".join(str(k) for k in kept)
        text = (f"This model stays on {where}, the {'card' if len(kept) == 1 else 'cards'} you chose earlier; this PC has {len(usable)} usable cards. "
                f"To use them all: litor launch --gpu {','.join(str(u) for u in sorted(usable))} (it is remembered from then on).")
        self.notices.append(text)
        self.emit("config", text, None)

    def apply_four_card(self, cfg: dict) -> None:
        self.four_card_parallel = None
        try:
            from litor_ctl import amd_four_card
            picked = cfg.get("gpu")
            if not (isinstance(picked, list) and len(picked) == amd_four_card.CARDS):
                return
            want = {int(i) for i in picked}
            cards = [c for c in self.catalog.computer().usable_gpus if int(c.get("index", -1)) in want]
            before = cfg.get("parallel")
            notes = amd_four_card.apply(cards, cfg, parallel_given=bool(self.s.parallel))
            if notes:
                self.four_card_parallel = cfg.get("parallel") if before is None and cfg.get("parallel") else None
                self.emit("model", "Four " + str(cards[0].get("name", "AMD")).replace("AMD Radeon ", "") + " cards: " + "; ".join(notes) + ".", None)
        except Exception:
            self.four_card_parallel = None

    def ensure_profile(self, config: Path) -> None:
        from litor_ctl import profiles
        name = self.profile
        parallel = self.s.parallel if self.s.parallel else (getattr(self, "four_card_parallel", None) or self.catalog_parallel())
        if parallel and not self.s.parallel and self.one_request_for_dflash2(config):
            parallel = None
        if parallel and self.run_config_owns_slots(config):
            parallel = None
        sets = [f"host={acc.host_for(self.s.access, self.s.listen)}", f"port={int(self.s.port)}"] + ([f"parallel={parallel}"] if parallel else [])
        try:
            current, _rev = profiles.load(name)
        except profiles.ProfileError:
            profiles.create(name, str(config))
        else:
            if current.get("source_config") != str(config.resolve()):
                proposed, rev = profiles.propose_source(name, str(config))
                profiles.save(name, proposed, expected_revision=rev)

        cur, rev = profiles.load(name)
        want = {k: v for k, v in (profiles.parse_assignment(x) for x in sets)}
        if cur.get("overrides") != want:
            profiles.save(name, {**cur, "overrides": want}, expected_revision=rev)

    @staticmethod
    def draft_layer_present(folder: str) -> bool:
        try:
            return Path(folder).is_dir() and any(Path(folder).iterdir())
        except OSError:
            return False

    @staticmethod
    def run_config_owns_slots(config: Path) -> bool:
        try:
            args = [str(a) for a in read_config(config).get("args") or []]
        except Exception:
            return False
        return "--batch" in args or "--slots" in args

    def catalog_parallel(self) -> int | None:
        try:
            comp = self.catalog.computer()
            return fit_parallel_for(self.catalog, self.s, comp.main_vram_gb) if comp.usable_gpus else None
        except Exception:
            return None

    def tune(self) -> None:
        s = self.s
        if s.tune == "skip":
            return
        from litor_ctl import presets
        if not self.retune:
            if s.tuned_preset:
                try:
                    presets.find(s.tuned_preset)
                    self.emit("tune", "This preset is already tuned for this computer. Add --retune to measure again.", 100)
                    return
                except presets.PresetError:
                    pass
            elif s.tuned_at:
                self.emit("tune", f"Already tuned on {s.tuned_at}: this computer runs best with the standard settings. Nothing to do; add --retune to measure again.", 100)
                return
            stored = self.stored_tuning()
            if stored:
                s.tuned_preset, s.tuned_at = stored["id"], stored["date"]
                self.emit("tune", f"This model was already tuned for this computer on {stored['date']} ('{stored['name']}'), so that result is used "
                                  "and nothing is measured again. Add --retune to measure again.", 100)
                return
        mode = "thorough" if s.tune == "thorough" else "quick"
        status_file = launch_dir() / f"{self.name}.tune.json"
        try:
            status_file.unlink()
        except OSError:
            pass
        argv = self._cli("tune", "auto", self.profile, "--mode", mode, "--output", "json", "--status-file", str(status_file),
                         "--name", (s.name or self.name))
        if s.tune_allow_small:
            argv.append("--allow-small-differences")
        self.stop_own_server_for_tuning()
        self.emit("tune", "Tuning for the best speed. Close other heavy programs while it measures.", 0)
        p = self._spawn(argv)
        out_lines: list[str] = []
        reader = threading.Thread(target=lambda: out_lines.extend(p.stdout.readlines()), daemon=True)
        reader.start()
        while p.poll() is None:
            if self.cancel.is_set():
                self._stop_children()
                raise Cancelled()
            st = _read_json(status_file)
            if st:
                done, planned = st.get("runs_done") or 0, st.get("runs_planned") or 0
                pct = (100.0 * done / planned) if planned else None
                left = st.get("minutes_left")
                self.emit("tune", st.get("message") or "Measuring…", pct, speeds=st.get("speeds") or [],
                          round=(done, planned), minutes_left=left)
            time.sleep(1.0)
        reader.join(timeout=3)
        result = None
        for line in reversed(out_lines):
            try:
                result = json.loads(line).get("result")
                break
            except (ValueError, AttributeError):
                continue
        self.tune_result = result
        word, sentence = tune_words(result, p.returncode)
        self.tune_word = word
        preset = (result or {}).get("preset") or {}
        if preset.get("id"):
            s.tuned_preset, s.tuned_at = preset["id"], time.strftime("%Y-%m-%d")
        elif result and result.get("outcome") == "default_confirmed":
            s.tuned_at = time.strftime("%Y-%m-%d")
        self.emit("tune", f"Tuning result: {word}. {sentence}", 100, level="info" if word in ("faster", "already fastest") else "warn", word=word)

    restart_after = True

    def stop_own_server_for_tuning(self) -> None:
        from litor_ctl import runtime
        from litor_ctl.profiles import ProfileError
        self.stop_others()
        try:
            state = runtime.status(self.profile).get("state")
        except Exception:
            return
        if state not in LEFTOVER_STATES:
            return
        if state in ("ready", "starting"):
            self.emit("tune", "Stopping the model to measure; it starts again afterwards." if self.restart_after
                      else "Stopping the model to measure.", 0)
        else:

            self.emit("tune", "Clearing a stopped server of this preset before measuring.", 0)
        try:
            runtime.stop(self.profile, timeout=120)
        except ProfileError as e:
            raise LaunchError(f"The running model could not be stopped to measure: {e}.", "Run `litor launch --stop` first, then measure again.", 6) from None

    def stored_tuning(self) -> dict | None:
        if self.config_path is None:
            return None
        from litor_ctl import presets
        try:
            _cfg, info = presets.overlay(read_config(self.config_path))
            if not info.get("applied") or not info.get("preset"):
                return None
            made = str(presets.load(info["preset"]["id"]).get("created") or "")[:10]
            return {"id": info["preset"]["id"], "name": info["preset"]["name"], "date": made or time.strftime("%Y-%m-%d")}
        except Exception:
            return None

    tune_word: str | None = None

    CHOICE_SKIP = ("schema", "name", "tuned_preset", "tuned_at", "last_used", "created", "api_key")

    def choices(self) -> dict:
        import hashlib
        d = {k: v for k, v in self.s.to_dict(with_key=False).items() if k not in self.CHOICE_SKIP}
        d["key"] = hashlib.sha256(("none" if self.s.no_key and not self.s.api_key else self.s.api_key or "").encode("utf-8")).hexdigest()[:16]
        return json.loads(json.dumps(d, sort_keys=True))

    def _choices_file(self, profile: str | None = None) -> Path:
        return launch_dir() / f"{(profile or self.profile)[7:]}.choices.json"

    def save_choices(self) -> None:
        try:
            write_private(self._choices_file(), self.choices())
        except OSError:
            pass

    def _saved_choices(self, profile: str) -> dict | None:
        try:
            return json.loads(self._choices_file(profile).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def serving_launches(self) -> list[dict]:
        from litor_ctl import profiles, runtime
        out = []
        try:
            listing = profiles.list_profiles()
        except Exception:
            return out
        for row in listing:
            pid = row["id"]
            if not pid.startswith("launch-"):
                continue
            try:
                if runtime.status(pid).get("state") not in ("ready", "starting"):
                    continue
                prof, _rev = profiles.load(pid)
            except Exception:
                continue
            port = int((prof.get("overrides") or {}).get("port", S.DEFAULT_PORT))
            out.append({"profile": pid, "name": pid[7:], "port": port, "choices": self._saved_choices(pid)})
        return out

    def running_phrase(self, row: dict) -> str:
        c = row.get("choices") or {}
        title = None
        try:
            title = next((r.title for r in self.catalog.rows() if r.family == c.get("family") and r.model == c.get("model")), None)
        except Exception:
            title = None
        title = title or ("Your model files" if c.get("model_path") else row["name"])
        return f"{title} is running on port {row['port']}" + (f" with {S.context_label(c['context'])}" if c.get("context") else "")

    @staticmethod
    def describe_running(row: dict) -> str:
        c = row.get("choices") or {}
        bits = []
        if c.get("context"):
            bits.append(f"context {S.context_label(c['context'])}")
        if c.get("vision"):
            bits.append(f"pictures {c['vision']}")
        if c.get("access"):
            bits.append(f"access {S.ACCESS_WORDS.get(c['access'], c['access'])}")
        return f"{row['name']} is serving on port {row['port']}" + (f" ({', '.join(bits)})" if bits else "")

    def check_serving(self) -> "Result | None":
        running = self.serving_launches()
        if not running:
            self.checked()
            return None
        own = next((r for r in running if r["profile"] == self.profile), None)
        same_port = [r for r in running if r["profile"] != self.profile and r["port"] == int(self.s.port)]
        beside = [r for r in running if r["profile"] != self.profile and r["port"] != int(self.s.port)]
        if own and not self.retune and not same_port and own["choices"] == self.choices() and own["port"] == int(self.s.port):
            self.checked()
            self.config_path = launch_dir() / f"{self.name}.json"
            urls = acc.urls_for(self.s, tunnel_url=(acc.tunnel_info(self.profile) or {}).get("url"))
            self.emit("done", "Already serving these choices; nothing was restarted.", 100, urls=urls)
            return Result(self.profile, urls, self.s.api_key, None, self.notices, str(self.config_path), reused=True)
        for r in beside:
            self.notices.append(f"{r['name']} is already loaded on port {r['port']}. Two models at once may not fit in the graphics memory; "
                                "the new one can fail to start. Stop the first with `litor launch --stop` if it does.")
        blocking = ([own] if own and not self.retune else []) + same_port
        if not blocking:
            self.checked()
            return None
        what = "; ".join(self.describe_running(r) for r in blocking)
        if not self.restart:
            if self.confirm_restart is not None:
                if not self.confirm_restart(f"{self.running_phrase(blocking[0])}. Restart it with these settings?", "Answers in progress stop."):
                    raise LaunchError("Left as it is: the running model keeps serving.", "", 130)
            else:
                raise LaunchError(f"A model is already running: {what}. These choices are different.",
                                  "Add --restart to stop it and start these, or run `litor launch --stop` first.", 6)
        self._stop_first = [r["profile"] for r in same_port]
        self._stop_own = own["profile"] if own and not self.retune else None
        self.checked()
        return None

    def stop_before_setup(self) -> None:
        from litor_ctl import runtime
        from litor_ctl.profiles import ProfileError
        self.stop_others()
        name, self._stop_own = self._stop_own, None
        if not name:
            return
        self.emit("start", f"Stopping {name[7:]} first: it holds the graphics memory the model's preparation needs…", None)
        try:
            runtime.stop(name, timeout=120)
            acc.stop_tunnel(name)
        except ProfileError as e:
            raise LaunchError(f"The running server {name[7:]} could not be stopped: {e}.", "Run `litor launch --stop` first.", 6) from None

    def checked(self) -> None:
        cb, self.after_check = self.after_check, None
        if cb is not None:
            cb()

    def stop_others(self) -> None:
        from litor_ctl import runtime
        from litor_ctl.profiles import ProfileError
        for pid in self._stop_first:
            self.emit("start", f"Stopping {pid[7:]} so the new choices can use port {int(self.s.port)}…", None)
            try:
                runtime.stop(pid, timeout=120)
                acc.stop_tunnel(pid)
            except ProfileError as e:
                raise LaunchError(f"The running server {pid[7:]} could not be stopped: {e}.", "Run `litor launch --stop` first.", 6) from None
        self._stop_first = []

    def start(self) -> None:
        from litor_ctl import runtime
        from litor_ctl.profiles import ProfileError
        name = self.profile
        self.stop_others()
        st = runtime.status(name)
        if st.get("state") in LEFTOVER_STATES:
            if st.get("state") in ("ready", "starting"):
                self.emit("start", "A server for this preset is already running; restarting it with these choices…")
            else:
                self.emit("start", "A server of this preset stopped earlier and was never cleared; clearing it before the start…")
            try:
                runtime.stop(name, timeout=120)
            except ProfileError as e:
                raise LaunchError(f"The running server could not be stopped: {e}.", "Run `litor launch --stop` first.", 6) from None
        self.check_port_free()
        self._marks = self.log_marks()
        self.emit("start", "Starting the engine and loading the model. The first start can take a few minutes.", None)
        done = threading.Event()
        box: dict[str, Any] = {}

        def go() -> None:
            try:
                box["r"] = runtime.start(name, wait=self.start_wait())
            except Exception as e:
                box["e"] = e
            finally:
                done.set()

        threading.Thread(target=go, daemon=True).start()
        t0 = time.monotonic()
        while not done.wait(1.0):
            if self.cancel.is_set():
                try:
                    runtime.stop(name, timeout=60)
                except Exception:
                    pass
                raise Cancelled()
            self.emit("start", f"Loading the model… {int(time.monotonic() - t0)} s", None)
        if "e" in box:
            self.end_failed_start()
            raise LaunchError(f"The server could not start: {box['e']}", self.helper_gone_next(box["e"]) or _log_hint(self.config_path, box["e"]), 6)
        r = box["r"]
        if r.get("engine_fallback"):
            self.emit("start", str(r.get("note") or ""), None, level="warn")
        if not r.get("ok"):
            text, nxt = explain_engine_exit(r, self.config_path, marks=self._marks, server_log=self.server_log_path(),
                                            shared_memory=self.shares_memory())
            self.end_failed_start()
            raise LaunchError(text, nxt, 6)

        warmed = bool(r.get("generation_ready"))
        self.emit("start", "The model is loaded and answering." + (MAC_FIRST_ANSWER if not warmed and self.mac_first_start() else ""), 100)
        self.report_drafting()

    _marks: dict | None = None

    def shares_memory(self) -> bool:
        try:
            return uses_integrated_gpu(self.catalog.computer(), self.s)
        except Exception:
            return False

    def helper_gone_next(self, error: object) -> str | None:
        from litor_ctl import runtime
        if runtime.HELPER_GONE not in str(error):
            return None
        try:
            log = str(runtime._paths(self.profile)[2])
        except Exception:
            log = "the host log"
        return (f"Run `litor launch` again. If it stops again, run `litor doctor` and send what it prints, together with the file {log}, "
                "when you ask for help. Nothing was changed on your computer.")

    def mac_first_start(self) -> bool:
        if sys.platform != "darwin":
            return False
        if getattr(self, "engine_fresh", False):
            return True
        return self.engine_first_start_here()

    def engine_first_start_here(self) -> bool:
        try:
            found = self.engine_exe_path()
            if not found:
                return False
            exe = Path(found)
            st = exe.stat()
            key = f"{exe}|{st.st_size}|{st.st_mtime_ns}"
            mark = launch_dir() / "mac-engines-started.json"
            try:
                seen = json.loads(mark.read_text(encoding="utf-8"))
                seen = seen if isinstance(seen, list) else []
            except (OSError, ValueError):
                seen = []
            if key in seen:
                return False
            write_private(mark, [*seen[-20:], key])
            return True
        except Exception:
            return False

    def engine_exe_path(self) -> str:
        try:
            exe = read_config(self.config_path).get("engine") if self.config_path else None
            if exe:
                return str(exe)
        except (OSError, ValueError, TypeError):
            pass
        from litor_ctl import engine_component as ec
        return str((ec.status().get("engine") or {}).get("exe") or "")

    def server_log_path(self) -> Path | None:
        try:
            from litor_ctl import runtime
            return runtime.runtime_dir() / f"{self.profile}.server.log"
        except Exception:
            return None

    def log_marks(self) -> dict:
        marks = {}
        paths = [self.server_log_path()]
        try:
            paths.append(Path(read_config(self.config_path).get("log"))) if self.config_path else None
        except (OSError, ValueError, TypeError):
            pass
        for path in paths:
            try:
                marks[str(path)] = Path(path).stat().st_size if path else 0
            except OSError:
                if path:
                    marks[str(path)] = 0
        return marks

    def check_port_free(self) -> None:
        import socket
        port = int(self.s.port)
        busy = False
        for host in (("127.0.0.1",) if not (self.s.access == "address" and self.s.listen) else (self.s.listen,)):
            try:
                with socket.create_connection((host, port), timeout=1.0):
                    busy = True
            except OSError:
                pass
        if not busy:
            return
        raise LaunchError(f"Port {port} is already in use by another program.",
                          f"Close it, or start with a different port (for example --port {port + 1}).", 6)

    def end_failed_start(self) -> None:
        from litor_ctl import runtime
        try:
            runtime.stop(self.profile, timeout=30)
        except Exception:
            pass
        try:
            runtime.cleanup(self.profile)
        except Exception:
            pass

    def report_drafting(self) -> None:
        try:
            import urllib.request
            headers = {"Authorization": f"Bearer {self.s.api_key}"} if self.s.api_key else {}
            with urllib.request.urlopen(urllib.request.Request(acc.local_url(self.s) + "/metrics", headers=headers), timeout=4) as resp:
                info = (json.loads(resp.read().decode("utf-8", "replace")).get("engine") or {})
        except Exception:
            return
        self.report_split_fallback(info)
        self.report_vision(info)
        note = str(info.get("drafting_note") or "")
        if note:
            self.notices.append(note)
            self.emit("start", note, None)

    def report_vision(self, info: dict) -> None:
        note = str(info.get("vision_note") or "")
        if note and note not in self.notices:
            self.notices.append(note)
            self.emit("start", note, None, level="warn")

    def report_split_fallback(self, info: dict) -> None:
        if not info.get("split_fallback"):
            return
        why = ""
        try:
            log = read_config(self.config_path).get("log") if self.config_path else None
            lines = Path(str(log) + ".split-engine").read_text(encoding="utf-8", errors="replace").splitlines() if log else []
            why = next((ln.strip() for ln in reversed(lines) if ln.lstrip().startswith("sfnx:")), "")
        except Exception:
            why = ""
        text = "The all-cards split engine could not start" + (f" ({why})" if why else "") + "; running the normal layer split."
        self.notices[:] = [n for n in self.notices if not n.startswith("Using the all-cards split engine")]
        self.notices.append(text)
        self.emit("start", text, None, level="warn")

    def open_access(self) -> str | None:
        s = self.s
        missing = acc.missing_helper(s.access)
        tunnel = None
        if s.access == "cloudflare":
            if missing:
                self.notices.append(missing + " The server is running on this computer meanwhile.")
                self.emit("access", missing, level="warn")
            else:
                self.emit("access", "Opening a Cloudflare quick tunnel…")
                tunnel, msg = acc.start_tunnel(self.profile, int(s.port))
                if tunnel is None:
                    self.notices.append(msg)
                self.emit("access", msg, level="info" if tunnel else "warn", url=tunnel)
        elif missing:
            self.notices.append(missing)
            self.emit("access", missing, level="warn")
        else:
            self.emit("access", "Ready: " + ", ".join(acc.urls_for(s)), 100)
        return tunnel

    def row(self):
        s = self.s
        return next((r for r in self.catalog.rows() if (r.family, r.model) == (s.family, s.model)), None)

    def drafter_part(self) -> dict | None:
        from litor_ctl import drafting, drafting_fetch
        _b, _cfg = self.installed_state()
        if _b is not None and self.other_copy() is not None:
            _cfg = None
        elif _b is not None:
            _cfg = read_config(_b)
        want = self.drafting_inputs(_cfg or {})
        want["data_dir"] = want["data_dir"] or self.existing_data_dir() or self.catalog.data_dir()
        sig = self.drafting_signals(_cfg or {}, want)
        missing_stock = drafting.needs_pack(**want, **sig)
        if not (missing_stock or drafting.needs_tuned(**want, **sig)):
            return None
        label = "the DFlash2 drafter"
        offered = None
        variant = None
        if drafting.tuned_applies(want["backend"], want["model_name"], want["archs"], **sig):
            variant = drafting.tuned_variant(want["backend"], want["model_name"])
            key = (want["backend"], variant)
            self.tuned_wanted = key
            offered = self.tuned_offered.get(key)
            if offered is None and self.look_up_feed:
                offered = self.tuned_offered[key] = drafting_fetch.tuned_offered(feed=self.feed, backend=want["backend"], variant=variant)
            if offered is not False:
                gb = drafting.tuned_pack(variant).gb
                return {"kind": "dflash2", "label": label, "gb": gb, "disk_gb": gb, "tuned": True, "variant": variant, "data_dir": str(want["data_dir"])}
        if not missing_stock:
            return None
        reads_q4 = want["backend"] != "sycl" and (drafting.installed_engine_exe() is None or drafting.engine_has_selector_q4())
        disk = (drafting.PACK_BYTES + (drafting.CONVERTED_BYTES if reads_q4 else 0)) / 1e9
        return {"kind": "dflash2", "label": label, "gb": drafting.DOWNLOAD_GB, "disk_gb": round(disk, 2), "tuned": False, "reads_q4": reads_q4, "data_dir": str(want["data_dir"])}

    def download_plan(self) -> dict:
        from litor_ctl import engine_component
        from litor_ctl import discovery
        from litor_ctl.discovery import MMPROJ_GB, MTP_FETCH_GB
        s = self.s
        st = self.model_state()
        parts = [{"kind": p.kind, "label": p.label, "gb": round(p.gb, 1)} for p in st.parts if p.gb >= 0.05]
        row = self.row()
        helpers = s.family in modelstate.HELPER_FAMILIES
        wants_pictures = s.vision not in (None, "off") and row is not None and bool(row.images)
        if helpers and (st.own_files or not st.installed):

            have = {p["kind"] for p in parts}
            try:
                data = Path(st.folder) if st.folder else (Path(s.data_dir) if s.data_dir else (self.existing_data_dir() or self.catalog.data_dir()))

                homes = [data, *[d for d in modelstate.data_places(self.catalog, Path(s.data_dir) if s.data_dir else None) if d != data]]
                if modelstate.mtp_choice(s.mtp, self.resolved_drafting(s.family)) != "off" and "mtp" not in have and discovery.mtp_layer_in(*homes) is None:
                    parts.append({"kind": "mtp", "label": "the draft layer", "gb": MTP_FETCH_GB})
                own = None
                if s.model_path:
                    own = Path(s.model_path)
                    own = own if own.is_dir() else own.parent

                has_reader = modelstate.reader_present(self.catalog, s.family, homes, own=own)
                if wants_pictures and "mmproj" not in have and not has_reader:
                    parts.append({"kind": "mmproj", "label": "the picture reader", "gb": MMPROJ_GB})
            except OSError:
                pass
        try:
            part = self.drafter_part()
            if part is not None:
                parts.append(part)
        except Exception:
            pass
        gap = self.ready_pack_gap() if st.own_files else None
        if gap:

            parts = [p for p in parts if p["kind"] != "weights"] + [{"kind": "weights", "label": "the ready-made pack", "gb": gap["gb"]}]
        intel = self.intel_chosen()
        if intel:
            parts = [p for p in parts if p["kind"] not in ("mtp", "mmproj")]
        gb = round(sum(p["gb"] for p in parts), 1)
        engine, here = True, []
        try:
            report = engine_component.status(Path(self.components_dir) if self.components_dir else None)
            engine = bool(report.get("usable"))
            here = [str(i.get("version")) for i in report.get("installed") or [] if i.get("version")]
        except Exception:
            pass
        if gb < 0.05:
            text = ("Nothing to download: your model files are used where they are." if st.own_files
                    else "Nothing to download: the model is already on this computer.")
        else:
            names = [f"{p['label']} ({p['gb']:.2f} GB)" if p["kind"] == "dflash2" and p["gb"] < 1 else f"{p['label']} ({p['gb']:.1f} GB)" for p in parts]
            what = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
            other = self.other_copy()
            text = (f"About {gb:.1f} GB to download into {Path(s.data_dir).expanduser()}: {what}." if other is not None else
                    f"About {gb:.1f} GB to download: {what}.")
            if other is not None:
                text += f" The copy in {other} is not used with this --data-dir."
            if st.on_disk_gb >= 1:
                text += f" {st.on_disk_gb:.0f} GB of the model is already in its folder."
            if st.own_files:
                text += " Your model files are used where they are."
            if gap:
                text += (f" This is a ready-made pack, and setup takes it from its own folder ({gap['folder']}), not from where your files are. "
                         "Copy or link your pack there to use it as it is" +
                         (f"; only {gap['free_gb']:.0f} GB are free on that drive, so choose a bigger drive with --data-dir" if gap.get("free_gb") is not None and gap["free_gb"] < gap["gb"] else "") + ".")
            if any(p["kind"] == "mmproj" for p in parts):
                text += " To skip the picture reader (the model then answers text only), add --vision off; or put its mmproj file next to your model files."
            if any(p["kind"] == "mtp" for p in parts):
                text += " To skip the draft layer (a little slower, less memory), add --mtp off."
            if any(p["kind"] == "dflash2" for p in parts):
                text += " To skip the DFlash2 drafter, add --drafting mtp."
        if not engine and here:

            text += (f" An engine ({', '.join(here[:3])}) is installed, but it did not pass Litor's check on this computer, so Litor looks for a working one "
                     "first. `litor components engine` says why.")
        elif not engine:
            text += " The engine for your graphics card is downloaded first (from the update source; its size is shown when it starts)."
        if intel:
            text += " For the Intel card Litor builds the model's pack from your files itself, once; it takes a few minutes and downloads nothing."
        return {"gb": gb, "parts": parts, "engine_missing": not engine and not here, "engine_usable": engine, "own_files": st.own_files, "text": text}

    def ready_pack_gap(self) -> dict | None:
        s = self.s
        try:
            mod = self.catalog.litor.setup_module()
            _m, families, _c, _src = self.catalog.tables()
            if mod is None or not (families.get(s.family or "") or {}).get("ready") or not hasattr(mod, "ready_needed"):
                return None
            data = Path(s.data_dir) if s.data_dir else (self.existing_data_dir() or self.catalog.data_dir())
            models_dir = data / "models"
            need = 0
            for f in mod.ready_needed(s.model, models_dir):
                if not mod.ready_verified(mod.ready_where(models_dir, f), f[5]):
                    need += int(f[4])
            if need <= 0:
                return None
            probe = next((q for q in (models_dir, *models_dir.parents) if q.exists()), None)
            free = self.catalog.disk_free(probe) if probe is not None else None
            return {"gb": round(need / 1e9, 1), "folder": str(models_dir), "free_gb": free}
        except Exception:
            return None

    def preflight_words(self) -> list[str]:
        out: list[str] = list(self.identity_notes)
        try:
            from litor_ctl import engine_component as ec
            report = ec.status(Path(self.components_dir) if self.components_dir else None)
            if report.get("usable"):
                stale = self.stale_engine(report["engine"].get("version"))
                if stale:
                    out.append(stale + " Litor will ask before updating it (`litor update` does it now).")
        except Exception:
            pass
        try:
            out += install_isolation_words(self.catalog, self.s.data_dir)
        except Exception:
            pass
        return out

    def plan(self) -> dict:
        s = self.s
        self.keep_saved_off()
        self.keep_saved_word()
        self.check_own_files()
        warns = [n.line() for n in (*S.check_access(s),)]
        warns += self.preflight_words()
        row = self.row()
        try:
            self.resolved_vision()
        except Exception:
            pass
        try:
            download = self.download_plan()
        except Exception:
            download = {"gb": None, "parts": [], "engine_missing": None, "own_files": bool(s.model_path),
                        "text": "How much would be downloaded could not be worked out here."}
        title = row.title if row is not None else (f"{s.family} {s.model}" if s.model else None)
        model = {"title": title, "family": s.family, "model": s.model, "model_gb": row.download_gb if row is not None else None,
                 "own_files": bool(s.model_path), "folder": s.model_path}
        out = {"profile": self.profile, "settings": s.to_dict(with_key=False), "warnings": warns,
               "flags": S.flags_text(s), "steps": list(STAGES), "model": model, "download": download, "drafting": self.drafting_plan_line()}
        return out

    def feed_without_draft_layer(self, family: str | None = None) -> bool:
        try:
            fam = self.catalog.tables()[1].get(family or self.s.family) or {}
            return bool(fam.get("feed")) and fam.get("drafter") == "none"
        except Exception:
            return False

    def fetch_missing_drafter(self, base_path: Path) -> Path:
        from litor_ctl import drafting
        try:
            cfg = read_config(base_path)
            want = self.drafting_inputs(cfg)
            if not cfg or drafting.normalize(want["mode"]) == "off" or want.get("mtp_here") is not False or self.feed_without_draft_layer() \
                    or self.s.family not in modelstate.HELPER_FAMILIES or drafting.decide(**want, **self.drafting_signals(cfg, want)).drafter != "off":
                return base_path
        except Exception:
            return base_path
        self._layer_fetch = True
        try:
            return self.ensure_model()
        except Cancelled:
            raise
        except LaunchError:
            return base_path
        finally:
            self._layer_fetch = False

    def note_setup_lines(self, lines: list[str]) -> None:
        from litor_ctl import netpolicy
        tail = netpolicy.WORDS["offline"].split("{host}", 1)[1].format(what="the draft layer")
        if any(tail in str(line) for line in lines or []):
            self._mtp_offline = True

    last_run: str = ""

    def say_last_run(self) -> None:
        try:
            from server import lastrun
            if not _on_linux() or os.environ.get("LITOR_LASTRUN") == "0":
                return
            old = json.loads(lastrun.marker_path(self.profile).read_text(encoding="utf-8"))
            words = lastrun.previous_end_words(old).removeprefix("[litor] ")
        except Exception:
            return
        if words:
            self.last_run = words
            self.notices.append(words)
            self.emit("note", words, None, level="warn")

    def say_mtp_offline(self, base_path: Path) -> None:
        if not getattr(self, "_mtp_offline", False) or getattr(self, "_mtp_offline_said", False):
            return
        from litor_ctl import drafting
        try:
            cfg = read_config(base_path)
            want = self.drafting_inputs(cfg)
            if drafting.normalize(want["mode"]) == "off" or drafting.decide(**want, **self.drafting_signals(cfg, want)).drafter != "off":
                return
        except Exception:
            return
        self._mtp_offline_said = True
        df2 = getattr(self, "_df2_offline", None)
        if df2:
            self.emit("model", df2, None, level="warn")
            return
        self.notices.append(drafting.MTP_OFFLINE_NOTE)
        self.emit("model", drafting.MTP_OFFLINE_NOTE, None, level="warn")

    def keep_saved_off(self) -> None:
        s = self.s
        if s.drafting is not None:
            return
        try:
            from litor_ctl import drafting
            prev = read_config(launch_dir() / f"{self.name}.json")
            if not isinstance(prev, dict) or drafting.normalize(prev.get("drafting")) != "off":
                return
            path = self.catalog.installed_config(self.catalog.tag_of(s.family, s.model))
            if path is not None and read_config(path).get("drafting") is not None:
                return
            s.drafting = "off"
        except Exception:
            return

    def keep_saved_word(self) -> None:
        s = self.s
        if s.drafting is not None:
            return
        try:
            from litor_ctl import drafting
            word = saved_launch_word(self.name)
            if word is None or word == "off" or modelstate.drafting_for_family(word, s.family) is None:
                return
            path = self.catalog.installed_config(self.catalog.tag_of(s.family, s.model))
            installed = read_config(path) if path is not None else {}
            if isinstance(installed, dict) and (installed.get("drafting") is not None or installed.get("mtp") is False):
                return
            s.drafting = drafting.normalize(word)
        except Exception:
            return

    def drafting_plan_line(self) -> str:
        from litor_ctl import drafting
        if self.feed_without_draft_layer():
            return drafting.summary_line(drafting.Decision("off", "off"))
        try:
            base, cfg = self.installed_state()
            want = self.drafting_inputs(cfg or {})
            if self.split_expected(cfg) and drafting.normalize(want.get("mode")) == "mtp":
                from litor_ctl.discovery import MTP_FETCH_GB
                from litor_ctl import split_engine as SE
                return SE.split_plan_line(MTP_FETCH_GB)
            sig = self.drafting_signals(cfg or {}, want)
            if drafting.needs_pack(**want, **sig) or drafting.needs_tuned(**want, **sig):
                return "Drafting: DFlash2 (its drafter is downloaded first)"
            return drafting.summary_line(drafting.decide(**want, **sig))
        except Exception:
            return ""

    def run(self, *, start: bool = True) -> Result:
        self.restart_after = start
        self.keep_saved_off()
        self.keep_saved_word()
        try:
            self.check_own_files()
            if start and self.s.access == "address":
                problem = acc.listen_problem(self.s.listen)
                if problem:
                    raise LaunchError(problem, "", 2)
            if start:
                reused = self.check_serving()
                if reused is not None:
                    return reused
                self.say_last_run()
            self.ensure_engine()
            self.check_cancel()
            if start:
                self.stop_before_setup()
                self.check_cancel()
            base = self.ensure_model()
            self.check_cancel()
            self.ensure_drafter(base)
            base = self.fetch_missing_drafter(base)
            self.say_mtp_offline(base)
            self.check_cancel()
            self.check_saved_state_readable()
            self.emit("config", "Writing this launch's settings…")
            cfg = self.build_config(base)
            self.announce_key_written()
            self.ensure_profile(cfg)
            self.emit("config", "Settings are saved.", 100)
            if self.engine_problem:
                text = no_engine_final(self.engine_problem, self.s.name or self.name)
                self.emit("done", text, 100, level="warn")
                return Result(self.profile, [], self.s.api_key, None, self.notices + [text], str(cfg), serving=False,
                              engine_problem=self.engine_problem, final_text=text)
            self.tune()
            self.check_cancel()
            if not start:
                return Result(self.profile, [], self.s.api_key, self.tune_word, self.notices, str(cfg))
            self.start()
            self.save_choices()
            tunnel = self.open_access()
            urls = acc.urls_for(self.s, tunnel_url=tunnel)
            res = Result(self.profile, urls, self.s.api_key, self.tune_word, self.notices, str(cfg), tunnel, last_run=self.last_run)
            self.emit("done", "Litor is serving.", 100, urls=urls)
            return res
        except Cancelled:
            self._stop_children()
            raise
        except LaunchError:
            self._stop_children()
            raise

    def stop(self) -> dict:
        from litor_ctl import runtime
        out = runtime.stop(self.profile, timeout=180)
        acc.stop_tunnel(self.profile)
        return out

from litor_ctl.models import ISSUE_WORDS, plain_issue

def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

CAUSE_LINE = re.compile(r"error|exception|failed|cannot|can't|could not|no device|not found|out of memory|unsupported|abort|invalid|missing|"
                        r"no kernel|illegal|denied|refus", re.I)

HSA_START = re.compile(r"hsa_exception|HSA_STATUS_ERROR", re.I)
HSA_START_NEXT = ("The graphics card was not ready yet; wait a few seconds and run it again. If it keeps happening, restart the PC "
                  "and report the log.")
VRAM_STOP_NEXT = ("A graphics card is too full for this start, even after Litor moved what it could to the processor and the RAM. Close other programs that use the "
                  "cards, or start on fewer cards (--gpu), or turn pictures off (--vision off); the context and the number of requests were not changed.")
KNOWN_CAUSES = (
    (re.compile(r"cannot run the expert kernel|needs AVX-?512", re.I),
     "This model folder holds the pack for CPUs with AVX-512, and this PC's CPU does not have it. Run `litor setup` again: on a CPU "
     "without AVX-512 it builds the pack that runs on AVX2 CPUs (Ryzen 3000-5000, Intel Core 12th-14th generation)."),
    (re.compile(r"no device of requested type|device not found|no (gpu|sycl|level.zero) device|permission denied.*(dri|render)", re.I),
     "The engine could not open the graphics card. On Linux the account must be allowed to use it: add it to the render group "
     "(`sudo usermod -aG render $USER`), log in again and start it again."),
    (re.compile(r"out of memory|not enough (gpu |video |free )?memory|cudaerrormemory|allocation failed", re.I),
     "The card or memory ran out. Close other programs that use the card, or choose a smaller context (`--context 16k`) and start again."),
    (re.compile(r"tqk\d|no kernel|unsupported (quant|type|model)|unknown (quant|tensor) type", re.I),
     "This engine is too old for this model. Update it with `litor update` and start again."),
    (re.compile(r"dll|libcu|cannot open shared object|0xc0000135", re.I),
     "A library the engine needs is missing. Update the engine (`litor update`) or install the graphics driver again."),

    (re.compile(r"requests at once do not fit", re.I),
     "This PC's memory cannot hold that many requests at once. Lower Concurrent requests in the app (or `--parallel` in the Terminal) by one and start again."),
)

def _lines_since(path: str | os.PathLike | None, mark: int | None, limit: int = 65536) -> list[str]:
    if not path:
        return []
    try:
        with open(path, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            start = 0 if (mark is None or mark > size) else mark
            stream.seek(max(start, size - limit))
            data = stream.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [x.rstrip() for x in data.splitlines() if x.strip()]

def engine_log_tail(config: Path | None, limit: int = 65536, since: dict | None = None) -> tuple[list[str], str | None]:
    log = None
    if config:
        try:
            log = read_config(config).get("log")
        except (OSError, ValueError):
            log = None
    if not log:
        return [], None
    if since is not None:
        return _lines_since(log, since.get(str(log)), limit), str(log)
    try:
        with open(log, "rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - limit))
            data = stream.read().decode("utf-8", "replace")
    except OSError:
        return [], str(log)
    return [x.rstrip() for x in data.splitlines() if x.strip()], str(log)

def _reader_token_limit(config: Path | None) -> int | None:
    try:
        value = (read_config(config).get("vision") or {}).get("max_tokens") if config else None
        return int(value) if value is not None else None
    except (OSError, ValueError, TypeError, AttributeError):
        return None

def _reader_room_facts(config: Path | None, room: reader_room.NoRoom) -> tuple[int | None, int | None]:
    card = free = None
    try:
        cfg = read_config(config) if config else {}
        vision = cfg.get("vision") or {}
        if vision.get("cuda_device") is not None:
            visible = [vision["cuda_device"]]
        else:
            from server import server as _server
            visible = _server.hip_visible(cfg) if cfg.get("backend") == "hip" else _server.ordered_gpus(cfg)
        card = reader_room.physical_card(room.device, visible)
    except Exception:
        card = None
    if card is not None:
        try:
            from litor_ctl import split_engine as SE
            cards = SE.probe_cards([card])
            free = cards[0].free_mib if cards else None
        except Exception:
            free = None
    return card, free

def explain_engine_exit(result: dict, config: Path | None, marks: dict | None = None, server_log: Path | None = None,
                        shared_memory: bool = False) -> tuple[str, str]:
    server_lines = _lines_since(server_log, (marks or {}).get(str(server_log))) if (server_log and marks is not None) else []
    for x in server_lines:
        busy = re.search(r"port (\d+) is already in use", x)
        if busy:
            return (f"Port {busy.group(1)} is already in use by another program.",
                    f"Close it, or start with a different port (for example --port {int(busy.group(1)) + 1}). The server's log: {server_log}")
    lines, log = engine_log_tail(config, since=marks)
    if marks is not None and not lines:
        own = [x for x in server_lines if re.search(r"server\.py: error:|error:", x, re.I)]
        if own:
            lines, log = own, str(server_log)
    lines = lines or [x.strip() for x in str(result.get("log_tail") or "").split(" | ") if x.strip()]

    vram_cause = vram_fit.engine_stop_reason(lines)
    reader = None if vram_cause else reader_room.find(lines)
    cause = vram_cause or next((x for x in reversed(lines) if CAUSE_LINE.search(x) and not x.lstrip().startswith(("litor generate: ", "litor serve: expert"))), None)
    cause = (cause or (lines[-1] if lines else "")).strip()
    cause = re.sub(r"^(\[litor\]\s*)?(\d{4}-\d\d-\d\d[ T][\d:.]+\s*)?", "", cause)[:240]
    state, why = result.get("state"), result.get("error") or result.get("message")
    if why == "startup_wait_expired":
        stage = "The model did not finish loading in time"
    elif why == "server_exited" or result.get("engine_exit_code") is not None:
        code = result.get("engine_exit_code")
        stage = "The engine stopped while it was loading the model" + (f" (exit code {code})" if code not in (None, 0) else "")
    else:
        stage = f"The server did not become ready ({state}: {why or 'see the engine log'})"
    hsa = HSA_START.search(" ".join(lines + [str(why or "")]))
    if hsa:

        real = next((x for x in reversed(lines) if any(p.search(x) for p, _ in KNOWN_CAUSES)), None)
        if real:
            hsa = None
            cause = re.sub(r"^(\[litor\]\s*)?(\d{4}-\d\d-\d\d[ T][\d:.]+\s*)?", "", real.strip())[:240]
        else:
            cause = ""
    if reader is not None and not hsa:
        card, free = _reader_room_facts(config, reader)
        said, nxt = reader_room.could_not_start(card, reader_room.whole_need_mib(reader.need_mib, _reader_token_limit(config)), free)
        return said, nxt + _log_sentence(log)
    text = stage + (f": {cause}" if cause else ".")
    if not text.endswith((".", "!")):
        text += "."
    step = HSA_START_NEXT if hsa else (VRAM_STOP_NEXT if vram_cause else next((words for pattern, words in KNOWN_CAUSES if pattern.search(" ".join([cause, str(why or "")]))), "Run it again; if it repeats, report the log."))
    if shared_memory and not hsa and not any(p.search(" ".join([cause, str(why or "")])) for p, _ in (*KNOWN_CAUSES[:2], KNOWN_CAUSES[-1])):

        try:
            from litor_ctl import uma_pool, user_args as _ua
            cfg = read_config(config) if config else {}
            effective = {"args": list(cfg.get("args") or []), _ua.USER_KEY: cfg.get(_ua.USER_KEY)}
            _ua.apply(effective)
            advice = uma_pool.stop_advice(effective["args"])
        except Exception:
            advice = None
        if advice:
            if cause and not CAUSE_LINE.search(cause):
                text = stage + "."
            return text, advice + _log_sentence(log)
    return text, step + _log_sentence(log)

def _log_sentence(log: str | None) -> str:
    if log and os.path.isfile(log):
        return f" The engine's log: {log}"
    if log:
        return " The engine did not get as far as writing its log, so the reason is in the lines above (`litor logs` has the server's own)."
    return " The engine's log has the reason (litor logs, or the log named in the run config)."

LEFTOVER_STATES = ("ready", "starting", "failed", "stale")

PROFILE_BUSY = re.compile(r"already has a live managed runtime", re.I)

def _log_hint(config: Path | None, error: object = None) -> str:
    if PROFILE_BUSY.search(str(error or "")):
        return ("Another Litor server for this preset is still running or starting, or one that stopped has not been cleared, so this start never began "
                "and there is no engine log for it. Run `litor launch --stop`, then start again without --retune: a tuning that finished is kept and is not measured again.")
    log = None
    if config:
        try:
            log = read_config(config).get("log")
        except (OSError, ValueError):
            log = None
    if log and os.path.isfile(log):
        return f"The engine's log has the reason: {log}"
    if log:
        return "The engine did not get as far as writing its log, so the reason is the message above (`litor logs` has the server's own)."
    return "The engine's log has the reason (litor logs, or the log named in the run config)."
