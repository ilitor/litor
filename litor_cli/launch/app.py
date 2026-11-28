from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from textual.app import App
from textual.binding import Binding

from litor_cli.launch import access as acc
from litor_cli.launch import params as P
from litor_cli.launch import settings as S
from litor_cli.launch import store
from litor_cli.launch.catalog import Catalog
from litor_cli.launch.runner import Cancelled, Event, LaunchError, Result, Runner, auto_signals, read_config
from litor_cli.launch.screens import (AccessScreen, AdvancedScreen, CardsScreen, ConfirmScreen, ContextScreen, DraftingScreen, FolderScreen,
                                       ModelScreen, ParallelScreen, PicturesScreen, RunScreen, SaveScreen, StartScreen,
                                       TuningScreen, flow_for)
from litor_cli.launch.widgets import CSS, Glyphs

SCREENS = {"model": ModelScreen, "cards": CardsScreen, "folder": FolderScreen, "context": ContextScreen, "pictures": PicturesScreen, "drafting": DraftingScreen,
           "parallel": ParallelScreen, "tuning": TuningScreen, "advanced": AdvancedScreen, "access": AccessScreen, "save": SaveScreen}

@dataclass
class Ctx:

    catalog: Catalog
    computer: Any
    rows: list
    settings: S.LaunchSettings
    glyphs: Glyphs = field(default_factory=Glyphs)
    feed: str | None = None
    move_data: bool = False
    retune: bool = False
    restart: bool = False
    pending_save: str | None = None
    notes: list[str] = field(default_factory=list)
    start_own_files: bool = False
    picked_in_list: bool = False
    tune_chosen: bool = False
    fresh_setup: bool = True
    engine_note: str = ""
    engine_flags: list[str] | None = None
    _adv: list | None = None
    _help: str | None = None
    _help_exe: str | None = None
    _cmd: tuple | None = None
    probe_offline: bool = False
    offline: bool | None = None
    _probing: bool = False
    tuned_offered: dict = field(default_factory=dict)
    _tuned_asking: set = field(default_factory=set)
    _tuned_wanted: tuple | None = None

    def probe_now(self) -> bool:
        from urllib.parse import urlparse
        from litor_ctl import drafting, drafting_fetch
        urls = []
        for u in (drafting.base_url(), drafting_fetch._feed_source(self.feed)):
            if not str(u).lower().startswith(("http://", "https://")):
                continue
            if (urlparse(str(u)).hostname or "").lower() in ("127.0.0.1", "localhost", "::1"):
                continue
            urls.append(u)
        return bool(urls) and not any(drafting_fetch.online(url, timeout=4.0) for url in urls)

    def is_offline(self) -> bool:
        if self.offline is None and self.probe_offline:
            try:
                self.offline = self.probe_now()
            except Exception:
                self.offline = False
        return bool(self.offline)

    def check_offline(self, on_done=None) -> None:
        if not self.probe_offline or self.offline is not None or self._probing:
            return
        self._probing = True

        def run() -> None:
            try:
                self.offline = self.probe_now()
            except Exception:
                self.offline = False
            finally:
                self._probing = False
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass
        import threading
        threading.Thread(target=run, daemon=True, name="offline-check").start()

    def download_plan(self) -> dict | None:
        import dataclasses
        import json
        try:
            key = json.dumps(dataclasses.asdict(self.settings), sort_keys=True, default=str)
        except Exception:
            key = None
        cached = getattr(self, "_plan", None)
        if key is not None and cached is not None and cached[0] == key:
            return cached[1]
        try:
            from litor_cli.launch.runner import Runner as PlanRunner
            planner = PlanRunner(self.settings, catalog=self.catalog, feed=self.feed)
            planner.tuned_offered = self.tuned_offered
            plan = planner.download_plan()
            self._tuned_wanted = planner.tuned_wanted
        except Exception:
            plan = None
        if key is not None:
            self._plan = (key, plan)
        return plan

    def drafter_term(self) -> str:
        import dataclasses
        import json
        try:
            key = json.dumps(dataclasses.asdict(self.settings), sort_keys=True, default=str)
        except Exception:
            key = None
        cached = getattr(self, "_term", None)
        if key is not None and cached is not None and cached[0] == key:
            return cached[1]
        try:
            from litor_cli.launch.runner import Runner as PlanRunner
            resolved = PlanRunner(self.settings, catalog=self.catalog).resolved_drafting(self.settings.family)
        except Exception:
            resolved = "mtp"
        word = {"dflash2": "the DFlash2 drafter", "mtp": "the draft layer"}.get(resolved, "")
        if key is not None:
            self._term = (key, word)
        return word

    def check_tuned(self, on_done=None) -> None:
        key = getattr(self, "_tuned_wanted", None)
        if not self.probe_offline or key is None or key in self.tuned_offered or key in self._tuned_asking:
            return
        self._tuned_asking.add(key)

        def run() -> None:
            try:
                from litor_ctl import drafting_fetch
                self.tuned_offered[key] = drafting_fetch.tuned_offered(feed=self.feed, backend=key[0], variant=key[1])
            except Exception:
                self.tuned_offered[key] = None
            finally:
                self._tuned_asking.discard(key)
            self._plan = None
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    pass
        import threading
        threading.Thread(target=run, daemon=True, name="feed-check").start()

    def refresh_disk(self) -> None:
        s = self.settings
        try:
            self.catalog.apply_disk(self.rows, self.computer.raw, own=(s.family, s.model) if s.model_path and s.family and s.model else None)
        except Exception:
            pass

    def computer_line(self, width: int | None = None) -> str:
        try:
            free = self.catalog.disk_free(self.settings.data_dir or self.catalog.data_dir())
            if free is not None:
                self.computer.disk_free_gb = free
        except Exception:
            pass
        return self.computer.line(width=width)

    def card_roles(self) -> tuple[dict[int, str], list[dict]] | None:
        c = self.computer
        if len(c.usable_gpus) < 2:
            return None
        try:
            from litor_ctl import gpu_roles
            from litor_cli.launch.runner import installed_cards
            cards = gpu_roles.rows(c.gpus, c.engine_vendor)
            s = self.settings
            if s.gpu_roles:
                return gpu_roles.normalize({int(k): v for k, v in s.gpu_roles.items()}, cards), cards
            if s.gpus:
                return gpu_roles.from_legacy(list(s.gpus), cards, "as_given"), cards
            try:
                inst = installed_cards(self.base_config(), c.usable_gpus)
            except Exception:
                inst = None
            if inst:
                return gpu_roles.from_legacy(inst, cards, "as_given"), cards
            return dict(gpu_roles.recommend(cards, c.engine_vendor)["roles"]), cards
        except Exception:
            return None

    def cards_line(self) -> str | None:
        found = self.card_roles()
        if found is None:
            return None
        from litor_ctl import gpu_roles
        return gpu_roles.describe(found[0], found[1]) or None

    def flags_line(self) -> str:
        line = S.flags_text(self.settings)
        found = self.card_roles()
        if found is not None and not self.settings.gpu_roles and not self.settings.gpus:
            line += " --gpu-roles " + ",".join(f"{k}={v}" for k, v in sorted(found[0].items()))
        return line

    def default_name(self) -> str:
        s = self.settings
        base = f"{s.model or 'my model'} {S.context_label(s.context)}"
        names = {p.name for p in store.list_presets()}
        if base not in names:
            return base
        n = 2
        while f"{base} ({n})" in names:
            n += 1
        return f"{base} ({n})"

    def warnings(self) -> list[str]:
        s = self.settings
        out = [n.line() for n in S.check_access(s)]
        out += [n.line() for n in S.check_parallel(s, vram_gb=self.computer.main_vram_gb or None)]
        out += [n.line() for n in S.check_context(s)]
        r = next((x for x in self.rows if (x.family, x.model) == (s.family, s.model)), None)
        if r is not None and r.verdict == "disk":
            if s.model_path:
                r = r.without_disk()
            elif s.data_dir:
                other = self.catalog.disk_free(s.data_dir)
                if other is not None and other >= r.disk_need_gb:
                    r = r.without_disk()
        if r is not None and r.verdict != "fits":
            out.append(f"{r.title}: {r.sentence}.")
        if self.computer.other_vendor_note:
            out.append(self.computer.other_vendor_note)
        missing = acc.missing_helper(s.access)
        if missing:
            out.append(missing)
        return out

    def base_config(self) -> dict | None:
        s = self.settings
        if not (s.family and s.model):
            return None
        path = self.catalog.installed_config(self.catalog.tag_of(s.family, s.model))
        if path is None:
            return None
        try:
            return read_config(path)
        except (OSError, ValueError):
            return None

    def engine_exe(self) -> str | None:
        try:
            from litor_ctl import engine_component as ec
            rep = ec.status()
            return (rep.get("engine") or {}).get("exe") if rep.get("usable") else None
        except Exception:
            return None

    def model_state(self, data_dir: str | None = None):
        from litor_cli.launch import modelstate
        s = self.settings
        return modelstate.assess(self.catalog, s.family, s.model, vision=s.vision, model_path=s.model_path,
                                 data_dir=data_dir if data_dir is not None else s.data_dir, rows=self.rows, mtp=s.mtp,
                                 drafting=modelstate.resolved_drafting(s.drafting, s.family, **auto_signals(self.catalog, s, s.family)))

    def default_folder(self) -> Path:
        s = self.settings
        if s.model_path:
            try:
                from litor_ctl import discovery
                p = Path(s.model_path).expanduser()
                first = p if p.is_file() else next(iter(sorted(p.glob("*.gguf"))), None)
                found = discovery.writable_beside(first) if first else None
                if found:
                    return Path(found)
            except OSError:
                pass
            return self.catalog.data_dir()
        return self.catalog.data_dir_for(s.family, s.model)

    def invalidate_rows(self) -> None:
        self._adv = None

    def advanced_rows(self) -> list[P.Row]:
        if self._adv is not None:
            return self._adv
        s = self.settings
        cfg = self.base_config()
        base_args = list((cfg or {}).get("args") or [])
        base_env = dict((cfg or {}).get("env") or {})
        tuned_args, tuned_env = None, None
        if cfg:
            try:
                from litor_ctl import presets
                merged, info = presets.overlay(cfg)
                if info.get("applied"):
                    tuned_args, tuned_env = list(merged.get("args") or []), dict(merged.get("env") or {})
            except Exception:
                pass
        exe = self.engine_exe()
        if exe and exe == self._help_exe:
            text = self._help
        else:
            text = P.engine_help_text(exe) if exe else None
            if text:
                self._help_exe, self._help = exe, text
        if exe and text:
            self.engine_flags = sorted({p.name for p in P.parse_help(text)})
            self.engine_note = ""
        else:
            self.engine_flags = None
            self.engine_note = ("The engine is not installed yet, so this list shows only what this launch uses. The full list "
                                "appears after the first launch installs it.") if not exe else \
                               "The engine's own list could not be read here; names are not checked."
        if not cfg and not s.extra:
            self.engine_note = self.engine_note or "The model is not installed yet; the defaults and tuned values appear after it is."
        from litor_ctl import speed_switches
        gpus = list(getattr(self.computer, "gpus", None) or [])
        switches = P.switch_params(speed_switches.applicable(cfg, gpus, self.catalog.installed_backend()))
        self._adv = P.build_rows(text, base_args, tuned_args, base_env, tuned_env, s.extra, switches)
        return self._adv

    def command_text(self) -> str:
        s = self.settings
        cfg = self.base_config()
        if cfg is None:
            return self._runtime_line() + "   (the engine command is shown once the model is installed)"
        try:
            import dataclasses
            import json
            key = json.dumps([dataclasses.asdict(s), cfg], sort_keys=True, default=str)
        except Exception:
            key = None
        if key is not None and self._cmd is not None and self._cmd[0] == key:
            command = self._cmd[1]
        else:
            command = self._engine_command(cfg)
            if key is not None:
                self._cmd = (key, command)
        return command if command is not None else self._runtime_line()

    def _runtime_line(self) -> str:
        s = self.settings
        return f"litor runtime start --profile {'launch-' + S.slug(s.name or self.default_name())}"

    def _engine_command(self, cfg: dict) -> str | None:
        s = self.settings
        try:
            from litor_ctl import tune_knobs
            from litor_cli.launch.runner import apply_choices, cards_for_launch, derive_config
            from server.server import engine_args
            import contextlib
            import io
            d = derive_config(apply_choices(cfg, s), s, bool_flags=tune_knobs.BOOL_FLAGS, gpus=cards_for_launch(s, self.catalog, base=cfg))
            if s.parallel:
                d["parallel"] = s.parallel
            with contextlib.redirect_stdout(io.StringIO()):
                argv = engine_args(d)
            argv = ["***" if (i and argv[i - 1] in ("--api-key",)) else a for i, a in enumerate(argv)]
            return f"{Path(str(d.get('exe', 'engine'))).name} {' '.join(str(a) for a in argv)}"
        except Exception:
            return None

def _info_for(result: Result, s: S.LaunchSettings) -> dict:
    cfg = {}
    try:
        cfg = read_config(Path(result.config))
    except (OSError, ValueError):
        pass
    return {"url": result.urls[0] if result.urls else f"http://127.0.0.1:{s.port}", "urls": result.urls, "key": result.key,
            "model": cfg.get("model_name") or "litor", "context": s.context, "name": s.name, "profile": result.profile, "running": True,
            "tunnel": result.tunnel, "last_run": getattr(result, "last_run", "")}

def run_monitor(info: dict, *, keep_default: bool = True, color: str = "auto") -> int:
    from litor_cli.client import Endpoint
    from litor_cli.launch.monitor_ext import LaunchMonitor
    local = next((u for u in info.get("urls", []) if "127.0.0.1" in u), None) or \
        (info.get("urls") or [None])[0] or f"http://127.0.0.1:{info.get('port', S.DEFAULT_PORT)}"
    endpoint = Endpoint(local, info.get("key"), 3.0, "")
    app = LaunchMonitor(endpoint, None, info={**info, "daily_check": True}, color=color)
    app.run()
    if app.stop_requested:
        from litor_ctl import runtime
        try:
            runtime.stop(info["profile"], timeout=180)
        except Exception as e:
            print(f"litor: could not stop the server: {e}", file=sys.stderr)
            return 6
        acc.stop_tunnel(info["profile"])
        print("Stopped. The model is unloaded and the graphics memory is free.")
    else:
        print(f"Still serving at {info['url']}. Watch it again: litor monitor --url {info['url']}   Stop: litor launch --stop")
    return 0

