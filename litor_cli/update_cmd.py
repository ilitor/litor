from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

DEFAULT_FEED = "https://github.com/Niko1221/Litor/releases/latest/download/litor-feed.json"
ENV_FEED = "LITOR_UPDATE_FEED"

ENV_APP_VERSION = "LITOR_APP_VERSION"

def default_feed() -> str:
    from litor_ctl import feed as feedmod
    return DEFAULT_FEED.rsplit("/", 1)[0] + "/" + feedmod.feed_name()

def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--feed", default=None, help=f"where the signed update feed is (URL or folder). Default: ${ENV_FEED}, the feed used last, or the project's")
    p.add_argument("--components-dir", default=None, help="the component folder (default: the per-user one, or LITOR_COMPONENTS_DIR)")
    p.add_argument("--backend", default=None, help="choose an engine family instead of detecting this PC's GPU")
    p.add_argument("--wait", type=float, default=None, metavar="SECONDS",
                   help="if an engine is serving, wait up to this long for it to stop instead of refusing")
    p.add_argument("--force", action="store_true", help="try a version again that failed its test start or was rolled back from")
    p.add_argument("--model-config", default=None, metavar="RUN_CONFIG.json",
                   help="the run config of the model to use for the test start (default: an installed model)")
    p.add_argument("--output", choices=("human", "json", "jsonl"), default="human")

def add_parsers(sp, components_sp) -> list:
    update = sp.add_parser("update", help="download and install the engine for this PC (and Control) from the signed feed; switches only after a test start")
    _common(update)
    update.add_argument("--check", action="store_true", help="only read the feed and say what would change")
    update.add_argument("--app", action="store_true", help="also download and verify the desktop app's installer")
    update.add_argument("--app-version", default=None, help=f"the installed app's version (default: ${ENV_APP_VERSION})")
    update.add_argument("--no-engine", action="store_true")
    update.add_argument("--no-control", action="store_true")
    update.add_argument("--yes", action="store_true", help="ask nothing (a script); a loaded model is not stopped by this alone, see --stop-model")
    update.add_argument("--stop-model", action="store_true", help="let the update stop a loaded model first (the script's yes to the question a terminal asks)")
    update.add_argument("--start-again", action="store_true", help="after the update, start the model(s) that were stopped for it again with the same settings")
    comp_update = components_sp.add_parser("update", help="the same as `litor update` (engine and Control)")
    _common(comp_update)
    comp_update.add_argument("--check", action="store_true")
    comp_update.add_argument("--app", action="store_true")
    comp_update.add_argument("--app-version", default=None)
    comp_update.add_argument("--no-engine", action="store_true")
    comp_update.add_argument("--no-control", action="store_true")
    comp_update.add_argument("--yes", action="store_true", help="ask nothing (a script); a loaded model is not stopped by this alone, see --stop-model")
    comp_update.add_argument("--stop-model", action="store_true", help="let the update stop a loaded model first (the script's yes to the question a terminal asks)")
    comp_update.add_argument("--start-again", action="store_true", help="after the update, start the model(s) that were stopped for it again with the same settings")
    rollback = components_sp.add_parser("rollback", help="return to the previous engine version the last update kept")
    _common(rollback)
    engines = components_sp.add_parser("engines", help="list the engines installed on this computer and which one is in use")
    _common(engines)
    use = components_sp.add_parser("use", help="switch to an installed engine (nothing is downloaded); `newest` goes back to following updates")
    use.add_argument("engine", help="a version (0.1.54), a folder name, or newest")
    use.add_argument("--family", choices=_ENGINE_FAMILIES, default=None, help="which engine family when both have that version (default: either)")
    _common(use)
    remove = components_sp.add_parser("remove", help="delete an installed engine (never the one in use); models and settings are not touched")
    remove.add_argument("engine", help="a version (0.1.54) or a folder name")
    remove.add_argument("--family", choices=_ENGINE_FAMILIES, default=None)
    _common(remove)
    install_file = components_sp.add_parser("install-file", help="install an engine package you downloaded yourself (no network; the package's signature is checked)")
    install_file.add_argument("file", help="the engine package (.tar.gz or .zip) from the release page")
    _common(install_file)
    add_build = components_sp.add_parser("add-build", help="use an engine you built on this computer (./setup --build): added as a local, unsigned engine "
                                                           "and used from now on; `litor components use newest` goes back")
    add_build.add_argument("folder", help="the folder with the engine program you built (litor, its libraries and BUILD.json)")
    _common(add_build)
    return [update, comp_update, rollback, install_file, engines, use, remove, add_build]

class _EngineFamilies(tuple):

    def __contains__(self, value) -> bool:
        if tuple.__contains__(self, value):
            return True
        from litor_ctl import engine_library, retired
        return engine_library.shape_of_family(value) is not None or retired.is_name(value)

_ENGINE_FAMILIES = _EngineFamilies(("qwen",))

def _emit_factory(a, lines: list):
    machine = a.output in ("json", "jsonl")
    state = {"pct": -10}

    def emit(event: dict) -> None:
        if a.output == "jsonl":
            print(json.dumps({"schema_version": 1, **event}, ensure_ascii=False), flush=True)
            return
        if machine:
            return
        if event.get("event") == "progress":
            pct = event.get("percent", 0)
            if sys.stdout.isatty():
                print(f"\r  downloading {event.get('label', '')}: {pct}%  ({event['done'] // 1_000_000} of {event['total'] // 1_000_000} MB)   ",
                      end="" if pct < 100 else "\n", flush=True)
            elif pct >= state["pct"] + 10 or pct == 100:
                state["pct"] = pct
                print(f"  downloading {event.get('label', '')}: {pct}%", flush=True)
        elif event.get("event") == "phase" and event.get("phase") != "download":
            print(f"  {event['message']}", flush=True)
        elif event.get("event") == "waiting":
            print(f"  {event['message']}", flush=True)
    return emit

def _source_version() -> str | None:
    try:
        from litor_ctl import updater
        return updater.source_tree_version()
    except Exception:
        return None

def _mib(n: int | None) -> str:
    from litor_ctl.updater import megabytes
    return f"{megabytes(n)} MB"

def _line(name: str, result: dict) -> str:
    status = result.get("status")
    if result.get("component") == "engine":
        before = (result.get("installed_before") or {}).get("version")
        after = (result.get("installed_after") or {}).get("version")
        if status == "updated":
            test = result.get("test_start") or {}
            detail = "tested: started, answered one token, stopped" if test.get("mode") == "full" else f"tested: {test.get('detail', 'engine ran')}"
            if result.get("from_disk"):
                detail = "already installed, nothing downloaded"
            return f"{name:<8}{before or 'none'} -> {after}   updated ({detail})"
        if status == "current":
            return f"{name:<8}{before}   up to date"
        if status == "failed":
            return f"{name:<8}{before or 'none'}   NOT changed: {result.get('error')}"
        return f"{name:<8}{before or 'none'}   {result.get('note') or status}"
    if result.get("shape"):
        from litor_ctl import shape_engine
        if status == "failed":
            return f"{shape_engine.WORDS['update_label']}  {result.get('installed_before') or '?'}   NOT changed: {result.get('error')}"
        return f"{shape_engine.WORDS['update_label']}  {result.get('note') or status}"
    if result.get("component") == "control":
        if status == "updated":
            return f"{name:<8}{result.get('installed_before') or '?'} -> {result.get('installed_after')}   updated. The next `litor` command already runs it; the app switches on its next start"
        if status == "current":
            return f"{name:<8}{result.get('installed_before')}   up to date"
        if status == "not-in-feed":
            return f"{name:<8}not part of this feed"
        if status == "failed":
            return f"{name:<8}{result.get('installed_before') or '?'}   NOT changed: {result.get('error')}"
        return f"{name:<8}{status}"
    if status == "downloaded":
        return f"{name:<8}{result.get('version')}   downloaded and verified: {result.get('path')}\n{'':<8}{result.get('note')}"
    if status == "failed":
        return f"{name:<8}NOT downloaded: {result.get('error')}"
    return f"{name:<8}{status}"

def _print_check(report: dict) -> None:
    feed, eng, ctl, app = report["feed"], report["engine"], report["control"], report["app"]
    print(f"Update feed  sequence {feed['sequence']}, {feed['channel']} channel, signed by {feed['key_id']} ({feed['trusted_by']})")
    installed = (eng["installed"] or {}).get("version")
    offered = (eng["offered"] or {}).get("version")
    text = {"available": (f"update available: {installed} -> {offered} (already installed; the update switches to it, nothing to download)"
                          if eng.get("installed_locally") else f"update available: {installed} -> {offered} ({_mib(eng['download_bytes'])})"),
            "install": f"no engine installed yet; {offered} is the one for this PC ({_mib(eng['download_bytes'])})",
            "current": f"{installed} is up to date", "none-for-this-pc": eng.get("note") or "the feed has no engine for this PC", "wrong-make": eng.get("note") or "nothing was changed",
            "not-in-feed": "the feed lists no engines"}.get(eng["status"], eng.get("note") or eng["status"])
    print(f"  Engine   {text}")
    pick = eng.get("offered")
    if pick and eng["status"] in ("available", "install", "current"):

        label = pick.get("label") or (f"{pick.get('version')} {pick.get('platform')}-{pick.get('backend')}" + (f"-{pick['variant']}" if pick.get("variant") else ""))
        print(f"           selected for this PC: {label}")
    if eng.get("reasons"):
        print("           not used for this PC:")
    for reason in eng.get("reasons") or []:
        print(f"           - {reason}")
    if eng.get("note") and eng["status"] not in ("failed-before", "skipped", "current"):
        print(f"           {eng['note']}")
    if ctl["status"] == "not-in-feed":
        print("  Control  not part of this feed")
    else:
        print(f"  Control  {ctl['installed'] or _source_version() or '?'}: {ctl['status']}" + (f" ({ctl['offered']})" if ctl["offered"] else ""))
    if app["status"] != "not-in-feed":
        if app["status"] == "unknown-installed":
            print(f"  App      latest is {app['offered']}; this terminal cannot tell which version of the app is installed (the app checks itself)")
        else:
            print(f"  App      {app['installed'] or 'unknown'} -> {app['offered']}: {app['status']}")
    if report.get("serving"):
        from litor_ctl import engine_update
        names = ", ".join(m.label for m in engine_update.running_models(report["serving"]))
        print(f"  {names} is running. An update asks before it stops it, downloads while it keeps serving, and asks whether to start it again.")
    if eng.get("status") in ("available", "install") and not report.get("serving"):
        print("  To update: litor update")

def source_store(checkout: Path | None = None) -> Path | None:
    here = checkout if checkout is not None else Path(__file__).resolve().parents[1]
    store = here / "engine-feed"
    try:
        from litor_ctl import engine_component as ec
        found, _ = ec.scan(store) if store.is_dir() else ([], [])
    except Exception:
        return None
    return store if found else None

def default_components_dir(ec) -> Path:
    chosen = ec.components_dir()
    if os.environ.get(ec.ENV_DIR):
        return chosen
    own = source_store()
    if own is None:
        return chosen
    try:
        found, _ = ec.scan(chosen) if chosen.is_dir() else ([], [])
    except Exception:
        found = []
    return chosen if found else own

def requested_hardware(backend: str, environ=None) -> dict:
    from litor_ctl import engine_component as ec, updater
    environ = os.environ if environ is None else environ
    family, variant = ec.split_backend(backend)
    if family in ec.BACKEND_MATRIX:
        hardware = updater.detect_hardware({**environ, ec.ENV_BACKEND: family})
    else:
        hardware = updater.detect_hardware(environ)
        hardware["backend"] = family
    if variant:
        hardware["variant_wanted"] = variant
    hardware["backend_source"] = "requested"
    return hardware

def _show_results(out: dict) -> None:
    print(f"Feed sequence {out['feed']['sequence']}, signed by {out['feed']['key_id']}")
    for result in out["results"]:
        print(_line(result["component"].capitalize(), result))
    if any(r.get("presets_marked") for r in out["results"]):
        print("Saved tuning presets: marked for the short re-check (nothing was deleted).")
    kept = next((r.get("previous") for r in out["results"] if r.get("status") == "updated" and r["component"] == "engine"), None)
    if kept:
        print("The previous engine version is kept; `litor components rollback` returns to it.")

def _ask_factory(a, machine: bool):
    if machine or getattr(a, "yes", False) or not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None

    def ask(question: str, default: bool) -> bool:
        try:
            answer = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
        except EOFError:
            return default
        return default if not answer else answer in ("y", "yes")
    return ask

def _gate_for(a, ctx, machine: bool):
    from litor_ctl import engine_update
    return engine_update.ModelGate(ask=_ask_factory(a, machine), say=(lambda text: None) if machine else (lambda text: print(text, flush=True)),
                                   emit=ctx.emit, allow_stop=bool(getattr(a, "stop_model", False)), start_again=bool(getattr(a, "start_again", False)))

def _gb(n: int | None) -> str:
    n = n or 0
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{max(1, round(n / 1e6))} MB"

def _add_build_command(a, ctx, machine: bool, root: Path) -> int:
    from litor_ctl import engine_library as lib, local_engine, updater
    ctx.serving = updater.serving_now
    _maybe_wait(a, ctx, machine)
    try:
        added = local_engine.add_build(root, Path(a.folder), backend=a.backend, detected=None if a.backend else ctx.hardware.get("backend"))
    except local_engine.AddBuildError as exc:
        raise updater.UpdateError(str(exc), exc.exit_code) from None
    out = lib.use_engine(ctx, lib.QWEN, added["folder"])
    if machine:
        print(json.dumps({"schema_version": 1, "ok": True, "added": added, **out}, ensure_ascii=False))
        return 0
    print(f"Engine {added['version']} from {Path(a.folder).expanduser()} is added as a local build ({added['folder']}) and is now in use.")
    print("It is not signed by Litor: it runs because you chose it, and Litor never picks it by itself.")
    print("`litor components use newest` goes back to the released engines; `litor components remove "
          f"{added['folder']}` deletes it (after switching away from it).")
    return 0

def _maybe_wait(a, ctx, machine: bool) -> None:
    if ctx.wait:
        return
    from litor_ctl import updater
    serving = updater.serving_now()
    if not serving:
        return
    names = ", ".join(item.get("profile", "an engine") for item in serving)
    if any(str(item.get("profile", "")).startswith("launch-") for item in serving):
        return
    if machine or not sys.stdin.isatty():
        return
    answer = input(f"{names} is serving. Wait for it to stop and then update? [y/N] ").strip().lower()
    if answer in ("y", "yes"):
        ctx.wait = 6 * 3600.0
