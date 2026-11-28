from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from litor_ctl import acquisition, drafting
from litor_ctl.discovery import MTP_FETCH_GB

def add_parser(sp) -> None:
    drafting_p = sp.add_parser("drafting", help="the DFlash2 drafter file: what it would download, and fetch it")
    d_sp = drafting_p.add_subparsers(dest="drafting_command", required=True)
    for name, text in (("plan", "say what fetching would download; nothing is changed"),
                       ("fetch", "download the drafter (pinned, checked) and pack it for the engine")):
        one = d_sp.add_parser(name, help=text)
        one.add_argument("--data-dir", metavar="DIR", help="the model data folder (default: the one Litor uses)")
        one.add_argument("--config", metavar="FILE", help="a model's run config: its data folder, model and drafting choice decide what is needed")
        one.add_argument("--family", metavar="NAME", help="the model family when there is no run config yet (qwen, gyro, coder, ...)")
        one.add_argument("--model", metavar="NAME", help="the model (size) when there is no run config yet, with --family: so the plan names the drafter this model will really use and its size")
        one.add_argument("--mode", choices=drafting.MODES, help="the choice to decide for (default: the run config's own)")
        one.add_argument("--no-split", action="store_true",
                         help="decide without the all-cards split engine, as if it will not take the start (a person's choice; the app asks this only after the draft layer for the split could not be downloaded, so the plan is DFlash2's again)")
        one.add_argument("--engines-unloading", action="store_true",
                         help=argparse.SUPPRESS)
        if name == "fetch":
            one.add_argument("--if-needed", action="store_true", help="download only when the choice would use the drafter and it is not here")
            one.add_argument("--throttle", action="store_true",
                             help="a load the person did not ask the drafter for (the app's plain load, a restart, a tuning run): skip the feed for 12 hours after it had nothing, and say nothing when it cannot be reached")
        one.add_argument("--output", choices=("human", "json", "jsonl"), default="human")

def _hardware(engine_backend: str | None = None) -> tuple[str | None, list[str]]:
    return drafting.hardware_for(engine_backend)

def _split_expected(cfg: dict, args: list, unloading: bool = False) -> bool:
    try:
        from litor_ctl import split_engine as SE
        flags = [str(x) for x in args]
        flag = lambda name: next((flags[i + 1] for i, x in enumerate(flags[:-1]) if x == name), None)
        gpus = cfg.get("gpu")
        cards = [int(g) for g in gpus] if isinstance(gpus, list) else ([int(gpus)] if isinstance(gpus, int) and not isinstance(gpus, bool) else None)
        probe = None
        if unloading:
            import dataclasses
            probe = lambda idx: [dataclasses.replace(c, free_mib=None) for c in SE.probe_cards(idx)]
        return SE.expected({"split_engine": cfg.get("split_engine"), "drafting": cfg.get("drafting"), "user_args": cfg.get("user_args"),
                            "replicas": cfg.get("replicas")}, indexes=cards, native=flag("--native"),
                           context=int(flag("--max-context") or SE.TESTED_CONTEXT), kv=flag("--kv"), probe=probe)
    except Exception:
        return False

def _planned_model_name(a) -> str | None:
    name = getattr(a, "model", None)
    if not name:
        return None
    if str(name).lower().startswith(drafting.MODEL_PREFIX):
        return str(name)
    try:
        from litor_cli.launch.catalog import Catalog
        cat = Catalog()
        family, model = cat.resolve(str(name), a.family)
        return cat.model_name_of(family, model)
    except Exception:
        return None

SEVERAL_MODELS = "Several models are set up here. Say which one: litor drafting fetch --model <name>, or --config <file>."

def _installed_dflash2_configs(a) -> list[dict]:
    if a.config or getattr(a, "model", None) or a.family or a.drafting_command != "fetch":
        return []
    try:
        from litor_cli.launch.catalog import Catalog
        return [c for c in Catalog().installed_configs() if c.get("path") and drafting.supported_model(c.get("model_name"))]
    except Exception:
        return []

def _only_installed_config(a) -> str | None:
    found = _installed_dflash2_configs(a)
    return str(found[0]["path"]) if len(found) == 1 else None

def _inputs(a) -> dict:
    cfg: dict = {}
    if not a.config:
        a.config = _only_installed_config(a)
    if a.config:
        try:
            cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            cfg = {}
    if a.data_dir:
        data = Path(a.data_dir)
    else:
        data = drafting.data_dir_of(cfg.get("args") or [])
        if data is None:
            from litor_cli.launch.catalog import Catalog
            data = Catalog().data_dir()
    backend, archs = _hardware(cfg.get("backend"))
    args = cfg.get("args") or []
    model_name = cfg.get("model_name") or _planned_model_name(a)
    mode = a.mode if a.mode else cfg.get("drafting")
    if cfg.get("mtp") is False and drafting.normalize(mode) == "auto":
        mode = "off"
    elif drafting.normalize(mode) in ("auto", "mtp") and not getattr(a, "no_split", False) and _split_expected({**cfg, "drafting": mode}, args, bool(getattr(a, "engines_unloading", False))):
        a._split = True
        mode = "mtp"
    parallel = cfg.get("parallel") if isinstance(cfg.get("parallel"), int) else 0
    slot_drafts = False
    if str(backend or "").lower() == "cuda" and drafting.request_count(args, parallel) in drafting.SLOT_DRAFT_REQUESTS:
        sig = _signals(a, {"backend": backend, "archs": archs})
        slot_drafts = drafting.slot_drafts_by_default(mode, backend=backend, archs=archs, vram_mib=sig.get("vram_mib"), args=sig.get("args"), slots=parallel)
    return {"mode": mode, "klass": drafting.card_class(archs), "model_name": model_name, "family": a.family, "data_dir": data,
            "backend": backend, "archs": archs, "mtp_here": drafting.mtp_ready(args) if cfg else None,
            "blocked": drafting.blocked_by(args, slots=parallel, named=drafting.normalize(mode) == "dflash2", backend=backend, slot_drafts=slot_drafts),
            "slots_none": drafting.slots_draft_nothing(drafting.merged_args(cfg), parallel),
            "mtp_dropped": drafting.batch_mtp_dropped(drafting.merged_args(cfg), parallel,
                                                      len(cfg["gpu"]) if isinstance(cfg.get("gpu"), list) and "--peer-device" not in args else 1)}

def _signals(a, want: dict) -> dict:
    try:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig")) if a.config else {}
        args = [str(x) for x in cfg.get("args") or []]
        if cfg.get("user_args"):
            from litor_ctl import user_args
            args = user_args.merge(args, cfg["user_args"])
        return {"args": args, "vram_mib": drafting.card_vram_mib(cfg, want["backend"], want["archs"])}
    except Exception:
        return {"args": [], "vram_mib": None}

def run(a) -> int:
    from litor_ctl import drafting_fetch
    machine = a.output in ("json", "jsonl")
    if len(_installed_dflash2_configs(a)) > 1:
        if machine:
            print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": "which_model", "message": SEVERAL_MODELS}}, ensure_ascii=False))
        else:
            print(f"litor: {SEVERAL_MODELS}", file=sys.stderr)
        return 2
    want = _inputs(a)
    folder = want["data_dir"]
    sig = _signals(a, want)
    needed = drafting.needs_pack(**want, **sig) or drafting.needs_tuned(**want, **sig)
    tuned_needed = drafting.needs_tuned(**want, **sig)
    mtp_needed = drafting.needs_mtp(**want, **sig) or (not needed and want["mtp_here"] is False and drafting.normalize(want["mode"]) != "off"
                                                       and drafting.decide(**want, **sig).drafter == "off")
    if a.drafting_command == "plan":
        decision = drafting.decide(**want, **sig)
        support = drafting.hardware_support(want["backend"], want["archs"], want["model_name"])

        result = {**drafting_fetch.plan(folder, drafting.installed_engine_exe(want["backend"]), model_name=want["model_name"], backend=want["backend"], archs=want["archs"], **sig), "needed": needed, "tuned_needed": tuned_needed, "mtp_here": want["mtp_here"], "mtp_needed": mtp_needed, "mtp_gb": MTP_FETCH_GB if mtp_needed else 0.0,
                  "serves": drafting.ENGINE_SERVES_DFLASH2 and support.can_run, "drafter": decision.drafter,
                  "choice": drafting.choice_of(want["mode"], model_name=want["model_name"], family=want["family"], backend=want["backend"], archs=want["archs"], **sig),
                  "split": bool(getattr(a, "_split", False)), "note": decision.note, "line": drafting.summary_line(decision), "support": support.level, "support_line": support.line}
        if result["split"]:
            from litor_ctl import split_engine as SE
            result["line"] = SE.split_plan_line(result["mtp_gb"] or None)
        if (a.config or a.mode or a.model) and not needed:
            result["gb"] = 0.0
            if not result["ready"]:
                result["text"] = "Nothing to download."
        if machine:
            print(json.dumps({"schema_version": 1, "ok": True, **result}, ensure_ascii=False))
        else:
            print(result["text"] if needed or not decision.note else result["line"])
        return 0
    if getattr(a, "if_needed", False) and not needed:
        if machine:
            print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": None, "skipped": True}, ensure_ascii=False))
        else:
            print("Nothing to download.")
        return 0

    def show(step: str, done: int, total: int) -> None:
        if a.output == "jsonl":
            print(json.dumps({"event": "progress", "step": step, "done": done, "total": total}, ensure_ascii=False), flush=True)
        elif not machine and total:

            print(f"\r{step} {done / 1e9:.2f} of {total / 1e9:.2f} GB" if total > 1 else f"\r{step}", end="", flush=True)

    try:
        out = drafting_fetch.ensure_for(folder, model_name=want["model_name"], backend=want["backend"], progress=show, archs=want["archs"],
                                        throttle=bool(getattr(a, "throttle", False)), **sig)
        if out is None and getattr(a, "throttle", False):
            if machine:
                print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": None, "skipped": True}, ensure_ascii=False))
            else:
                print("Nothing to download.")
            return 0
        if out is None:
            offline = drafting_fetch.OfflineError("There is no internet connection, so the DFlash2 drafter can't be downloaded now.")
            offline.files_note = drafting_fetch.offline_files_note(folder, tuned=drafting.tuned_applies(want["backend"], want["model_name"], want["archs"], **sig),
                                                                  variant=drafting.tuned_variant(want["backend"], want["model_name"]))
            raise offline
    except (drafting_fetch.DraftingError, acquisition.AcquisitionRefused) as exc:
        note = getattr(exc, "files_note", "")
        if machine:
            print(json.dumps({"schema_version": 1, "ok": False, "error": {"code": "drafting_failed", "message": str(exc), **({"help": note} if note else {})}}, ensure_ascii=False))
        else:
            print(f"\nlitor: {exc}" + (f" {note}" if note else ""), file=sys.stderr)
        return 5
    if machine:
        print(json.dumps({"schema_version": 1, "ok": True, "event": "result", "pack": str(out)}, ensure_ascii=False))
    else:
        print(f"\nThe DFlash2 drafter is ready: {out}")
    return 0
