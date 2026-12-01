from __future__ import annotations

from typing import Any, Mapping

from litor_ctl import tune_knobs, user_args

CALIBRATED_KEY = "calibrated"
EXPLICIT_KEY = "launch_set"
DERIVED_KEY = "args_derived"

def _max_context(args: list[str]) -> str | None:
    for i, a in enumerate(args):
        if a == "--max-context" and i + 1 < len(args):
            return str(args[i + 1])
    return None

def calibration_record(settings: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict:
    args = [str(a) for a in cfg.get("args") or []]
    return {"settings": {str(k): str(v) for k, v in settings.items()}, "model_name": cfg.get("model_name"),
            "max_context": _max_context(args), "images": "--vision" in args}

def _calibration_fits(rec: Any, cfg: Mapping[str, Any]) -> bool:
    if not isinstance(rec, dict) or not isinstance(rec.get("settings"), dict):
        return False
    args = [str(a) for a in cfg.get("args") or []]
    return (rec.get("model_name") == cfg.get("model_name") and rec.get("max_context") == _max_context(args)
            and bool(rec.get("images")) == ("--vision" in args))

def _hand_edits(prev: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(prev, Mapping) or not isinstance(prev.get(DERIVED_KEY), list):
        return []
    mine = user_args.capture({"args": prev.get("args"), user_args.USER_KEY: prev.get(user_args.USER_KEY),
                              user_args.WRITTEN_KEY: prev.get(user_args.WRITTEN_KEY)})
    given = {str(f) for f in prev.get(EXPLICIT_KEY) or []}
    return user_args.flat([g for g in user_args.groups(mine) if user_args.flag_of(g) not in given])

def _put(mine: list[str], flag: str, value: Any, bool_flags: frozenset[str]) -> list[str]:
    if value is None or value is False:
        return user_args.set_flag(mine, flag, None)
    rest = [g for g in user_args.groups(mine) if user_args.flag_of(g) != flag]
    rest.append([flag] if value is True or flag in bool_flags else [flag, *user_args.value_tokens(flag, value)])
    return user_args.flat(rest)

def layer(cfg: dict, explicit: Mapping[str, Any] | None = None, prev: Mapping[str, Any] | None = None,
          bool_flags: frozenset[str] = tune_knobs.BOOL_FLAGS) -> dict:
    explicit = dict(explicit or {})
    args = [str(a) for a in cfg.get("args") or []]

    rec = None
    for source in (prev, cfg):
        if _calibration_fits((source or {}).get(CALIBRATED_KEY), cfg):
            rec = source[CALIBRATED_KEY]
            break
    cfg.pop(CALIBRATED_KEY, None)
    if rec:
        args = tune_knobs.apply_to_argv(args, {k: v for k, v in rec["settings"].items()})
        cfg[CALIBRATED_KEY] = rec

    mine = user_args.merge(user_args.flat(user_args.groups(cfg.get(user_args.USER_KEY))), _hand_edits(prev))

    for flag, value in explicit.items():
        mine = _put(mine, flag, value, bool_flags)
    args = tune_knobs.apply_to_argv(args, explicit, bool_flags) if explicit else args
    cfg["args"] = user_args.merge(args, mine)
    if mine:
        cfg[user_args.USER_KEY] = mine
    else:
        cfg.pop(user_args.USER_KEY, None)
    if explicit:
        cfg[EXPLICIT_KEY] = sorted(explicit)
    else:
        cfg.pop(EXPLICIT_KEY, None)
    return {"calibrated": bool(rec), "persisted": [user_args.flag_of(g) for g in user_args.groups(mine) if user_args.flag_of(g) and user_args.flag_of(g) not in explicit],
            "explicit": sorted(explicit)}

SOURCE_LAUNCH, SOURCE_YOURS, SOURCE_CALIBRATED, SOURCE_TUNED = "launch", "yours", "calibrated", "tuned"

def sources(cfg: Mapping[str, Any], tuned_flags: Any = ()) -> dict[str, str]:
    flags = [user_args.flag_of(g) for g in user_args.groups(cfg.get("args"))]
    explicit = {str(f) for f in cfg.get(EXPLICIT_KEY) or []}
    mine = {user_args.flag_of(g) for g in user_args.groups(cfg.get(user_args.USER_KEY))}
    rec = cfg.get(CALIBRATED_KEY)
    calibrated = {str(k) for k in (rec.get("settings") or {})} if isinstance(rec, dict) and _calibration_fits(rec, cfg) else set()
    tuned = {str(f) for f in tuned_flags}
    out: dict[str, str] = {}
    for flag in flags:
        if not flag or flag in out:
            continue
        for key, held in ((SOURCE_LAUNCH, explicit), (SOURCE_YOURS, mine), (SOURCE_CALIBRATED, calibrated), (SOURCE_TUNED, tuned)):
            if flag in held:
                out[flag] = key
                break
    return out

def stamp(cfg: dict) -> None:
    written = [str(a) for a in cfg.get("args") or []]
    cfg[DERIVED_KEY] = list(written)
    cfg[user_args.WRITTEN_KEY] = list(written)

def record_calibration(candidate: dict, before: Mapping[str, Any], settings: Mapping[str, Any]) -> None:
    candidate[CALIBRATED_KEY] = calibration_record(settings, candidate)
    if before.get(user_args.WRITTEN_KEY) is not None or before.get(user_args.USER_KEY):
        mine = user_args.capture(dict(before))
        mine = user_args.flat([g for g in user_args.groups(mine) if user_args.flag_of(g) not in settings])
        user_args.stamp(candidate, mine)
        if user_args.WRITTEN_KEY not in before:
            candidate.pop(user_args.WRITTEN_KEY, None)
    if isinstance(candidate.get(DERIVED_KEY), list):
        stamp(candidate)
