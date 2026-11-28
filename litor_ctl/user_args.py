from __future__ import annotations

import re
from typing import Any

USER_KEY = "user_args"
WRITTEN_KEY = "args_written"

USER_KEPT_FLAGS = frozenset({"--control-vector", "--control-vector-scaled", "--control-vector-layer-range", "--cvec-mode",
                             "--cvec-dir"})

MULTI_VALUE_FLAGS = {"--control-vector-layer-range": 2}

def value_tokens(flag: str, value: Any) -> list[str]:
    n = MULTI_VALUE_FLAGS.get(flag, 1)
    if n == 1:
        return [str(value)]
    parts = [str(v) for v in value] if isinstance(value, (list, tuple)) else re.split(r"[,;\s]+|(?<=\d)-(?=\d)", str(value).strip())
    return [t for t in parts if t]

def groups(args: Any) -> list[list[str]]:
    out: list[list[str]] = []
    for a in args if isinstance(args, list) else []:
        a = str(a)
        if a.startswith("--") or not out:
            out.append([a])
        else:
            out[-1].append(a)
    return out

def flat(gs: list[list[str]]) -> list[str]:
    return [t for g in gs for t in g]

def flag_of(group: list[str]) -> str:
    return group[0] if group and group[0].startswith("--") else ""

def merge(args: Any, user: Any) -> list[str]:
    ug = groups(user)
    mine = {flag_of(g) for g in ug if flag_of(g)}
    kept = [g for g in groups(args) if flag_of(g) not in mine]
    return flat(kept + ug)

def apply(cfg: dict) -> list[str]:
    ug = groups(cfg.get(USER_KEY))
    if not ug or not isinstance(cfg.get("args"), list):
        return []
    cfg["args"] = merge(cfg["args"], flat(ug))
    return [flag_of(g) for g in ug if flag_of(g)]

def _by_flag(gs: list[list[str]]) -> dict[str, list[list[str]]]:
    d: dict[str, list[list[str]]] = {}
    for g in gs:
        d.setdefault(flag_of(g), []).append(g)
    return d

def capture(cfg: dict, skip=frozenset()) -> list[str]:
    mine = _by_flag(groups(cfg.get(USER_KEY)))
    written = cfg.get(WRITTEN_KEY)
    if isinstance(written, list) and isinstance(cfg.get("args"), list):
        cur, was = _by_flag(groups(cfg["args"])), _by_flag(groups(written))
        for flag, gs in cur.items():
            if flag and flag not in skip and was.get(flag) != gs:
                mine[flag] = gs
        for flag in list(mine):
            if flag in was and flag not in cur:
                del mine[flag]
    return flat([g for gs in mine.values() for g in gs])

def stamp(cfg: dict, user: list[str] | None = None) -> None:
    if user is not None:
        if user:
            cfg[USER_KEY] = list(user)
        else:
            cfg.pop(USER_KEY, None)
    if isinstance(cfg.get("args"), list):
        cfg[WRITTEN_KEY] = list(cfg["args"])

def dropped_by_setup(old_args: Any, new_args: Any, setup_flags: set[str] | frozenset[str], skip=frozenset()) -> list[str]:
    have = {flag_of(g) for g in groups(new_args)}
    out = [g for g in groups(old_args) if flag_of(g) and flag_of(g) not in have and flag_of(g) not in skip
           and (flag_of(g) not in setup_flags or flag_of(g) in USER_KEPT_FLAGS)]
    return flat(out)

def set_flag(user: list[str], flag: str, value: Any) -> list[str]:
    rest = [g for g in groups(user) if flag_of(g) != flag]
    if value is not None:
        rest.append([flag, *value_tokens(flag, value)])
    return flat(rest)
