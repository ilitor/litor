from __future__ import annotations

from typing import Any, Callable

from litor_ctl import gpu_fit

ROLES = ("main", "helper", "off")
OFF_AT_OR_BELOW_GB = 8.0
SAME_SPEED = 1.05
MEMORY_GUARD_SPEED = 0.5

CPU_ONLY_LINE = "Performance is degraded on CPU only."
def _idx(c: dict) -> int:
    return int(c.get("index", 0))

def _speed(c: dict) -> float:
    v = c.get("speed")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0.0

def rnd_(x: float) -> int:
    return round(x)

def _can_run(c: dict) -> bool:
    return c.get("usable") is not False

def rows(cards: list[dict], vendor: str | None = None) -> list[dict]:
    vendor = vendor or gpu_fit.pick_vendor(cards)
    mine = gpu_fit.for_vendor(cards, vendor)[0]
    return sorted(mine, key=_idx)

def _on(roles: dict[int, str]) -> list[int]:
    return [i for i, r in roles.items() if r != "off"]

def normalize(roles: dict[int, str], cards: list[dict]) -> dict[int, str]:
    cs = {_idx(c): c for c in cards}
    out = {i: (r if r in ROLES else "off") for i, r in roles.items() if i in cs}
    on = _on(out)
    mains = [i for i in on if out[i] == "main"]
    if on and not mains:
        best = sorted(on, key=lambda i: (-_speed(cs[i]), -round(_mem(cs[i])), i))[0]
        out[best] = "main"
    for extra in mains[1:]:
        out[extra] = "helper"
    if len(on) == 1:
        out[on[0]] = "main"
    return out

def order(roles: dict[int, str], cards: list[dict]) -> list[int]:
    cs = {_idx(c): c for c in cards}
    roles = normalize(roles, cards)
    helpers = sorted([i for i, r in roles.items() if r == "helper"], key=lambda i: (_speed(cs[i]), i))
    return helpers + [i for i, r in roles.items() if r == "main"]

def speed_stage_order(order: list[int], speeds: dict[int, float], vram_mib: "dict[int, int] | Callable[[], dict[int, int] | None] | None" = None) -> tuple[list[int], str, tuple[int, int] | None]:
    gl = list(order)
    if len(gl) < 2:
        return gl, "same", None
    if max(speeds[i] for i in gl) < SAME_SPEED * min(speeds[i] for i in gl):
        return gl, "same", None
    out = sorted(gl, key=lambda i: speeds[i])
    if out == gl:
        return gl, "kept", None
    vram = vram_mib() if callable(vram_mib) else vram_mib
    if vram is not None and all(i in vram for i in gl) and vram[out[-1]] < vram[gl[-1]]:
        return gl, "kept-vram", (vram[out[-1]], vram[gl[-1]])
    return out, "faster-last", None

def engine_order(roles: dict[int, str], speeds: dict[int, float] | None = None) -> list[int]:
    sp = speeds or {}
    helpers = sorted([i for i, r in roles.items() if r == "helper"], key=lambda i: (sp.get(i, 0.0), i))
    return helpers + sorted(i for i, r in roles.items() if r == "main")

def visible_cards(cards: list[dict], vendor: str | None, environ: dict | None = None, keep: set[int] | frozenset[int] = frozenset()) -> list[dict]:
    vis = env_visible([_idx(c) for c in cards], vendor, environ, alike=len({(str(c.get("name")), rnd_(_mem(c))) for c in cards}) <= 1)
    if vis is None:
        return list(cards)
    return [c for c in cards if _idx(c) in vis or _idx(c) in keep]

def add_speeds(gpus: list[dict]) -> None:
    nv = [g for g in gpus if str(g.get("vendor")) == "nvidia"]
    if not nv:
        return
    sp = nvidia_speeds()
    for g in nv:
        if g.get("index") in sp:
            g["speed"] = sp[g["index"]]
