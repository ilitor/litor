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

def _mem(c: dict) -> float:
    return float(c.get("vram_gb") or 0)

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

def pick_main(cs: list[dict]) -> tuple[dict | None, str]:
    pool = _eligible(cs)
    if not pool:
        return None, "none"
    if len(pool) == 1:
        return pool[0], "only"
    top = max(_speed(c) for c in pool)
    group = [c for c in pool if _speed(c) * SAME_SPEED >= top] if top > 0 else list(pool)
    main = sorted(group, key=lambda c: (-round(_mem(c)), _idx(c)))[0]
    why = "faster" if len(group) == 1 else "same"
    if len(group) > 1 and len({(str(c.get("name")), rnd_(_mem(c))) for c in group}) == 1:
        main = max(group, key=_idx)
    if top <= 0 and len({round(_mem(c)) for c in pool}) > 1:
        why = "memory"
    bigger = [c for c in pool if round(_mem(c)) > round(_mem(main)) and (top <= 0 or _speed(c) >= MEMORY_GUARD_SPEED * top)]
    if bigger:
        main = sorted(bigger, key=lambda c: (-round(_mem(c)), _idx(c)))[0]
        why = "memory"
    return main, why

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

def _int_list(g: Any) -> list[int]:
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]

def parse_saved(value: Any) -> dict[int, str] | None:
    if not isinstance(value, dict) or not value:
        return None
    out: dict[int, str] = {}
    for k, v in value.items():
        try:
            i = int(str(k).strip())
        except ValueError:
            return None
        if str(v).lower() not in ROLES:
            return None
        out[i] = str(v).lower()
    if sum(1 for r in out.values() if r == "main") > 1:
        return None
    return out

def engine_order(roles: dict[int, str], speeds: dict[int, float] | None = None) -> list[int]:
    sp = speeds or {}
    helpers = sorted([i for i, r in roles.items() if r == "helper"], key=lambda i: (sp.get(i, 0.0), i))
    return helpers + sorted(i for i, r in roles.items() if r == "main")

def _ordinals(value: str | None, indexes: list[int]) -> list[int] | None:
    if value is None:
        return None
    if not value.strip():
        return []
    out: list[int] = []
    for tok in value.split(","):
        tok = tok.strip()
        if not tok.lstrip("-").isdigit():
            return None
        n = int(tok)
        if n < 0 or n >= len(indexes):
            break
        out.append(indexes[n])
    return out

def env_visible(indexes: list[int], vendor: str | None, environ: dict | None = None, *, alike: bool = False) -> list[int] | None:
    import os
    env = os.environ if environ is None else environ
    cards = sorted(indexes)
    if vendor == "amd":
        seen: list[int] | None = None
        for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
            raw = env.get(name)
            if raw is None:
                continue
            got = _ordinals(raw, seen if seen is not None else cards)
            if got is None:
                return None
            seen = got
        return seen
    if vendor != "nvidia":
        return None
    raw = env.get("CUDA_VISIBLE_DEVICES")
    if raw is not None and raw.strip() and len(cards) > 1 and not alike and str(env.get("CUDA_DEVICE_ORDER") or "").strip().upper() != "PCI_BUS_ID":
        return None
    return _ordinals(raw, cards)

def visible_cards(cards: list[dict], vendor: str | None, environ: dict | None = None, keep: set[int] | frozenset[int] = frozenset()) -> list[dict]:
    vis = env_visible([_idx(c) for c in cards], vendor, environ, alike=len({(str(c.get("name")), rnd_(_mem(c))) for c in cards}) <= 1)
    if vis is None:
        return list(cards)
    return [c for c in cards if _idx(c) in vis or _idx(c) in keep]

def nvidia_speeds(timeout: float = 20.0) -> dict[int, float]:
    import os
    import subprocess
    import sys
    code = ("import ctypes,sys,os\n"
            "os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'\n"
            "lib=ctypes.CDLL('nvcuda.dll' if os.name=='nt' else 'libcuda.so.1')\n"
            "assert lib.cuInit(0)==0\n"
            "n=ctypes.c_int()\n"
            "assert lib.cuDeviceGetCount(ctypes.byref(n))==0\n"
            "for i in range(n.value):\n"
            "    d=ctypes.c_int()\n"
            "    assert lib.cuDeviceGet(ctypes.byref(d),i)==0\n"
            "    sm=ctypes.c_int(); mhz=ctypes.c_int()\n"
            "    lib.cuDeviceGetAttribute(ctypes.byref(sm),16,d)\n"
            "    lib.cuDeviceGetAttribute(ctypes.byref(mhz),13,d)\n"
            "    print(i,sm.value,mhz.value)\n")
    try:
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env.pop("CUDA_VISIBLE_DEVICES", None)

        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, errors="replace", timeout=timeout, env=env, stdin=subprocess.DEVNULL)
        out = {}
        for line in r.stdout.splitlines():
            i, sm, khz = (int(x) for x in line.split())
            if sm > 0 and khz > 0:
                out[i] = float(sm) * float(khz)
        return out
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}

def add_speeds(gpus: list[dict]) -> None:
    nv = [g for g in gpus if str(g.get("vendor")) == "nvidia"]
    if not nv:
        return
    sp = nvidia_speeds()
    for g in nv:
        if g.get("index") in sp:
            g["speed"] = sp[g["index"]]
