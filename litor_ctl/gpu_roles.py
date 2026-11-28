from __future__ import annotations

from typing import Any, Callable

from litor_ctl import gpu_fit

ROLES = ("main", "helper", "off")
OFF_AT_OR_BELOW_GB = 8.0
SAME_SPEED = 1.05
MEMORY_GUARD_SPEED = 0.5

CPU_ONLY_LINE = "Performance is degraded on CPU only."
NO_CARD_LINE = "This engine needs a graphics card to start. Turn one on."

def _idx(c: dict) -> int:
    return int(c.get("index", 0))

def _mem(c: dict) -> float:
    return float(c.get("vram_gb") or 0)

def _speed(c: dict) -> float:
    v = c.get("speed")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else 0.0

def rnd_(x: float) -> int:
    return round(x)

def _shares(c: dict) -> bool:
    return gpu_fit._shares_memory(c)

def _can_run(c: dict) -> bool:
    return c.get("usable") is not False

def short_name(c: dict) -> str:
    n = str(c.get("name") or f"GPU {_idx(c) + 1}")
    for junk in ("NVIDIA GeForce ", "NVIDIA ", "GeForce ", "AMD Radeon ", "AMD ", "Intel(R) ", "Intel "):
        if n.startswith(junk):
            n = n[len(junk):]
            break
    return n.strip()

def gpu_label(c: dict) -> str:
    return f"GPU {_idx(c) + 1}"

def rows(cards: list[dict], vendor: str | None = None) -> list[dict]:
    vendor = vendor or gpu_fit.pick_vendor(cards)
    mine = gpu_fit.for_vendor(cards, vendor)[0]
    return sorted(mine, key=_idx)

def _eligible(cs: list[dict]) -> list[dict]:
    real = [c for c in cs if _can_run(c) and not _shares(c) and _mem(c) >= gpu_fit.MIN_CARD_GB]
    if real:
        return real
    return [c for c in cs if _can_run(c)]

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

def recommend(cards: list[dict], vendor: str | None = None) -> dict[str, Any]:
    cs = rows(cards, vendor)
    main, why = pick_main(cs)
    roles: dict[int, str] = {}
    reasons: dict[int, str] = {}

    has_bigger = any(_can_run(c) and not _shares(c) and round(_mem(c)) > OFF_AT_OR_BELOW_GB for c in cs)
    for c in cs:
        i = _idx(c)
        if main is not None and c is main:
            roles[i], reasons[i] = "main", why
        elif not _can_run(c):
            roles[i], reasons[i] = "off", "cannot_run"
        elif _shares(c) and main is not None:
            roles[i], reasons[i] = "off", "igpu"
        elif round(_mem(c)) <= OFF_AT_OR_BELOW_GB and (has_bigger or _mem(c) < gpu_fit.MIN_CARD_GB):
            roles[i], reasons[i] = "off", "small"
        else:
            roles[i], reasons[i] = "helper", "helper"
    return {"roles": roles, "main": _idx(main) if main is not None else None, "why": why, "reasons": reasons}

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

def set_role(roles: dict[int, str], cards: list[dict], idx: int, role: str) -> tuple[dict[int, str], str | None]:
    cs = {_idx(c): c for c in cards}
    out = dict(roles)
    note: str | None = None
    if idx not in cs or role not in ROLES:
        return out, None
    if role == "main":
        old = next((i for i in out if i != idx and out[i] == "main"), None)
        out[idx] = "main"
        if old is not None:
            out[old] = "helper"
            note = f"old_main_helper:{old}"
    elif role == "helper":
        if out.get(idx) == "main":
            others = sorted([i for i in out if i != idx and out[i] == "helper"], key=lambda i: (-_speed(cs[i]), i))
            if not others:
                return out, "only_main"
            out[idx] = "helper"
            out[others[0]] = "main"
            note = f"promoted:{others[0]}"
        else:
            out[idx] = "helper"
    else:
        was_main = out.get(idx) == "main"
        out[idx] = "off"
        if was_main:
            nxt = sorted([i for i in out if out[i] == "helper"], key=lambda i: (-_speed(cs[i]), i))
            if nxt:
                out[nxt[0]] = "main"
                note = f"promoted:{nxt[0]}"
    on = _on(out)
    if len(on) == 1:
        out[on[0]] = "main"
    elif on and not any(out[i] == "main" for i in on):
        out[on[0]] = "main"
    return out, note

def order(roles: dict[int, str], cards: list[dict]) -> list[int]:
    cs = {_idx(c): c for c in cards}
    roles = normalize(roles, cards)
    helpers = sorted([i for i, r in roles.items() if r == "helper"], key=lambda i: (_speed(cs[i]), i))
    return helpers + [i for i, r in roles.items() if r == "main"]

def mirror(roles: dict[int, str], cards: list[dict]) -> dict[str, Any]:
    roles = normalize(roles, cards)
    lst = order(roles, cards)
    out: dict[str, Any] = {"gpu_roles": {str(i): roles[i] for i in sorted(roles)}}
    if lst:
        out["gpu"] = lst[0] if len(lst) == 1 else lst
        out["gpu_order"] = "as_given"
    else:
        out["gpu"] = []
        out["gpu_none"] = True
    out["gpu_cards"] = {str(_idx(c)): "|".join(x for x in (short_name(c), str(c.get("bus") or "")) if x) for c in cards if _idx(c) in roles}
    return out

def parse_roles(text: str, cards: list[dict] | None = None) -> dict[int, str]:
    out: dict[int, str] = {}
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        sep = "=" if "=" in part else ":" if ":" in part else None
        if sep is None:
            raise ValueError(f"{part!r}: write each card as number=role, e.g. 1=main,0=helper,2=off")
        k, v = (x.strip().lower() for x in part.split(sep, 1))
        if not k.isdigit() or v not in ROLES:
            raise ValueError(f"{part!r}: a card number and one of main, helper, off, e.g. 1=main")
        if int(k) in out:
            raise ValueError(f"card {k} is named twice")
        out[int(k)] = v
    if not out:
        raise ValueError("no cards named; write e.g. 1=main,0=helper")
    mains = [i for i, r in out.items() if r == "main"]
    if len(mains) > 1:
        raise ValueError("only one card can be Main")
    if cards is not None:
        known = {_idx(c) for c in cards}
        missing = [i for i in out if i not in known]
        if missing:
            raise ValueError("no card " + ", ".join(str(i) for i in missing) + " on this computer (cards: " + ", ".join(str(i) for i in sorted(known)) + ")")
    return out

def roles_from_text(text: str, cards: list[dict]) -> dict[int, str]:
    named = parse_roles(text, cards)
    full = {_idx(c): named.get(_idx(c), "off") for c in cards}
    return normalize(full, cards)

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

def from_legacy(gpu: Any, cards: list[dict], gpu_order: str | None = None, speed_order: bool = True) -> dict[int, str]:
    items: list[int] = []
    if isinstance(gpu, (list, tuple)):
        items = [int(x) for x in gpu]
    elif gpu is not None and str(gpu).strip() != "":
        items = [int(x) for x in str(gpu).split(",") if x.strip() != ""]
    cs = {_idx(c): c for c in cards}
    items = [i for i in items if i in cs]
    if not items:
        return dict(recommend(cards)["roles"])
    if len(items) > 1 and gpu_order != "as_given" and speed_order and all(_speed(cs[i]) for i in items):

        vram = {i: int(_mem(cs[i]) * 1024) for i in items} if all(_mem(cs[i]) for i in items) else None
        items = speed_stage_order(items, {i: _speed(cs[i]) for i in items}, vram)[0]
    roles = {i: "off" for i in cs}
    for i in items[:-1]:
        roles[i] = "helper"
    roles[items[-1]] = "main"
    return roles

def is_recommended(roles: dict[int, str], cards: list[dict], vendor: str | None = None) -> bool:
    rec = recommend(cards, vendor)["roles"]
    return {i: r for i, r in roles.items() if i in rec} == rec

def warnings(roles: dict[int, str], cards: list[dict], *, spill_gb: float = 0.0, engine_runs_cpu_only: bool = False) -> list[dict]:
    cs = {_idx(c): c for c in cards}
    out: list[dict] = []
    for i in sorted(roles):
        c, role = cs.get(i), roles[i]
        if c is None or role == "off":
            continue
        if not _can_run(c):
            out.append({"code": "cannot_run", "card": i, "text": f"{short_name(c)} cannot run Litor.", "fix": {"card": i, "role": "off"}})
        elif role == "main" and _shares(c) and any(not _shares(x) and _can_run(x) for x in cs.values()):
            real = sorted([x for x in cs.values() if not _shares(x) and _can_run(x)], key=lambda x: (-_speed(x), -_mem(x), _idx(x)))[0]
            out.append({"code": "igpu_main", "card": i, "text": f"{short_name(c)} is built-in graphics; it is slow as Main.",
                        "fix": {"card": _idx(real), "role": "main"}})
    if not _on(roles):
        out.append({"code": "cpu_only", "card": None, "text": CPU_ONLY_LINE if engine_runs_cpu_only else NO_CARD_LINE, "fix": None})
    elif spill_gb >= 1.0:
        out.append({"code": "low_memory", "card": None, "text": f"Not enough memory for this setup: about {spill_gb:.0f} GB is read from the drive.", "fix": None})
    return out

def spill_for(roles: dict[int, str], cards: list[dict], memory_gb: float | None, ram_gb: float | None) -> float:
    if not memory_gb or not ram_gb:
        return 0.0
    cs = {_idx(c): c for c in cards}
    on = [cs[i] for i in _on(roles) if i in cs and not _shares(cs[i])]
    vram = sum(_mem(c) for c in on) - gpu_fit.SPLIT_CARD_OVERHEAD_GB * max(0, len(on) - 1)
    return float(gpu_fit.fit(float(memory_gb), float(ram_gb), max(0.0, vram))["spill_gb"])

def note_text(code: str | None, cards: list[dict]) -> str:
    if not code:
        return ""
    cs = {_idx(c): c for c in cards}
    kind, _, arg = code.partition(":")
    c = cs.get(int(arg)) if arg.isdigit() else None
    name = short_name(c) if c else "That card"
    if kind == "old_main_helper":
        return f"{name} is now a Helper."
    if kind == "promoted":
        return f"{name} is now Main."
    if kind == "only_main":
        return "The only card that is on has to be Main."
    return ""

def sentence(cards: list[dict], vendor: str | None = None) -> str:
    cs = rows(cards, vendor)
    rec = recommend(cards, vendor)
    byi = {_idx(c): c for c in cs}
    if rec["main"] is None:
        return "No graphics card that Litor can use was found."
    m = byi[rec["main"]]
    if len(cs) == 1:
        return f"Litor will use your {short_name(m)}."
    helpers = [byi[i] for i, r in rec["roles"].items() if r == "helper"]
    why = {"same": "the cards are alike", "memory": "it has more memory", "faster": "it is faster", "only": "it is the only card"}[rec["why"]]
    if helpers and rec["why"] == "same" and all(short_name(h) == short_name(m) for h in helpers):

        n = len(helpers) + 1
        s = (f"Both cards are {short_name(m)}, so they are alike: one is Main and the other helps." if n == 2 else
             f"All {n} cards are {short_name(m)}, so they are alike: one is Main and the others help.")
    else:
        s = f"{short_name(m)} is Main: {why}."
        if helpers:
            s += " " + " and ".join(short_name(h) for h in helpers) + (" help." if len(helpers) > 1 else " helps.")
    for i, r in rec["roles"].items():
        if r == "off":
            code = rec["reasons"][i]
            c = byi[i]
            s += f" {short_name(c)} starts Off: " + ("Litor cannot run it." if code == "cannot_run" else "built-in graphics." if code == "igpu" else f"{OFF_AT_OR_BELOW_GB:.0f} GB or less.")
    return s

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

def saved_roles(cfg: dict) -> tuple[dict[int, str] | None, str | None]:
    roles = parse_saved(cfg.get("gpu_roles"))
    if roles is None:
        return None, ("run settings: gpu_roles is not {card: main|helper|off} with one main; ignored" if cfg.get("gpu_roles") is not None else None)
    try:
        gl = _int_list(cfg.get("gpu"))
    except ValueError:
        return None, "run settings: gpu is not a card number or a list; gpu_roles ignored"
    on = [i for i, r in roles.items() if r != "off"]
    main = next((i for i, r in roles.items() if r == "main"), None)
    if cfg.get("gpu_none") and not on:
        return roles, None
    if not gl:
        return (roles, None) if on else (None, None)
    if sorted(gl) != sorted(on) or (main is not None and gl[-1] != main):
        return None, "run settings: gpu was edited by hand, gpu_roles ignored"
    return roles, None

def engine_order(roles: dict[int, str], speeds: dict[int, float] | None = None) -> list[int]:
    sp = speeds or {}
    helpers = sorted([i for i, r in roles.items() if r == "helper"], key=lambda i: (sp.get(i, 0.0), i))
    return helpers + sorted(i for i, r in roles.items() if r == "main")

def describe(roles: dict[int, str], cards: list[dict], *, card_numbers: bool = False) -> str:
    cs = {_idx(c): c for c in cards}
    parts = []
    for role, word in (("main", "Main"), ("helper", "Helper"), ("off", "Off")):
        label = (lambda i: f"GPU {i + 1} (--gpu {i})") if card_numbers else (lambda i: f"GPU {i + 1}")
        names = [f"{label(i)} {short_name(cs[i])}" if i in cs else label(i) for i in sorted(roles) if roles[i] == role]
        if names:
            parts.append(f"{word}: {', '.join(names)}.")
    return " ".join(parts)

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
