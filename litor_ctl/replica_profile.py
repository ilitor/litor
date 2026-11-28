from __future__ import annotations

import os
import sys

ARENA_GB = {"iq3_s": 50.3, "iq3_xxs": 42.9, "q2_0": 34.0}
PER_REPLICA_GB = 8.0
HEADROOM_GB = 12.0
MIN_CARD_GB = 24.0
MIN_REPLICAS = 2
REPLICA_RESERVE_MIB = 2500
SWITCHES = {"LITOR_QSA_SLOTS": "1", "LITOR_BATCH_SELF_COMMIT": "1", "LITOR_SLOT_COPY_DIRECT": "1",
            "LITOR_CKPT_POOL": "1", "LITOR_CKPT_POOL_READY": "4", "LITOR_SLOT_CKPT_MOVE": "1",
            "LITOR_SLOT_COPY_BATCHSYNC": "1"}
OFF_VALUES = ("0", "off", "no", "false")
ON_VALUES = ("1", "on", "yes", "true")

def requested(cfg: dict | None = None, environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if cfg and cfg.get("replica_profile") is not None:
        return cfg.get("replica_profile") is True
    return str(environ.get("LITOR_REPLICA_PROFILE", "")).strip().lower() in ON_VALUES

def quant_of(cfg: dict) -> str | None:
    text = " ".join([str(cfg.get("model_name") or "")] + [str(a) for a in cfg.get("args") or []]).lower().replace("-", "_").replace(".", "_")
    if "qwen3_8" not in text:
        return None
    for q in ARENA_GB:
        if q in text:
            return q
    return None

def shared_arena_possible(platform: str | None = None) -> bool:
    return (sys.platform if platform is None else platform).startswith(("linux", "win"))

def replicas_for(n_cards: int, arena_gb: float, ram_gb: float, shared: bool) -> int:
    if shared:
        room = ram_gb - HEADROOM_GB - arena_gb
        k = int(room // PER_REPLICA_GB) if room > 0 else 0
    else:
        k = int((ram_gb - HEADROOM_GB) // (arena_gb + PER_REPLICA_GB))
    return max(0, min(n_cards, k))

def apply(cards: list[dict], cfg: dict, ram_gb: float, *, parallel_given: bool = False, platform: str | None = None,
          environ=None) -> list[str]:
    ok, why = applies(cards, cfg, ram_gb, platform=platform, environ=environ)
    if not ok:
        return [why] if why else []
    environ = os.environ if environ is None else environ
    q = quant_of(cfg)
    shared = shared_arena_possible(platform)
    k = replicas_for(len(cards), ARENA_GB[q], ram_gb, shared)
    gpus = cfg.get("gpu") if isinstance(cfg.get("gpu"), list) else [c.get("index", i) for i, c in enumerate(cards)]
    chosen = list(gpus)[:k]
    cfg["gpu"] = chosen
    cfg["replicas"] = [{"gpus": [g]} for g in chosen]
    if shared:
        cfg.setdefault("replica_shared_arena", True)
    env = dict(cfg.get("env") or {})
    for key, val in SWITCHES.items():
        if key not in environ:
            env.setdefault(key, val)
    cfg["env"] = env

    if "--vram-reserve-mib" not in {str(x) for x in cfg.get("args") or []}:
        cfg["args"] = list(cfg.get("args") or []) + ["--vram-reserve-mib", str(REPLICA_RESERVE_MIB)]
    notes = [f"{k} engines of one card each instead of one layer split of {len(cards)}: requests spread over them "
             f"(about 1.8 times the throughput at 8 to 16 requests at once; one request alone is as fast as before)"]
    if k < len(cards):
        notes.append(f"{len(cards) - k} card(s) left out: the RAM ({ram_gb:.0f} GB) holds {k} engines")
    notes.append("the experts are in RAM once for all engines (shared expert arena)" if shared else
                 "each engine keeps its own copy of the experts in RAM (this OS cannot share them)")
    if not parallel_given and "parallel" not in cfg and not {"--batch", "--slots"} & set(str(a) for a in cfg.get("args") or []):
        cfg["parallel"] = 8 if k == 2 else 4
        notes.append(f"{cfg['parallel']} requests at once on each engine (--parallel N changes it)")
    return notes
