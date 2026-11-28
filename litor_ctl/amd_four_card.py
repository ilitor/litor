from __future__ import annotations

import os

PARALLEL = 32
GROUPS = 4
LAYER_SPLIT = "13,26,39"
PREFILL_CHUNK = "2048"
BATCH_ENV = {"LITOR_QSA_SLOTS": "1", "LITOR_BATCH_SELF_COMMIT": "1", "LITOR_SLOT_COPY_DIRECT": "1"}
PROMPT_CACHE_OFF = False
MIN_CARD_GB = 28.0
CARDS = 4
OFF_VALUES = ("0", "off", "no", "false")

def disabled(cfg: dict | None = None) -> bool:
    if str(os.environ.get("LITOR_FOUR_CARD_PROFILE", "")).strip().lower() in OFF_VALUES:
        return True
    return bool(cfg) and cfg.get("four_card_profile") is False

def card_class(cards: list[dict]) -> bool:
    if len(cards) != CARDS:
        return False
    names = {str(c.get("name") or "") for c in cards}
    if len(names) != 1 or "R9700" not in next(iter(names)).upper().replace(" ", ""):
        return False
    return all(str(c.get("vendor") or "amd").lower() == "amd" and float(c.get("vram_gb") or 0.0) >= MIN_CARD_GB for c in cards)

def model_ok(cfg: dict) -> bool:
    text = " ".join([str(cfg.get("model_name") or "")] + [str(a) for a in cfg.get("args") or []]).lower().replace("-", "_").replace(".", "_")
    return "qwen3_8" in text and "iq3_s" in text

def applies(cards: list[dict], cfg: dict) -> bool:
    args = [str(a) for a in cfg.get("args") or []]
    return (not disabled(cfg)) and card_class(cards) and cfg.get("backend", "hip") == "hip" and model_ok(cfg) \
        and "--peer-device" not in args and not cfg.get("replicas")

def apply(cards: list[dict], cfg: dict, *, parallel_given: bool = False) -> list[str]:
    if not applies(cards, cfg):
        return []
    args = [str(a) for a in cfg.get("args") or []]
    env = dict(cfg.get("env") or {})
    notes: list[str] = []
    if str(cfg.get("layer_split") or "auto") == "auto" and "--layer-split" not in args:
        cfg["layer_split"] = LAYER_SPLIT
        notes.append(f"layer split {LAYER_SPLIT}: the last card also holds the output head, so it takes fewer layers")
    if "--prefill" not in args:
        args.extend(["--prefill", PREFILL_CHUNK])
    elif args[args.index("--prefill") + 1:args.index("--prefill") + 2] == ["auto"]:
        args[args.index("--prefill") + 1] = PREFILL_CHUNK
    if PROMPT_CACHE_OFF and "--prompt-cache" not in args:
        args.extend(["--prompt-cache", "0"])
    for k, v in BATCH_ENV.items():
        if k not in os.environ:
            env.setdefault(k, v)
    if not parallel_given and "parallel" not in cfg and not {"--batch", "--slots"} & set(args):
        cfg["parallel"] = PARALLEL
        if "--batch-groups" not in args:
            args.extend(["--batch-groups", str(GROUPS)])
        notes.append(f"{PARALLEL} requests at once in {GROUPS} groups, one group per card (--parallel N changes it)")
    cfg["args"] = args
    cfg["env"] = env
    return notes
