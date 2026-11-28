from __future__ import annotations

import os

GROUPS = 4
LAYER_SPLIT = "13,26,39"
PREFILL_CHUNK = "2048"
BATCH_ENV = {"LITOR_QSA_SLOTS": "1", "LITOR_BATCH_SELF_COMMIT": "1", "LITOR_SLOT_COPY_DIRECT": "1"}
PROMPT_CACHE_OFF = False
MIN_CARD_GB = 28.0
OFF_VALUES = ("0", "off", "no", "false")

def disabled(cfg: dict | None = None) -> bool:
    if str(os.environ.get("LITOR_FOUR_CARD_PROFILE", "")).strip().lower() in OFF_VALUES:
        return True
    return bool(cfg) and cfg.get("four_card_profile") is False

def model_ok(cfg: dict) -> bool:
    text = " ".join([str(cfg.get("model_name") or "")] + [str(a) for a in cfg.get("args") or []]).lower().replace("-", "_").replace(".", "_")
    return "qwen3_8" in text and "iq3_s" in text

def applies(cards: list[dict], cfg: dict) -> bool:
    args = [str(a) for a in cfg.get("args") or []]
    return (not disabled(cfg)) and card_class(cards) and cfg.get("backend", "hip") == "hip" and model_ok(cfg) \
        and "--peer-device" not in args and not cfg.get("replicas")

