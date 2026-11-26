import json
import math
import re
import threading
from collections import OrderedDict

_CACHE_MIN = 64
_CACHE_MAX = 4
_last = None
_lock = threading.Lock()

def normalize(value, vocab_size=None):
    return dict(_entry(value, vocab_size)[0])

def engine_key(value):
    entry = _entry(value, None)
    if not entry[0]:
        return ""
    if entry[1] is None:
        entry[1] = " logit_bias=" + ",".join(f"{i}:{b:g}" for i, b in sorted(entry[0].items()))
    return entry[1]

def validate_request(req, engine, vocab_size):
    normalized = normalize(req.get("logit_bias"), vocab_size)
    if normalized:
        if getattr(engine, "split_engine", False):
            raise ValueError("logit_bias: not supported by the all-cards split engine; start with --split-engine off")
        if getattr(engine, "info", {}).get("logit_bias") != 1:
            raise ValueError("logit_bias: this engine does not support token biases; use a supporting CUDA/HIP build")
    return normalized
