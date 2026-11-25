from __future__ import annotations

import codecs
import os
import re
from server.server_parts.base import RATE_MIN_SPAN_S

def top_logprobs(req: dict):
    lp = req.get("logprobs")
    if lp is True:
        k = req.get("top_logprobs")
        return max(0, min(20, k)) if isinstance(k, int) and not isinstance(k, bool) else 0
    if isinstance(lp, int) and not isinstance(lp, bool) and lp >= 0:
        return min(20, lp)
    return None

