from __future__ import annotations

import collections
import os
import re
import sys
from pathlib import Path

IM_END = "<|im_end|>"

IMAGE_PAD = "<|image_pad|>"

REASONING_CLOSE = "\n</think>\n\n"

LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")

RATE_MIN_SPAN_S = 0.25

ENGINE_SILENCE_S = 300.0

