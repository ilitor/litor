from __future__ import annotations

import hmac
import json
import os
import re
import socket
import socketserver
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from litor_ctl import engine_component
from litor_ctl import reader_room
from litor_ctl import hipblaslt_tuning

from server.server_parts.base import LOOPBACK_NAMES

READER_NEEDS_MIB = reader_room.READER_NEEDS_MIB

def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return ""

_REFUSAL = re.compile(r"NoSuchTool|rejected before execution|unavailable tool|unknown tool|no such tool|tool '?[\w.:-]+'? (?:does not exist|is not available|not found)",
                      re.IGNORECASE)

