from __future__ import annotations

import asyncio
import math
import os
import random
import sys
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import Input, Static

from litor_cli import nav
from litor_cli.client import ClientError, Endpoint
from litor_cli.dashboard import MonitorHistory, render_dashboard
from litor_cli.detail_dashboard import render_detail_dashboard
from litor_cli.logs import ActivityContinuity
from litor_cli.render import VIEWS, render_view, request_rows, safe

def choose_glyphs(requested: str, encoding: str | None, term: str | None) -> str:
    if requested != "auto":
        return requested
    from litor_cli import consoleinfo
    if term == "dumb" or not encoding:
        return "ascii"
    if consoleinfo.legacy_console():
        forced = os.environ.get("LITOR_GLYPHS", "").strip().lower()
        if forced in ("ascii", "legacy"):
            return "ascii"
        if forced == "solid":
            return "solid"

        return "unicode" if consoleinfo.classic_style()["mode"] == "full" else "solid"
    try:
        "▁█░".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return "ascii"
    return "unicode"

def with_aggregate_rate(previous: dict, current: dict) -> dict:
    old_id = (previous.get("instance") or {}).get("id")
    new_id = (current.get("instance") or {}).get("id")
    old = (previous.get("rates") or {}).get("output_tokens_server_counter")
    new = (current.get("rates") or {}).get("output_tokens_server_counter")
    old_at, new_at = previous.get("sampled_at"), current.get("sampled_at")
    rates = current.setdefault("rates", {})
    rates["aggregate_output_tok_s"] = None
    rates["aggregate_window_s"] = None
    if not old_id or old_id != new_id or not all(isinstance(v, (int, float)) and
                                                  not isinstance(v, bool) and math.isfinite(v)
                                                  for v in (old, new, old_at, new_at)) or old < 0:
        return current
    dt = new_at - old_at
    if 0 < dt <= 30 and new >= old:
        rates["aggregate_output_tok_s"] = round((new - old) / dt, 1)
        rates["aggregate_window_s"] = round(dt, 2)
    return current

