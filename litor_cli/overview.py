from __future__ import annotations

from typing import Any

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from litor_cli import nav
from litor_cli.client import card_link
from litor_cli.render import short_gpu, shares_memory

GIB = 2 ** 30
BLUE = "#5aa9ff"
AMBER = "#f5c56b"
RED = "#f28b82"
ACCENT = "#34d399"
GREY = "#59636b"
STATES = ("Idle", "Reading", "Generating", "Queued", "Error")

SOLID_ACCENT, SOLID_BLUE, SOLID_AMBER, SOLID_RED, SOLID_TRACK = "bright_green", "bright_blue", "yellow", "red", "bright_black"

def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return float(v)

def _gib(v: Any) -> float | None:
    n = _num(v)
    return None if n is None else n / GIB

def _series(history: dict, key: str, scale: float = 1.0) -> list[float | None]:
    raw = history.get(key) if isinstance(history, dict) else None
    if not isinstance(raw, list):
        return []
    return [(None if _num(x) is None else _num(x) / scale) for x in raw[-60:]]

def request_speed(r: dict) -> float | None:
    out, ms = _num(r.get("output_tokens")), _num(r.get("decode_ms"))
    if r.get("decode_tok_s") is not None and _num(r.get("decode_tok_s")) is not None:
        return _num(r.get("decode_tok_s"))
    return round(out / (ms / 1000.0), 1) if out and out >= 2 and ms and ms > 0 else None

def run_average_speed(metrics: dict) -> float | None:
    totals = metrics.get("totals") or {}
    out, ms = _num(totals.get("output_tokens")), _num(totals.get("decode_ms"))
    return round(out / (ms / 1000.0), 1) if out and out >= 2 and ms and ms > 0 else None

def _cards(hw: dict, static: dict) -> list[dict]:
    raw = hw.get("gpus") if isinstance(hw.get("gpus"), list) else []
    cards = [{"index": c.get("index"), "name": c.get("name"), "util": _num(c.get("util")), "mem_used": _gib(c.get("mem_used")),
              "mem_total": _gib(c.get("mem_total")), "temp": _num(c.get("temp")), "power": _num(c.get("power")),
              "power_limit": _num(c.get("power_limit")),

              "pcie_gen": _num(c.get("pcie_gen")), "pcie_gen_max": _num(c.get("pcie_gen_max")),
              "pcie_width": _num(c.get("pcie_width")), "pcie_width_max": _num(c.get("pcie_width_max"))}
             for c in raw[:16] if isinstance(c, dict)]
    return cards if len(cards) >= 2 else []

def _total(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None

def _most(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return max(present) if present else None

def solid_spark(values: list, width: int, lo: float | None, hi: float | None) -> Text:
    vals = values[-width:]
    present = [v for v in vals if v is not None]
    if not present:
        return Text(" " * width)
    out = Text(" " * (width - len(vals)))
    low = min(present) if lo is None else lo
    high = max(present) if hi is None else hi
    if high - low < 1e-9:
        high = low + 1.0
    for v in vals:
        if v is None:
            out.append(" ")
            continue
        f = (v - low) / (high - low)
        if f < 0.25:
            out.append("▄", style=SOLID_TRACK)
        elif f < 0.6:
            out.append("▄")
        else:
            out.append("█")
    return out

def spark(values: list[float | None], width: int, glyphs: str, lo: float | None = None, hi: float | None = None) -> str | Text:
    if glyphs == "solid":
        return solid_spark(values, width, lo, hi)
    ramp = ".:-=+*#@" if glyphs == "ascii" else "▁▂▃▄▅▆▇█"
    vals = values[-width:]
    present = [v for v in vals if v is not None]
    if not present:
        return " " * width
    low = min(present) if lo is None else lo
    high = max(present) if hi is None else hi
    if high - low < 1e-9:
        high = low + 1.0
    cells = []
    for v in vals:
        if v is None:
            cells.append(" ")
        else:
            cells.append(ramp[min(7, max(0, int((v - low) / (high - low) * 7.999)))])
    return " " * (width - len(cells)) + "".join(cells)

def bar(frac: float | None, width: int, glyphs: str, color: str, empty: str = GREY) -> Text:
    t = Text(no_wrap=True)
    if glyphs == "solid":
        n = 0 if frac is None else int(round(max(0.0, min(1.0, frac)) * width))
        t.append("█" * n, style=color)
        t.append("▄" * (width - n), style=SOLID_TRACK)
        return t
    full, hollow = ("#", ".") if glyphs == "ascii" else ("█", "░")
    if frac is None:
        t.append(hollow * width, style=GREY)
        return t
    n = int(round(max(0.0, min(1.0, frac)) * width))
    t.append(full * n, style=color)
    t.append(hollow * (width - n), style=empty)
    return t

def fmt(v: float | None, digits: int = 0, unit: str = "") -> str:
    if v is None:
        return "--"
    return f"{v:,.{digits}f}{unit}"

def tokens(v: float | None) -> str:
    return "--" if v is None else f"{v:,.0f}"

def k(v: float | None) -> str:
    if v is None:
        return "--"
    return f"{v / 1024:.0f}K" if v >= 1024 else f"{v:.0f}"

def _tile(title: str, big: str, sub, series: str, width: int, *, accent: str, box_style, big_style: str = "bold") -> Panel:
    if isinstance(sub, (list, tuple)):
        room = width - 4
        sub = next((s for s in sub if len(s) <= room), str(sub[-1])[:room])
    body = Text(no_wrap=True, overflow="crop")
    body.append(big + "\n", style=big_style)
    body.append(sub + "\n", style="dim")
    if isinstance(series, Text):
        styled = Text(style=accent)
        styled.append_text(series)
        body.append_text(styled)
    else:
        body.append(series, style=accent)
    return Panel(body, title=Text(title, style="dim"), title_align="left", box=box_style, padding=(0, 1), width=width,
                 border_style="dim")

def _cards_strip(cards: list[dict], glyphs: str, accent: str, ascii_mode: bool, width: int = 110) -> Text:
    t = Text(no_wrap=True, overflow="crop")
    t.append("Cards" + chr(10), style=f"bold {accent}")
    shown = cards[:4]
    names = [short_gpu(c.get("name")) for c in shown]
    pad = min(16, max(len(n) for n in names))
    heads, tails = [], []
    for c, name in zip(shown, names):
        util, used, total = c["util"], c["mem_used"], c["mem_total"]
        heads.append(f"GPU {c['index'] if c['index'] is not None else '?'}  {name[:pad]:<{pad}}  ")
        mem = (f"{fmt(used, 1)} / {fmt(total, 0)} GB" if used is not None and total is not None else
               "shared memory" if shares_memory(c.get("name")) else "-- GB")
        temp = f"{fmt(c['temp'])} {'C' if ascii_mode else '°C'}"
        tails.append(f"  {fmt(util):>3} %   {mem:<14}  {temp:>6}   {fmt(c['power']):>4} W")
    links = ["" if shares_memory(c.get("name")) else card_link(c) for c in shown]
    col = max((len(x) for x in links), default=0)

    room = width - max(len(h) + 10 + len(x) for h, x in zip(heads, tails)) - 2
    for form in ({"gap": False}, {"gap": False, "show_gen": False}, None):
        if not col or col <= room:
            break
        links = [card_link(c, **form) if form is not None else "" for c in shown]
        col = max((len(x) for x in links), default=0)
    for c, name, head, tail, link in zip(shown, names, heads, tails, links):
        t.append(head)
        t.append_text(bar((c["util"] / 100.0) if c["util"] is not None else None, 10, glyphs, accent))
        t.append(tail + (f"  {link:>{col}}" if col else "") + chr(10))
    if len(cards) > 4:
        t.append(f"+ {len(cards) - 4} more cards: press 5" + chr(10), style="dim")
    return t

