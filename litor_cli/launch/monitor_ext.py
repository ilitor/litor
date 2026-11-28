from __future__ import annotations

import textwrap
import threading
from rich.text import Text
from textual.widgets import Static

from litor_cli import nav
from litor_cli.launch import check, harness
from litor_cli.launch.screens import ConfirmScreen
from litor_cli.launch.widgets import DARK, LIGHT, Glyphs
from litor_cli.monitor import MonitorApp

CONNECT = 6

def connect_palette(theme: str, color: bool):
    if not color or theme == "terminal":
        return None
    return LIGHT if theme == "light" else DARK

