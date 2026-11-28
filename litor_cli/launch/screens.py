from __future__ import annotations

import os
import re
import textwrap
from pathlib import Path

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Input, Static

from litor_cli.launch import access as acc
from litor_cli.launch import params as P
from litor_cli.launch import settings as S
from litor_cli.launch import store
STEPS = (("model", "Model"), ("cards", "Cards"), ("folder", "Folder"), ("context", "Context"), ("pictures", "Pictures"),
         ("parallel", "Parallel"), ("tuning", "Tuning"), ("advanced", "Advanced"), ("access", "Access"), ("save", "Save"))

STEP_LABELS = {**dict(STEPS), "drafting": "Drafting"}

def middle_shorten(text: str, width: int, dots: str = "…") -> str:
    from rich.cells import cell_len
    if cell_len(text) <= width:
        return text
    room = max(2, width - cell_len(dots))
    head_n = max(1, room * 2 // 5)
    tail_n = max(1, room - head_n)
    head, tail = "", ""
    for ch in text:
        if cell_len(head + ch) > head_n:
            break
        head += ch
    for ch in reversed(text):
        if cell_len(ch + tail) > tail_n:
            break
        tail = ch + tail
    return head + dots + tail

MIN_STAGE_BAR = 8

def stage_bar_width(wide: int, screen_width: int, text_len: int) -> int:
    room = screen_width - 14 - 7 - text_len
    if room < MIN_STAGE_BAR:
        return wide
    return min(wide, room)

def tuned_sentence(row) -> str:
    tuned = getattr(row, "tuned", None)
    if tuned in ("-", "", None) or str(tuned) == str(getattr(row, "default", "") or ""):
        return ""
    return f" The tuner chose {tuned}."

def drafting_choice_available(ctx, family: str | None = None) -> bool:
    from litor_ctl import drafting
    family = family if family is not None else getattr(getattr(ctx, "settings", None), "family", None)
    if family not in drafting.SUPPORTED_FAMILIES or not drafting.ENGINE_SERVES_DFLASH2:
        return False
    catalog = getattr(ctx, "catalog", None)
    backend, archs = drafting.hardware_for(catalog.installed_backend() if catalog is not None else None)
    return drafting.hardware_support(backend, archs).can_run

def flow_for(ctx, family: str | None = None) -> list[str]:
    ids = [sid for sid, _ in STEPS]
    if len(ctx.computer.usable_gpus) < 2:
        ids.remove("cards")
    if drafting_choice_available(ctx, family):
        ids.insert(ids.index("pictures") + 1, "drafting")
    return ids

def _t(*parts: tuple[str, str] | str) -> Text:
    out = Text(no_wrap=False)
    for p in parts:
        if isinstance(p, tuple):
            out.append(p[0], style=p[1])
        else:
            out.append(p)
    return out

class ConfirmScreen(ModalScreen):
    BINDINGS = [Binding("up", "move(-1)", show=False), Binding("down", "move(1)", show=False),
                Binding("enter", "pick", show=False), Binding("escape", "cancel", show=False)]
    DEFAULT_CSS = f"""
    ConfirmScreen {{ align: center middle; background: #0e1113 80%; }}
    #dialog {{ width: 70; max-width: 100%; height: auto; max-height: 100%; background: #161a1d; border: solid {ACCENT}; padding: 1 2; }}
    """

    def __init__(self, question: str, detail: str, options: list[tuple[str, str]]):
        super().__init__()
        self.question, self.detail, self.options = question, detail, options

    def compose(self) -> ComposeResult:
        pal = LIGHT if self.app.has_class("theme-light") else DARK
        with Vertical(id="dialog"):
            yield Static(Text(self.question, style=f"bold {pal.accent}"), markup=False)
            yield Static(Text(self.detail, style=pal.mute), markup=False)
            yield Static("", markup=False)
            yield Menu(id="confirm-menu", palette=pal)
            yield Static(Text("Up/Down choose   Enter confirm   Esc cancel", style=pal.mute), markup=False)

    def on_mount(self) -> None:
        m = self.query_one(Menu)
        m.set_items([Item([label], key=key) for key, label in self.options], 0)
        if self.app.has_class("theme-light"):
            dialog = self.query_one("#dialog")
            dialog.styles.background = LIGHT.panel
            dialog.styles.border = ("solid", LIGHT.accent)
            dialog.styles.color = LIGHT.fg
            self.styles.background = "#f9fafb 70%"
            for static in dialog.query(Static):
                static.styles.background = LIGHT.panel

    def action_move(self, step: int) -> None:
        self.query_one(Menu).move(step)

    def action_pick(self) -> None:
        self.dismiss(self.query_one(Menu).current.key)

    def action_cancel(self) -> None:
        self.dismiss(None)

def drafting_launch_word(ctx) -> str | None:
    try:
        from litor_cli.launch import runner
        return runner.saved_launch_word(runner.launch_name_of(ctx.settings))
    except Exception:
        return None

def drafting_saved_choice(ctx, choices) -> str:
    from litor_cli.launch import modelstate
    base = ctx.base_config() or {}
    own = str(base.get("drafting") or "").strip().lower()
    if own in choices:
        return own
    if modelstate.layer_off_without_choice(base):
        return "off"
    word = drafting_launch_word(ctx)
    return word if word in choices and modelstate.drafting_for_family(word, ctx.settings.family) is not None else "auto"

