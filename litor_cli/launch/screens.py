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

class StartScreen(Base):
    step_id = "start"
    title_line = "Launch"
    hints = "↑↓ choose   Enter launch   e edit preset   d delete   ? help   q quit"
    help_text = ("Pick a saved preset to start it at once, or set up from the beginning. A preset remembers the model, "
                 "context size, parallel requests, tuned settings and who can reach it.")

    BINDINGS = Base.BINDINGS + [Binding("e", "edit", "Edit", show=False), Binding("d", "delete", "Delete", show=False),
                                Binding("delete", "delete", show=False)]

    def body(self) -> ComposeResult:
        yield Static("", id="intro", markup=False)
        yield Menu([("", 34), ("", 14), ("", 8), ("", 14), ("", 16)], id="menu")

    def on_mount(self) -> None:
        self.reload()
        self.paint()

    def reload(self, keep: int | None = None) -> None:
        self.presets = store.list_presets()
        columns, with_used = self.preset_columns()
        items: list[Item] = []
        for p in self.presets:
            sm = store.summary(p)
            req = (f"{p.parallel} request" + ("s" if p.parallel != 1 else "")) if p.parallel else "fit to card"
            tuned = f"tuned {p.tuned_at[5:]}" if p.is_tuned and p.tuned_at else "not tuned"
            used = f"last used {p.last_used[5:10]}" if p.last_used else "not used yet"
            cells = [p.name or "?", str(sm["model"]), S.context_label(p.context), req, Cell(tuned, MUTE if not p.is_tuned else ""), Cell(used, MUTE)]
            items.append(Item(cells if with_used else cells[:-1], key=("preset", p.name)))
        items.append(Item([Cell("Set up from the beginning", "")], key=("new", None)))
        items.append(Item([Cell("Use model files I already have", "")], key=("own", None)))
        m = self.query_one(Menu)
        m.columns = columns
        m.show_header = False
        m.set_items(items, keep if keep is not None else 0)

    def preset_columns(self) -> tuple[list[tuple[str, int]], bool]:
        room = self.width() - 2
        fixed = [14, 7, 13, 13]
        used = 17
        if room - sum(fixed) - used >= 24:
            return [("", min(34, room - sum(fixed) - used)), *[("", w) for w in fixed], ("", 0)], True
        return [("", max(16, min(34, room - sum(fixed)))), *[("", w) for w in fixed]], False

    def on_resize(self, _e) -> None:
        if getattr(self, "presets", None) is not None and self.is_mounted:
            self.reload(keep=self.query_one(Menu).index)
        self.paint()

    def refresh_body(self) -> None:
        intro = Text()
        if self.presets:
            intro.append("Start from a saved preset\n", style=f"bold {ACCENT}")
        else:
            intro.append("No saved presets yet\n", style=f"bold {ACCENT}")
            intro.append("A preset remembers all your choices so next time you start with one key.\n", style=MUTE)
        try:
            from litor_ctl import engine_update
            line = engine_update.notice_line()
        except Exception:
            line = None
        if line:
            intro.append(line + "\n", style=MUTE)
        self.query_one("#intro", Static).update(intro)

    def explain(self) -> Text:
        c = self.ctx.computer
        return Text(f"This computer: {self.ctx.computer_line()}.  " + ("Preset: model, context, parallel requests, tuned settings, access. "
                    "Shared with the Litor app." if self.presets else "Choose how to begin."), style=MUTE)

    def head_text(self) -> Text:
        out = Text(no_wrap=True, overflow="crop")
        out.append("LITOR  Launch", style=f"bold {ACCENT}")
        info = self.ctx.computer_line(self.width() - len("LITOR  Launch") - 2)
        gap = max(2, self.width() - len("LITOR  Launch") - len(info))
        out.append(" " * gap + info, style=MUTE)
        return out

    def action_next(self) -> None:
        it = self.query_one(Menu).current
        if it is None:
            return
        kind, name = it.key
        if kind == "preset":
            self.app.start_preset(name)
        elif kind == "new":
            self.app.begin_setup()
        else:
            self.app.begin_setup(own_files=True)

    def action_edit(self) -> None:
        it = self.query_one(Menu).current
        if it and it.key[0] == "preset":
            self.app.begin_setup(preset=it.key[1])

    def action_delete(self) -> None:
        it = self.query_one(Menu).current
        if not it or it.key[0] != "preset":
            return
        name = it.key[1]

        def done(choice: str | None) -> None:
            if choice == "yes":
                try:
                    store.delete(name)
                except store.PresetError as e:
                    self.say(str(e), True)
                self.reload()
                self.say(f"Deleted '{name}'. Models and tuning results were not touched.")

        self.app.push_screen(ConfirmScreen(f"Delete the preset '{name}'?",
                                           "Only the saved choices go. The model files and tuning results stay.",
                                           [("yes", "Delete it"), ("no", "Keep it")]), done)

    def action_back(self) -> None:
        self.app.exit(None)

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

class DraftingScreen(Base):
    step_id = "drafting"
    help_text = "Drafting is how the model guesses the next words ahead to make answers faster. One drafter runs at a time."

    CHOICES = (("auto", "Auto (recommended)"), ("mtp", "MTP"), ("dflash2", "DFlash2"), ("off", "Off"))

    def body(self) -> ComposeResult:
        yield Static(Text("How should the model guess ahead?", style=f"bold {ACCENT}"), markup=False)
        yield Menu(id="menu")

    def on_mount(self) -> None:
        s = self.ctx.settings
        from litor_cli.launch import modelstate
        now = {"dflash2": "DFlash2", "mtp": "MTP", "off": "Off"}[modelstate.resolved_drafting(None, s.family)]
        items = [Item([label, Cell(now, "") if key == "auto" else Cell("", "")], key=key) for key, label in self.CHOICES]
        shown = s.drafting if s.drafting in dict(self.CHOICES) else drafting_saved_choice(self.ctx, dict(self.CHOICES))
        sel = [key for key, _ in self.CHOICES].index(shown)
        self.query_one(Menu).columns = [("", 24), ("", 0)]
        self.query_one(Menu).set_items(items, sel)
        self.paint()

    def explain(self) -> Text:
        return Text("")

    def commit(self) -> None:
        key = self.menu().current.key
        from litor_cli.launch import modelstate

        base = self.ctx.base_config() or {}
        layer_off = modelstate.layer_off_without_choice(base)
        if layer_off and key == "off" and self.ctx.settings.drafting is None:
            return
        saved = "off" if layer_off else base.get("drafting") if base.get("drafting") is not None else drafting_launch_word(self.ctx)
        self.ctx.settings.drafting = modelstate.drafting_to_save(key, saved)

class TuningScreen(Base):
    step_id = "tuning"
    hints = "↑↓ choose   Enter next   a answer-changing settings on/off   Esc back   ? help"
    help_text = ("Tuning measures a few settings on this computer and keeps only real gains. It runs after the model is downloaded, "
                 "before serving starts. You can stop it at any time: nothing changes until it is done.")

    BINDINGS = Base.BINDINGS + [Binding("a", "allow", "Allow", show=False)]

    def body(self) -> ComposeResult:
        yield Static(Text("Tune for the best speed on this computer?", style=f"bold {ACCENT}"), markup=False)
        yield Menu([("", 12), ("", 22), ("", 0)], id="menu")
        yield Static("", id="allowline", markup=False)

    def on_mount(self) -> None:
        s = self.ctx.settings
        items = [Item(["Quick", "about 20 minutes", "checks the most likely gains"], key="quick"),
                 Item(["Thorough", "up to 2 hours", "tries more settings, measures each one several times"], key="thorough"),
                 Item(["Skip", "", "use the default settings (already good on most computers)"], key="skip")]

        self.query_one(Menu).set_items(items, {"quick": 0, "thorough": 1, "skip": 2}.get(s.tune, 2))
        self.paint()

    def refresh_body(self) -> None:
        on = self.ctx.settings.tune_allow_small

        tail = "   press a to change" if self.width() >= 90 else ""
        self.query_one("#allowline", Static).update(Text(
            f"\n  [{'x' if on else ' '}] Allow settings that change answers very slightly (same quality){tail}", style=MUTE))

    def explain(self) -> Text:
        later = ""
        if self.ctx.fresh_setup and not self.ctx.settings.is_tuned:
            later = " Skip lets you start sooner; you can tune any time later with: litor launch --tune quick."
        return Text("Tuning is optional: it keeps only real gains, and the result is a preset the Litor app can use too. Close other heavy "
                    "programs while it measures." + later, style=MUTE)

    def action_allow(self) -> None:
        self.ctx.settings.tune_allow_small = not self.ctx.settings.tune_allow_small
        self.paint()

    def commit(self) -> None:
        self.ctx.settings.tune = self.menu().current.key
        self.ctx.tune_chosen = True

