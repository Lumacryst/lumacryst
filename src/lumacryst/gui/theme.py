"""Colours that follow the desktop's light or dark theme (O11, part).

Qt gives every widget the desktop palette (a dark one on a dark Ubuntu/KDE
desktop), but our ribbon, icons and coloured messages used fixed colours chosen
for a light background, so on a dark desktop they were dark-on-dark. Everything
we colour ourselves now asks this module, which picks the light or dark set from
the application palette at the moment of use.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Colours:
    dark: bool
    background: str  # ribbon background
    text: str
    muted: str  # group titles, hints
    disabled: str  # unavailable tools: dimmed but still readable
    accent: str  # selected tab, checked tools
    hover: str
    checked: str
    border: str
    scrollbar: str
    ok: str  # success
    warn: str  # cautions in dialogs
    error: str
    icon: str
    icon_active: str
    icon_disabled: str
    panel: str  # preview areas (path-trace dialog)
    tile: str = "transparent"  # the resting face of a ribbon icon tile


LIGHT = Colours(
    dark=False, background="#f6f7f9", text="#2d3440", muted="#5f6673", disabled="#868c97",
    accent="#1f6feb", hover="#e8ecf3", checked="#dde8fb", border="#d4dae4",
    scrollbar="#c9ced6", ok="#2b7a3d", warn="#8a5a00", error="#b33a00", icon="#2d3440",
    icon_active="#1f6feb", icon_disabled="#959ba5", panel="#eef0f3", tile="#eceff4",
)  # fmt: skip

DARK = Colours(
    dark=True, background="#2f3136", text="#e3e6eb", muted="#a7adb7", disabled="#7d838d",
    accent="#5aa2ff", hover="#3b3f46", checked="#24406a", border="#4a4e56",
    scrollbar="#5a5f68", ok="#6fd08c", warn="#f2b35c", error="#ff8a73", icon="#dfe3ea",
    icon_active="#5aa2ff", icon_disabled="#767c86", panel="#25272b", tile="#383b41",
)  # fmt: skip


def is_dark() -> bool:
    """True when the application palette has a dark window background."""
    from PySide6.QtGui import QGuiApplication, QPalette

    app = QGuiApplication.instance()
    if app is None:
        return False
    return app.palette().color(QPalette.ColorRole.Window).lightness() < 128


#: How the window chrome is coloured (O11). "system" follows the desktop.
MODES = ("system", "light", "dark")
SETTING = "theme"
#: The theme of a first start (the owner's choice, 14 Dec 2026).
DEFAULT = "dark"


def mode() -> str:
    """The theme the user chose: "system", "light" or "dark"."""
    from lumacryst.core import settings

    value = str(settings.get(SETTING, DEFAULT))
    return value if value in MODES else DEFAULT


def set_mode(value: str) -> str:
    """Remember a theme choice and apply it (O11)."""
    from lumacryst.core import settings

    if value not in MODES:
        raise ValueError(f"unknown theme {value!r}")
    settings.set(SETTING, value)
    apply_mode(value)
    return value


def apply_mode(value: str | None = None) -> str:
    """Put the chosen palette on the application. Returns the mode applied."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    value = value or mode()
    if app is None:
        return value
    if value == "system":
        # Restore the desktop's own palette, then forget it. Keeping it cached
        # meant that every later return to "system" re-applied the palette as it
        # was when the app started, so a desktop that had changed theme in the
        # meantime was overwritten by the stale one.
        if _SYSTEM["palette"] is not None:
            app.setPalette(_SYSTEM["palette"])
            _SYSTEM["palette"] = None
        return value
    if _SYSTEM["palette"] is None:  # remember the desktop's own colours once
        _SYSTEM["palette"] = app.palette()
    app.setPalette(dark_palette() if value == "dark" else light_palette())
    return value


_SYSTEM: dict[str, object] = {"palette": None}


def _palette(window, base, text, highlight, disabled):
    from PySide6.QtGui import QColor, QPalette

    role = QPalette.ColorRole
    group = QPalette.ColorGroup
    p = QPalette()
    for which, colour in (
        (role.Window, window), (role.Base, base), (role.AlternateBase, window),
        (role.Button, window), (role.ToolTipBase, base), (role.ToolTipText, text),
        (role.WindowText, text), (role.Text, text), (role.ButtonText, text),
        (role.BrightText, "#ff5555"), (role.Highlight, highlight),
        (role.HighlightedText, base if _light(highlight) is False else text),
        (role.Link, highlight), (role.PlaceholderText, disabled),
    ):  # fmt: skip
        p.setColor(which, QColor(colour))
    for which in (role.WindowText, role.Text, role.ButtonText):
        p.setColor(group.Disabled, which, QColor(disabled))
    return p


def _light(colour: str) -> bool:
    return _luminance(colour) > 0.5


def dark_palette():
    """A dark window palette, used when the user asks for dark on a light desktop."""
    return _palette("#232529", "#1b1d20", "#e6e9ee", "#3b74c4", "#7a808a")


def light_palette():
    """A light window palette, used when the user asks for light on a dark desktop."""
    return _palette("#f2f3f5", "#ffffff", "#17191c", "#2f6fd0", "#9aa0aa")


def colours() -> Colours:
    return DARK if is_dark() else LIGHT


def span(text: str, role: str = "muted") -> str:
    """Rich text in one of the theme's colours ("muted", "warn", "error", "accent")."""
    return f"<span style='color:{getattr(colours(), role)}'>{text}</span>"


def style(role: str) -> str:
    """A ``color:`` style sheet for a label."""
    return f"color: {getattr(colours(), role)};"


# --------------------------------------------------------------------- contrast
def _luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two colours (1 to 21)."""
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)
