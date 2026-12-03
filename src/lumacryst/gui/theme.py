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


LIGHT = Colours(
    dark=False, background="#f6f7f9", text="#2d3440", muted="#5f6673", disabled="#868c97",
    accent="#1f6feb", hover="#e8ecf3", checked="#dde8fb", border="#d4dae4",
    scrollbar="#c9ced6", ok="#2b7a3d", warn="#8a5a00", error="#b33a00", icon="#2d3440",
    icon_active="#1f6feb", icon_disabled="#959ba5", panel="#eef0f3",
)  # fmt: skip

DARK = Colours(
    dark=True, background="#2f3136", text="#e3e6eb", muted="#a7adb7", disabled="#7d838d",
    accent="#5aa2ff", hover="#3b3f46", checked="#24406a", border="#4a4e56",
    scrollbar="#5a5f68", ok="#6fd08c", warn="#f2b35c", error="#ff8a73", icon="#dfe3ea",
    icon_active="#5aa2ff", icon_disabled="#767c86", panel="#25272b",
)  # fmt: skip


def is_dark() -> bool:
    """True when the application palette has a dark window background."""
    from PySide6.QtGui import QGuiApplication, QPalette

    app = QGuiApplication.instance()
    if app is None:
        return False
    return app.palette().color(QPalette.ColorRole.Window).lightness() < 128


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
