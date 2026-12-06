"""Several views of one structure at once (G09).

Four panes showing the same scene from four directions is how a crystallographer
reads a structure: the perspective view for shape, and three orthographic ones down
the axes for what lines up with what. OVITO and VESTA both offer it and it is hard
to go back.

It is **one canvas and one scene**, drawn several times into sub-rectangles with a
camera each, rather than several renderers. That matters for more than tidiness: a
second renderer means a second copy of every buffer on the GPU, and the scene here
can be millions of atoms. Rendering the same scene again costs geometry passes, not
memory.

Only one pane is *live* at a time -- the one last clicked -- and it is the only one
the orbit controller is attached to. Dragging in a pane turns that pane. The active
pane is framed so it is never a mystery which one the mouse will move.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

#: The layouts offered, and how many panes each has.
LAYOUTS = {
    "single": ("One view", 1),
    "two": ("Two, side by side", 2),
    "four": ("Four — perspective and the three axes", 4),
}
#: What each pane of the four-pane layout looks down, by default. The first keeps
#: whatever the user had, so switching to four panes never loses the view they were
#: working in.
FOUR_UP = ("current", "a", "b", "c")


@dataclass
class Pane:
    """One view: where it is on the canvas and what it looks along."""

    rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h in physical pixels
    down: str = "current"  # "current", or a lattice direction
    label: str = ""


def rects(layout: str, width: int, height: int, gap: int = 2) -> list[tuple[int, int, int, int]]:
    """Where each pane goes, in physical pixels.

    A gap is left between panes so the join is visible: without it four views of the
    same structure read as one confusing picture.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout!r}; the ones there are: {', '.join(LAYOUTS)}")
    width, height = max(1, int(width)), max(1, int(height))
    if layout == "single":
        return [(0, 0, width, height)]
    if layout == "two":
        half = (width - gap) // 2
        return [(0, 0, half, height), (half + gap, 0, width - half - gap, height)]
    half_w, half_h = (width - gap) // 2, (height - gap) // 2
    right, bottom = width - half_w - gap, height - half_h - gap
    return [
        (0, 0, half_w, half_h),
        (half_w + gap, 0, right, half_h),
        (0, half_h + gap, half_w, bottom),
        (half_w + gap, half_h + gap, right, bottom),
    ]


def which(rects_: list[tuple[int, int, int, int]], x: float, y: float) -> int:
    """Which pane a point is in; the nearest one if it is in the gap."""
    for index, (rx, ry, rw, rh) in enumerate(rects_):
        if rx <= x < rx + rw and ry <= y < ry + rh:
            return index
    centres = [(rx + rw / 2, ry + rh / 2) for rx, ry, rw, rh in rects_]
    return int(np.argmin([(cx - x) ** 2 + (cy - y) ** 2 for cx, cy in centres]))


def direction_for(down: str, cell) -> tuple[np.ndarray, np.ndarray] | None:
    """``(view direction, up)`` for a pane that looks down a lattice vector.

    None for ``"current"``, which keeps the camera it already had.
    """
    if down == "current":
        return None
    axes = {"a": 0, "b": 1, "c": 2}
    if down not in axes:
        raise ValueError(f"a pane looks down a, b or c, not {down!r}")
    if cell is None:
        return None
    cell = np.asarray(cell, float)
    view = -cell[axes[down]]
    norm = np.linalg.norm(view)
    if norm < 1e-9:
        return None
    view = view / norm
    # up: the lattice vector least parallel to the view, so the picture is not
    # arbitrarily rolled from one pane to the next
    others = [cell[i] for i in range(3) if i != axes[down]]
    up = min(others, key=lambda v: abs(float(np.dot(v / (np.linalg.norm(v) or 1), view))))
    up = np.asarray(up, float)
    up = up / (np.linalg.norm(up) or 1.0)
    return view, up


def panes_for(layout: str, cell=None) -> list[Pane]:
    """The panes of a layout, with what each looks down."""
    _label, count = LAYOUTS[layout]
    if layout == "four":
        downs = FOUR_UP
    elif layout == "two":
        downs = ("current", "c")
    else:
        downs = ("current",)
    names = {"current": "View", "a": "Along a", "b": "Along b", "c": "Along c"}
    return [Pane(down=downs[i], label=names[downs[i]]) for i in range(count)]
