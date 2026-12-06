"""Drawing a second structure over the first, to compare them (E13).

Two structures in one view answers a question two windows cannot: *what moved*. The
relaxed geometry over the starting one, the defect cell over the perfect one, a
predicted structure over the measured one -- the useful picture is both at once, with
one of them visibly the reference.

Three decisions make it readable rather than a muddle.

**The reference is drawn differently, not just in another colour.** It is smaller and
faded, so the two never compete for attention; the structure you are working on stays
the one that looks solid. Colour alone would also fail for anyone who cannot
distinguish the two hues (G14).

**They are not moved onto each other.** Lining them up would hide exactly the shift
that matters when a cell has been relaxed. Alignment is offered, through the same
matching C09 already does, but it is a choice and the report says which was used.

**Side by side is the same data, laid out differently.** Rather than a second
renderer, the reference is translated along the longest axis of the pair, so every
tool that works on a scene -- export, path tracing, the figure composer -- keeps
working with no idea that two structures are in it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: How the reference is shown.
MODES = {
    "overlay": "Over the top — the two structures in one place",
    "side": "Side by side — the reference moved clear of it",
}
#: How much smaller the reference's atoms are drawn.
REFERENCE_SCALE = 0.55
#: How much of the reference's colour survives (0 is invisible, 1 is solid).
REFERENCE_FADE = 0.45
#: Gap left between the two when they are side by side, as a fraction of the span.
SIDE_GAP = 0.15


class OverlayError(ValueError):
    """The two structures cannot be shown together."""


@dataclass
class OverlayReport:
    """What was drawn, and how the two were placed."""

    mode: str = "overlay"
    atoms: int = 0
    reference_atoms: int = 0
    aligned: bool = False
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    largest_displacement: float | None = None
    rms_displacement: float | None = None
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = [
            f"{self.atoms} atoms over a reference of {self.reference_atoms}",
            MODES.get(self.mode, self.mode),
        ]
        if self.aligned:
            lines.append("the reference was aligned onto the structure before drawing")
        if self.largest_displacement is not None:
            lines.append(
                f"largest displacement {self.largest_displacement:.3f} Å, "
                f"RMS {self.rms_displacement:.3f} Å"
            )
        lines.extend(self.notes)
        return "\n".join(lines)


def _span(positions: np.ndarray) -> np.ndarray:
    if len(positions) == 0:
        return np.zeros(3)
    return np.ptp(positions, axis=0)


def place(structure, reference, mode: str = "overlay", align: bool = False, axis: int = 0):
    """Where to draw the reference, and what to say about it (E13).

    Returns ``(shifted_reference_positions, OverlayReport)``. The reference is not
    modified; only where to draw it is decided here.
    """
    if mode not in MODES:
        raise OverlayError(f"unknown mode {mode!r}; use {' or '.join(MODES)}")
    here = np.asarray(structure.positions, float)
    there = np.asarray(reference.positions, float)
    if len(there) == 0:
        raise OverlayError("the reference has no atoms")

    report = OverlayReport(mode=mode, atoms=len(here), reference_atoms=len(there), aligned=False)
    moved = there.copy()

    if align:
        if len(here) != len(there):
            report.notes.append(
                f"the two have {len(here)} and {len(there)} atoms, so they were not "
                "aligned: an alignment needs the same atoms in the same order"
            )
        else:
            offset = here.mean(axis=0) - there.mean(axis=0)
            moved = moved + offset
            report.aligned = True
            report.shift = tuple(float(x) for x in offset)

    if mode == "side":
        # Along x by default, not along whichever axis happens to be longest: for a
        # near-cubic cell the longest axis is decided by rounding, so the reference
        # would appear beside, above or behind the structure depending on noise.
        # Predictable beats clever; the caller can choose another axis.
        both = np.vstack([here, moved])
        span = _span(both)
        which = int(axis) % 3
        gap = float(span[which]) * (1.0 + SIDE_GAP) or 1.0
        offset = np.zeros(3)
        offset[which] = gap
        moved = moved + offset
        report.shift = tuple(float(x) for x in offset)

    if mode == "overlay" and len(here) == len(there):
        delta = np.linalg.norm(here - moved, axis=1)
        report.largest_displacement = float(delta.max())
        report.rms_displacement = float(np.sqrt((delta**2).mean()))
        if report.largest_displacement < 1e-9:
            report.notes.append("the two structures are in the same place to 1e-9 Å")

    return moved, report


def reference_batch(reference, positions: np.ndarray, scheme: str, scale: float):
    """A faded, shrunken sphere batch for the reference structure.

    It is deliberately not the same drawing as the structure: smaller and washed out
    towards the background, so which one is the reference is obvious without reading
    a legend, and still obvious to someone who cannot tell the two colours apart.
    """
    from lumacryst.visual.elements import covalent_radius, element_colors
    from lumacryst.visual.scene import SphereBatch

    numbers = np.asarray(reference.numbers, int)
    colors = np.asarray(element_colors(numbers, scheme), float).copy()
    if colors.shape[1] == 3:
        colors = np.hstack([colors, np.ones((len(colors), 1))])
    colors[:, 3] = REFERENCE_FADE
    radii = covalent_radius(numbers) * float(scale) * REFERENCE_SCALE
    return SphereBatch(
        centers=np.asarray(positions, float),
        radii=radii,
        colors=colors,
        ids=np.full(len(numbers), -1, int),  # not pickable: it is only a reference
        role="reference",
    )
