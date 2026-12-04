"""Cutting away part of the view (E12).

A cut plane hides the atoms on one side of it, so you can look inside a slab, a
particle or a unit cell without changing the structure: it is a display setting,
like the drawing range, and the atoms come back when it is turned off.

The plane is ``h·f = offset`` in fractional coordinates when the structure has a
cell — the same convention as the lattice planes of E06, so (1 1 1) with an offset
in units of d_hkl means what it does in VESTA — and ``n·r = offset`` in Å without
one. A thickness keeps a slab between two parallel planes instead of a half-space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CutPlane:
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset: float = 0.0
    thickness: float = 0.0  # 0 keeps everything on one side
    flip: bool = False

    @property
    def is_valid(self) -> bool:
        return bool(np.any(np.asarray(self.normal, float)))


def values(positions: np.ndarray, cell: np.ndarray | None,
           normal) -> np.ndarray:  # fmt: skip
    """Where each position sits along the plane normal, in the plane's own units
    (multiples of d_hkl with a cell, Å without one)."""
    n = np.asarray(normal, float)
    pos = np.atleast_2d(np.asarray(positions, float))
    if cell is not None and np.linalg.matrix_rank(np.asarray(cell, float)) == 3:
        frac = pos @ np.linalg.inv(np.asarray(cell, float))
        return frac @ n
    length = np.linalg.norm(n)
    return pos @ (n / length) if length else np.zeros(len(pos))


def span(positions: np.ndarray, cell: np.ndarray | None, normal) -> tuple[float, float]:
    """The range the offset can usefully take for these atoms."""
    v = values(positions, cell, normal)
    if not len(v):
        return 0.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    pad = 0.02 * (hi - lo) + 1e-6
    return lo - pad, hi + pad


def keep(positions: np.ndarray, cell: np.ndarray | None, cut: CutPlane) -> np.ndarray:
    """Which positions stay visible."""
    pos = np.atleast_2d(np.asarray(positions, float))
    if cut is None or not cut.is_valid:
        return np.ones(len(pos), bool)
    v = values(pos, cell, cut.normal)
    if cut.thickness > 0:
        inside = (v >= cut.offset) & (v <= cut.offset + cut.thickness)
    else:
        inside = v >= cut.offset
    return ~inside if cut.flip else inside


def from_style(style) -> CutPlane | None:
    """The cut a style asks for, or None when it has none."""
    if not getattr(style, "cut_normal", None):
        return None
    cut = CutPlane(tuple(float(x) for x in style.cut_normal), float(style.cut_offset),
                   float(style.cut_thickness), bool(style.cut_flip))  # fmt: skip
    return cut if cut.is_valid else None
