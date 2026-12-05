"""Magnetic-moment arrows through the atoms (E07, moments part).

Each arrow is centred on its atom (as in VESTA), along the moment, with a length
proportional to its size: a cylinder shaft plus a cone head. By default the scale makes
the largest arrow stick out 0.7 Å on both sides of its atom. Collinear moments are
vermillion when up (along +z, VASP's collinear axis) and blue when down; non-collinear
ones shade from blue to vermillion with their z component.
"""

from __future__ import annotations

import numpy as np

from lumacryst.visual.scene import CylinderBatch, MeshBatch
from lumacryst.visual.vectors import OUTSIDE, VectorField, cones
from lumacryst.visual.vectors import arrows as _vector_arrows

#: The cone builder moved to :mod:`lumacryst.visual.vectors`; the old name still works.
_cones = cones

UP = np.array([0.84, 0.37, 0.0, 1.0], dtype=np.float32)  # Okabe-Ito vermillion
DOWN = np.array([0.0, 0.45, 0.70, 1.0], dtype=np.float32)  # Okabe-Ito blue
NEUTRAL = np.array([0.45, 0.45, 0.45, 1.0], dtype=np.float32)
__all__ = ["arrows", "auto_scale", "display_moments", "moment_colors"]


def display_moments(data) -> tuple[np.ndarray, bool] | None:
    """(N, 3) moments to draw and whether they are collinear: final moments of a run,
    else initial moments stored in the structure; None when there are none."""
    m = getattr(data, "magnetism", None)
    if m is not None and len(m) == len(data.structure):
        return m.moments, m.collinear
    from lumacryst.analysis.magnetic_order import moments

    start = moments(data.structure) if data.structure is not None else None
    if start is None:
        return None
    vec = np.zeros((len(start), 3))
    vec[:, 2] = start
    return vec, True


def auto_scale(moments: np.ndarray, radii: np.ndarray, threshold: float) -> float:
    """Å per μB so that the largest arrow sticks out ``OUTSIDE`` on each side."""
    size = np.linalg.norm(moments, axis=1)
    if size.max(initial=0) < threshold:
        return 0.0
    k = int(np.argmax(size))
    return (2 * (radii[k] + OUTSIDE)) / size[k]


def arrows(positions: np.ndarray, atom: np.ndarray, moments: np.ndarray, collinear: bool,
           radii: np.ndarray, scale: float | None = None,
           threshold: float = 0.1) -> tuple[CylinderBatch | None, list[MeshBatch]]:  # fmt: skip
    """Shafts and heads for the displayed atoms (``atom``: index of each display
    instance into ``moments`` and ``radii``)."""
    field = VectorField("moments", "Magnetic moments", np.asarray(moments, float), "\u03bcB",
                        centred=True, coloring="updown",
                        meta={"collinear": bool(collinear)})  # fmt: skip
    return _vector_arrows(positions, atom, field, radii, scale, threshold)


def moment_colors(d: np.ndarray, collinear: bool) -> np.ndarray:
    """Vermillion along +z, blue against it; shaded for non-collinear moments."""
    z = d[:, 2]
    if collinear:
        return np.where((z >= 0)[:, None], UP, DOWN).astype(np.float32)
    t = np.round((z + 1) / 2 * 4) / 4  # five shades, so heads can share meshes
    lo = NEUTRAL + (DOWN - NEUTRAL) * (1 - 2 * t)[:, None]
    hi = NEUTRAL + (UP - NEUTRAL) * (2 * t - 1)[:, None]
    return np.where((t < 0.5)[:, None], lo, hi).astype(np.float32)
