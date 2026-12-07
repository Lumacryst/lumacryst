"""Guides that show the constraints on a structure (B13).

A fixed atom is drawn muted. The other constraints have a direction or a partner,
and a muted colour cannot show either, so each gets a line drawing: a fixed line is
a short line through its atom, a fixed plane is the outline of a square in that
plane, and a spring is a zigzag between its two atoms.
"""

from __future__ import annotations

import numpy as np

from lumacryst.visual.scene import LineSegments

GUIDE_COLOR = (0.0, 0.45, 0.70, 1.0)  # Okabe–Ito blue; measurements are vermillion
LINE_HALF = 1.6  # Å either side of the atom
PLANE_HALF = 1.3  # Å, half the side of the square
ZIGS = 6


def _perpendiculars(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(normal, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def constraint_segments(atoms) -> np.ndarray:
    """Line segments, as consecutive point pairs (2K, 3), for every fixed-line,
    fixed-plane and spring constraint on ``atoms``."""
    from ase.constraints import FixedLine, FixedPlane, Hookean

    positions = atoms.get_positions()
    points: list[np.ndarray] = []
    for constraint in atoms.constraints:
        if isinstance(constraint, FixedLine):
            d = np.asarray(constraint.dir, float)
            for i in np.atleast_1d(constraint.index):
                points += [positions[i] - LINE_HALF * d, positions[i] + LINE_HALF * d]
        elif isinstance(constraint, FixedPlane):
            u, v = _perpendiculars(np.asarray(constraint.dir, float))
            for i in np.atleast_1d(constraint.index):
                corners = [positions[i] + PLANE_HALF * (a * u + b * v)
                           for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]  # fmt: skip
                for k in range(4):
                    points += [corners[k], corners[(k + 1) % 4]]
        elif isinstance(constraint, Hookean) and len(getattr(constraint, "indices", [])) == 2:
            a, b = (positions[i] for i in constraint.indices)
            if atoms.cell.rank == 3:  # the partner across the boundary, as bonds are drawn
                from ase.geometry import find_mic

                b = a + find_mic(b - a, atoms.cell, atoms.pbc)[0]
            length = float(np.linalg.norm(b - a))
            if length < 1e-6:
                continue
            _u, side = _perpendiculars((b - a) / length)
            path = [a + (b - a) * t + side * (0.18 if k % 2 else -0.18) * (0 < k < ZIGS)
                    for k, t in enumerate(np.linspace(0.0, 1.0, ZIGS + 1))]  # fmt: skip
            for k in range(ZIGS):
                points += [path[k], path[k + 1]]
    return np.array(points, float).reshape(-1, 3)


def constraint_guides(structure) -> LineSegments | None:
    """The guides for a structure, or None when it has nothing but fixed atoms."""
    atoms = structure.to_ase()
    if len(atoms.constraints) == 0:
        return None
    segments = constraint_segments(atoms)
    if not len(segments):
        return None
    return LineSegments(segments, color=GUIDE_COLOR, width=2.0, on_top=True)
