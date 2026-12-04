"""Orienting a crystal (B27): lattice directions and orthogonal cells.

Cutting a new cell along chosen directions is ASE's ``cut``; what it does not do is
*find* the directions. These helpers look for the shortest lattice vectors that are
perpendicular to a given axis (and to one another), which is what turns "I want c
along [1 1 1]" into a cell a plane-wave code can use.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from lumacryst.builders.crystals import BuildError

#: Two directions count as perpendicular (or parallel) within this angle, in degrees.
TOLERANCE = 0.5


def cartesian(cell: np.ndarray, uvw) -> np.ndarray:
    return np.asarray(uvw, float) @ np.asarray(cell, float)


def normal_of(cell: np.ndarray, hkl) -> np.ndarray:
    """The Cartesian direction normal to the lattice plane (h k l)."""
    h = np.asarray(hkl, float)
    if not h.any():
        raise BuildError("(0 0 0) is not a plane")
    n = np.linalg.solve(np.asarray(cell, float), h)
    return n / np.linalg.norm(n)


def _candidates(max_index: int) -> np.ndarray:
    r = range(-int(max_index), int(max_index) + 1)
    v = np.array([c for c in product(r, r, r) if any(c)], float)
    return v[np.argsort(np.abs(v).sum(axis=1), kind="stable")]


def shortest_along(cell: np.ndarray, direction, max_index: int = 6) -> np.ndarray | None:
    """The shortest lattice direction [u v w] parallel to a Cartesian direction, so a
    (h k l) normal can become a cell vector."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    cell = np.asarray(cell, float)
    best, best_len = None, np.inf
    for uvw in _candidates(max_index):
        v = uvw @ cell
        length = np.linalg.norm(v)
        if length < 1e-9:
            continue
        if np.degrees(np.arccos(np.clip(abs(v @ d) / length, -1, 1))) > TOLERANCE:
            continue
        if length < best_len - 1e-9:
            best, best_len = (uvw if v @ d > 0 else -uvw), length
    return None if best is None else best.astype(int)


def orthogonal_cell(cell: np.ndarray, axis, max_index: int = 6,
                    angle_tolerance: float = TOLERANCE):  # fmt: skip
    """Three lattice directions, as close to orthogonal as the lattice allows, with the
    third along ``axis`` (a lattice direction [u v w]).

    Returns (a, b, c) as integer triples, or None when no such cell exists within
    ``max_index`` — a hexagonal lattice, for instance, has no orthogonal cell along
    some axes.
    """
    cell = np.asarray(cell, float)
    c = np.asarray(axis, float)
    if not c.any():
        raise BuildError("give a direction for the third axis")
    cz = c @ cell
    cz /= np.linalg.norm(cz)
    perpendicular = []
    for uvw in _candidates(max_index):
        v = uvw @ cell
        length = np.linalg.norm(v)
        if length < 1e-9:
            continue
        if abs(np.degrees(np.arccos(np.clip(v @ cz / length, -1, 1))) - 90) > angle_tolerance:
            continue
        perpendicular.append((length, uvw, v / length))
    perpendicular.sort(key=lambda t: t[0])
    for _la, ua, da in perpendicular:
        for _lb, ub, db in perpendicular:
            if abs(np.degrees(np.arccos(np.clip(da @ db, -1, 1))) - 90) > angle_tolerance:
                continue
            if np.linalg.det(np.array([ua, ub, c])) > 1e-9:
                return ua.astype(int), ub.astype(int), np.round(c).astype(int)
    return None
