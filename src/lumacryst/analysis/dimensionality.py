"""Is a structure bulk, a slab, a wire, a cluster or a molecule? Decided from vacuum
gaps along each periodic lattice direction."""

from __future__ import annotations

import numpy as np

from lumacryst.core.data import Structure

#: A gap at least this wide (Å) along a lattice direction counts as vacuum.
VACUUM_GAP = 5.0

KINDS = ("none", "molecule", "cluster", "wire", "slab", "bulk")


def vacuum_gaps(structure: Structure) -> np.ndarray:
    """Largest empty gap (Å) along each lattice direction, measured perpendicular
    to the opposite pair of cell faces. Zero for directions without a cell vector."""
    gaps = np.zeros(3)
    if not structure.has_cell or len(structure) == 0:
        return gaps
    cell = structure.cell
    frac = np.linalg.solve(cell.T, structure.positions.T).T % 1.0
    recip = np.linalg.inv(cell).T  # rows: reciprocal vectors (no 2π)
    for i in range(3):
        spacing = 1.0 / np.linalg.norm(recip[i])  # distance between the two faces
        f = np.sort(frac[:, i])
        diffs = np.diff(np.concatenate([f, [f[0] + 1.0]]))
        gaps[i] = diffs.max() * spacing
    return gaps


def classify(structure: Structure | None) -> tuple[str, int]:
    """Return (kind, number of truly periodic directions)."""
    if structure is None or len(structure) == 0:
        return "none", 0
    if not structure.has_cell or not any(structure.pbc):
        return ("molecule" if len(structure) < 30 else "cluster"), 0
    gaps = vacuum_gaps(structure)
    periodic = [bool(p) and g < VACUUM_GAP for p, g in zip(structure.pbc, gaps, strict=True)]
    dims = int(sum(periodic))
    kind = {3: "bulk", 2: "slab", 1: "wire"}.get(dims)
    if kind is None:
        kind = "molecule" if len(structure) < 30 else "cluster"
    return kind, dims
