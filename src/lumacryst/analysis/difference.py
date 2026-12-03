"""Charge-density differences (F03): rho(AB) - rho(A) - rho(B) and the like.

The grids are combined point by point, so they must be on the same grid: the same
number of points along each axis and the same cell (VASP: run every part with the
cell and the NGXF/NGYF/NGZF of the whole system). Densities are in e/Å³ (charge
files are divided by the cell volume when read), so the electron count of each term
and of the difference are integrals of the same kind.

**Charge displacement** (Belpassi et al., J. Am. Chem. Soc. 130, 1048 (2008)):
Δq(z) = ∫_0^z dz' ∫∫ Δrho dx dy, the charge that has moved across the plane at z along
the normal of an axis; for an adsorbate on a slab, its value between the two is the
charge transferred.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import VolumetricGrid

CELL_TOL = 1e-3  # Å: largest difference between cell vectors of combined grids


class GridMismatch(ValueError):
    pass


@dataclass(frozen=True)
class DifferenceReport:
    electrons: tuple[float | None, ...]  # of each term, first the base (None: not a charge)
    weights: tuple[float, ...]  # first is 1 (the base)
    total: float | None  # integral of the difference (e)

    @property
    def text(self) -> str:
        if self.total is None:
            return "Difference computed (not a charge density: no electron count)"
        terms = " ".join(f"{'+' if w > 0 else '−'} {abs(w):g}×{n:.3f}" if abs(w) != 1
                         else f"{'+' if w > 0 else '−'} {n:.3f}"
                         for w, n in zip(self.weights, self.electrons, strict=True))  # fmt: skip
        return f"Electrons: {terms.lstrip('+ ')} = {self.total:.4f} e"


def check_compatible(base: VolumetricGrid, other: VolumetricGrid, name: str = "") -> None:
    label = f" ({name})" if name else ""
    if base.shape != other.shape:
        raise GridMismatch(f"grid {other.shape} differs from {base.shape}{label}: run every "
                           "part with the same NGXF, NGYF, NGZF")  # fmt: skip
    gap = float(np.abs(np.asarray(base.cell) - np.asarray(other.cell)).max())
    if gap > CELL_TOL:
        raise GridMismatch(f"cell differs by {gap:.4f} Å{label}: use the same cell for every part")
    if base.periodic != other.periodic:
        raise GridMismatch(f"one grid is periodic and the other is not{label}")


def difference(base: VolumetricGrid, others, channel: str | None = None,
               weights=None, names=None) -> tuple[np.ndarray, DifferenceReport]:  # fmt: skip
    """``base[channel] + Σ weight_i · other_i[channel]`` (weights default to −1).
    ``others``: grids; each must have ``channel`` (or the same first channel)."""
    channel = channel or base.names[0]
    weights = [-1.0] * len(others) if weights is None else [float(w) for w in weights]
    if len(weights) != len(others):
        raise ValueError("one weight per grid")
    names = names or [""] * len(others)
    result = np.asarray(base[channel], np.float64).copy()
    charge = base.kind == "charge" and base.periodic
    electrons = [base.integrate(channel) if charge else None]
    for grid, w, name in zip(others, weights, names, strict=True):
        check_compatible(base, grid, name)
        ch = channel if channel in grid.channels else grid.names[0]
        result += w * np.asarray(grid[ch], np.float64)
        electrons.append(grid.integrate(ch) if charge and grid.kind == "charge" else None)
    total = None
    if charge and all(e is not None for e in electrons):
        total = float(result.sum() * base.voxel_volume)
    return result.astype(np.float32), DifferenceReport(tuple(electrons), (1.0, *weights), total)


@dataclass(frozen=True)
class ChargeDisplacement:
    z: np.ndarray  # Å along the normal (plane positions)
    dq: np.ndarray  # e: charge moved across each plane (cumulative from z = 0)
    axis: int


def charge_displacement(grid: VolumetricGrid, channel: str | None = None,
                        axis: int = 2) -> ChargeDisplacement:  # fmt: skip
    """Δq(z) of a density difference (see the module docstring). The integral starts at
    the cell's lower face; for a slab put the boundary in the vacuum."""
    from lumacryst.analysis.potential import face_spacing, planar_average

    avg = planar_average(grid, channel, axis)
    area = abs(np.linalg.det(grid.cell)) / face_spacing(grid.cell, axis)
    dz = avg.period / len(avg.z)
    # each plane carries the charge of its slab of thickness dz (midpoint rule)
    dq = np.cumsum(avg.values) * area * dz
    return ChargeDisplacement(avg.z + dz / 2, dq, axis)
