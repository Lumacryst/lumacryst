"""Tidying up a unit cell: reduce, unskew, rebox (B34).

Three operations that leave the crystal alone and change only how its periodicity is
written down. They matter because the same lattice can be described by infinitely many
sets of vectors, and some of those descriptions break other programs:

* **Reduce** finds the shortest, most nearly orthogonal set of vectors describing the
  same lattice. ASE's Minkowski reduction does this; Niggli reduction is offered too
  because it is what crystallographic conventions are written in terms of.
* **Unskew** enforces the tilt convention that LAMMPS (and several other MD codes)
  require: each off-diagonal term no larger than half the box length beside it. A cell
  that violates it describes a perfectly good lattice that LAMMPS will refuse to read.
  Unskewing subtracts whole lattice vectors, so the lattice is unchanged.
* **Rebox** gives a cell to something that has none — a molecule or a cluster — as a
  box around the atoms with a margin, and for a periodic structure puts every atom
  back inside the cell it already has.

All three are lattice-preserving in the strict sense: the transformation from old
vectors to new is an integer matrix of determinant ±1, so every lattice point of one
description is a lattice point of the other. The validation case checks exactly that.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

#: Reduction methods we offer.
METHODS = {
    "minkowski": "Shortest vectors (Minkowski)",
    "niggli": "Niggli reduced cell",
}
#: How much a tilt may exceed half the box length before unskewing bothers.
TILT_SLACK = 1e-9


class CellError(Exception):
    """Raised when a cell operation cannot be carried out, with the reason."""


@dataclass
class CellReport:
    """What changed, in numbers worth seeing."""

    operation: str = ""
    lengths_before: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lengths_after: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angles_before: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angles_after: tuple[float, float, float] = (0.0, 0.0, 0.0)
    volume_before: float = 0.0
    volume_after: float = 0.0
    #: Largest off-diagonal tilt as a fraction of the box length beside it.
    tilt_before: float = 0.0
    tilt_after: float = 0.0

    def summary(self) -> str:
        a, b, c = self.lengths_after
        alpha, beta, gamma = self.angles_after
        text = (
            f"{self.operation}: a b c = {a:.3f} {b:.3f} {c:.3f} Å, "
            f"α β γ = {alpha:.2f} {beta:.2f} {gamma:.2f}°"  # noqa: RUF001
        )
        if self.volume_before:
            change = abs(self.volume_after / self.volume_before - 1.0)
            text += f", volume {self.volume_after:.2f} Å³"
            if change > 1e-9:
                text += f" ({100 * change:+.3f}%)"
        return text


def _geometry(cell) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    cell = np.asarray(cell, float)
    lengths = tuple(float(np.linalg.norm(row)) for row in cell)
    angles = []
    for first, second in ((1, 2), (0, 2), (0, 1)):
        left, right = cell[first], cell[second]
        norm = np.linalg.norm(left) * np.linalg.norm(right)
        if norm <= 0:
            angles.append(0.0)
            continue
        cosine = float(np.dot(left, right) / norm)
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    return lengths, tuple(angles), abs(float(np.linalg.det(cell)))


def tilt_factor(cell) -> float:
    """The worst off-diagonal tilt, as a fraction of the box length beside it.

    Measured in the lower-triangular convention MD codes use: ``xy`` against ``xx``,
    ``xz`` and ``yz`` against ``xx`` and ``yy``. A value above 0.5 is what LAMMPS
    refuses.
    """
    lower = _lower_triangular(np.asarray(cell, float))
    xx, yy = abs(lower[0, 0]), abs(lower[1, 1])
    worst = 0.0
    if xx > 0:
        worst = max(worst, abs(lower[1, 0]) / xx, abs(lower[2, 0]) / xx)
    if yy > 0:
        worst = max(worst, abs(lower[2, 1]) / yy)
    return float(worst)


def _lower_triangular(cell: np.ndarray) -> np.ndarray:
    """The same cell written with a along x and b in the x-y plane.

    This is the orientation MD codes store a box in. It is a pure rotation of the
    cell, so nothing about the crystal changes.
    """
    a, b, c = cell
    if np.linalg.norm(a) <= 0:
        return cell.copy()
    xx = float(np.linalg.norm(a))
    unit_x = a / xx
    xy = float(np.dot(b, unit_x))
    perpendicular = b - xy * unit_x
    yy = float(np.linalg.norm(perpendicular))
    unit_y = perpendicular / yy if yy > 0 else np.zeros(3)
    xz = float(np.dot(c, unit_x))
    yz = float(np.dot(c, unit_y))
    zz = float(np.sqrt(max(np.dot(c, c) - xz * xz - yz * yz, 0.0)))
    return np.array([[xx, 0.0, 0.0], [xy, yy, 0.0], [xz, yz, zz]])


def reduce_cell(atoms, method: str = "minkowski"):
    """Shorten the lattice vectors without changing the lattice. In place on a copy."""
    from ase.build import niggli_reduce as ase_niggli
    from ase.geometry import minkowski_reduce

    if method not in METHODS:
        raise CellError(f"unknown reduction {method!r}; try one of {', '.join(METHODS)}")
    out = atoms.copy()
    cell = np.asarray(out.cell, float)
    if np.linalg.matrix_rank(cell) < 3:
        raise CellError("reducing a cell needs three lattice vectors")
    before = _geometry(cell)
    tilt_was = tilt_factor(cell)
    if method == "niggli":
        try:
            ase_niggli(out)
        except Exception as error:
            raise CellError(f"the cell could not be Niggli reduced: {error}") from error
    else:
        reduced, _operation = minkowski_reduce(cell)
        out.set_cell(reduced)
        out.wrap()
    after = _geometry(out.cell)
    report = CellReport(
        operation=METHODS[method],
        lengths_before=before[0], angles_before=before[1], volume_before=before[2],
        lengths_after=after[0], angles_after=after[1], volume_after=after[2],
        tilt_before=tilt_was, tilt_after=tilt_factor(out.cell),
    )  # fmt: skip
    return out, report


def unskew(atoms, orient: bool = False):
    """Bring every tilt within half the box length beside it, keeping the lattice.

    ``orient`` also rotates the cell into the lower-triangular form MD codes store,
    which changes the Cartesian frame but not a single bond length.
    """
    out = atoms.copy()
    cell = np.asarray(out.cell, float)
    if np.linalg.matrix_rank(cell) < 3:
        raise CellError("unskewing a cell needs three lattice vectors")
    before = _geometry(cell)
    tilt_was = tilt_factor(cell)
    fractional = out.get_scaled_positions(wrap=False)

    lower = _lower_triangular(cell)
    # Subtract whole lattice vectors until each tilt is within half the box beside it.
    # Working on the lower-triangular form means a is fixed, b can shed multiples of
    # a, and c can shed multiples of both; every step is an integer operation on the
    # lattice, so the lattice itself never moves.
    changed = True
    rounds = 0
    while changed and rounds < 100:
        changed = False
        rounds += 1
        if abs(lower[0, 0]) > 0:
            for row in (1, 2):
                steps = round(lower[row, 0] / lower[0, 0])
                if steps:
                    lower[row] -= steps * lower[0]
                    changed = True
        if abs(lower[1, 1]) > 0:
            steps = round(lower[2, 1] / lower[1, 1])
            if steps:
                lower[2] -= steps * lower[1]
                changed = True
    new_cell = lower if orient else _in_old_frame(cell, lower)
    out.set_cell(new_cell)
    out.set_scaled_positions(fractional % 1.0)
    after = _geometry(out.cell)
    report = CellReport(
        operation="Unskew" + (" and orient" if orient else ""),
        lengths_before=before[0], angles_before=before[1], volume_before=before[2],
        lengths_after=after[0], angles_after=after[1], volume_after=after[2],
        tilt_before=tilt_was, tilt_after=tilt_factor(out.cell),
    )  # fmt: skip
    return out, report


def _in_old_frame(original: np.ndarray, lower: np.ndarray) -> np.ndarray:
    """``lower`` written back in the Cartesian frame ``original`` was given in."""
    rotation = np.linalg.lstsq(_lower_triangular(original), original, rcond=None)[0]
    return lower @ rotation


def rebox(atoms, padding: float = 10.0, cubic: bool = False):
    """Put a box around a finite structure, or every atom back inside a periodic one."""
    out = atoms.copy()
    cell = np.asarray(out.cell, float)
    before = _geometry(cell)
    periodic = np.linalg.matrix_rank(cell) == 3
    if periodic:
        out.wrap()
        operation = "Wrap into the cell"
    else:
        if padding < 0:
            raise CellError("the margin cannot be negative")
        if not len(out):
            raise CellError("there are no atoms to put a box around")
        positions = out.get_positions()
        span = positions.max(axis=0) - positions.min(axis=0)
        side = span + 2.0 * float(padding)
        if cubic:
            side = np.full(3, float(side.max()))
        out.set_cell(np.diag(side))
        out.set_pbc(True)
        out.center()
        operation = f"Box with a {padding:g} Å margin"
    after = _geometry(out.cell)
    report = CellReport(
        operation=operation,
        lengths_before=before[0], angles_before=before[1], volume_before=before[2],
        lengths_after=after[0], angles_after=after[1], volume_after=after[2],
        tilt_before=tilt_factor(cell) if periodic else 0.0,
        tilt_after=tilt_factor(out.cell),
    )  # fmt: skip
    return out, report


def lattice_transformation(before, after) -> np.ndarray:
    """The matrix taking the vectors ``before`` to ``after``.

    For a lattice-preserving operation this is an integer matrix of determinant ±1;
    the validation case checks that for every operation here.
    """
    before = np.asarray(before, float)
    after = np.asarray(after, float)
    return np.linalg.solve(before.T, after.T).T
