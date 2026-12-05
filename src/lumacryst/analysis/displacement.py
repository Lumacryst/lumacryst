"""Displacement of every atom from a reference (M04).

What moved, and by how much, between a reference structure and the one on screen: a
relaxation against its starting point, a frame of an MD run against the first frame,
a defect cell against the perfect one. Each displacement is the shortest vector
between the two positions, so an atom that crossed the cell boundary shows the step
it really took rather than the width of the cell.

The vectors feed the arrow layer (:mod:`lumacryst.visual.vectors`), and the summary
is what a user reads out loud: the largest move, which atom made it, and the root
mean square over everything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Structure


class DisplacementError(Exception):
    """The two structures cannot be compared atom by atom."""


@dataclass(frozen=True)
class Displacements:
    """Per-atom displacement from a reference, in Å."""

    vectors: np.ndarray  # (N, 3)
    #: True where the shortest vector crossed a periodic boundary.
    wrapped: np.ndarray  # (N,) bool
    reference: str = ""

    @property
    def sizes(self) -> np.ndarray:
        return np.linalg.norm(self.vectors, axis=1)

    @property
    def largest(self) -> tuple[int, float]:
        """(atom, distance) of the atom that moved most."""
        sizes = self.sizes
        if not len(sizes):
            return -1, 0.0
        k = int(np.argmax(sizes))
        return k, float(sizes[k])

    @property
    def rms(self) -> float:
        sizes = self.sizes
        return float(np.sqrt((sizes**2).mean())) if len(sizes) else 0.0

    def moved(self, threshold: float = 0.1) -> np.ndarray:
        """Indices of the atoms that moved further than ``threshold`` Å."""
        return np.flatnonzero(self.sizes > threshold)

    def text(self, structure: Structure | None = None, threshold: float = 0.1) -> str:
        """One line a user can read: how much moved, and what moved most."""
        if not len(self.vectors):
            return "No atoms to compare."
        k, biggest = self.largest
        name = ""
        if structure is not None and 0 <= k < len(structure):
            name = f" ({structure.to_ase().get_chemical_symbols()[k]}{k + 1})"
        moved = len(self.moved(threshold))
        where = f" from {self.reference}" if self.reference else ""
        return (f"{moved} of {len(self.vectors)} atoms moved more than {threshold:g} Å{where}; "
                f"largest {biggest:.3f} Å{name}, RMS {self.rms:.3f} Å")  # fmt: skip


def displacements(current: Structure, reference: Structure, minimum_image: bool = True,
                  label: str = "") -> Displacements:  # fmt: skip
    """Where every atom of ``current`` sits relative to ``reference``.

    The two must hold the same elements in the same order — the atom a file calls
    number 7 has to be the same atom in both — which is what a trajectory, a
    relaxation and a pair of VASP runs all give.
    """
    if len(current) != len(reference):
        raise DisplacementError(
            f"{len(current)} atoms here against {len(reference)} in the reference: "
            "the two structures must hold the same atoms in the same order."
        )
    here, there = np.asarray(current.numbers), np.asarray(reference.numbers)
    if not np.array_equal(here, there):
        wrong = int(np.flatnonzero(here != there)[0])
        raise DisplacementError(
            f"the atoms are not in the same order (atom {wrong + 1} is "
            f"{current.to_ase().get_chemical_symbols()[wrong]} here and "
            f"{reference.to_ase().get_chemical_symbols()[wrong]} in the reference)."
        )
    delta = np.asarray(current.positions, float) - np.asarray(reference.positions, float)
    wrapped = np.zeros(len(delta), bool)
    if minimum_image and current.has_cell and any(current.pbc):
        delta, wrapped = _shortest(delta, np.asarray(current.cell, float), current.pbc)
    return Displacements(delta, wrapped, label)


def _shortest(delta: np.ndarray, cell: np.ndarray, pbc) -> tuple[np.ndarray, np.ndarray]:
    """The shortest equivalent of each vector under the periodic boundaries.

    Rounding the fractional coordinates is exact for the cells a simulation uses; a
    very skewed cell can need a neighbouring image as well, so the 27 nearest images
    are checked and the shortest kept.
    """
    inverse = np.linalg.pinv(cell)
    fractional = delta @ inverse
    shift = np.where(np.asarray(pbc, bool)[None, :], np.round(fractional), 0.0)
    best = (fractional - shift) @ cell
    moved = np.any(shift != 0, axis=1)
    steps = [-1.0, 0.0, 1.0]
    offsets = np.array([[i, j, k] for i in steps for j in steps for k in steps])
    offsets = offsets[np.any(np.asarray(pbc, bool)[None, :] | (offsets == 0), axis=1)]
    for offset in offsets:
        if not offset.any():
            continue
        if not np.all(np.asarray(pbc, bool) | (offset == 0)):
            continue
        trial = best + offset @ cell
        closer = np.linalg.norm(trial, axis=1) < np.linalg.norm(best, axis=1) - 1e-12
        if closer.any():
            best = np.where(closer[:, None], trial, best)
            moved |= closer
    return best, moved
