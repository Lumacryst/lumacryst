"""Magnetic moments from a DFT run (L04): plain arrays, no pymatgen objects.

Site moments are what the code integrates inside a sphere around each atom (VASP:
RWIGS from the POTCAR), so they do not add up to the cell's total moment; the rest
sits between the spheres. Both are kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class MagneticMoments:
    """Final (and, when known, initial) moments of every atom, in μB.

    ``moments`` and ``initial`` are (N, 3): collinear runs keep their moments along z,
    so ``moments[:, 2]`` is the signed moment. ``orbital`` holds the s/p/d/f parts of
    the site moments in the same shape. ``total`` is the cell's moment (3,) from the
    code (not the sum of the site moments)."""

    moments: np.ndarray
    collinear: bool = True
    orbital: dict[str, np.ndarray] = field(default_factory=dict)
    total: np.ndarray | None = None
    initial: np.ndarray | None = None
    energy: float | None = None  # final total energy (eV), for later analyses
    source: str | None = None
    notes: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "moments", per_atom(self.moments))
        if self.initial is not None:
            object.__setattr__(self, "initial", per_atom(self.initial))
        if self.total is not None:
            t = np.asarray(self.total, float)
            object.__setattr__(self, "total", np.array([0, 0, float(t)]) if t.ndim == 0
                               else t.reshape(3).copy())  # fmt: skip
        object.__setattr__(self, "orbital", {k: per_atom(v) for k, v in self.orbital.items()})
        n = len(self.moments)
        if self.initial is not None and len(self.initial) != n:
            raise ValueError(f"{len(self.initial)} initial moments for {n} atoms")

    def __len__(self) -> int:
        return len(self.moments)

    @property
    def values(self) -> np.ndarray:
        """Signed moments (collinear) or their sizes (non-collinear), (N,)."""
        if self.collinear:
            return self.moments[:, 2].copy()
        return np.linalg.norm(self.moments, axis=1)

    @property
    def initial_values(self) -> np.ndarray | None:
        if self.initial is None:
            return None
        return self.initial[:, 2].copy() if self.collinear else np.linalg.norm(self.initial, axis=1)

    @property
    def total_value(self) -> float | None:
        if self.total is None:
            return None
        return float(self.total[2]) if self.collinear else float(np.linalg.norm(self.total))

    def take(self, indices) -> MagneticMoments:
        """The moments of a subset (or reordering) of the atoms."""
        idx = np.asarray(indices, int)
        return replace(
            self,
            moments=self.moments[idx],
            initial=None if self.initial is None else self.initial[idx],
            orbital={k: v[idx] for k, v in self.orbital.items()},
            total=None,  # no longer the computed cell
        )

    def tile(self, n: int) -> MagneticMoments:
        """Moments of ``n`` copies of the cell, atoms in ASE's ``repeat`` order."""
        idx = np.tile(np.arange(len(self)), n)
        out = self.take(idx)
        total = None if self.total is None else self.total * n
        return replace(out, total=total)


def per_atom(a) -> np.ndarray:
    """Per-atom moments as (N, 3): a 1D array holds signed collinear values (along z)."""
    a = np.asarray(a, float)
    if a.ndim == 1:
        out = np.zeros((len(a), 3))
        out[:, 2] = a
        return out
    return a.reshape(-1, 3).copy()
