"""Bond detection from covalent radii (periodic-aware, vectorized)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase.data import covalent_radii
from ase.neighborlist import neighbor_list

from lumacryst.core.data import Bonds, Structure

#: Non-metals and metalloids. Bonds between two atoms outside this set are
#: treated as metal–metal bonds, which are hidden by default (they clutter slabs
#: and nanoparticles).
NON_METALS = frozenset(
    {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86}
)


@dataclass(frozen=True)
class BondRule:
    """Default bond criterion: ``d < factor * (r_cov_i + r_cov_j)``."""

    factor: float = 1.15
    min_distance: float = 0.4
    include_metal_metal: bool = False


def detect_bonds(structure: Structure, rule: BondRule | None = None) -> Bonds:
    rule = rule or BondRule()
    n = len(structure)
    if n < 2:
        return Bonds.empty()

    atoms = structure.to_ase()
    if not structure.has_cell:
        # neighbor_list needs a cell; a free-standing molecule gets a dummy one.
        atoms.pbc = False
    radii = covalent_radii[atoms.numbers] * rule.factor
    i, j, d, S = neighbor_list("ijdS", atoms, radii, self_interaction=False)

    # Each bond appears twice (i→j and j→i); keep one copy.
    keep = (i < j) | ((i == j) & _lexpos(S))
    keep &= d > rule.min_distance
    if not rule.include_metal_metal:
        nm = np.isin(atoms.numbers, list(NON_METALS))
        keep &= nm[i] | nm[j]
    pairs = np.stack([i[keep], j[keep]], axis=1).astype(np.int64)
    offsets = S[keep].astype(np.int64)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return Bonds(pairs[order], offsets[order])


def _lexpos(S: np.ndarray) -> np.ndarray:
    """True where the integer vector is lexicographically positive."""
    first = np.argmax(S != 0, axis=1)
    val = S[np.arange(len(S)), first]
    return val > 0
