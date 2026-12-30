"""The small repeating cell of a large crystal, fast.

spglib finds the pure translations of a cell by trying every atom on every other, so a
symmetry search on a cell of 20,000 atoms takes 20 seconds and four times that for twice
the atoms, holding the interpreter lock the whole time. For a supercell all of that is
spent finding the unit cell again. :func:`reduced` finds it with a k-d tree: a translation
that maps a few atoms onto atoms of their kind is a candidate, and the three shortest that
map *every* atom become the cell. What is left for spglib is a handful of atoms. A
polycrystal, or a crystal with a defect, has no such translation and is known not to.
"""

from __future__ import annotations

import numpy as np

#: Below this many atoms spglib alone is quick, and is asked directly.
SMALL = 400
#: A symmetry search on more atoms than this holds up the window for seconds.
SYMMETRY_LIMIT = 2000
#: Atoms every candidate is tried on before the whole crystal is.
SAMPLE = 6
#: Candidates that may fail on the whole crystal before it is taken to have no repeat (with
#: one atom missing every translation of the crystal nearly fits, thousands of them).
FAILURES = 40


def reduced(atoms, tol: float = 1e-3):
    """``atoms`` as a cell with fewer of them that repeats to the same crystal, in the same
    orientation; ``atoms`` itself when it is small already, not periodic along all three
    directions, or has no translation inside its cell (within ``tol`` Å)."""
    from ase import Atoms
    from scipy.spatial import cKDTree

    n = len(atoms)
    cell = np.asarray(atoms.cell.array, float)
    if n <= SMALL or abs(np.linalg.det(cell)) < 1e-9 or not all(atoms.pbc):
        return atoms
    numbers = np.asarray(atoms.numbers)
    frac = np.linalg.solve(cell.T, atoms.positions.T).T % 1.0
    frac[frac >= 1.0] = 0.0
    kinds, counts = np.unique(numbers, return_counts=True)
    kind = kinds[np.argmin(counts)]
    if np.gcd.reduce(counts) == 1:  # n copies of a cell have n times every element
        return atoms
    tree = cKDTree(frac, boxsize=1.0)
    reach = tol * np.linalg.norm(np.linalg.inv(cell), axis=0).max()  # in fractions

    def lands(points, wanted):
        """Whether each point is on an atom of the kind wanted."""
        distance, at = tree.query(points % 1.0 % 1.0)
        return (distance <= reach * 1.8) & (numbers[at] == wanted)

    same = np.flatnonzero(numbers == kind)
    steps = frac[same] - frac[same[0]]
    steps -= np.round(steps)
    tried = np.linspace(0, n - 1, SAMPLE).astype(int)
    for i in tried:
        steps = steps[lands(frac[i] + steps, numbers[i])]
        if len(steps) <= 1:
            return atoms
    vectors = np.concatenate([steps[np.abs(steps).max(axis=1) > 1e-9], np.eye(3)]) @ cell
    vectors = vectors[np.argsort(np.linalg.norm(vectors, axis=1), kind="stable")]
    inverse = np.linalg.inv(cell)
    basis: list[np.ndarray] = []
    failed = 0
    for v in vectors:
        trial = [*basis, v]
        flat = np.linalg.svd(np.array(trial) / np.linalg.norm(v), compute_uv=False)[-1] < 1e-3
        if flat:
            continue
        if not lands(frac + v @ inverse, numbers).all():
            failed += 1
            if failed > FAILURES:
                return atoms
            continue
        basis = trial
        if len(basis) == 3:
            break
    if len(basis) < 3:
        return atoms
    small = np.array(basis)
    if np.linalg.det(small) < 0:
        small = -small
    expected = round(n * abs(np.linalg.det(small) / np.linalg.det(cell)))
    if not 0 < expected < n:
        return atoms
    to_small = np.linalg.inv(small)
    inside = (atoms.positions - atoms.positions[0]) @ to_small
    left = np.arange(n)
    keep = []
    while len(left) and len(keep) <= expected:
        keep.append(left[0])
        away = inside[left] - inside[left[0]]
        away = (away - np.round(away)) @ small
        left = left[np.einsum("ij,ij->i", away, away) > (4 * tol) ** 2]
    if len(keep) != expected:
        return atoms
    return Atoms(numbers=numbers[keep], positions=atoms.positions[keep], cell=small, pbc=True)


def for_symmetry(atoms, tol: float = 1e-3):
    """:func:`reduced`, or None when what is left is still too much for spglib: no perfect
    crystal has thousands of atoms in its smallest cell."""
    small = reduced(atoms, tol)
    return small if len(small) <= SYMMETRY_LIMIT else None
