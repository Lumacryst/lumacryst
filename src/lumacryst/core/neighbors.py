"""ASE's neighbour search, safe for atoms outside a non-periodic box.

ASE sorts atoms into bins over the cell. Along a direction that is not periodic, an
atom outside the cell is clipped into the first or last bin, so a cluster centred on
a corner of its box (as many cluster and nanoparticle files are) puts hundreds of
atoms into a handful of bins, and the search, quadratic in the atoms per bin, takes
minutes and gigabytes for a few hundred atoms.

Along a non-periodic direction nothing repeats, so the length of that cell vector and
where the atoms sit along it change no neighbour, distance or shift. :func:`enclosed`
stretches each such vector to span the atoms and moves them inside; the periodic
vectors are untouched, so neighbours, distance vectors and the shifts ``S`` come out
exactly as for the original atoms. Use :func:`neighbor_list` in place of ASE's.
"""

from __future__ import annotations

import numpy as np

#: Fraction of the stretched vector left empty at each end.
PAD = 1.0e-3


def enclosed(atoms):
    """``atoms``, or a copy in which every non-periodic cell vector spans the atoms."""
    pbc = np.asarray(atoms.pbc, bool)
    cell = atoms.cell.array
    if pbc.all() or len(atoms) == 0 or atoms.cell.rank < 3:
        return atoms  # ASE sizes a missing cell vector from the atoms itself
    frac = np.linalg.solve(cell.T, atoms.positions.T).T
    lo, hi = frac.min(axis=0), frac.max(axis=0)
    outside = ~pbc & ((lo < 0.0) | (hi > 1.0))
    if not outside.any():
        return atoms
    new_cell = cell.copy()
    shift = np.zeros(3)
    for i in np.flatnonzero(outside):
        span = max(hi[i] - lo[i], 0.0) + 2 * PAD
        shift -= (lo[i] - PAD) * cell[i]
        new_cell[i] = cell[i] * span
    copy = atoms.copy()
    copy.constraints = []
    copy.set_cell(new_cell, scale_atoms=False)
    copy.positions = atoms.positions + shift
    return copy


def neighbor_list(quantities, a, cutoff, self_interaction=False, max_nbins=1e6):
    """:func:`ase.neighborlist.neighbor_list` on :func:`enclosed` atoms."""
    from ase.neighborlist import neighbor_list as ase_neighbor_list

    return ase_neighbor_list(quantities, enclosed(a), cutoff,
                             self_interaction=self_interaction, max_nbins=max_nbins)  # fmt: skip


def with_images(atoms, reach: float, index: bool = False):
    """Positions of the atoms wrapped into their cell, followed by every periodic image
    within ``reach`` Å of it: for a k-d tree, which knows no skewed cell. With ``index``
    also which atom each one is."""
    cell = atoms.cell.array
    pbc = np.asarray(atoms.pbc, bool)
    if not pbc.any() or atoms.cell.rank < 3:
        plain = np.array(atoms.positions, float)
        return (plain, np.arange(len(plain))) if index else plain
    inverse = np.linalg.inv(cell)
    frac = atoms.positions @ inverse
    frac[:, pbc] %= 1.0
    which = np.arange(len(frac))
    margin = np.where(pbc, reach * np.linalg.norm(inverse, axis=0), 0.0)
    for axis in np.flatnonzero(pbc):
        n = int(np.ceil(margin[axis]))
        copies, own = [frac], [which]
        for k in [*range(-n, 0), *range(1, n + 1)]:
            moved = frac[:, axis] + k
            near = (moved >= -margin[axis]) & (moved <= 1.0 + margin[axis])
            image = frac[near].copy()
            image[:, axis] += k
            copies.append(image)
            own.append(which[near])
        frac, which = np.concatenate(copies), np.concatenate(own)
    return (frac @ cell, which) if index else frac @ cell


def pairs_within(atoms, cutoff: float):
    """(i, j, distance, vector) of every pair up to ``cutoff``, both ways round and through
    the boundaries, as ASE's neighbour list gives them (in another order); several times
    quicker for the few hundred atoms a relaxation meets again at every step."""
    from scipy.spatial import cKDTree

    points, which = with_images(atoms, cutoff, index=True)
    n = len(atoms)
    near = cKDTree(points[:n]).sparse_distance_matrix(
        cKDTree(points), cutoff, output_type="coo_matrix"
    )
    i, image, d = near.row, near.col, near.data
    keep = image != i  # an atom and itself; its images are kept
    i, image, d = i[keep], image[keep], d[keep]
    return i, which[image], d, points[image] - points[i]


def closest_distance(atoms, longest: float = 6.0) -> float:
    """The shortest distance between two atoms, periodic images included; 0 if none is
    within ``longest`` Å. One neighbour is looked up for each atom, so a hundred thousand
    atoms, or many piled into a small space, are quick."""
    from scipy.spatial import cKDTree

    if len(atoms) < 2:
        return 0.0
    points = with_images(atoms, longest)
    found = cKDTree(points).query(points[: len(atoms)], k=2, distance_upper_bound=longest)[0]
    nearest = float(found[:, 1].min())
    return nearest if np.isfinite(nearest) else 0.0
