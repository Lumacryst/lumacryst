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
