"""The neighbour search with atoms outside a non-periodic box (a cluster centred on a
corner of its box made ASE's search take minutes and gigabytes)."""

import re
import time
from pathlib import Path

import numpy as np
from ase.build import bulk, fcc111
from ase.cluster import Octahedron
from ase.neighborlist import natural_cutoffs
from ase.neighborlist import neighbor_list as ase_neighbor_list

from lumacryst.core.neighbors import enclosed, neighbor_list

SRC = Path(__file__).resolve().parents[1] / "src" / "lumacryst"


def _pairs(i, j, extra):
    return sorted(zip(i.tolist(), j.tolist(), np.round(extra, 8).tolist(), strict=True))


def test_a_cluster_on_the_corner_of_its_box():
    cluster = Octahedron("Al", 11, cutoff=3)  # 405 atoms
    cluster.center()
    cluster.positions -= cluster.positions.mean(axis=0)  # half of it outside the box
    cluster.set_cell([40.0, 40.0, 40.0])
    cluster.pbc = False
    cut = natural_cutoffs(cluster, mult=1.2)
    start = time.perf_counter()
    i, j, d = neighbor_list("ijd", cluster, cut)
    assert time.perf_counter() - start < 2.0
    inside = cluster.copy()
    inside.positions += 20.0
    i0, j0, d0 = ase_neighbor_list("ijd", inside, cut)
    assert _pairs(i, j, d) == _pairs(i0, j0, d0) and len(i) > 3000
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import Structure

    assert detect_bonds(Structure.from_ase(cluster)) is not None


def test_a_slab_below_its_box_keeps_its_periodic_neighbours():
    slab = fcc111("Cu", (3, 3, 4), vacuum=5.0)
    slab.positions[:, 2] -= 12.0  # most of the slab below z = 0
    cut = natural_cutoffs(slab)
    i, j, dvec, shift = neighbor_list("ijDS", slab, cut)
    moved = slab.copy()
    moved.positions[:, 2] += 12.0
    i0, j0, d0, s0 = ase_neighbor_list("ijDS", moved, cut)
    ours = sorted(zip(i, j, map(tuple, shift), map(tuple, np.round(dvec, 8)), strict=True))
    theirs = sorted(zip(i0, j0, map(tuple, s0), map(tuple, np.round(d0, 8)), strict=True))
    assert ours == theirs and np.any(shift[:, :2])
    assert not np.any(shift[:, 2])
    stretched = enclosed(slab)
    assert np.allclose(stretched.cell[:2], slab.cell[:2])
    frac = stretched.get_scaled_positions(wrap=False)[:, 2]
    assert frac.min() > 0 and frac.max() < 1


def test_nothing_changes_when_nothing_is_outside():
    crystal = bulk("Cu", cubic=True)
    assert enclosed(crystal) is crystal
    slab = fcc111("Cu", (2, 2, 3), vacuum=5.0)
    assert enclosed(slab) is slab


def test_no_module_calls_ases_search_directly():
    pattern = re.compile(r"^\s*from ase\.neighborlist import .*\bneighbor_list\b", re.M)
    offenders = [
        p.relative_to(SRC).as_posix()
        for p in SRC.rglob("*.py")
        if p.name != "neighbors.py" and pattern.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []
