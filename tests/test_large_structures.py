"""No tool holds up the window on a polycrystal of tens of thousands of atoms (30 Dec).

The magnet button (MAGMOM / +U) froze LumaCryst on the owner's polycrystal; timing every
tool on one found some twenty more. The costly ones were quadratic in the atoms."""

from __future__ import annotations

import time

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, make_supercell

from lumacryst.core.neighbors import closest_distance, neighbor_list, with_images
from lumacryst.core.unit_cell import SYMMETRY_LIMIT, for_symmetry, reduced


def _disordered(n: int, side: float) -> Atoms:
    """About ``n`` Fe atoms with no repeat: a bcc crystal, each atom moved a little."""
    k = round((n / 2) ** (1 / 3))
    atoms = bulk("Fe", a=side / k, cubic=True) * (k, k, k)
    atoms.rattle(0.05, seed=1)
    return atoms


@pytest.mark.parametrize(
    ("unit", "repeat", "left"),
    [
        (bulk("Cu", cubic=True), (15, 15, 15), 1),
        (bulk("Cu", cubic=True), (30, 30, 1), 1),
        (bulk("Ti"), (12, 12, 12), 2),
        (bulk("NaCl", "rocksalt", a=5.64, cubic=True), (6, 6, 6), 2),
    ],
)
def test_the_unit_cell_of_a_supercell(unit, repeat, left):
    import spglib

    big = unit * repeat
    big.positions += [0.37, -91.3, 5.0]  # atoms outside the box, none at the origin
    small = reduced(big)
    assert len(small) == left
    assert small.get_volume() / left == pytest.approx(big.get_volume() / len(big), rel=1e-9)

    def number(a):
        cell = (a.cell.array, a.get_scaled_positions(), a.numbers)
        return spglib.get_symmetry_dataset(cell, symprec=1e-3).number

    assert number(small) == number(unit)
    # the same crystal in the same place: every atom of the cell is an atom of the big one
    frac = small.positions @ np.linalg.inv(big.cell.array)
    ours = big.positions @ np.linalg.inv(big.cell.array)
    for f, z in zip(frac, small.numbers, strict=True):
        away = ours - f
        away -= np.round(away)
        k = np.argmin(np.linalg.norm(away, axis=1))
        assert np.linalg.norm(away[k] @ big.cell.array) < 1e-6 and big.numbers[k] == z


def test_a_skewed_supercell_and_what_has_no_smaller_cell():
    big = make_supercell(bulk("Si", cubic=True), [[7, 1, 0], [-2, 9, 1], [0, 3, 8]])
    assert len(reduced(big)) == 2
    crystal = bulk("Cu", cubic=True) * (12, 12, 12)
    vacancy = crystal.copy()
    del vacancy[100]
    one = crystal.copy()
    one.numbers[5] = 28
    rattled = crystal.copy()
    rattled.rattle(0.02, seed=3)
    for atoms in (vacancy, one, rattled):
        assert reduced(atoms) is atoms and for_symmetry(atoms) is None
    slab = crystal.copy()
    slab.pbc = (True, True, False)
    assert reduced(slab) is slab
    small = bulk("Cu", cubic=True) * (2, 2, 2)
    assert reduced(small) is small  # left to spglib


def test_the_closest_distance_equals_the_neighbour_list():
    rng = np.random.default_rng(4)
    cell = [[6.0, 0, 0], [2.5, 5.0, 0], [-1.0, 1.5, 7.0]]
    for pbc in ((True, True, True), (True, False, True), (False, False, False)):
        for n in (2, 9, 40):
            atoms = Atoms(f"H{n}", positions=rng.uniform(-9, 9, (n, 3)), cell=cell, pbc=pbc)
            d = neighbor_list("d", atoms, 6.0)
            assert closest_distance(atoms, 6.0) == pytest.approx(d.min() if len(d) else 0.0)
    assert len(with_images(Atoms("H", cell=[4, 4, 4], pbc=True), 4.0)) == 27


def test_a_filled_region_keeps_its_distance_across_the_boundaries():
    from lumacryst.builders.fill import fill_region

    host = bulk("Cu", cubic=True) * (3, 3, 3)
    host.center(vacuum=6.0, axis=2)
    host.pbc = True
    filled, report = fill_region(host, "H2O", 20, min_distance=1.9, seed=2)
    assert report.placed == 20
    new = np.arange(len(host), len(filled))
    d = filled.get_all_distances(mic=True)
    assert d[np.ix_(new, np.arange(len(host)))].min() >= 1.9


def test_orders_are_not_looked_for_in_a_polycrystal():
    from lumacryst.analysis.magnetic_order import ORDER_LIMIT, enumerate_orders
    from lumacryst.core.data import Structure

    assert enumerate_orders(Structure.from_ase(bulk("Fe", cubic=True)))
    t = time.perf_counter()
    assert enumerate_orders(Structure.from_ase(_disordered(20000, 60.0))) == []
    assert time.perf_counter() - t < 1.0
    assert ORDER_LIMIT < 1000


def test_tools_that_search_for_symmetry_say_their_limit():
    from lumacryst.commands.catalog import standard_commands
    from lumacryst.commands.context import Context

    small = Context(kind="bulk", n_atoms=100, has_cell=True, periodic_dims=3)
    large = Context(kind="bulk", n_atoms=SYMMETRY_LIMIT * 10, has_cell=True, periodic_dims=3)
    commands = {c.id: c for c in standard_commands()}
    for cid in ("analyze.symmetry", "analyze.symmetrize", "analyze.setting", "surface.cleave",
                "analyze.symmetry_elements", "analyze.xrd", "analyze.saed", "build.defect",
                "analyze.bond_valence", "build.grain_boundary", "elec.bz", "elec.unfold",
                "build.interstitial", "build.primitive"):  # fmt: skip
        command = commands[cid]
        command.handler = lambda: None
        assert command.availability(small) == (True, "")
        offered, why = command.availability(large)
        assert not offered and "atoms" in why


@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def test_the_magnet_button_on_a_polycrystal(window):
    window.show_atoms(bulk("Fe", cubic=True), "iron")
    vasp = window.show_vasp_inputs("magnetism")
    offered = vasp.order.count()
    symmetry = window.show_symmetry()
    assert offered > 1 and symmetry.isVisible()
    window.show_atoms(_disordered(12000, 50.0), "polycrystal")  # the open windows follow
    assert not symmetry.isVisible()
    assert vasp.order.count() == 1 and "500 atoms" in vasp.order.toolTip()
    t = time.perf_counter()
    window.show_vasp_inputs("magnetism")
    window.show_qe_inputs()
    assert time.perf_counter() - t < 20  # about 1 s here; it was minutes
    window.show_atoms(bulk("Fe", cubic=True), "iron again")
    assert vasp.order.count() == offered and "500 atoms" not in vasp.order.toolTip()
