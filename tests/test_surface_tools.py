"""R23 near-surface alloys, R24 cleavage and adhesion, R33 stacking faults."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.calculators.emt import EMT

from lumacryst.builders import cleave as cl
from lumacryst.builders import near_surface as ns
from lumacryst.builders import stacking_fault as sf


def _energy(atoms) -> float:
    atoms = atoms.copy()
    atoms.calc = EMT()
    return float(atoms.get_potential_energy())


# ======================================================================== R23
def test_a_near_surface_alloy_keeps_the_skin_and_fills_the_layer_below():
    slab = fcc111("Pt", (3, 3, 6), vacuum=8.0)
    top, _bottom = ns.substrate_layers(slab)
    assert top.max() == 6 and set(np.bincount(top)[1:]) == {9}
    out, report = ns.near_surface_alloy(slab, "Cu", layers=(2,))
    symbols = np.array(out.get_chemical_symbols())
    assert set(symbols[top == 1]) == {"Pt"}  # the skin is untouched
    assert set(symbols[top == 2]) == {"Cu"}
    assert report.host == "Pt" and report.replaced == {"2": 9}
    half, report = ns.near_surface_alloy(slab, "Ni", layers=(2, 3), fraction=0.5, side="both",
                                         seed=1)  # fmt: skip
    symbols = np.array(half.get_chemical_symbols())
    assert report.replaced == {"top 2": 4, "top 3": 4, "bottom 2": 4, "bottom 3": 4}
    assert (symbols == "Ni").sum() == 16 and set(symbols[top == 1]) == {"Pt"}
    same, _ = ns.near_surface_alloy(slab, "Ni", layers=(2, 3), fraction=0.5, side="both", seed=1)
    assert same.get_chemical_symbols() == half.get_chemical_symbols()  # the seed decides


def test_near_surface_alloy_refusals_and_notes():
    slab = fcc111("Pt", (2, 2, 4), vacuum=8.0)
    with pytest.raises(ns.NearSurfaceError, match="not an element"):
        ns.near_surface_alloy(slab, "Qq")
    with pytest.raises(ns.NearSurfaceError, match="layer 7 is not there"):
        ns.near_surface_alloy(slab, "Cu", layers=(7,))
    with pytest.raises(ns.NearSurfaceError, match="are Pt already"):
        ns.near_surface_alloy(slab, "Pt", layers=(2,))
    _out, report = ns.near_surface_alloy(slab, "Cu", layers=(1,))
    assert "surface alloy, not a near-surface one" in report.summary()


# ======================================================================== R24
def test_cleaving_a_crystal_costs_twice_its_surface_energy():
    cell = sf.fault_cell(bulk("Cu", "fcc", 3.61), (1, 1, 1), 12)
    planes = cl.cleavage_planes(cell)
    assert len(planes) == 11  # between every pair of the 12 layers
    opened, report = cl.cleave(cell, planes[5], 15.0)
    assert report.above == report.below == 6 and len(opened) == len(cell)
    assert opened.cell[2][2] == pytest.approx(cell.cell[2][2] + 15.0)
    w = cl.work_of_separation(_energy(cell), _energy(opened), report.area)
    # the same EMT numbers through a slab: gamma = (E_slab - N e_bulk) / 2A
    slab = fcc111("Cu", (1, 1, 12), a=3.61, vacuum=10.0, periodic=True)
    e_bulk = _energy(bulk("Cu", "fcc", 3.61))
    gamma = (_energy(slab) - len(slab) * e_bulk) / (2 * report.area) * cl.EV_A2_TO_J_M2
    assert w == pytest.approx(2 * gamma, rel=1e-6)


def test_the_binding_energy_curve_returns_the_work_it_was_made_with():
    area, work, length = 6.0, 1.2, 0.55
    d = np.linspace(0, 6, 13)
    e = -40 - (work / cl.EV_A2_TO_J_M2) * area * (1 + d / length) * np.exp(-d / length)
    fit = cl.binding_curve(d, e, area)
    assert fit.work == pytest.approx(work, rel=1e-6) and fit.length == pytest.approx(length)
    with pytest.raises(cl.CleaveError, match="at least four"):
        cl.binding_curve(d[:3], e[:3], area)


def test_griffith_toughness():
    # K = sqrt(E' G): E = 200 GPa, nu = 0.3, G = 2 J/m2
    expected = np.sqrt(200e9 / (1 - 0.09) * 2.0) / 1e6
    assert cl.toughness(2.0, 200.0, 0.3) == pytest.approx(expected)
    assert cl.toughness(2.0, 200.0, 0.3, plane_strain=False) == pytest.approx(
        np.sqrt(200e9 * 2.0) / 1e6
    )


def test_a_cut_through_a_layer_is_pointed_out():
    cell = sf.fault_cell(bulk("Cu", "fcc", 3.61), (1, 1, 1), 6)
    layer = float(cl.heights(cell)[0])
    _out, report = cl.cleave(cell, layer + 0.05 if layer > 0.1 else 0.05, 5.0)
    assert "goes through a layer" in report.summary()
    with pytest.raises(cl.CleaveError, match="inside the cell"):
        cl.cleave(cell, -1.0, 5.0)


# ======================================================================== R33
def test_the_fault_cell_is_a_whole_stacking_period_with_c_normal_to_the_plane():
    cell = sf.fault_cell(bulk("Cu", "fcc", 3.61), (1, 1, 1), 10)
    assert len(cell) == 12  # rounded up to whole ABC repeats
    assert np.allclose(cell.cell[2][:2], 0) and np.allclose(cell.cell[:2, 2], 0)
    # with no displacement the energy per atom is the bulk's
    assert _energy(cell) / len(cell) == pytest.approx(_energy(bulk("Cu", "fcc", 3.61)), abs=1e-9)


def test_the_gamma_line_of_fcc_111_has_the_intrinsic_fault_where_it_should():
    from lumacryst.analysis.ptm import classify

    cell = sf.fault_cell(bulk("Cu", "fcc", 3.61), (1, 1, 1), 12)
    a, b = cell.cell[0], cell.cell[1]
    area = float(np.linalg.norm(np.cross(a, b)))
    for direction in (a + b, -(a + b)):  # the same reading either way
        points = sf.line(direction, cell.cell, 13)
        assert np.allclose(np.abs(points[-1]), (1, 1))  # one lattice translation
        energies = [_energy(sf.faulted(cell, u, v)) for u, v in points]
        line = sf.gamma_surface(points, energies, area)
        assert line.gamma[0] == pytest.approx(0) and line.gamma[-1] == pytest.approx(0, abs=1e-6)
        assert 0 < line.unstable() < line.gamma.max()  # the barrier, not the on-top peak
        assert abs(line.intrinsic()) < 0.05
    # at the stable fault, two {111} layers sit in hcp stacking
    k = int(np.argmin(np.abs(line.gamma - line.intrinsic())))
    faulted = sf.faulted(cell, *points[k])
    found = classify(faulted, orientations=False)
    labels = np.asarray(found.labels)[found.codes]
    assert int((labels == "hcp").sum()) == 2 and int((labels == "fcc").sum()) == len(cell) - 2


def test_fault_inputs_and_reading_them_back(tmp_path):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write

    cell = sf.fault_cell(bulk("Al", "fcc", 4.05), (1, 1, 1), 6)
    points = sf.grid((2, 2))
    made = sf.write_inputs(cell, points, tmp_path)
    assert len(made.names) == 4 and (tmp_path / "displacements.csv").is_file()
    for (u, v), name in zip(points, made.names, strict=True):
        atoms = read(tmp_path / name / "POSCAR")
        assert np.allclose(atoms.cell[2], cell.cell[2] + u * cell.cell[0] + v * cell.cell[1])
        atoms.calc = SinglePointCalculator(atoms, energy=-20.0 + u + 2 * v)
        write(tmp_path / f"{name}.extxyz", atoms)  # a finished run
    surface, notes = sf.from_runs(tmp_path)
    assert notes == [] and len(surface.gamma) == 4
    assert surface.gamma.max() == pytest.approx(1.5 / made.area * cl.EV_A2_TO_J_M2)
