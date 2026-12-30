"""The grain-boundary search (R49a) and EAM files as calculators (I08). Energies against
published ones are in ``validation/boundary_search.py``."""

from __future__ import annotations

import time

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT

from lumacryst.analysis import boundary_search as bs
from lumacryst.analysis import calculators as C
from lumacryst.builders.boundaries import BoundaryError, grain_boundary
from lumacryst.core.cancel import Cancelled
from lumacryst.core.data import Structure


def _open(sigma=5, axis=(0, 0, 1), plane=(2, 1, 0), symbol="Cu"):
    atoms, _ = grain_boundary(
        Structure.from_ase(bulk(symbol, cubic=True)), axis=axis, sigma=sigma, plane=plane
    )
    return atoms.to_ase() if hasattr(atoms, "to_ase") else atoms


def _write_eam(path, symbol="Cu"):
    """A small made-up setfl file: a pair repulsion and a square-root embedding."""
    n, dr, drho, cut = 500, 0.012, 0.02, 5.9
    r = np.arange(n) * dr
    rho = np.arange(n) * drho
    smooth = np.where(r < cut, (1 - (r / cut) ** 2) ** 3, 0.0)
    density = np.exp(-1.2 * (r - 2.5)) * smooth * 0.08
    phi = 0.6 * np.exp(-4.0 * (r - 2.5)) * smooth
    embedding = -2.4 * np.sqrt(rho)
    blocks = [embedding, density, r * phi]
    text = ["made up", "for a test", "", f"1 {symbol}", f"{n} {drho} {n} {dr} {cut}",
            "29 63.546 3.61 fcc"]  # fmt: skip
    for block in blocks:
        text += [" ".join(f"{v:.12e}" for v in block[k : k + 5]) for k in range(0, n, 5)]
    path.write_text("\n".join(text) + "\n")
    return path


def test_reading_the_two_grains():
    plan = bs.read_grains(_open())
    assert plan.symbol == "Cu" and plan.area == pytest.approx(3.61**2 * np.sqrt(5), rel=1e-3)
    assert plan.per_plane == 2 and plan.spacing == pytest.approx(3.61 / np.sqrt(5) / 2, rel=1e-3)
    for basis in plan.lattices:  # fcc: a quarter of the cube, neighbours at a/√2
        assert abs(np.linalg.det(basis)) == pytest.approx(3.61**3 / 4, rel=1e-3)
    twin = bs.read_grains(_open(3, (1, 1, 1), (1, 1, 1)))  # nothing disordered to find it by
    assert twin.per_plane == 4
    with pytest.raises(BoundaryError, match="one orientation"):
        bs.read_grains(bulk("Cu", cubic=True) * (2, 2, 10))
    alloy = _open()
    alloy.numbers[3] = 28
    with pytest.raises(BoundaryError, match="one element"):
        bs.read_grains(alloy)


def test_a_candidate_holds_the_boundary_twice():
    plan = bs.read_grains(_open())
    atoms, density = bs.candidate(plan, (0.25, 0.4), 0.0)
    assert 0 <= density < 1 and len(atoms) % 2 == 0
    assert np.allclose(atoms.cell.array[:2], plan.sides)
    # as dense as the crystal, less what the boundary takes
    assert 0.9 < len(atoms) * 3.61**3 / 4 / atoms.get_volume() < 1.02
    from lumacryst.core.neighbors import closest_distance

    assert closest_distance(atoms) >= bs.MERGE[2] * plan.nearest - 1e-6


def test_the_search_finds_a_lower_boundary_and_can_stop():
    plan = bs.read_grains(_open(), spacing=2.5, thickness=7.0)
    seen = []
    result = bs.search(plan, "emt", keep=3, rough_steps=10, steps=60, fmax=0.05,
                       progress=lambda d, t, text: seen.append((d, t, text)))  # fmt: skip
    energies = [f.energy for f in result.found]
    assert energies == sorted(energies) and result.first >= result.best.energy
    assert 0.3 < result.best.energy < 2.0 and seen[-1][1] >= result.tried
    opened = result.structure(0)  # the size of the crystal that was open
    assert np.allclose(np.linalg.norm(opened.cell.array[:2], axis=1),
                       np.linalg.norm(plan.sides, axis=1))  # fmt: skip
    assert result.table().count("\n") == len(result.found) + 1

    def stop(done, total, text):
        if done >= 4:
            raise Cancelled()

    early = bs.search(plan, "emt", keep=3, rough_steps=5, progress=stop)
    assert early.stopped and early.tried == 4 and early.found


def test_an_eam_file_is_a_calculator(tmp_path):
    from ase.calculators.eam import EAM

    path = _write_eam(tmp_path / "test.eam.alloy")
    atoms = bulk("Cu", cubic=True) * (2, 2, 2)
    atoms.rattle(0.1, seed=1)
    key = C.model_key(path)
    ours, ases = atoms.copy(), atoms.copy()
    ours.calc = C.make(key, Structure.from_ase(atoms))
    ases.calc = EAM(potential=str(path))
    assert ours.get_potential_energy() == pytest.approx(ases.get_potential_energy(), abs=1e-9)
    assert np.allclose(ours.get_forces(), ases.get_forces(), atol=1e-9)
    assert np.allclose(ours.get_stress(), ases.get_stress(), atol=1e-9)
    assert ours.get_potential_energies().sum() == pytest.approx(ours.get_potential_energy())
    assert C.installed(key) and "EAM test.eam.alloy" in C.caveat(key)
    with pytest.raises(C.CalculatorError, match="has no Ni"):
        C.make(key, Structure.from_ase(bulk("Ni")))
    bad = tmp_path / "bad.eam.alloy"
    bad.write_text("not a potential")
    with pytest.raises(C.CalculatorError, match="could not be read"):
        C.make(C.model_key(bad))
    path.unlink()
    with pytest.raises(C.CalculatorError, match="not there"):
        C.make(key)


def test_pairs_within_equals_ases_neighbour_list():
    from lumacryst.core.neighbors import neighbor_list, pairs_within

    atoms = bulk("Cu", cubic=True) * (1, 2, 2)
    atoms.rattle(0.1, seed=3)
    skew = np.array([[0, 0, 0], [0.7, 0, 0], [0.3, -0.4, 0]])
    atoms.set_cell(atoms.cell.array + skew, scale_atoms=True)
    for pbc in (True, (True, False, True), False):
        atoms.pbc = pbc
        i, j, d, vector = pairs_within(atoms, 5.0)
        a, b, r, v = neighbor_list("ijdD", atoms, 5.0)
        ours = sorted(zip(i, j, np.round(d, 8), *np.round(vector, 6).T + 0.0, strict=True))
        ases = sorted(zip(a, b, np.round(r, 8), *np.round(v, 6).T + 0.0, strict=True))
        assert np.allclose(ours, ases)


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


def test_the_window_searches_in_the_background(window, tmp_path):
    from PySide6.QtWidgets import QApplication

    window.show_atoms(_open(), "boundary")
    search = window.show_boundary_search()
    search.spacing.setValue(3.0)
    search.thickness.setValue(6.0)
    search.keep.setValue(1)
    search.calculator.setCurrentIndex(search.calculator.findData("emt"))
    search.compute()
    assert search.job is not None and not search.run.isEnabled()
    end = time.monotonic() + 120
    while search.job is not None and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    assert search.result is not None, search.summary.toPlainText()
    assert search.table.rowCount() == len(search.result.found) and search.run.isEnabled()
    assert "J/m²" in search.summary.toPlainText()
    paths = search.write(tmp_path / "out")
    assert len(paths) == len(search.result.found) and (tmp_path / "out/boundaries.csv").is_file()
    atoms = search.open_selected()
    assert len(window.data.structure) == len(atoms)

    window.show_atoms(bulk("Cu", cubic=True) * (2, 2, 8), "no boundary")
    search.set_data(window.data)
    search.compute()
    assert search.job is None and "no grain boundary" in search.summary.toPlainText()


def test_a_perfect_crystal_costs_nothing():
    plan = bs.read_grains(_open())
    plan.lattices = (plan.lattices[0],) * 2
    atoms, _ = bs.candidate(plan, (0.0, 0.0), 0.0)
    atoms.calc = EMT()
    alone = bulk("Cu") * (3, 3, 3)
    alone.calc = EMT()
    each = alone.get_potential_energy() / 27
    assert atoms.get_potential_energy() == pytest.approx(len(atoms) * each, abs=1e-6)
