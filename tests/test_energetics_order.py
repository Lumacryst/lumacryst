"""Surface energetics (D19, D20, D21) and local order (N11, N12, N13)."""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.io import write

from lumacryst.analysis import local_order as lo
from lumacryst.analysis import surface_energetics as se


# ------------------------------------------------------------------ surfaces, headless
def test_surface_energy_routes_and_refusals():
    units, energies = se.parse_slabs("# n E\n5 -18.0\n7 -25.4  # thick\n\n9 -32.8\n")
    assert list(units) == [5, 7, 9] and energies[1] == -25.4
    fitted = se.surface_energy(units, energies, 6.0)
    assert fitted.direct is None and fitted.bulk_fitted == pytest.approx(-3.7)
    assert fitted.best == pytest.approx(0.5 / 12) and "Line through the 3 slabs" in fitted.summary()
    one = se.surface_energy([5], [-18.0], 6.0, -3.7)
    assert one.fitted is None and one.best == pytest.approx(0.5 / 12)
    assert any("One thickness" in n for n in one.notes)
    assert any("negative" in n.lower() for n in se.surface_energy([5], [-19.0], 6.0, -3.7).notes)
    for bad in (([5], [-18.0], 6.0, None), ([5, 7], [-18.0], 6.0, -3.7), ([5], [-18.0], 0.0, -3.7),
                ([-5], [-18.0], 6.0, -3.7)):  # fmt: skip
        with pytest.raises(se.EnergeticsError):
            se.surface_energy(*bad)
    for text in ("", "5", "five -18"):
        with pytest.raises(se.EnergeticsError):
            se.parse_slabs(text)
    cell = np.array([[3.0, 0, 0], [1.5, 2.6, 0], [0, 0, 20.0]])
    assert se.face_area(cell) == pytest.approx(7.8) and se.face_area(cell, 0) == pytest.approx(
        20 * np.hypot(1.5, 2.6)
    )


def test_adsorption_rows_labels_and_refusals():
    rows = se.parse_adsorption("p(2x2) O  1  -106.5\nc(2x2) O 2 -112.7\n")
    assert rows[0] == ("p(2x2) O", 1.0, -106.5) and rows[1][0] == "c(2x2) O"
    r = se.adsorption(rows, -100.0, -4.9)
    assert r.rows[0].coverage is None and r.rows[0].average == pytest.approx(-1.6)
    assert r.rows[1].differential == pytest.approx(-1.3) and "Strongest binding" in r.summary()
    full = se.adsorption([("a", 1, -106.0), ("b", 2, -110.0)], -100.0, -4.9, sites=2)
    assert "costs energy" in full.summary() and full.rows[1].coverage == 1.0
    for bad in ([], [("x", 0, -1.0)]):
        with pytest.raises(se.EnergeticsError):
            se.adsorption(bad, -100.0, -4.9)
    with pytest.raises(se.EnergeticsError):
        se.adsorption(rows, -100.0, -4.9, sites=0)
    with pytest.raises(se.EnergeticsError):
        se.parse_adsorption("O 1")


def test_gases_and_surface_phase_refusals():
    assert float(se.delta_mu("H2", 0.0)) == 0.0
    assert float(se.delta_mu("O2", 900.0)) < float(se.delta_mu("O2", 300.0)) < 0
    assert se.delta_mu("CO", [300.0, 600.0], [[1.0], [1e-6]]).shape == (2, 2)
    for bad in (("Xe", 300.0, 1.0), ("O2", -5.0, 1.0), ("O2", 300.0, 0.0)):
        with pytest.raises(se.EnergeticsError):
            se.delta_mu(*bad)
    with pytest.raises(se.EnergeticsError):
        se.pressure_at("O2", -0.5, 0.0)
    d = se.surface_phases([("half", 2, -103.4)], -100.0, 0.0, 30.0)
    assert [p.label for p in d.phases] == ["clean", "half"] and d.transitions[0][
        0
    ] == pytest.approx(-1.7)
    assert "Never" not in d.summary()
    high = se.surface_phases([("weak", 1, -99.5)], -100.0, 0.0, 30.0)
    assert any("condense" in n for n in high.notes)
    for bad in (([], 30.0), ([("x", 0, -1.0)], 30.0), ([("x", 1, -1.0)], 0.0)):
        with pytest.raises(se.EnergeticsError):
            se.surface_phases(bad[0], -100.0, 0.0, bad[1])


# ------------------------------------------------------------------ local order, headless
def _alloy(seed=0, repeat=5):
    atoms = bulk("Cu", cubic=True) * (repeat, repeat, repeat)
    symbols = np.array(["Cu"] * len(atoms))
    symbols[np.random.default_rng(seed).permutation(len(atoms))[: len(atoms) // 3]] = "Ni"
    atoms.set_chemical_symbols(list(symbols))
    return atoms


def test_short_range_order_shells_summary_and_refusals():
    alloy = _alloy()
    found = lo.short_range_order(alloy, count=3)
    assert len(found.shells) == 3 and np.allclose(found.neighbours[:, 0], [12, 6, 24])
    given = lo.short_range_order(alloy, [(0.0, 3.0), (3.0, 4.0)])
    assert np.allclose(given.alpha, found.alpha[:2])
    assert found.elements == ("Cu", "Ni") and found.per_atom.shape == (3, len(alloy))
    assert "random within the scatter" in found.summary()
    b2 = Atoms("FeAl", cell=[2.9] * 3, pbc=True,
               scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]]) * (3, 3, 3)  # fmt: skip
    text = lo.short_range_order(b2, count=1).summary()
    assert "ordering: unlike neighbours preferred" in text and "Only 54 atoms" in text
    with pytest.raises(lo.LocalOrderError, match="one element"):
        lo.short_range_order(bulk("Cu", cubic=True) * (2, 2, 2))
    with pytest.raises(lo.LocalOrderError):
        lo.short_range_order(alloy, [(3.0, 3.0)])
    with pytest.raises(lo.LocalOrderError):
        lo.find_shells(Atoms("Cu", cell=[30] * 3, pbc=True))


def test_similarity_by_element_and_refusals():
    alloy = _alloy()
    blind = lo.similarity(alloy, [0])
    assert blind.values.min() > 1 - 1e-9  # the same lattice everywhere
    aware = lo.similarity(alloy, [0], lo.FingerprintSettings(by_element=True))
    assert aware.values.min() < 0.99 and aware.values[0] == pytest.approx(1.0)
    assert (
        len(aware.alike(0.999)) < len(alloy) and "Similarity to the surroundings" in aware.summary()
    )
    mixed = lo.similarity(alloy, [0, 1, 2, 3, 4, 5], lo.FingerprintSettings(by_element=True))
    assert len(mixed.reference) == 6
    lone = Atoms("Cu2", positions=[[0, 0, 0], [20, 0, 0]], cell=[40] * 3, pbc=True)
    for bad in (([], None), ([99999], None), ([0], lo.FingerprintSettings(cutoff=-1.0))):
        with pytest.raises(lo.LocalOrderError):
            lo.similarity(alloy, bad[0], bad[1])
    with pytest.raises(lo.LocalOrderError, match="no neighbour"):
        lo.similarity(lone, [0])


def test_angular_order_kinds_and_refusals():
    q = lo.angular_order(bulk("Si", cubic=True) * (2, 2, 2))
    assert q.kind == "tetrahedral" and "64 atoms are above 0.85" in q.summary()
    few = lo.angular_order(Atoms("H3", positions=np.eye(3), cell=[30] * 3, pbc=True))
    assert np.isnan(few.values).all() and "no atom has enough neighbours" in few.summary()
    layer = fcc111("Cu", (3, 3, 1), vacuum=8.0)
    assert lo.angular_order(layer, "psi6").values.min() == pytest.approx(1.0)
    assert lo.angular_order(layer, "psi4").values.max() == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(lo.LocalOrderError):
        lo.angular_order(layer, "psi7")
    with pytest.raises(lo.LocalOrderError):
        lo.planar_order(layer, 6, normal=(0, 0, 0))
    with pytest.raises(lo.LocalOrderError):
        lo.planar_order(layer, 1)


# ------------------------------------------------------------------ the windows
@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.resize(900, 650)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_surface_energetics_windows(window, tmp_path):
    slab = fcc111("Cu", (2, 2, 5), a=3.6, vacuum=8.0)
    path = tmp_path / "slab.vasp"
    write(path, slab, format="vasp")
    window.open_file(path)
    groups = [a for a in ("surface.surface_energy", "surface.adsorption_energy",
                          "surface.phase_diagram") if window.actions[a].isEnabled()]  # fmt: skip
    assert len(groups) == 3

    w = window.show_surface_energy()
    assert w.area.value() == pytest.approx(4 * 3.6**2 * np.sqrt(3) / 4, abs=1e-3)
    assert w.compute() is not None and "J/m²" in w.summary.toPlainText()
    w.bulk.setText("")
    assert w.compute().direct is None
    w.text.setPlainText("5 -18.0")
    assert w.compute() is None and "bulk energy" in w.summary.toPlainText()
    w.bulk.setText("minus three")
    assert w.compute() is None and "not a number" in w.summary.toPlainText()
    w.close()

    w = window.show_adsorption_energy()
    r = w.compute()
    assert r is not None and r.rows[0].average == pytest.approx(-1.6)
    assert r.rows[-1].coverage == 1.0 and w.save_figure(tmp_path / "ads.png")
    w.sites.setText("")
    w.correction.setValue(0.3)
    assert w.compute().rows[0].coverage is None and "ΔG" in w.summary.toPlainText()
    w.clean.setText("")
    assert w.compute() is None and "clean slab" in w.summary.toPlainText()
    w.close()

    w = window.show_surface_phases()
    r = w.compute()
    assert r is not None and r.phases[0].label == "clean"
    assert "bar" in w.summary.toPlainText() and len(r.transitions) == 4
    w.view.setCurrentIndex(1)
    w.gas.setCurrentIndex(w.gas.findData("H2"))
    w.temperature.setValue(900.0)
    assert "At 900 K" in w.summary.toPlainText() and w.save_figure(tmp_path / "map.png")
    w.close()


def test_local_order_windows(window, tmp_path):
    alloy = _alloy(1)
    del alloy[7]
    path = tmp_path / "alloy.vasp"
    write(path, alloy, format="vasp")
    window.open_file(path)

    w = window.show_short_range_order()
    assert w.compute() is not None and "Shell 2" in w.summary.toPlainText()
    w.radii.setText("3.0")
    assert len(w.compute().shells) == 1
    w.radii.setText("near")
    assert w.compute() is None and "numbers in Å" in w.summary.toPlainText()
    w.radii.setText("")
    steps = len(window.document.state.steps)
    assert w.colour() and window.style_.color_by == "short_range_order"
    assert len(window.document.state.steps) == steps + 1
    w.close()

    w = window.show_similarity()
    window.set_selection([])
    assert w.compute() is None and "Select the atom" in w.summary.toPlainText()
    assert w.select() == []
    window.set_selection([200])
    w.cutoff.setValue(3.2)
    r = w.compute()
    assert r is not None and int((r.values < 0.98).sum()) == 12  # round the vacancy
    alike = w.select()
    assert len(alike) == len(alloy) - 12 and window.selection == set(alike)
    assert w.colour() and window.style_.color_by == "similarity"
    w.close()

    w = window.show_angular_order()
    assert w.compute() is not None and "Tetrahedral order" in w.summary.toPlainText()
    w.kind.setCurrentIndex(w.kind.findData("psi4"))
    r = w.compute()
    assert r.kind == "psi4" and np.nanmax(r.values) == pytest.approx(1.0)  # (001) layers
    assert len(w.select()) == len(alloy)  # three of four square neighbours are still square
    w.below.setChecked(True)
    assert w.select() == []
    w.close()
