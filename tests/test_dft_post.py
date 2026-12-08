"""Reaction diagrams (D18), elastic surfaces (K03), band surfaces (J07), COHP (J08),
phase and Pourbaix diagrams (K07), LEED (H10) and the genetic search (D12)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import add_adsorbate, bulk, fcc100
from ase.io import write

from lumacryst.analysis import (
    bands3d,
    cohp,
    elastic_surface,
    genetic,
    leed,
    phase,
    reaction,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))


# ------------------------------------------------------------------ reaction
def test_pathway_parsing_and_its_refusals():
    p = reaction.parse("A + B  0.0\nTS‡  0.7\nC 2  -0.5  2e\n# a comment\n\nD -0.2 ts\nE -1")
    assert [s.label for s in p.states] == ["A + B", "TS‡", "C 2", "D", "E"]
    assert [s.ts for s in p.states] == [False, True, False, True, False]
    assert p.states[2].electrons == 2.0
    steps = p.steps()
    assert steps[0].barrier == pytest.approx(0.7) and steps[0].delta == pytest.approx(-0.5)
    assert steps[1].barrier == pytest.approx(0.3) and "Hardest step: A + B" in p.summary()
    for bad in ("A 0", "A 0\nB", "A 0\nT 1 ts\nU 2 ts\nB 0", "T 1 ts\nB 0\nC 1", "A zero\nB 1"):
        with pytest.raises(reaction.ReactionError):
            reaction.parse(bad)
    # no electrons: no limiting potential
    assert reaction.parse("A 0\nB -1").limiting_potential() is None


def test_a_transition_state_moves_with_half_the_electrons_of_its_step():
    p = reaction.parse("A 0\nTS 0.6 ts\nB -0.2 1e", potential=0.4)
    energy = p.shifted()
    assert energy[1] == pytest.approx(0.6 + 0.2) and energy[2] == pytest.approx(-0.2 + 0.4)
    assert "symmetric barrier" in p.summary()


# ------------------------------------------------------------------ elastic surfaces
def test_elastic_surface_input_and_refusals():
    text = "168.4 121.4 121.4 0 0 0\n168.4 121.4 0 0 0\n168.4 0 0 0\n75.4 0 0\n75.4 0\n75.4"
    c = elastic_surface.parse_matrix(text)
    assert c.shape == (6, 6) and np.allclose(c, c.T) and c[1, 0] == 121.4
    r = elastic_surface.analyse(c, 31, 61)
    assert "auxetic" in r.summary()  # copper is, along [110]
    x, y, z, values = r.surface("young")
    assert np.allclose(np.sqrt(x**2 + y**2 + z**2), values)
    with pytest.raises(elastic_surface.ElasticSurfaceError):
        elastic_surface.parse_matrix("1 2 3")
    unstable = c.copy()
    unstable[0, 1] = unstable[1, 0] = 400.0
    with pytest.raises(elastic_surface.ElasticSurfaceError, match="not mechanically stable"):
        elastic_surface.analyse(unstable)


# ------------------------------------------------------------------ band surfaces
def test_band_surfaces_choose_bands_and_refuse_paths_and_thin_meshes():
    from dft_post import graphene_model

    g, k, eig, _energy = graphene_model(12)
    r = bands3d.band_surfaces(g, k, eig, 0.0)
    assert r.bands == (1, 2) and r.energies.shape == (1, 13, 13, 2)
    assert any("metal or semimetal" in n for n in r.notes) or r.valence == 1
    only = bands3d.band_surfaces(g, k, eig, 0.0, bands=(2,))
    assert only.bands == (2,) and only.energies.min() > -1e-9
    with pytest.raises(bands3d.BandSurfaceError):
        bands3d.band_surfaces(g, k, eig, 0.0, bands=(7,))
    with pytest.raises(bands3d.BandSurfaceError):
        bands3d.band_surfaces(g, k, eig, 0.0, axis=0)  # that plane has one point across
    with pytest.raises(bands3d.BandSurfaceError):
        bands3d.band_surfaces(g, k[:5], eig[:, :5], 0.0)  # not a whole mesh


# ------------------------------------------------------------------ COHP
def test_cohp_files_of_each_kind_and_bad_ones(tmp_path):
    from dft_post import write_cohpcar

    path = tmp_path / "COHPCAR.lobster"
    write_cohpcar(path, 2)
    c = cohp.read(path)
    assert c.kind == "cohp" and c.sign == -1 and c.nspin == 2 and len(c.bonds) == 2
    assert c.bonds[0].atoms == ("Fe1", "O2") and c.total().shape == c.average.shape
    assert "ICOHP(E_F)" in c.summary()
    coop = tmp_path / "COOPCAR.lobster"
    coop.write_text(path.read_text())
    assert cohp.read(coop).sign == 1 and cohp.kind_of("x/COBICAR.lobster.gz") == "cobi"
    bad = tmp_path / "COHPCAR.bad"
    bad.write_text("not a lobster file\n")
    with pytest.raises(cohp.CohpError):
        cohp.read(bad)
    with pytest.raises(cohp.CohpError):
        cohp.read(tmp_path / "missing")


# ------------------------------------------------------------------ phases
def test_phase_entries_per_atom_polymorphs_and_ternaries():
    entries = phase.parse_entries("Li 0\nO2 0\nFe 0\nLi2O -6.0\nFeO -1.4 /atom\nFeO -2.5 hp\n"
                                  "LiFeO2 -8.0")  # fmt: skip
    assert entries[4].energy == pytest.approx(-2.8) and entries[5].name == "hp"
    r = phase.phase_diagram(entries)
    assert r.elements == ("Fe", "Li", "O") and len(r.facets) >= 3
    assert any("polymorphs" in n for n in r.notes)
    stable = {row.formula + row.decomposition for row in r.rows if row.stable}
    assert "Li2O" in stable and "LiFeO2" in stable
    for bad in ("Li 0", "Li zero\nO2 0", "Xq2 1\nLi 0"):
        with pytest.raises(phase.PhaseError):
            phase.phase_diagram(phase.parse_entries(bad))


def test_pourbaix_refusals_and_the_materials_project_needs_a_key(monkeypatch):
    with pytest.raises(phase.PhaseError):
        phase.pourbaix([])
    with pytest.raises(phase.PhaseError):
        phase.pourbaix_entries([("Zn", 0.0, "gas")])
    from lumacryst.io import databases

    monkeypatch.setattr(databases, "materials_project_key", lambda: "")
    with pytest.raises(phase.PhaseError, match="API key"):
        phase.pourbaix_from_materials_project(["Zn"])


# ------------------------------------------------------------------ LEED
def test_leed_refusals_and_labels():
    square = np.array([[2.5, 0.0], [0.0, 2.5]])
    p = leed.pattern(square, [[1, 1], [-1, 1]], 120.0, symmetry=4)
    labels = {s.label for s in p.spots}
    assert "(0 0)" in labels and "(1/2 1/2)" in labels and "(1 0)" in labels
    assert p.wood == "(√2×√2)R45°" and "extra spot" in p.summary()
    assert all(np.hypot(*s.xy) <= np.sin(np.radians(60)) + 1e-9 for s in p.spots)
    low = leed.pattern(square, np.eye(2), 10.0)
    assert len(low.spots) == 1 and any("first order appears above" in n for n in low.notes)
    for kwargs in ({"energy": -1.0}, {"energy": 50.0, "screen": 120.0},
                   {"energy": 50.0, "symmetry": 5}):  # fmt: skip
        with pytest.raises(leed.LeedError):
            leed.pattern(square, np.eye(2), **kwargs)
    with pytest.raises(leed.LeedError):
        leed.pattern(np.array([[1.0, 0], [2.0, 0]]), np.eye(2), 50.0)


# ------------------------------------------------------------------ genetic
def test_genetic_operators_keep_the_composition_and_the_search_is_repeatable():
    rng = np.random.default_rng(0)
    a = ("Cu",) * 6 + ("Au",) * 4
    b = tuple(rng.permutation(a))
    positions = rng.random((10, 3))
    target = {"Cu": 6, "Au": 4}
    for _ in range(50):
        child = genetic.crossover(a, b, positions, target, rng)
        assert sorted(child) == sorted(a)
        assert sorted(genetic.mutate(child, rng, 2)) == sorted(a)
    atoms = bulk("Cu", "fcc", a=3.7, cubic=True) * (2, 2, 1)
    atoms.pbc = False
    symbols = atoms.get_chemical_symbols()
    symbols[:6] = ["Au"] * 6
    atoms.set_chemical_symbols(symbols)
    s = genetic.GeneticSettings(population=8, generations=6, seed=4)
    first, second = genetic.search(atoms, settings=s), genetic.search(atoms, settings=s)
    assert first.best == second.best and first.energy == second.energy
    assert first.energy <= first.start_energy and len(first.history) == 6
    assert [h[0] for h in first.history] == sorted((h[0] for h in first.history), reverse=True)
    # only some sites; a stop keeps what was found
    part = genetic.search(atoms, indices=range(8), settings=s)
    assert len(part.best) == 8
    with pytest.raises(genetic.GeneticCancelled) as stopped:
        genetic.search(atoms, settings=s, cancelled=lambda: True)
    assert stopped.value.result.evaluated >= 8
    with pytest.raises(genetic.GeneticError):
        genetic.search(bulk("Cu", "fcc", a=3.6, cubic=True))
    with pytest.raises(genetic.GeneticError):
        genetic.search(atoms, settings=genetic.GeneticSettings(calculator="nonsense"))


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


def test_typed_input_windows(window, tmp_path):
    from dft_post import write_cohpcar

    w = window.show_reaction_diagram()
    assert w.compute() is not None and "Limiting potential +0.800 V" in w.summary.toPlainText()
    assert "Overpotential 0.430 V" in w.summary.toPlainText()
    w.text.setPlainText("A 0\nB -1\n---\nA 0\nT 0.5 ts\nB -1")
    assert len(w.compute()) == 2 and (tmp_path / "r.png") == Path(
        w.save_figure(tmp_path / "r.png"))  # fmt: skip
    w.text.setPlainText("nothing")
    assert w.compute() is None and "expected a label" in w.summary.toPlainText()
    w.close()

    w = window.show_elastic_surface()
    assert w.compute() is not None and "Young's modulus: 66.6" in w.summary.toPlainText()
    w.what.setCurrentIndex(3)
    assert not w.use_fit() and "no fit yet" in w.summary.toPlainText()
    w.set_matrix(np.diag([100.0] * 3 + [50.0] * 3))
    assert w.result is not None
    w.close()

    path = tmp_path / "COHPCAR.lobster"
    write_cohpcar(path, 1)
    w = window.show_cohp()
    assert w.open(path) is not None and w.list.count() == 2
    assert w.export_data(tmp_path / "cohp.csv") is not None
    w.total.setChecked(True)
    w.close()

    w = window.show_phase_diagram()
    assert w.compute() is not None and "stable" in w.summary.toPlainText()
    w.kind.setCurrentIndex(1)
    assert w.compute() is not None and len(w.result.domains) == 5
    assert w.fetch_dialog() is None and "Name the elements" in w.summary.toPlainText()
    w.text.setPlainText("Zn 0 liquid")
    assert w.compute() is None
    w.close()


def test_structure_windows(window, tmp_path):
    d = 3.6 / np.sqrt(2)
    slab = fcc100("Cu", (2, 2, 4), a=3.6, vacuum=8)
    add_adsorbate(slab, "O", 1.0, position=(d / 2, d / 2))
    add_adsorbate(slab, "O", 1.0, position=(1.5 * d, 1.5 * d))
    path = tmp_path / "c2x2.vasp"
    write(path, slab, format="vasp")
    window.open_file(path)
    w = window.show_leed()
    assert w.compute() is not None and w.result.wood == "(√2×√2)R45°"
    before = len(w.result.spots)
    w.energy.setValue(200.0)
    assert len(w.result.spots) > before
    w.matrix.setText("2 0 0 2")
    assert w.compute().wood == "p(2×2)"
    w.matrix.setText("2 0 0")
    assert w.compute() is None
    w.close()

    alloy = bulk("Cu", "fcc", a=3.7, cubic=True) * (2, 2, 1)
    symbols = alloy.get_chemical_symbols()
    symbols[:6] = ["Au"] * 6
    alloy.set_chemical_symbols(symbols)
    path = tmp_path / "alloy.vasp"
    write(path, alloy, format="vasp")
    window.open_file(path)
    w = window.show_genetic()
    w.population.setValue(8)
    w.generations.setValue(4)
    assert w.compute() is not None and w.apply.isEnabled()
    n = len(window.document.state.steps)
    assert w.apply_best() and len(window.document.state.steps) == n + 1
    assert sorted(window.data.structure.symbols) == sorted(symbols)
    w.close()

    w = window.show_band_surfaces()
    assert w.compute() is None and "uniform k-mesh" in w.summary.toPlainText()
    w.close()


def test_a_lobster_file_opened_like_any_other_goes_to_the_cohp_window(window, tmp_path):
    from dft_post import write_cohpcar

    for name in ("COHPCAR.lobster", "run2-COOPCAR.lobster"):
        path = tmp_path / name
        write_cohpcar(path, 1)
        tabs = window.doc_tabs.count()
        assert window.open_file(path)  # was: "Could not read COHPCAR.lobster: lobster"
        assert window.doc_tabs.count() == tabs  # bond curves are not a structure
        assert window.cohp_window.isVisible() and window.cohp_window.list.count() == 2
        assert window.cohp_window.result.kind == ("cohp" if "COHP" in name else "coop")
    other = tmp_path / "ICOHPLIST.lobster"
    other.write_text("x")
    assert not window.open_file(other)
    bad = tmp_path / "COHPCAR.lobster.bad"
    bad.write_text("not a lobster file\n")
    assert not window.open_file(bad) and "COHPCAR" in window.cohp_window.summary.toPlainText()
    window.cohp_window.close()
