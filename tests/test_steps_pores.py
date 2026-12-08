"""Stepped surfaces and reconstructions (D22, D23, D24); pores and voids (N14-N16)."""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, diamond100, fcc110
from ase.io import write

from lumacryst.analysis import pores
from lumacryst.builders import reconstruct as rc
from lumacryst.builders import stepped as st
from lumacryst.builders.crystals import BuildError
from lumacryst.pipeline.document import BuildSource, Document, source_from_dict
from lumacryst.pipeline.steps import Reconstruct, Step, StepError


# ------------------------------------------------------------------ stepped, headless
def test_stepped_names_and_refusals():
    assert st.stepped_miller("111x100", 3) == (2, 1, 1)
    assert st.kinked_miller(3, 2, 1) == (6, 4, 3) and st.kinked_miller(2, 0, 0) == (1, 1, 1)
    assert st.microfacets((-3, 6, 4)) == (3, 2, 1)  # any order and sign
    assert st.is_chiral((6, 4, 3)) and not st.is_chiral((3, 3, 1)) and not st.is_chiral((3, 1, 0))
    for bad in (("111x100", 1), ("111x111", 2), ("zigzag", 3)):
        with pytest.raises(st.SteppedError):
            st.stepped_miller(*bad)
    for bad in ((0, 0, 0), (-1, 2, 1)):
        with pytest.raises(st.SteppedError):
            st.kinked_miller(*bad)
    with pytest.raises(st.SteppedError):
        st.build_stepped("Pt", (0, 0, 0))
    with pytest.raises(st.SteppedError, match="not fcc"):
        st.build_stepped("Fe", (2, 1, 1))
    with pytest.raises(st.SteppedError):
        st.build_stepped("Xx", (2, 1, 1))
    with pytest.raises(st.SteppedError):
        st.build_stepped("Pt", (2, 1, 1), thickness=-1.0)
    assert issubclass(st.SteppedError, BuildError)


def test_stepped_slabs_thickness_vacuum_repeat_and_report():
    slab = st.build_stepped("Pt", (5, 3, 3), thickness=9.0, vacuum=14.0, repeat=(2, 1))
    z = slab.positions[:, 2]
    assert np.ptp(z) >= 9.0 and slab.cell[2, 2] - np.ptp(z) == pytest.approx(14.0, abs=1e-6)
    assert st.surface_census(slab) == {7: 2, 9: 4, 10: 2} and tuple(slab.pbc) == (True, True, False)
    report = st.describe(slab)
    assert report.facets == (3, 2, 0) and not report.chiral and "(5 3 3)" in report.summary()
    iron = st.build_stepped("Fe", (2, 1, 1), a=3.6)  # fcc iron, by giving its lattice constant
    assert st.surface_census(iron) == {7: 1, 9: 1, 10: 1}
    kinked = st.describe(st.build_stepped("Cu", (6, 4, 3)))
    assert kinked.chiral and "other hand" in kinked.summary() and kinked.step_spacing is None
    assert st.describe(st.build_stepped("Cu", (1, 1, 1))).counts == {9: 1}


def test_the_stepped_builder_is_a_saveable_source():
    source = BuildSource.make("stepped", kind="family", family="111x111", n=4, symbol="Pt",
                              thickness=8.0, vacuum=10.0)  # fmt: skip
    assert source.describe() == "Pt(221)"
    again = source_from_dict(source.to_dict())
    assert again == source and len(again.load().structure) == len(source.load().structure)
    doc = Document.build("stepped", kind="kinked", terrace=3, step=2, kink=1, symbol="Cu")
    assert doc.state.source.describe() == "Cu(643)" and len(doc.data.structure) > 20
    by_index = BuildSource.make("stepped", kind="miller", hkl=(3, 1, 0), symbol="Ni")
    assert by_index.describe() == "Ni(310)" and by_index.load().bonds is not None


# ------------------------------------------------------------------ reconstructions
def test_reconstruction_rows_directions_and_refusals():
    slab = fcc110("Au", (2, 2, 7), vacuum=8.0)
    top = rc.top_layer(slab)
    assert len(top) == 4 and len(rc.top_layer(slab, side=-1)) == 4
    assert [len(r) for r in rc.rows_of(slab, top, 0)] == [2, 2]
    assert rc.choose_direction(slab, "missing_row") == 0  # the close-packed rows
    made, removed = rc.reconstruct(slab, "missing_row")
    assert removed == 2 and len(made) == len(slab) - 2
    silicon = diamond100("Si", (2, 2, 6), vacuum=8.0)
    made, pairs = rc.reconstruct(silicon, "dimer_rows", bond=2.4)
    assert pairs == 2 and len(made) == len(silicon)
    for bad in (("missing_row", fcc110("Au", (1, 1, 5), vacuum=8.0)), ("lava", slab)):
        with pytest.raises(rc.ReconstructError):
            rc.reconstruct(bad[1], bad[0])
    with pytest.raises(rc.ReconstructError, match="shorter"):
        rc.dimer_rows(silicon, rc.choose_direction(silicon, "dimer_rows"), bond=9.0)
    with pytest.raises(rc.ReconstructError):
        rc.rows_of(slab, top, 2)
    with pytest.raises(rc.ReconstructError):
        rc.top_layer(Atoms())


def test_reconstruct_step_round_trips_and_refuses():
    from lumacryst.core.data import DataCollection, Structure

    slab = fcc110("Au", (2, 2, 7), vacuum=8.0)
    data = DataCollection(structure=Structure.from_ase(slab))
    step = Reconstruct("missing_row", -1, 0.0, True)
    assert Step.from_dict(step.to_dict()) == step and "both faces" in step.describe()
    assert len(step.apply(data).structure) == len(slab) - 4
    assert Reconstruct("dimer_rows").describe() == "Dimer-row reconstruction"
    odd = DataCollection(structure=Structure.from_ase(fcc110("Au", (1, 1, 7), vacuum=8.0)))
    with pytest.raises(StepError, match="even number"):
        step.apply(odd)
    lone = DataCollection(structure=Structure.from_ase(Atoms("Au", positions=[[0, 0, 0]])))
    with pytest.raises(StepError):
        step.apply(lone)


# ------------------------------------------------------------------ pores, headless
def _cubic(radius_cell=6.0, repeat=1):
    return Atoms("Ar", cell=[radius_cell] * 3, pbc=True) * (repeat, repeat, repeat)


def test_pore_radii_probes_and_refusals():
    silicon = bulk("Si", cubic=True)
    assert pores.radii_of(silicon, "covalent")[0] == pytest.approx(1.11)
    assert pores.radii_of(silicon, "vdw", 0.5)[0] == pytest.approx(1.05)
    assert np.isfinite(pores.radii_of(Atoms("Fe", cell=[4] * 3, pbc=True))).all()
    r = pores.analyse(_cubic(), probe=0.5, custom={"Ar": 1.5}, spacing=0.3)
    assert "pore-limiting diameter" in r.summary() and len(r.lining) == 1
    big = pores.analyse(_cubic(), probe=4.5, custom={"Ar": 1.5}, spacing=0.3)
    assert big.accessible_fraction == 0 and any("larger than the largest" in n for n in big.notes)
    stuck = pores.analyse(_cubic(), probe=0.3, custom={"Ar": 4.6}, spacing=0.2)
    assert stuck.dimensionality == 0 and any("cannot move between" in n for n in stuck.notes)
    full = pores.analyse(_cubic(3.0), probe=0.3, custom={"Ar": 3.0}, spacing=0.3)
    assert full.largest_included == 0 and any("fill the cell" in n for n in full.notes)
    molecule = Atoms("Ar", positions=[[0, 0, 0]])
    for bad in ((molecule, {}), (_cubic(), {"probe": -1.0}), (_cubic(), {"spacing": 0.0}),
                (_cubic(), {"radii": "ionic"}), (_cubic(), {"scale": 0.0}),
                (Atoms(), {})):  # fmt: skip
        with pytest.raises(pores.PoreError):
            pores.analyse(bad[0], **bad[1])
    with pytest.raises(pores.PoreError):
        pores.scan(molecule)


def test_pore_scan_profile_and_percolation_pieces():
    scan = pores.scan(_cubic(), custom={"Ar": 1.5}, steps=12, spacing=0.3)
    assert scan.diameters[0] == 0 and scan.dimensionality[0] == 3 and scan.dimensionality[-1] == 0
    assert np.all(np.diff(scan.accessible + scan.pockets) <= 1e-12)  # less room for more probe
    empty, through = pores.percolation(np.zeros((3, 3, 3), bool))
    assert through == {} and empty.max() == 0
    slab = np.zeros((4, 4, 4), bool)
    slab[:, :, 1] = True
    _labels, through = pores.percolation(slab)
    assert pores._rank([v for vs in through.values() for v in vs])[0] == 2
    blob = np.zeros((5, 5, 5), bool)
    blob[2, 2, 2] = True
    assert pores.percolation(blob)[1] == {} and pores._rank([]) == (0, [])
    area, each = pores.accessible_surface(_cubic(), np.array([1.5]), 0.5, 200)
    assert area == pytest.approx(16 * np.pi) and each.shape == (1,)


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


def test_stepped_surface_dialog_builds_what_it_shows(window):
    from PySide6.QtWidgets import QDialogButtonBox

    from lumacryst.gui.steps_dialogs import SteppedSurfaceDialog

    for action in ("surface.stepped", "surface.kinked"):
        assert window.actions[action].isEnabled()
    dialog = SteppedSurfaceDialog(window, "family")
    ok = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert (
        ok.isEnabled() and "(2 1 1)" in dialog.preview.text() and "19.47°" in dialog.preview.text()
    )
    assert dialog._draw_picture() and dialog.last_image is not None
    dialog.family.setCurrentIndex(dialog.family.findData("111x111"))
    dialog.n.setValue(2)
    assert not ok.isEnabled() and "at least 3" in dialog.preview.text()
    dialog.n.setValue(4)
    assert ok.isEnabled() and dialog.params()["family"] == "111x111"
    assert window.build_new("stepped", **dialog.params())
    assert window.document.state.source.describe() == "Pt(221)"

    dialog = SteppedSurfaceDialog(window, "kinked")
    assert "kink" in dialog.preview.text() and "Chiral" in dialog.preview.text()
    dialog.mirror.setChecked(True)
    dialog.symbol.setText("Cu")
    assert dialog.params()["mirror"] and window.build_new("stepped", **dialog.params())
    assert window.data.structure.symbols[0] == "Cu"
    dialog.symbol.setText("Fe")
    assert not dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    dialog.a.setValue(3.6)
    assert dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    dialog.kind.setCurrentIndex(dialog.kind.findData("miller"))
    assert dialog.params()["hkl"] == (2, 1, 1)


def test_reconstruction_dialog_applies_an_undoable_step(window, tmp_path):
    from PySide6.QtWidgets import QDialogButtonBox

    from lumacryst.gui.steps_dialogs import ReconstructDialog

    path = tmp_path / "au110.vasp"
    write(path, fcc110("Au", (2, 2, 7), vacuum=8.0), format="vasp")
    window.open_file(path)
    assert window.actions["surface.reconstruct"].isEnabled()
    dialog = ReconstructDialog(window)
    assert "removes 2 atom(s)" in dialog.report.text() and not dialog.bond.isEnabled()
    before = len(window.data.structure)
    assert window.apply_step(dialog.step()) and len(window.data.structure) == before - 2
    window.undo()
    assert len(window.data.structure) == before
    dialog.kind.setCurrentIndex(1)
    dialog.across.setCurrentIndex(1)
    dialog.both.setChecked(True)
    step = dialog.step()
    assert (step.kind, step.across, step.both_faces) == ("dimer_rows", 0, True)
    odd = tmp_path / "odd.vasp"
    write(odd, fcc110("Au", (1, 1, 7), vacuum=8.0), format="vasp")
    window.open_file(odd)
    refused = ReconstructDialog(window)
    assert "even number" in refused.report.text()
    assert not refused.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()


def test_pores_window_three_views_and_selection(window, tmp_path):
    path = tmp_path / "spheres.vasp"
    write(path, _cubic(6.0, 2), format="vasp")
    window.open_file(path)
    for action in ("analyze.pores", "analyze.pore_volume", "analyze.channels"):
        assert window.actions[action].isEnabled()
    w = window.show_pores("channels")
    assert w.view.currentData() == "channels" and window.show_pores("access") is w
    w.custom.setText("Ar 1.5")
    w.probe_kind.setCurrentIndex(w.probe_kind.findData(0.0))
    assert w.probe.value() == 0.0
    w.probe.setValue(0.5)
    w.spacing.setValue(0.3)
    r = w.compute()
    assert r is not None and r.largest_included == pytest.approx(6 * np.sqrt(3) - 3, abs=5e-3)
    assert r.dimensionality == 3 and "channels in all three" in w.summary.toPlainText()
    for view in ("sizes", "access", "channels"):
        w.show_view(view)
        assert w.save_figure(tmp_path / f"{view}.png")
    lining = w.select()
    assert len(lining) == 8 and window.selection == set(lining)  # the corners of the cavity
    w.custom.setText("Ar")
    assert w.compute() is None and "pairs" in w.summary.toPlainText()
    w.custom.setText("Ar big")
    assert w.compute() is None and "not a number" in w.summary.toPlainText()
    w.close()
