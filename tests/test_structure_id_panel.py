"""The Identify Structure side panel (N01-N07)."""

import os

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from lumacryst.pipeline import steps
from lumacryst.visual import structure_colors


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
    win.resize(1000, 700)
    win.show()
    app.processEvents()
    yield win
    win.close()


def bicrystal():
    """bcc iron with a slab of rubble through it: grains and a boundary."""
    rng = np.random.default_rng(1)
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (8, 6, 6)
    rubble = np.abs(atoms.positions[:, 0] - atoms.cell[0, 0] / 2) < 3.0
    atoms.positions[rubble] += rng.normal(0.0, 0.5, (int(rubble.sum()), 3))
    return atoms, rubble


def test_colours_are_by_name_and_can_be_replaced():
    assert structure_colors.hex_of("bcc") == "#6666ff"
    assert structure_colors.hex_of("fcc") == "#66cc66"
    assert structure_colors.hex_of("bcc", (("bcc", "#102030"),)) == "#102030"
    table = structure_colors.colours_for(
        np.array([0, 3, 3, np.nan]), ("other", "fcc", "hcp", "bcc")
    )
    assert table.shape == (4, 4) and np.allclose(table[1], table[2])
    assert np.allclose(table[0], table[3])  # a missing value is "other"
    assert not np.allclose(table[0], table[1])
    # a label with no default still gets a colour
    assert structure_colors.hex_of("something new", (), 2).startswith("#")


def test_codes_do_not_depend_on_the_templates_asked_for():
    from lumacryst.analysis import structure_id as sid

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (3, 3, 3)
    labels = sid.METHODS["ptm"].labels
    for kinds in (None, ("bcc",), ("bcc", "fcc"), ("sc", "bcc", "ico")):
        report = sid.identify(atoms, "ptm", kinds=kinds)
        assert set(report.codes) == {labels.index("bcc")}, kinds
        assert report.counts["bcc"] == len(atoms)
        assert report.extras["rmsd"].max() < 1e-6


def test_a_new_cutoff_reuses_the_matching():
    import time

    from lumacryst.analysis import ptm

    atoms, _ = bicrystal()
    atoms = atoms * (2, 2, 2)
    first = ptm.classify(atoms, rmsd_max=0.1)
    start = time.perf_counter()
    again = ptm.classify(atoms, rmsd_max=0.05)
    quick = time.perf_counter() - start
    fresh = ptm.classify(atoms.copy(), rmsd_max=0.05, kinds=("bcc", "fcc", "hcp"))
    assert quick < 0.2
    assert np.array_equal(again.names(), fresh.names())
    assert (again.codes > 0).sum() < (first.codes > 0).sum()


def test_the_panel_identifies_colours_and_follows_its_settings(window, tmp_path):
    atoms, rubble = bicrystal()
    path = tmp_path / "fe.extxyz"
    write(path, atoms)
    window.open_file(path)
    panel = window.structure_id_window("ptm")
    assert panel.isVisible() and panel.spec().id == "ptm"
    names = [panel.table.item(r, 2).text() for r in range(panel.table.rowCount())]
    assert names[:4] == ["other", "fcc", "hcp", "bcc"]
    # fcc, hcp and bcc are looked for unless told otherwise
    ticked = [n for r, n in enumerate(names)
              if panel.table.item(r, 0).checkState().name == "Checked"]  # fmt: skip
    assert ticked == ["fcc", "hcp", "bcc"]

    assert panel.identify()
    assert window.style_.color_by == "ptm" and window.style_.color_map == "labels"
    count = {n: int(panel.table.item(r, 3).text().replace(",", "") or 0)
             for r, n in enumerate(names)}  # fmt: skip
    assert count["bcc"] + count["other"] == len(atoms)
    assert count["bcc"] > 0.4 * len(atoms) and count["other"] > 0.5 * rubble.sum()
    n_steps = len(window.document.state.steps)
    assert isinstance(window.document.state.steps[-1], steps.IdentifyStructure)

    # the atoms are drawn in the colours of the table
    from lumacryst.visual.build import atom_colors

    colours = atom_colors(window.data, window.style_)
    codes = window.data.structure.to_ase().arrays["ptm"].astype(int)
    blue = structure_colors.colour_of("bcc")
    assert np.allclose(colours[codes == 3], blue, atol=1e-3)

    # a stricter cutoff replaces the step where it is: fewer bcc, no new step
    panel.cutoff.setValue(0.02)
    panel._timer.stop()
    panel._update_existing()
    assert len(window.document.state.steps) == n_steps
    assert window.document.state.steps[-1].cutoff == pytest.approx(0.02)
    stricter = int(panel.table.item(3, 3).text().replace(",", ""))
    assert stricter <= count["bcc"]

    # a colour of the user's own, with nothing recomputed
    before = window.data
    panel.choose_colour(3, "#ff00ff")
    assert window.data is before
    assert ("bcc", "#ff00ff") in window.style_.label_colors
    colours = atom_colors(window.data, window.style_)
    codes = window.data.structure.to_ase().arrays["ptm"].astype(int)
    assert np.allclose(colours[codes == 3][0, :3], (1.0, 0.0, 1.0), atol=1e-3)
    panel.reset_colours()
    assert window.style_.label_colors == ()

    # the legend names the kinds that are there, in those colours
    panel.legend.setChecked(True)
    from lumacryst.visual.build import build_scene

    legend = build_scene(window.data, window.style_).legend
    assert legend is not None and {e[0].split(" (")[0] for e in legend.entries} <= set(names)
    panel.legend.setChecked(False)

    # selecting a row's atoms
    picked = panel.select_rows([0])
    assert set(picked) == set(np.flatnonzero(codes == 0).tolist()) or len(picked) > 0
    assert window.selection == set(picked)

    # unticking bcc: nothing is bcc any more
    panel.table.item(3, 0).setCheckState(panel.table.item(1, 0).checkState().Unchecked)
    panel._timer.stop()
    panel._update_existing()
    assert window.document.state.steps[-1].kinds == ("fcc", "hcp")
    assert int(panel.table.item(3, 3).text().replace(",", "") or 0) == 0

    # the RMSD as a property
    panel.keep_rmsd.setChecked(True)
    panel._timer.stop()
    panel._update_existing()
    assert "ptm_rmsd" in window.data.structure.to_ase().arrays

    # a large structure is matched behind a progress dialog first
    from lumacryst.gui import structure_id_panel

    was = structure_id_panel.BACKGROUND_ABOVE
    structure_id_panel.BACKGROUND_ABOVE = 100
    try:
        panel.table.item(3, 0).setCheckState(panel.table.item(1, 0).checkState().Checked)
        panel._timer.stop()
        assert panel.identify(), panel.notes.text()
        assert int(panel.table.item(3, 3).text().replace(",", "")) == stricter
    finally:
        structure_id_panel.BACKGROUND_ABOVE = was

    assert panel.remove_step()
    assert len(window.document.state.steps) == n_steps - 1
    assert window.style_.color_by is None


def test_other_methods_use_the_same_panel(window, tmp_path):
    path = tmp_path / "cu.extxyz"
    write(path, bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3))
    window.open_file(path)
    panel = window.structure_id_window("cna")
    assert panel.spec().id == "cna" and not panel.cutoff.isVisible()
    assert panel.identify()
    assert panel.table.item(1, 2).text() == "fcc"
    assert int(panel.table.item(1, 3).text()) == 108
    panel = window.structure_id_window("centrosymmetry")
    assert not panel.table.isVisible()
    assert panel.identify()
    assert window.style_.color_by == "centrosymmetry" and window.style_.color_map == "viridis"
    assert "mean" in panel.notes.text()
    panel.close()


def test_the_panel_goes_with_its_structure(window, tmp_path):
    """Closing the structure closes the panel; so does leaving for a tab without an
    identification, and coming back to the tab that has one brings it back."""
    atoms, _ = bicrystal()
    first = tmp_path / "first.extxyz"
    write(first, atoms)
    window.open_file(first)
    panel = window.structure_id_window("ptm")
    panel.cutoff.setValue(0.08)
    assert panel.identify() and panel.isVisible()

    second = tmp_path / "second.extxyz"
    write(second, bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2))
    window.open_file(second)  # a new tab, with nothing identified
    assert not panel.isVisible()

    window.doc_tabs.setCurrentIndex(window.doc_tabs.count() - 2)  # back to the first
    assert panel.isVisible() and panel.spec().id == "ptm"
    assert panel.cutoff.value() == pytest.approx(0.08)
    assert panel.table.item(3, 3).text() != ""

    window.data = None  # every tab closed
    assert not panel.isVisible()
