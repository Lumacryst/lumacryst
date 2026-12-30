"""GUI smoke tests on an offscreen Qt platform. Skipped without PySide6 or a GPU adapter."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pygfx")
wgpu = pytest.importorskip("wgpu")

from ase.build import fcc111 as _fcc111  # noqa: E402
from ase.build import molecule  # noqa: E402
from ase.io import write  # noqa: E402


def _has_adapter() -> bool:
    try:
        return wgpu.gpu.request_adapter_sync() is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_adapter(), reason="no GPU adapter available")


@pytest.fixture(autouse=True)
def no_modal_message_boxes(monkeypatch):
    """Modal boxes would wait forever for a click on the offscreen platform."""
    from PySide6.QtWidgets import QMessageBox

    shown = []
    for name in ("warning", "information", "critical", "question", "about"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, _n=name, **k: shown.append((_n, a)))
    return shown


@pytest.fixture(scope="module")
def window():
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False  # no "save changes?" boxes between tests
    win.resize(800, 600)
    win.show()
    app.processEvents()
    yield win
    win.close()


@pytest.fixture
def h2o_file(tmp_path):
    path = tmp_path / "water.xyz"
    write(path, molecule("H2O"))
    return path


def test_open_file_updates_status(window, h2o_file):
    assert window.open_file(h2o_file)
    text = window.status_label.text()
    assert "H2O" in text and "3 atoms" in text and "2 bonds" in text
    assert "water.xyz" in window.windowTitle()


def test_open_bad_file_shows_warning(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    bad = tmp_path / "bad.cif"
    bad.write_text("nonsense")
    assert not window.open_file(bad)
    assert shown


def test_style_changes_and_export(window, h2o_file, tmp_path):
    from PIL import Image

    window.open_file(h2o_file)
    for mode in ("space-filling", "stick", "ball-and-stick"):
        window.set_style(mode=mode)
    window.set_style(projection="orthographic")
    window.set_style(projection="perspective")
    out = window.export_image(tmp_path / "shot.png", scale=2, transparent=True)
    w, h = window.canvas.get_logical_size()
    img = Image.open(out)
    assert img.size == (int(w * 2), int(h * 2)) and img.mode == "RGBA"


def test_bug_dialog_builds_report(window, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    from lumacryst.gui.bug_dialog import BugReportDialog

    dlg = BugReportDialog(window, logs="log line")
    dlg.load_system_info(include_gpu=False)
    dlg.title.setText("Viewer froze")
    dlg.description.setPlainText("It froze after rotating")
    dlg.open_report()
    assert opened and opened[0].startswith("https://github.com/Lumacryst/lumacryst/issues/new?")
    assert "Viewer" in opened[0] and "LumaCryst" in opened[0]


def test_crash_handler_writes_report(tmp_path, monkeypatch):
    from lumacryst.gui import crash

    monkeypatch.setattr(crash, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(crash, "_show_dialog", lambda text, path: None)
    try:
        raise RuntimeError("boom")
    except RuntimeError as e:
        crash.handle_exception(type(e), e, e.__traceback__)
    reports = list(tmp_path.glob("crash-*.txt"))
    assert reports and "RuntimeError: boom" in reports[0].read_text()


def test_ribbon_has_all_tabs_and_groups(window):
    from lumacryst.commands.registry import TABS

    tabs = [window.ribbon.tabs.tabText(i) for i in range(window.ribbon.tabs.count())]
    assert tabs == list(TABS)
    assert len(window.ribbon.buttons()) == len(window.registry)


def test_tools_enable_with_context(window, h2o_file, tmp_path):
    from ase.build import fcc111

    window.data = None
    window.update_commands()
    assert window.actions["file.open"].isEnabled()
    assert not window.actions["file.export_image"].isEnabled()
    assert "Open or build" in window.actions["file.export_image"].toolTip()

    window.open_file(h2o_file)  # molecule: no cell
    assert window.actions["file.export_image"].isEnabled()
    assert not window.actions["view.along_c"].isEnabled()
    assert "unit cell" in window.actions["view.along_c"].toolTip()

    slab = tmp_path / "slab.vasp"
    write(slab, fcc111("Pt", (3, 3, 3), vacuum=7.0), format="vasp")
    window.open_file(slab)
    assert "slab" in window.status_label.text()
    assert window.actions["view.along_c"].isEnabled()
    window.actions["view.along_c"].trigger()  # top view, must not raise
    # A tool that is not built yet keeps its place but cannot be clicked, and its
    # reason names the feature it belongs to. Every tool in the catalogue is built
    # now, so this is checked on a command made for the purpose.
    from lumacryst.commands.catalog import P

    planned = P("build.someday", "Someday", "Build", "Edit", "zap", "Not yet", "Z99")
    enabled, reason = planned.availability(None)  # decided before the context is looked at
    assert not enabled and "future version" in reason and "Z99" in reason
    assert not [c.id for c in window.registry if c.handler is None]

    window.open_file(h2o_file)
    built = window.actions["surface.sites"]  # built, and needs a slab or cluster
    assert not built.isEnabled() and "slab or cluster" in built.toolTip()


def test_checkable_tools_follow_style(window, h2o_file):
    window.open_file(h2o_file)
    window.actions["view.style.space-filling"].trigger()
    assert window.style_.mode == "space-filling"
    assert window.actions["view.style.space-filling"].isChecked()
    assert not window.actions["view.style.ball-and-stick"].isChecked()
    window.actions["view.bonds"].trigger()
    assert window.style_.show_bonds is False and not window.actions["view.bonds"].isChecked()
    window.actions["view.bonds"].trigger()
    window.actions["view.style.ball-and-stick"].trigger()


def test_ribbon_collapses(window):
    window.ribbon.set_collapsed(True)
    assert window.ribbon.collapsed and not window.ribbon.pages.isVisible()
    window.ribbon.set_collapsed(False)
    assert not window.ribbon.collapsed


def test_menus_built_from_registry(window):
    titles = [a.text() for a in window.menuBar().actions()]
    assert titles == ["&File", "&Edit", "&View", "&Tools", "&Help"]


# --- selection, picking, context menu, undo ----------------------------------------
def _screen_pos(window, atom_index):
    """Project an atom's centre to logical pixel coordinates in the viewport."""
    import numpy as np

    p = np.append(window.data.structure.positions[atom_index], 1.0)
    ndc = window.camera.camera_matrix @ p
    ndc = ndc[:3] / ndc[3]
    w, h = window.canvas.get_logical_size()
    return (ndc[0] + 1) / 2 * w, (1 - ndc[1]) / 2 * h


def _render(window):
    from PySide6.QtWidgets import QApplication

    window.canvas.force_draw()
    QApplication.processEvents()


def test_click_selects_atom_and_highlights(window, h2o_file):
    window.open_file(h2o_file)
    window.set_style(mode="space-filling")
    _render(window)
    o_index = window.data.structure.symbols.index("O")
    x, y = _screen_pos(window, o_index)
    assert window.pick_atom(x, y) == o_index
    window.click(x, y, button=1)
    assert window.selection == {o_index}
    assert "O #" in window.selection_label.text()
    assert window.actions["edit.delete"].isEnabled()
    # Highlight: the selected atom's colour changed in the scene description.
    batch = window.graph.render_scene.spheres[0]
    assert batch.colors[batch.ids == o_index, 1].min() > 0.3  # red tinted towards orange
    # Click on empty space clears the selection.
    window.click(2, 2, button=1)
    assert window.selection == set()
    assert not window.actions["edit.delete"].isEnabled()
    window.set_style(mode="ball-and-stick")


def test_shift_click_toggles(window, h2o_file):
    from dataclasses import replace

    from lumacryst.render.realtime.view import fit_camera

    window.open_file(h2o_file)
    # Look straight at the molecular plane (yz) so no atom hides another.
    fit_camera(window.camera, replace(window.graph.render_scene.camera, view_dir=(1, 0, 0)))
    h = [i for i, s in enumerate(window.data.structure.symbols) if s == "H"]
    for i in h:
        _render(window)  # each selection rebuilds the scene; pick from the new frame
        window.click(*_screen_pos(window, i), button=1, modifiers=("Shift",))
    assert window.selection == set(h)
    _render(window)
    window.click(*_screen_pos(window, h[0]), button=1, modifiers=("Shift",))
    assert window.selection == {h[1]}


def test_selection_commands(window, h2o_file):
    window.open_file(h2o_file)
    window.actions["select.all"].trigger()
    assert window.selection == {0, 1, 2}
    window.set_selection([1])
    window.actions["select.same_element"].trigger()
    assert window.selection == {1, 2}  # both hydrogens
    window.actions["select.invert"].trigger()
    assert window.selection == {0}
    table = window.selection_table()
    assert table.splitlines()[0].startswith("index\telement")
    assert table.splitlines()[1].split("\t")[1] == "O"
    window.actions["select.clear"].trigger()
    assert window.selection == set()


def test_context_menus(window, h2o_file):
    window.open_file(h2o_file)
    window.set_selection([0])
    texts = [a.text() for a in window.context_menu(0).actions()]
    assert "Copy Coordinates" in texts and "Delete" in texts and "Replace Element" in texts
    assert "Measure" in texts  # placeholder, still listed
    empty = [a.text() for a in window.context_menu(None).actions()]
    assert "Select All" in empty and "Reset View" in empty


def test_delete_replace_undo_redo(window, h2o_file):
    window.open_file(h2o_file)
    assert not window.actions["edit.undo"].isEnabled()
    o = window.data.structure.symbols.index("O")
    window.set_selection([o])
    window.replace_selected("s")
    assert window.data.structure.formula == "H2S"
    assert window.selection == set()  # cleared after edits
    window.set_selection([0, 1])
    window.actions["edit.delete"].trigger()
    assert len(window.data.structure) == 1
    assert window.actions["edit.undo"].isEnabled()
    assert "Delete 2 atoms" in window.actions["edit.undo"].toolTip()
    window.actions["edit.undo"].trigger()
    assert len(window.data.structure) == 3
    window.actions["edit.undo"].trigger()
    assert window.data.structure.formula == "H2O"
    assert not window.actions["edit.undo"].isEnabled()
    window.actions["edit.redo"].trigger()
    assert window.data.structure.formula == "H2S"


def test_undoing_a_supercell_refits_the_view(window, tmp_path):
    """Undo, Redo and the pipeline editor frame the structure again when its size
    changes, as the edit itself does: undoing a supercell left the unit cell a speck
    in a view framed for the supercell (owner, 28 Dec)."""
    from ase.build import bulk
    from ase.io import write

    from lumacryst.pipeline.steps import Supercell

    path = tmp_path / "cu.cif"
    write(path, bulk("Cu", "fcc", a=3.6, cubic=True))
    window.open_file(path)

    def width():
        return float(window.camera.get_state()["width"])

    small = width()
    window.apply_step(Supercell((4, 4, 4)))
    big = width()
    assert big > 2 * small
    window.undo()
    assert width() == pytest.approx(small, rel=0.05)
    window.redo()
    assert width() == pytest.approx(big, rel=0.05)
    window.remove_step(0)  # the pipeline editor (O02)
    assert width() == pytest.approx(small, rel=0.05)
    window.undo()
    window.walk_history(0)  # the History list (H05)
    assert width() == pytest.approx(small, rel=0.05)


def test_bad_edit_shows_warning(window, h2o_file, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    window.open_file(h2o_file)
    window.set_selection([0])
    window.replace_selected("Qq")
    assert shown and window.data.structure.formula == "H2O" and not window.document.can_undo


def test_supercell_dialog_and_wrap(window, tmp_path):
    from ase.build import bulk

    from lumacryst.gui.main_window import SupercellDialog

    path = tmp_path / "si.vasp"
    write(path, bulk("Si", "diamond", a=5.43), format="vasp")
    window.open_file(path)
    dlg = SupercellDialog(2)
    for sp, v in zip(dlg.spins, (2, 2, 3), strict=True):
        sp.setValue(v)
    assert dlg.repeat() == (2, 2, 3) and "24 atoms" in dlg.preview.text()
    from lumacryst.pipeline.steps import Supercell

    window.apply_step(Supercell(dlg.repeat()))
    assert len(window.data.structure) == 24
    window.actions["build.wrap"].trigger()
    assert window.document.undo_label == "Wrap atoms into cell"


# --- adsorption sites panel ---------------------------------------------------------
@pytest.fixture
def pt111_file(tmp_path):
    from ase.build import fcc111

    path = tmp_path / "Pt111.vasp"
    write(path, fcc111("Pt", (3, 3, 3), vacuum=8.0), format="vasp")
    return path


def _markers(window):
    return [b for b in window.graph.render_scene.spheres if b.role == "site"]


def _preview(window):
    return [b for b in window.graph.render_scene.spheres if b.role == "preview"]


def test_adsorption_panel_shows_and_filters_sites(window, pt111_file):
    window.open_file(pt111_file)
    assert window.actions["surface.sites"].isEnabled()
    panel = window.show_adsorption_panel()
    assert panel.isVisible() and len(panel.sites) == 9 + 27 + 9 + 9
    assert len(_markers(window)[0]) == 54
    panel.kind_checks["bridge"].setChecked(False)
    assert len(_markers(window)[0]) == 27
    assert not panel.kind_checks["4fold"].isVisible()  # no 4-fold sites on (111)
    panel.kind_checks["bridge"].setChecked(True)
    panel.close()
    window.refresh()
    assert _markers(window) == []


def test_subsurface_and_bottom_face_sites(window, pt111_file):
    """R46: the voids between the first and second layers, on either face."""
    window.open_file(pt111_file)
    panel = window.show_adsorption_panel()
    try:
        _subsurface_checks(window, panel)
    finally:  # the panel is kept between tests: leave it as it was
        panel.face.setCurrentIndex(0)
        panel.depth.setCurrentIndex(0)
        panel.adsorbate.setCurrentText("CO")
        panel.target.setCurrentIndex(0)
        panel.close()


def _subsurface_checks(window, panel):
    panel.depth.setCurrentIndex(panel.depth.findData("subsurface"))
    from collections import Counter

    kinds = Counter((s.kind, s.morphology) for s in panel.sites)
    assert kinds == {("octahedral", "under an fcc hollow"): 9,
                     ("tetrahedral", "under an hcp hollow"): 9,
                     ("tetrahedral", "under a top atom"): 9}  # fmt: skip
    assert "first subsurface layer, below the top face" in panel.info.text()
    assert panel.kind_checks["octahedral"].isVisible() and not panel.kind_checks["fcc"].isVisible()
    assert len(_markers(window)[0]) == 27
    panel.adsorbate.setCurrentText("H")
    panel.target.setCurrentIndex(panel.target.findData("octahedral"))
    site = panel.sites[panel.current]
    step = panel.step_for()
    assert step.height == 0.0 and window.apply_step(step)
    s = window.data.structure
    h = s.positions[s.symbols.index("H")]
    assert np.allclose(h, site.position, atol=1e-9)
    pt = s.positions[[k for k, e in enumerate(s.symbols) if e == "Pt"]]
    from ase.geometry import get_distances

    _, d = get_distances([h], pt, cell=s.cell, pbc=s.pbc)
    assert np.sort(d[0])[:6] == pytest.approx([2.77 / np.sqrt(2)] * 6, abs=0.02)
    assert panel.occupied.sum() == 1 and "1 occupied" in panel.info.text()
    window.undo()
    panel.face.setCurrentIndex(panel.face.findData("bottom"))
    assert len(panel.sites) == 27 and all(site.normal[2] < 0 for site in panel.sites)
    panel.depth.setCurrentIndex(panel.depth.findData("surface"))
    assert len(panel.sites) == 54 and "bottom surface" in panel.info.text()


def test_click_marker_places_adsorbate_and_undo(window, pt111_file):
    from PySide6.QtWidgets import QApplication

    window.open_file(pt111_file)
    panel = window.show_adsorption_panel()
    window.view_along(2)  # top view
    panel.adsorbate.setCurrentText("CO")
    window.canvas.force_draw()
    QApplication.processEvents()
    mk = _markers(window)[0]
    j = next(j for j, k in enumerate(mk.ids) if panel.sites[k].kind == "fcc")
    site = panel.sites[mk.ids[j]]
    p = np.append(mk.centers[j], 1.0)
    ndc = window.camera.camera_matrix @ p
    ndc = ndc[:3] / ndc[3]
    w, h = window.canvas.get_logical_size()
    x, y = (ndc[0] + 1) / 2 * w, (1 - ndc[1]) / 2 * h
    window.click(x, y, button=1)
    # The first click only moves the preview there: nothing is added yet.
    assert len(window.data.structure) == 27 and panel.current == mk.ids[j]
    assert len(_preview(window)[0]) == 2
    window.canvas.force_draw()
    QApplication.processEvents()
    window.click(x, y, button=1)  # the second click on the same spot places

    s = window.data.structure
    assert s.symbols.count("C") == 1 and s.symbols.count("O") == 1
    c = s.positions[s.symbols.index("C")]
    assert c[2] == pytest.approx(site.position[2] + 1.3, abs=1e-6)  # default fcc height
    assert window.document.undo_label == "Add CO at fcc site"
    assert panel.occupied.sum() >= 1  # the site is now marked occupied
    n_markers = len(_markers(window)[0])
    assert n_markers < 54
    window.undo()
    assert len(window.data.structure) == 27 and len(_markers(window)[0]) == 54
    panel.close()


def test_adsorbate_preview_cycles_and_places(window, pt111_file):
    from PySide6.QtCore import Qt

    window.open_file(pt111_file)
    panel = window.show_adsorption_panel()
    panel.adsorbate.setCurrentText("O")
    # The preview is there from the start, on the first free site, and is not an atom.
    assert panel.current == panel.candidates()[0] and len(_preview(window)[0]) == 1
    assert len(window.data.structure) == 27
    assert panel.where.text().endswith("1 of 54") and panel.place_button.text() == "Place"
    # Choosing a site type narrows what the arrows step through.
    panel.target.setCurrentIndex(panel.target.findData("hcp"))
    hcp = panel.candidates()
    assert len(hcp) == 9 and all(panel.sites[k].kind == "hcp" for k in hcp)
    assert panel.current == hcp[0] and "1 of 9" in panel.where.text()
    panel.next.click()
    assert panel.current == hcp[1]
    panel.previous.click()
    panel.previous.click()  # wraps round
    assert panel.current == hcp[-1] and "9 of 9" in panel.where.text()
    assert panel.handle_key("ArrowRight") and panel.current == hcp[0]
    assert panel.handle_key(Qt.Key.Key_Left) and panel.current == hcp[-1]
    assert not panel.handle_key("a")
    # The preview follows the height and sits where Place then puts the atom.
    ghost = _preview(window)[0].centers[0].copy()
    site = panel.sites[panel.current]
    assert ghost[2] == pytest.approx(site.position[2] + 1.3, abs=1e-5)
    assert panel.handle_key("Enter")  # Enter places
    s = window.data.structure
    assert len(s) == 28 and s.positions[-1] == pytest.approx(ghost, abs=1e-5)
    assert window.document.undo_label == "Add O at hcp site"
    # ...and the preview has moved on to a site that is still free.
    assert len(panel.candidates()) == 8 and panel.current in panel.candidates()
    assert "8 free" in panel.target.currentText()
    assert "8 free of 9" in panel.kind_checks["hcp"].text()
    panel.done_button.click()
    assert not panel.isVisible() and _preview(window) == [] and _markers(window) == []


def test_adsorbate_fill_is_one_step(window, pt111_file):
    window.open_file(pt111_file)
    panel = window.show_adsorption_panel()
    panel.adsorbate.setCurrentText("CO")
    panel.target.setCurrentIndex(panel.target.findData("fcc"))
    panel.fill.setChecked(True)
    assert len(panel.chosen()) == 9 and panel.place_button.text() == "Place 9"
    assert len(_preview(window)[0]) == 18 and "1.00 ML" in panel.summary.text()
    # Kept apart, the layer thins out, and the arrows move it to another registry.
    panel.spacing.setValue(4.0)
    first = panel.chosen()
    assert len(first) == 3 and "0.33 ML" in panel.summary.text()
    panel.next.click()
    assert len(panel.chosen()) == 3 and set(panel.chosen()) != set(first)
    assert window.place_previewed()
    s = window.data.structure
    assert s.symbols.count("C") == 3 and window.document.undo_label == "Add 3 CO at fcc sites"
    carbon = s.positions[[i for i, x in enumerate(s.symbols) if x == "C"]]
    cell = s.cell
    for i in range(3):
        for j in range(i):
            d = carbon[i] - carbon[j]
            f = np.linalg.solve(cell.T, d)
            f[:2] -= np.round(f[:2])
            assert np.linalg.norm(f @ cell) >= 4.0
    # A second fill keeps its distance from what is already there.
    assert all(
        np.linalg.norm(np.asarray(panel.sites[k].position)[:2] - c[:2]) >= 2.0
        for k in panel.chosen() for c in carbon
    )  # fmt: skip
    window.undo()  # one Undo takes the whole fill off
    assert len(window.data.structure) == 27
    # With nothing left to place on, Place is off and says why.
    panel.fill.setChecked(False)
    for cb in panel.kind_checks.values():
        cb.setChecked(False)
    assert panel.chosen() == [] and not panel.place_button.isEnabled()
    assert not window.place_previewed() and _preview(window) == []
    panel.close()


def test_adsorption_panel_explains_non_slab(window, h2o_file):
    window.open_file(h2o_file)
    assert not window.actions["surface.sites"].isEnabled()
    panel = window.show_adsorption_panel()  # e.g. still open from before
    assert panel.sites == [] and "slab" in panel.info.text().lower()
    panel.close()


# --- builders, fixing, export ------------------------------------------------------
def test_bulk_dialog_preview_and_params():
    from PySide6.QtWidgets import QDialogButtonBox

    from lumacryst.gui.builder_dialogs import BulkDialog

    dlg = BulkDialog()
    ok = dlg.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok.isEnabled() and "Pt" in dlg.preview.text()
    assert dlg.a.value() == pytest.approx(3.92)  # reference lattice constant
    dlg.name.setText("NaCl")
    dlg.structure.setCurrentIndex(dlg.structure.findData("perovskite"))
    assert not ok.isEnabled()  # NaCl is not ABO3
    dlg.structure.setCurrentIndex(dlg.structure.findData("rocksalt"))
    dlg.auto.setChecked(False)
    dlg.a.setValue(5.64)
    assert ok.isEnabled()
    assert dlg.params() == {
        "name": "NaCl",
        "crystalstructure": "rocksalt",
        "cubic": False,
        "a": 5.64,
    }


def test_surface_and_cleave_dialogs(window):
    from lumacryst.gui.builder_dialogs import CleaveDialog, SurfaceDialog

    s = SurfaceDialog()
    s.surface.setCurrentIndex(s.surface.findData("fcc211"))
    s.nx.setValue(2)  # fcc(211) needs a multiple of 3 along a
    assert "multiple of 3" in s.preview.text()
    s.nx.setValue(3)
    assert "atoms" in s.preview.text()

    from ase.build import bulk

    c = CleaveDialog(bulk("NaCl", "rocksalt", a=5.64))
    assert c.terminations.count() >= 1 and "polar" in c.terminations.item(0).text()
    c.nx.setValue(2)
    assert c.params()["repeat"] == (2, 1)
    # Where the slab sits: centred unless asked, and the typed vacuum is the one made.
    assert c.params()["position"] == "centre" and c.params()["exact_vacuum"] is True
    c.position.setCurrentIndex(c.position.findData("bottom"))
    assert c.params()["position"] == "bottom"
    assert "position" not in s.params()  # a centred surface is saved as it always was
    s.position.setCurrentIndex(s.position.findData("bottom"))
    assert s.params()["position"] == "bottom" and "atoms" in s.preview.text()


def test_build_cleave_fix_export_workflow(window, tmp_path):
    assert window.build_new("bulk", name="Pt", crystalstructure="fcc", a=3.92)
    assert "bulk" in window.status_label.text()
    assert window.actions["surface.cleave"].isEnabled()
    from lumacryst.pipeline.steps import CleaveSlab

    window.apply_step(CleaveSlab((1, 1, 1), 8.0, 15.0, 0, (2, 2), True))
    assert "slab" in window.status_label.text()
    from lumacryst.pipeline.steps import FixLayers

    window.apply_step(FixLayers(2))
    assert "8 fixed" in window.status_label.text()
    # Fixed atoms drawn muted (spheres map to atoms through their ids).
    batch = window.graph.render_scene.spheres[0]
    fixed = window.data.structure.fixed[batch.ids]
    assert batch.colors[fixed, 0].mean() < batch.colors[~fixed, 0].mean()

    window.set_selection([len(window.data.structure) - 1])
    window.actions["build.fix"].trigger()
    assert window.data.structure.fixed.sum() == 9
    window.set_selection([len(window.data.structure) - 1])
    window.actions["build.fix"].trigger()  # toggles back
    assert window.data.structure.fixed.sum() == 8

    out = window.export_structure(tmp_path / "POSCAR")
    assert out is not None and "Selective dynamics" in out.read_text()


def test_build_bad_parameters_warn(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    assert not window.build_new("surface", surface="fcc211", symbol="Pt", size=(2, 2, 3))
    assert shown


# --- periodic display ----------------------------------------------------------------
def test_boundary_complete_and_repeat_tools(window, tmp_path):
    from ase.build import bulk

    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    window.open_file(path)
    spheres = lambda: window.graph.render_scene.n_spheres  # noqa: E731
    assert window.actions["view.boundary"].isChecked() and spheres() == 27
    assert not window.actions["view.complete"].isChecked()  # automatic: off for bulk
    window.actions["view.boundary"].trigger()
    assert not window.style_.boundary and spheres() == 8
    window.set_style(repeat=(2, 1, 1))
    assert spheres() == 16
    window.set_style(repeat=(1, 1, 1), boundary=True)
    window.actions["view.complete"].trigger()
    assert window.style_.complete_bonds is True and spheres() > 27
    window.set_style(complete_bonds=None)
    assert len(window.data.structure) == 8  # display only: the structure is unchanged


def test_clicking_an_image_selects_its_atom(window, tmp_path):
    from ase.build import bulk
    from PySide6.QtWidgets import QApplication

    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    window.open_file(path)
    window.set_style(mode="space-filling")
    window.view_along(2)
    window.canvas.force_draw()
    QApplication.processEvents()
    b = window.graph.render_scene.spheres[0]
    # Pick the image instance (not the home one) of some atom that is drawn twice.
    ids, counts = np.unique(b.ids, return_counts=True)
    atom = int(ids[counts > 1][0])
    k = np.flatnonzero(b.ids == atom)[-1]
    p = np.append(b.centers[k], 1.0)
    ndc = window.camera.camera_matrix @ p
    ndc = ndc[:3] / ndc[3]
    w, h = window.canvas.get_logical_size()
    hit = window.pick_atom((ndc[0] + 1) / 2 * w, (1 - ndc[1]) / 2 * h)
    assert hit is not None and 0 <= hit < len(window.data.structure)
    window.set_style(mode="ball-and-stick")


def test_path_trace_dialog_renders_and_saves(window, h2o_file, tmp_path):
    if not _mitsuba_installed():
        pytest.skip("Mitsuba not installed")
    from PIL import Image

    from lumacryst.render.pathtrace.mitsuba_backend import PathTraceSettings

    window.open_file(h2o_file)
    assert window.actions["render.pathtrace"].isEnabled()
    window.actions["render.pathtrace"].trigger()
    dlg = window._pathtrace
    assert dlg is not None and dlg.isVisible()
    s = dlg.settings()
    assert s.spp == 64 and s.material == "glossy" and s.background == (1, 1, 1, 1)
    dlg.background.setCurrentText("Transparent")
    assert dlg.settings().background is None

    worker = dlg.start(settings=PathTraceSettings(size=(64, 48), spp=4, background=None))
    assert worker is not None and not dlg.render_button.isEnabled()
    assert dlg.wait(300)
    assert dlg.image is not None and dlg.image.shape == (48, 64, 4)
    assert dlg.save_button.isEnabled() and "Done" in dlg.status.text()
    out = dlg.save(tmp_path / "pt.png")
    assert Image.open(out).size == (64, 48)

    # Stopping mid-render leaves the previous image in place.
    dlg.start(settings=PathTraceSettings(size=(320, 240), spp=4096))
    dlg.stop()
    assert dlg.wait(300)
    assert dlg.status.text() == "Stopped." and dlg.image.shape == (48, 64, 4)
    assert dlg.render_button.isEnabled()

    window.actions["render.pathtrace"].trigger()  # reuses the same dialog
    assert window._pathtrace is dlg
    assert dlg.lighting.currentData() == window.style_.lighting  # the style sets it
    dlg.close()


@pytest.fixture
def chgcar_file(tmp_path):
    from ase.build import bulk
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp.outputs import VolumetricData

    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    n = 32
    f = np.arange(n) / n
    x, y, z = np.meshgrid(f, f, f, indexing="ij")
    wave = np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y) * np.cos(2 * np.pi * z)
    v = atoms.get_volume()
    path = tmp_path / "CHGCAR"
    data = {"total": (1.0 + 0.8 * wave) * v, "diff": 0.3 * wave * v}
    VolumetricData(AseAtomsAdaptor.get_structure(atoms), data).write_file(str(path))
    return path


def test_isosurface_panel(window, chgcar_file, h2o_file):
    assert window.open_file(chgcar_file)
    panel = window.iso_panel
    assert panel is not None and panel.isVisible() and panel.isEnabled()
    assert window.actions["elec.charge"].isEnabled()
    assert "charge grid 32×32×32" in window.status_label.text()
    assert "Electrons: " in panel.info.text()
    meshes = window.graph.render_scene.meshes
    assert len(meshes) == 1  # density: one positive surface

    # Moving the level changes the surface (after the debounce).
    before = len(meshes[0])
    panel.slider.setValue(900)
    panel.flush()
    assert window.style_.iso.level == pytest.approx(panel.value.value())
    assert len(window.graph.render_scene.meshes[0]) != before

    # Signed data: two lobes, and the moment is reported.
    panel.channel.setCurrentIndex(panel.channel.findData("magnetization"))
    panel.flush()
    assert window.style_.iso.channel == "magnetization" and window.style_.iso.signed
    assert len(window.graph.render_scene.meshes) == 2
    assert "Total moment" in panel.info.text()
    panel.opacity.setValue(100)
    panel.flush()
    assert window.graph.render_scene.meshes[0].color[3] == pytest.approx(1.0)
    panel.set_colour("positive_color", (1.0, 0.0, 0.0))
    assert window.graph.render_scene.meshes[0].color[:3] == (1.0, 0.0, 0.0)

    panel.show_box.setChecked(False)
    assert window.graph.render_scene.meshes == []
    panel.show_box.setChecked(True)

    # A structure without a grid disables the panel and the volumetric tools.
    window.open_file(h2o_file)
    assert not panel.isEnabled() and window.graph.render_scene.meshes == []
    assert not window.actions["elec.charge"].isEnabled()


def test_electronic_window(window, tmp_path, h2o_file):
    from pathlib import Path

    data = Path(__file__).parent / "data" / "vasp"
    assert window.open_file(data / "si_bands" / "vasprun.xml.gz")
    # Opening DFT output must NOT throw the window up by itself: it covers the
    # structure the user opened the file to look at, and decides for them that
    # bands are what they wanted. Reported from real use.
    assert window.electronic_window is None
    assert "Indirect gap 0.614 eV" in window.status_label.text()

    w = window.show_electronic()  # Electronic → Band Structure does open it
    assert w is not None and w.isVisible()
    assert "Indirect gap 0.614 eV" in w.summary.text() and "non-magnetic" in w.summary.text()
    assert [w.kind.itemData(i) for i in range(w.kind.count())] == ["bands"]
    assert not w.spin.isEnabled()  # non-magnetic: one set of bands
    assert window.actions["elec.bands"].isEnabled() and window.actions["elec.gap"].isEnabled()

    assert w.load_dos(data / "si_indirect" / "vasprun.xml.gz")
    assert w.kind.currentData() == "both" and len(w.figure.axes) == 2
    w.set_projections(["Si p"])
    assert w.settings().projections == ("Si p",)
    w.emin.setValue(-2)
    assert w.figure.axes[0].get_ylim()[0] == pytest.approx(-2)
    png = w.export_figure(tmp_path / "si.png", dpi=72)
    assert png.stat().st_size > 5000
    assert w.export_data(tmp_path / "si.csv", "bands").exists()

    # An edit that keeps the cell keeps the window (and the added DOS).
    window.apply_step(__import__("lumacryst.pipeline.steps", fromlist=["Wrap"]).Wrap())
    assert w.isVisible() and w.kind.currentData() == "both"

    assert window.open_file(data / "lifepo4_spin" / "vasprun.xml.gz")
    assert w.spin.isEnabled() and "magnetic" in w.summary.text()
    assert [w.kind.itemData(i) for i in range(w.kind.count())] == ["dos"]

    window.open_file(h2o_file)
    assert not w.isVisible() and not window.actions["elec.bands"].isEnabled()


def test_brillouin_zone_and_masses(window, tmp_path, h2o_file):
    from pathlib import Path

    from ase.build import bulk

    data = Path(__file__).parent / "data" / "vasp"
    assert window.open_file(data / "si_bands" / "vasprun.xml.gz")
    assert window.actions["elec.bz"].isEnabled()
    assert window.actions["elec.effective_mass"].isEnabled()
    window.actions["elec.bz"].trigger()
    bz = window.brillouin_window
    assert bz.isVisible() and bz.source.currentData() == "calculation"
    assert bz.kpath.text == "Γ–X–W–K–Γ–L–U–W–L–K|U–X"
    assert not bz.save_cell_button.isEnabled() and bz.warning.text() == ""
    bz.divisions.setValue(20)
    kpoints = bz.save_kpoints(tmp_path / "KPOINTS")
    assert kpoints.read_text().splitlines()[1].strip() == "20"
    assert bz.export_figure(tmp_path / "bz.png", dpi=60).stat().st_size > 3000

    window.actions["elec.effective_mass"].trigger()
    masses = window.electronic_window._masses_dialog
    assert masses.isVisible() and masses.table.rowCount() == 10
    assert masses.table.isColumnHidden(2)  # non-magnetic: no spin column
    assert "along Γ–X" in masses.as_text()

    # A conventional cell: the standard path belongs to the primitive cell.
    path = tmp_path / "Si.cif"
    from ase.io import write

    write(path, bulk("Si", "diamond", a=5.43, cubic=True))
    window.open_file(path)
    window.actions["elec.bz"].trigger()
    from lumacryst.analysis.kpath import CONVENTIONS

    assert bz.source.currentData() == "setyawan_curtarolo"
    # one entry per convention; no "from the calculation" entry without bands
    assert bz.source.count() == len(CONVENTIONS)
    assert "standard primitive cell" in bz.warning.text()
    assert bz.save_cell_button.isEnabled()
    poscar = bz.save_cell(tmp_path / "POSCAR")
    from ase.io import read

    assert len(read(poscar, format="vasp")) == 2
    bz.source.setCurrentIndex(bz.source.findData("hinuma"))
    assert bz.kpath.convention == "hinuma" and "Γ" in bz.kpath.text

    window.open_file(h2o_file)
    assert not window.actions["elec.bz"].isEnabled()


def test_vasp_inputs_window(window, tmp_path, h2o_file):
    import sys
    from pathlib import Path

    from pymatgen.core import Lattice
    from pymatgen.core import Structure as PS

    sys.path.insert(0, str(Path(__file__).parent))
    from fake_potcars import make_library

    src = tmp_path / "NiO.cif"
    PS.from_spacegroup("Fm-3m", Lattice.cubic(4.17), ["Ni", "O"],
                       [[0, 0, 0], [0.5, 0.5, 0.5]]).to(filename=str(src))  # fmt: skip
    assert window.open_file(src)
    assert window.actions["elec.vasp_inputs"].isEnabled()
    window.actions["elec.vasp_inputs"].trigger()
    w = window.vasp_window
    assert w.isVisible() and "POTCAR.spec" in w.status.text()  # no library yet
    assert "LDAUU = 6.2 0" in w.incar_view.toPlainText()

    assert w.set_library(make_library(tmp_path / "pots"))
    assert "POTCAR and README" in w.status.text()
    assert w.table.item(0, 2).text() == "370"  # Ni_pv ENMAX from the (fake) header
    w.kspacing.setValue(0.4)
    assert w.mesh_label.text().startswith("mesh ")

    # Edit the INCAR by hand; it is written as edited.
    w.incar_view.setPlainText(w.incar_view.toPlainText() + "NCORE = 4\n")
    written = w.write(tmp_path / "out")
    assert "NCORE = 4" in (written[0] / "INCAR").read_text()
    assert (written[0] / "POTCAR").is_file()

    # Antiferromagnetic orders of the conventional NiO cell; type II is the real one.
    assert w.order.isEnabled() and w.order.count() > 2
    k = next(i for i in range(w.order.count()) if w.order.itemText(i).startswith("Type II"))
    w.order.setCurrentIndex(k)
    assert "Type II (fcc) order" in w.incar_view.toPlainText()
    assert len(w.files[0].structure) == 16 and "Magnetic order" in w.notes_view.toPlainText()
    w.spin.setCurrentIndex(w.spin.findData("off"))
    assert not w.order.isEnabled() and "ISPIN = 1" in w.incar_view.toPlainText()
    w.spin.setCurrentIndex(w.spin.findData("auto"))

    # A new window finds the remembered library.
    window.vasp_window = None
    window.actions["elec.kpoints"].trigger()
    w = window.vasp_window
    assert w.library is not None
    w.task.setCurrentIndex(w.task.findData("bands"))
    assert w.folder.count() == 2 and w.incar_view.isReadOnly()

    window.open_file(h2o_file)
    assert window.actions["elec.vasp_inputs"].isEnabled()  # molecules are fine (Γ only)


def test_slices_window(window, chgcar_file, h2o_file, tmp_path):
    assert window.open_file(chgcar_file)
    assert window.actions["elec.slices"].isEnabled()
    window.actions["elec.slices"].trigger()
    w = window.slices_window
    assert w.isVisible() and w.slice is not None
    assert [m.role for m in window.graph.render_scene.meshes].count("plane") == 1
    w.h.setValue(1)
    w.k.setValue(1)
    w.l.setValue(1)
    w.position.setValue(0.5)
    w.recompute()
    assert w.slice.plane.hkl == (1, 1, 1) and w.position_slider.value() == 500
    assert "d =" in w.distance.text()
    w.channel.setCurrentIndex(w.channel.findData("magnetization"))
    w.contours.setValue(5)
    w.recompute()
    assert w.figure.axes[0].get_images()[0].norm.vmin < 0
    w.auto_range.setChecked(False)
    assert w.vmin.isEnabled() and w.vmin.value() < 0
    assert w.export_figure(tmp_path / "s.png", dpi=60).stat().st_size > 3000
    # the resolution chosen sets the picture's size; the file type chosen wins (22 Dec)
    from PIL import Image

    from lumacryst.gui import slices_window as sw

    w.resolution.setCurrentIndex(w.resolution.findData(2))
    two = Image.open(w.export_figure(tmp_path / "two.png")).size
    assert abs(two[0] - w.picture_size(2)[0]) <= 2 and "2×" in w.resolution.currentText()
    picked = tmp_path / "slice.png"
    monkey = {"path": str(picked), "filter": "PDF (*.pdf)"}
    original = sw.QFileDialog.getSaveFileName
    sw.QFileDialog.getSaveFileName = staticmethod(
        lambda *a, **k: (monkey["path"], monkey["filter"])
    )
    try:
        w.export_dialog()
    finally:
        sw.QFileDialog.getSaveFileName = original
    assert (tmp_path / "slice.pdf").read_bytes()[:4] == b"%PDF" and not picked.exists()
    assert w.export_csv(tmp_path / "s.csv").exists()
    w.show_in_3d.setChecked(False)
    w.recompute()
    assert "plane" not in [m.role for m in window.graph.render_scene.meshes]
    w.show_in_3d.setChecked(True)
    w.recompute()
    w.hide()
    assert "plane" not in [m.role for m in window.graph.render_scene.meshes]
    window.open_file(h2o_file)
    assert not window.actions["elec.slices"].isEnabled()


def _mitsuba_installed() -> bool:
    """Checked without importing it: tests must not load Dr.Jit in-process."""
    import importlib.util

    return importlib.util.find_spec("mitsuba") is not None


def test_magnetism_window(window, h2o_file, tmp_path):
    data = Path(__file__).parent / "data" / "vasp"
    window.open_file(h2o_file)
    assert not window.actions["elec.magnetism"].isEnabled()
    assert window.open_file(data / "nio_soc" / "OUTCAR.gz")
    assert window.actions["elec.magnetism"].isEnabled()
    assert "arrow" in [m.role for m in window.graph.render_scene.meshes]
    window.actions["elec.magnetism"].trigger()
    w = window.magnetism_window
    assert w.isVisible() and "Antiferromagnetic" in w.summary.text()
    assert w.table.rowCount() == 4 and w.table.horizontalHeaderItem(5).text() == "mz (μB)"
    w.table.cellClicked.emit(1, 0)
    assert window.selection == {1}
    w.show_arrows.setChecked(False)
    assert "arrow" not in [m.role for m in window.graph.render_scene.meshes]
    w.show_arrows.setChecked(True)
    w.scale.setValue(1.0)
    assert window.style_.moment_scale == 1.0
    assert w.export_csv(tmp_path / "m.csv").read_text().startswith("#,element")
    # A quenched run: flagged in the check line and in the table
    assert window.open_file(data / "fe_monomer" / "OUTCAR.gz")
    assert "quenched" in w.check.text() and w.rows[0][-1] == "quenched"
    # Edits that keep the atoms keep the moments; data without moments hides the window
    window.open_file(h2o_file)
    assert not w.isVisible()
    w.scale.setValue(0.0)


def test_potential_window(window, h2o_file, tmp_path):
    locpot = Path(__file__).parent / "data" / "vasp" / "dy_slab" / "LOCPOT.gz"
    assert window.open_file(locpot)
    assert window.actions["elec.work_function"].isEnabled()
    window.actions["elec.work_function"].trigger()
    w = window.potential_window
    assert w.isVisible() and w.axis.currentData() == 2
    assert "Φ = 3.18" in w.summary.text() and "OUTCAR.gz" in w.fermi_source.text()
    assert w.window_.value() == pytest.approx(2.869, abs=0.01) and w.macro is not None
    w.auto_fermi.setChecked(False)
    w.fermi.setValue(1.0)
    assert "Φ = 2.243" in w.summary.text()
    w.auto_fermi.setChecked(True)
    assert w.fermi.value() == pytest.approx(0.0603)
    w.axis.setCurrentIndex(0)  # no vacuum along a
    assert "not a slab" in w.summary.text() and w.avg is not None
    assert w.export_csv(tmp_path / "p.csv").exists()
    assert w.export_figure(tmp_path / "p.png", dpi=60).stat().st_size > 3000
    window.open_file(h2o_file)
    assert not w.isVisible() and not window.actions["elec.work_function"].isEnabled()


def test_difference_dialog(window, tmp_path):
    from ase.build import fcc111

    from lumacryst.core.data import Structure, VolumetricGrid
    from lumacryst.gui.difference_dialog import DifferenceDialog
    from lumacryst.io.volumetric import write_volumetric

    slab = Structure.from_ase(fcc111("Pt", (1, 1, 3), a=3.92, vacuum=5.0))
    paths = {}
    for name, value in (("AB", 3.0), ("A", 1.0), ("B", 1.5), ("bad", 1.0)):
        shape = (4, 4, 30) if name != "bad" else (4, 4, 32)
        g = VolumetricGrid({"density": np.full(shape, value)}, slab.cell, kind="charge")
        paths[name] = write_volumetric(tmp_path / f"CHGCAR_{name}", slab, g)
    assert window.open_file(paths["AB"])
    assert window.actions["elec.difference"].isEnabled()
    d = DifferenceDialog(window.data, window)
    ok = d.buttons.button(d.buttons.StandardButton.Ok)
    assert not ok.isEnabled()
    d.add_file(paths["bad"])
    assert not ok.isEnabled() and "NGXF" in d.report.text()
    d.table.selectRow(0)
    d.remove_selected()
    d.add_file(paths["A"])
    d.add_file(paths["B"])
    assert ok.isEnabled() and d.report.text().startswith("Electrons:")
    assert window.apply_step(d.step())
    assert window.data.volumetric.names[0] == "difference"
    assert np.allclose(window.data.volumetric["difference"], 0.5, atol=1e-5)
    # the charge displacement in the planar-average window
    w = window.show_potential()
    w.displacement.setChecked(True)
    assert w.cd is not None and "net charge" in w.summary.text()
    assert w.export_csv(tmp_path / "dq.csv").read_text(encoding="utf-8").startswith("z (Å),Δq")
    w.displacement.setChecked(False)
    window.undo()
    assert window.data.volumetric.names[0] == "density"


def test_eos_window(window, tmp_path):
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from PySide6.QtCore import Qt

    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    frames = []
    for f in np.linspace(0.94, 1.06, 7):
        a = cu.copy()
        a.set_cell(cu.cell[:] * f ** (1 / 3), scale_atoms=True)
        a.calc = EMT()
        a.calc = SinglePointCalculator(a, energy=a.get_potential_energy())
        frames.append(a)
    write(tmp_path / "cu.extxyz", frames)
    cif = tmp_path / "Cu.cif"
    cu.write(cif)
    assert window.open_file(cif)
    assert window.actions["elec.eos"].isEnabled()
    window.actions["elec.eos"].trigger()
    w = window.eos_window
    w.add_paths([tmp_path / "cu.extxyz", tmp_path / "nothing.csv"])
    assert w.table.rowCount() == 7 and "Skipped" in w.summary.text()
    assert w.result is not None and w.result.lattice["abc"][0] == pytest.approx(3.59, abs=0.01)
    w.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    assert len(w.used_points()) == 6 and w.result is not None
    w.form.setCurrentIndex(w.form.findData("vinet"))
    assert "Vinet" in w.summary.text()
    written = w.write_inputs(tmp_path / "strained")
    assert len(written) == 7 and "Wrote 7 folders" in w.summary.text()
    w.add_folder(tmp_path / "strained")  # no finished runs there
    assert w.table.rowCount() == 7
    assert w.export_csv(tmp_path / "e.csv").exists()
    assert w.export_figure(tmp_path / "e.png", dpi=60).stat().st_size > 3000
    w.table.selectRow(0)
    w.remove_selected()
    assert w.table.rowCount() == 6


def test_elastic_window(window, tmp_path):
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from PySide6.QtCore import Qt

    from lumacryst.core.data import Structure
    from lumacryst.io.elastic import deformed_structures

    cu = bulk("Cu", "fcc", a=3.59, cubic=True)
    frames = []
    for _n, _e, s in deformed_structures(Structure.from_ase(cu)):
        a = s.to_ase()
        a.calc = EMT()
        a.calc = SinglePointCalculator(a, energy=a.get_potential_energy(), stress=a.get_stress())
        frames.append(a)
    write(tmp_path / "s.extxyz", frames)
    cif = tmp_path / "Cu.cif"
    cu.write(cif)
    assert window.open_file(cif)
    assert window.actions["elec.elastic"].isEnabled()
    window.actions["elec.elastic"].trigger()
    w = window.elastic_window
    w.add_paths([tmp_path / "s.extxyz", tmp_path / "nothing.extxyz"])
    assert w.table.rowCount() == 24 and "Skipped" in w.summary.toPlainText()
    assert w.result is not None and w.result.stable
    assert w.result.matrix[0, 0] == pytest.approx(172.5, abs=1.5)
    assert "residual stress is assumed" in w.summary.toPlainText()
    for r in range(4):  # drop every xx strain: the fit must refuse
        w.table.item(r, 0).setCheckState(Qt.CheckState.Unchecked)
    assert w.result is None
    for r in range(4):
        w.table.item(r, 0).setCheckState(Qt.CheckState.Checked)
    assert w.result is not None
    w.plane.setCurrentIndex(w.plane.findData("xz"))
    assert len(w.figure.axes) == 2
    written = w.write_inputs(tmp_path / "strained")
    assert len(written) == 25 and "Wrote 25 folders" in w.summary.toPlainText()
    assert w.export_data(tmp_path / "c.json").exists()
    assert w.export_figure(tmp_path / "e.png", dpi=60).stat().st_size > 3000
    w.table.selectRow(0)
    w.remove_selected()
    assert w.table.rowCount() == 23 and w.result is not None


def test_thermo_window(window, tmp_path):
    from test_thermo import H2O, outcar_block, water

    (tmp_path / "OUTCAR").write_text(outcar_block([*H2O, 20.0, 10.0, 5.0, 4.0, 2.0], [30.0]))
    xyz = tmp_path / "h2o.xyz"
    water().write(xyz)
    window.actions["surface.free_energy"].trigger()
    w = window.thermo_window
    assert w.result is None and "Open the OUTCAR" in w.summary.toPlainText()
    assert w.load(tmp_path / "OUTCAR")
    assert "9 modes" in w.source.text()
    assert w.result is not None and w.result.model == "adsorbate" and len(w.scan) == 100
    w.model.setCurrentIndex(w.model.findData("gas"))
    assert "needs its structure" in w.summary.toPlainText()  # nothing open, no atoms
    assert window.open_file(xyz)
    assert w.result is not None and w.result.symmetry_number == 2
    w.pressure.setValue(1e5)
    assert w.result.entropy * 96485.332 == pytest.approx(188.84, abs=0.5)
    w.use_floor.setChecked(True)
    w.freqs.setPlainText("3657\n1595\n3756\n40\n30\n20\n10\n5\n1")
    assert "Molecule from the open structure" in w.summary.toPlainText()
    w.model.setCurrentIndex(w.model.findData("adsorbate"))
    assert "raised to 50" in w.summary.toPlainText()
    assert w.export_csv(tmp_path / "t.csv").exists()
    assert w.export_figure(tmp_path / "t.png", dpi=60).stat().st_size > 3000
    assert w.load(tmp_path / "nothing") is False


def test_save_and_open_project(window, tmp_path, monkeypatch):
    from dataclasses import replace

    from ase.build import bulk
    from PySide6.QtWidgets import QMessageBox

    from lumacryst.pipeline.steps import Supercell
    from lumacryst.visual.build import Style

    cif = tmp_path / "Cu.cif"
    bulk("Cu", "fcc", a=3.6, cubic=True).write(cif)
    assert window.open_file(cif)
    assert window.windowTitle() == "Cu.cif — LumaCryst" and not window.is_modified
    assert window.actions["file.save"].isEnabled()
    window.apply_step(Supercell((2, 1, 1)))
    assert window.is_modified and window.windowTitle().startswith("Cu.cif *")
    window.style_ = replace(window.style_, mode="space-filling", repeat=(1, 2, 1))
    window.refresh()
    window.camera.local.position = (1.0, 2.0, 30.0)
    target = tmp_path / "session.lumacryst"
    assert window.save_project(target)
    assert window.windowTitle() == "session.lumacryst — LumaCryst" and not window.is_modified
    window.undo()
    assert window.is_modified
    window.redo()
    assert not window.is_modified  # back at the saved state

    window.style_ = Style()  # changes, then open the project again
    assert window.open_file(cif)  # confirm_discard is off in this fixture
    assert window.open_file(target)
    assert len(window.data.structure) == 8 and window.style_.mode == "space-filling"
    assert window.style_.repeat == (1, 2, 1) and window.project_path == target
    assert np.allclose(window.camera.local.position, (1.0, 2.0, 30.0))
    assert window.document.can_undo  # the supercell step can be undone after opening
    assert "each can be undone" in window.statusBar().currentMessage()

    # unsaved changes are asked about when their tab closes: Cancel keeps the tab,
    # Save saves it first, Discard drops it
    window.confirm_discard = True
    try:
        window.apply_step(Supercell((1, 1, 2)))
        tabs = window.doc_tabs.count()
        monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Cancel)
        assert not window.close_tab() and window.doc_tabs.count() == tabs
        assert len(window.data.structure) == 16
        monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Save)
        assert window.close_tab() and window.doc_tabs.count() == tabs - 1
        assert window.open_file(target) and len(window.data.structure) == 16  # was saved
        window.apply_step(Supercell((1, 1, 2)))
        monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Discard)
        assert window.close_tab()
        assert window.open_file(target) and len(window.data.structure) == 16  # not saved
    finally:
        window.confirm_discard = False
    (tmp_path / "broken.lumacryst").write_text("not a zip")
    assert not window.open_file(tmp_path / "broken.lumacryst")


def test_measure_tool(window, h2o_file):
    from dataclasses import replace

    from lumacryst.render.realtime.view import fit_camera
    from lumacryst.visual.build import Style

    window.open_file(h2o_file)
    window.style_ = Style()  # ball-and-stick: no atom hides the centre of another
    window.refresh()
    fit_camera(window.camera, replace(window.graph.render_scene.camera, view_dir=(1, 0, 0)))
    s = window.data.structure
    o = s.symbols.index("O")
    h = [i for i, x in enumerate(s.symbols) if x == "H"]
    window.actions["analyze.measure"].trigger()
    panel = window.measure_panel
    assert window.measuring and panel.isVisible() and panel.needed == 2
    panel.set_kind(3)
    for i in (h[0], o, h[1]):
        _render(window)
        window.click(*_screen_pos(window, i), button=1)
    m = panel.current
    assert m is not None and m.kind == "angle"
    assert m.value == pytest.approx(molecule("H2O").get_angle(h[0], o, h[1]), abs=1e-4)
    assert panel.table.rowCount() == 1 and "angle" in panel.as_text()
    assert window.selection == {o, *h}
    overlay = [ls for ls in window.graph.render_scene.lines if ls.on_top]
    assert len(overlay) == 1 and len(overlay[0].points) == 4  # two dashed segments
    # the same atom twice in a row is ignored
    panel.set_kind(2)
    for i in (o, o):
        _render(window)
        window.click(*_screen_pos(window, i), button=1)
    assert len(panel.picks) == 1
    _render(window)
    window.click(2, 2, button=1)  # empty space: start again
    assert panel.picks == [] and window.selection == set()
    window.actions["analyze.measure"].trigger()  # off
    assert not window.measuring and not panel.isVisible()
    assert not [ls for ls in window.graph.render_scene.lines if ls.on_top]

    # with atoms already selected, Measure measures them in selection order
    window.set_selection([h[0]])
    window.set_selection([o], "add")
    window.actions["analyze.measure"].trigger()
    assert panel.needed == 2 and panel.current.value == pytest.approx(
        np.linalg.norm(s.positions[h[0]] - s.positions[o]))  # fmt: skip
    window.set_measure_mode(False)


def test_symmetry_window(window, tmp_path):
    from ase.build import bulk

    cif = tmp_path / "Si.cif"
    bulk("Si", "diamond", a=5.43, cubic=True).write(cif)
    assert window.open_file(cif)
    window.actions["analyze.symmetry"].trigger()
    w = window.symmetry_window
    assert w.info.number == 227 and w.table.rowCount() == 1
    assert "Fd-3m" in w.header.text()
    w.table.selectRow(0)
    assert len(window.selection) == 8
    assert w.apply_cell("primitive") and len(window.data.structure) == 2
    assert w.info.n_atoms == 2  # the window follows the edit
    window.undo()
    assert len(window.data.structure) == 8
    w.preset.setCurrentIndex(0)
    assert w.symprec.value() == pytest.approx(1e-5)
    assert w.apply_symmetrize()
    assert window.actions["build.primitive"].isEnabled()
    window.data = None
    w.set_data(None)
    assert "Open a structure" in w.header.text()


def test_display_options(window, tmp_path):
    from ase.spacegroup import crystal
    from PySide6.QtCore import Qt

    from lumacryst.visual.build import Style

    cif = tmp_path / "TiO2.cif"
    crystal(["Ti", "O"], basis=[(0, 0, 0), (0.3049, 0.3049, 0)], spacegroup=136,
            cellpar=[4.594, 4.594, 2.959, 90, 90, 90]).write(cif)  # fmt: skip
    window.style_ = Style()
    assert window.open_file(cif)
    assert window.graph.has_triad and window.actions["view.axes"].isChecked()
    window.actions["view.polyhedra"].trigger()
    assert window.style_.show_polyhedra
    assert any(m.role == "polyhedron" for m in window.graph.render_scene.meshes)
    window.actions["view.labels"].trigger()
    assert window.graph.render_scene.labels and window.graph._billboards
    _render(window)  # labels and triad face the camera without errors
    window.actions["view.axes"].trigger()
    assert not window.graph.has_triad

    window.actions["view.planes"].trigger()
    dlg = window.display_dialog
    assert dlg.tabs.tabText(dlg.tabs.currentIndex()) == "Lattice Planes"
    dlg.h.setValue(1), dlg.k.setValue(1), dlg.l.setValue(0), dlg.distance.setValue(1.0)
    assert dlg.add_plane() and window.style_.planes == ((1, 1, 0, 1.0),)
    assert dlg.planes.rowCount() == 1 and dlg.planes.item(0, 2).text().startswith("3.24")
    assert any(m.role == "lattice-plane" for m in window.graph.render_scene.meshes)
    dlg.planes.selectRow(0)
    dlg.remove_planes()
    assert window.style_.planes == ()

    centers = {dlg.centers.item(k).text(): dlg.centers.item(k) for k in range(dlg.centers.count())}
    assert centers["Ti"].checkState() == Qt.CheckState.Checked  # automatic choice shown
    centers["O"].setCheckState(Qt.CheckState.Checked)
    assert window.style_.polyhedra_centers == ("O", "Ti")
    dlg.label_mode.setCurrentIndex(dlg.label_mode.findData("element"))
    assert window.graph.render_scene.labels[0].texts[0] == "Ti"
    window.undo()  # display settings are not edits: undo does not touch them
    assert window.style_.label_mode == "element"
    assert window.is_modified  # but they are unsaved changes
    dlg.close()
    window.style_ = Style()
    window.refresh()


def test_trajectory_playback_rdf_msd(window, tmp_path):
    from ase.build import bulk
    from ase.io import write

    from lumacryst.pipeline.steps import Supercell

    base = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(2)
    rng = np.random.default_rng(0)
    images = []
    for k in range(20):
        a = base.copy()
        a.positions += rng.normal(0, 0.03, a.positions.shape) + 0.02 * k
        a.info["time"] = 5.0 * k
        images.append(a)
    path = tmp_path / "md.extxyz"
    write(path, images)
    assert window.open_file(path)
    tl = window.timeline
    assert tl.isVisible() and tl.slider.maximum() == 19
    assert window.actions["dyn.play"].isEnabled() and window.actions["dyn.msd"].isEnabled()
    tl.set_frame(7)
    assert window.document.frame == 7 and window.data.metadata["frame"] == 7
    assert np.allclose(window.data.structure.positions, images[7].positions, atol=1e-6)
    window.apply_step(Supercell((1, 1, 2)))
    tl.step.setValue(5)
    assert tl.advance() and window.document.frame == 12
    assert len(window.data.structure) == 64  # the step applies to every frame
    tl.loop.setChecked(False)
    tl.set_frame(18)
    assert not tl.advance() and window.document.frame == 18  # stops at the end
    window.actions["dyn.play"].trigger()
    assert tl.timer.isActive()
    window.actions["dyn.play"].trigger()
    assert not tl.timer.isActive()

    target = tmp_path / "md.lumacryst"
    assert window.save_project(target)
    assert window.open_file(target) and window.document.frame == 18  # the frame is saved

    w = window.show_rdf()
    assert w.n_frames == 20 and w.pairs.count() == 1
    assert w.compute() and "Cu-Cu" in w.summary.toPlainText()
    assert w.export_data(tmp_path / "rdf.csv").read_text(encoding="utf-8").startswith("r (A)")
    m = window.show_msd()
    assert m.dt.value() == pytest.approx(5.0)  # from the file's times
    assert m.compute() and "D (Å²/ps)" in m.summary.toPlainText()
    assert m.result.diffusion["all"].n_atoms == 32  # the file's frames, without steps
    assert m.export_figure(tmp_path / "msd.png", dpi=50).exists()

    h2o = tmp_path / "w.xyz"
    write(h2o, molecule("H2O"))
    assert window.open_file(h2o) and not tl.isVisible()
    assert not window.actions["dyn.msd"].isEnabled()


def test_nanoparticle_sites_and_coverage(window, tmp_path):
    from lumacryst.gui.builder_dialogs import NanoparticleDialog

    dlg = NanoparticleDialog(window)
    dlg.shape.setCurrentIndex(dlg.shape.findData("octahedron"))
    dlg.length.setValue(5)
    dlg.cutoff.setValue(2)
    assert "Pt55" in dlg.preview.text()
    params = dlg.params()
    assert params["shape"] == "octahedron" and params["cutoff"] == 2
    dlg.cutoff.setValue(3)  # too large for 5 atoms per edge
    assert not dlg.buttons.button(dlg.buttons.StandardButton.Ok).isEnabled()
    dlg.close()
    assert window.build_new("nanoparticle", **params)
    assert len(window.data.structure) == 55 and window.windowTitle().startswith("Pt octahedron")
    assert window.actions["surface.sites"].isEnabled()

    window.actions["surface.sites"].trigger()
    panel = window.adsorption
    assert len(panel.sites) == 42 + 96 + 32 + 24 and "particle" in panel.info.text()
    assert panel.morph_checks["vertex"].isVisibleTo(panel)
    k = next(i for i, s in enumerate(panel.sites) if s.kind == "4fold")
    assert window.place_at_site(k)
    assert len(window.data.structure) == 57  # CO added on the (100) facet
    window.actions["surface.identify"].trigger()
    cov = window.coverage_window
    assert cov.result is not None and cov.table.rowCount() == 1
    assert cov.table.item(0, 0).text() == "CO" and "4-fold" in cov.table.item(0, 2).text()
    cov.table.selectRow(0)
    assert window.selection == {55, 56}
    assert cov.export(tmp_path / "c.csv").read_text(encoding="utf-8").startswith("# coverage CO")
    window.undo()
    assert cov.table.rowCount() == 0  # the window follows the edit: no adsorbates left
    panel.close()


def test_editing_and_selection_tools(window, tmp_path):
    from ase.build import add_adsorbate, fcc111

    from lumacryst.gui.edit_dialogs import (
        AddAtomDialog,
        LayerDialog,
        SelectExpressionDialog,
        TransformDialog,
    )
    from lumacryst.pipeline.steps import DeleteAtoms

    slab = fcc111("Pt", (2, 2, 4), vacuum=8.0)
    add_adsorbate(slab, "O", 1.5, "fcc")
    path = tmp_path / "slab.cif"
    slab.write(path)
    assert window.open_file(path)
    o = window.data.structure.symbols.index("O")

    dlg = SelectExpressionDialog(window)
    dlg.expression.setText("element == 'Pt' and layer == 1")
    assert "4</b> of 17" in dlg.count.text() and dlg.apply()
    assert len(window.selection) == 4
    dlg.expression.setText("x +")
    assert not dlg.ok.isEnabled()
    before = set(window.selection)
    dlg.expression.setText("index <= 2")
    dlg.mode.setCurrentIndex(dlg.mode.findData("remove"))
    dlg.apply()
    assert window.selection == before - {0, 1}

    layers = LayerDialog(window)
    layers.set_checked([1, 2], adsorbates=True)
    layers.apply()
    assert len(window.selection) == 9 and o in window.selection

    window.hide_selected()
    assert window.hidden and window.selection == set()
    assert len(window.graph.render_scene.spheres[0].ids) < 17 + 30  # fewer drawn
    assert not ({o} & set(window.graph.render_scene.spheres[0].ids.tolist()))
    window.show_all()
    assert not window.hidden

    window.set_selection([o])
    t = TransformDialog(window)
    t.tabs.setCurrentIndex(0)
    t.dz.setValue(0.5)
    z0 = window.data.structure.positions[o][2]
    assert window.apply_step(t.step())
    assert window.data.structure.positions[o][2] == pytest.approx(z0 + 0.5)
    assert window.document.undo_label == "Move 1 atom"

    top = [i for i in range(16) if window.data.structure.positions[i][2] > z0 - 2.5]
    window.set_selection(top[:3])
    add = AddAtomDialog(window)
    add.element.setText("H")
    add.lift.setValue(1.0)
    step = add.step()
    assert window.apply_step(step) and window.data.structure.symbols[-1] == "H"
    centre = np.mean([window.data.structure.positions[i] for i in top[:3]], axis=0)
    assert window.data.structure.positions[-1][2] == pytest.approx(centre[2] + 1.0, abs=1e-3)

    window.set_selection([0, 1])
    window.hidden = {5}
    window.apply_step(DeleteAtoms((0,)))
    assert window.hidden == set()  # indices moved: everything shown again


def test_spacegroup_defects_and_compare(window, tmp_path):
    from ase.build import bulk

    from lumacryst.gui.builder_dialogs import SpaceGroupDialog
    from lumacryst.gui.compare_window import CompareWindow
    from lumacryst.gui.edit_dialogs import DefectDialog

    dlg = SpaceGroupDialog(window)
    assert "8 atoms" in dlg.preview.text() and "Fm-3m (225)" in dlg.preview.text()
    dlg.example.setCurrentIndex(dlg.example.findData("MgAl2O4 (spinel)"))
    assert dlg.setting.count() == 2 and dlg.setting.currentData() == 2
    assert "56 atoms" in dlg.preview.text()
    assert [dlg.sites.item(r, 4).text() for r in range(3)] == ["8", "16", "32"]
    assert not dlg.cell[1].isEnabled() and not dlg.cell[3].isEnabled()  # cubic
    dlg.add_site("Mg", "1/8", "1/8", "1/8")  # the same orbit twice
    assert not dlg.buttons.button(dlg.buttons.StandardButton.Ok).isEnabled()
    dlg.remove_site()
    dlg.example.setCurrentIndex(dlg.example.findData("NaCl (rock salt)"))
    assert window.build_new("spacegroup", **dlg.params())
    assert len(window.data.structure) == 8

    # a Cl vacancy in a 2x2x2 supercell
    d = DefectDialog(window)
    assert [d.repeat[i].value() for i in range(3)] == [2, 2, 2]
    rows = [d.sites.item(i).text() for i in range(d.sites.count())]
    assert rows[0].startswith("Na (4a)") and rows[1].startswith("Cl (4b)")
    d.sites.setCurrentRow(1)
    assert "63 atoms" in d.note.text() and d.ok.isEnabled()
    assert window.apply_defect(d.steps())
    s = window.data.structure
    assert len(s) == 63 and s.symbols.count("Cl") == 31
    assert window.document.undo_label.startswith("Vacancy")
    window.undo()
    window.undo()
    assert len(window.data.structure) == 8

    # an interstitial in the cubic site, no supercell; the new atom is selected
    d = DefectDialog(window)
    for b in d.repeat:
        b.setValue(1)
    d.kind.setCurrentIndex(d.kind.findData("interstitial"))
    assert "cubic" in d.sites.item(0).text()
    d.element.setText("Li")
    assert window.apply_defect(d.steps())
    assert window.data.structure.symbols[-1] == "Li" and window.selection == {8}

    # substitution of the selected atoms
    window.set_selection([0])
    d = DefectDialog(window)
    for b in d.repeat:
        b.setValue(1)
    d.kind.setCurrentIndex(d.kind.findData("substitution"))
    assert d.sites.item(0).text() == "The selected atoms (1)"
    d.element.setText("Na")
    assert not d.ok.isEnabled() and "already Na" in d.note.text()
    d.element.setText("K")
    assert window.apply_defect(d.steps()) and window.data.structure.symbols[0] == "K"

    # compare with the unedited crystal, then with a file
    c = CompareWindow(window)
    c.source.setCurrentIndex(c.source.findData("unedited"))
    r = c.compare()
    assert r is not None and not r.same and "2 edit(s)" in c.b_label.text()
    f = tmp_path / "nacl.vasp"
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    nacl.positions[1] += (0.2, 0, 0)
    nacl.write(f, format="vasp")
    window.undo()
    window.undo()
    c.source.setCurrentIndex(c.source.findData("file"))
    assert c.set_file(f)
    r = c.compare()
    assert r.same and r.max_displacement > 0.15
    assert c.atoms.rowCount() == 8
    c.threshold.setValue(0.1)
    c.select_moved()
    assert len(window.selection) == 1
    assert not c.set_file(tmp_path / "missing.cif") and not c.run.isEnabled()


def test_app_starts_from_a_fresh_process():
    """`lumacryst` on its own: nothing has imported Qt yet, and the window must stay
    open until it is closed (regressions: rendercanvas.qt imported before PySide6;
    rendercanvas's loop.run() returning at once so the app quit by itself)."""
    import subprocess
    import sys

    code = (
        "import sys, time\n"
        "from lumacryst.gui import app\n"
        "assert 'PySide6' not in sys.modules\n"
        "make = app.create_window\n"
        "fired = []\n"
        "def create(*a, **k):\n"
        "    qapp, w = make(*a, **k)\n"
        "    from PySide6.QtCore import QTimer\n"
        "    def close():\n"
        "        fired.append(w.isVisible())\n"
        "        qapp.quit()\n"
        "    QTimer.singleShot(1500, close)\n"
        "    return qapp, w\n"
        "app.create_window = create\n"
        "code = app.run(safe_mode=True)\n"
        "print('closed by timer:', fired, 'exit', code)\n"
    )
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=120, env=env)  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    assert "closed by timer: [True] exit 0" in r.stdout, r.stdout + r.stderr[-2000:]


def test_new_file_resets_panels_and_structure_settings(window, chgcar_file, tmp_path):
    """Opening another file closes the panels of the previous one (the ELFCAR side bar
    must not stay open for a CONTCAR) and resets its per-structure display settings."""
    from dataclasses import replace

    from ase.build import add_adsorbate, fcc111

    assert window.open_file(chgcar_file)
    assert window.iso_panel.isVisible()
    window.style_ = replace(window.style_, repeat=(2, 2, 2), planes=((1, 1, 1, 0.5),),
                            mode="space-filling")  # fmt: skip
    window.set_measure_mode(True)
    window.set_selection([0, 1])
    window.hidden = {2}

    slab = fcc111("Pt", (2, 2, 3), vacuum=8.0)
    add_adsorbate(slab, "O", 1.5, "fcc")
    path = tmp_path / "CONTCAR"
    slab.write(path, format="vasp")
    assert window.open_file(path)
    assert not window.iso_panel.isVisible()
    assert not window.measure_panel.isVisible()
    assert not window.actions["analyze.measure"].isChecked()
    assert window.selection == set() and window.hidden == set()
    assert window.style_.repeat == (1, 1, 1) and window.style_.planes == ()
    assert window.style_.mode == "space-filling"  # a preference, kept

    window.show_adsorption_panel()
    assert window.adsorption.isVisible()
    assert window.open_file(chgcar_file)  # bulk: no adsorption sites
    assert window.iso_panel.isVisible() and not window.adsorption.isVisible()


def test_periodic_table_layout():
    from lumacryst.gui.periodic_table import N_ELEMENTS, position

    cells = [position(z) for z in range(1, N_ELEMENTS + 1)]
    assert len(set(cells)) == N_ELEMENTS  # no two elements share a cell
    assert position(1) == (1, 1) and position(2) == (1, 18) and position(5) == (2, 13)
    assert position(26) == (4, 8) and position(79) == (6, 11) and position(86) == (6, 18)
    assert position(57) == (9, 3) and position(71) == (9, 17) and position(72) == (6, 4)
    assert position(103) == (10, 17) and position(118) == (7, 18)
    with pytest.raises(ValueError):
        position(119)


def test_replace_element_with_the_periodic_table(window, h2o_file, monkeypatch):
    from lumacryst.gui import periodic_table
    from lumacryst.gui.periodic_table import PeriodicTableDialog, element_row

    d = PeriodicTableDialog(window, current="O", present={"O", "H"})
    assert len(d.table.buttons) == 118 and "3px" in d.table.buttons["O"].styleSheet()
    d.table.buttons["S"].click()
    assert d.symbol == "S" and d.result() == d.DialogCode.Accepted
    d = PeriodicTableDialog(window)
    assert not d.choose("Xx") and "not an element" in d.message.text()
    assert d.choose(" fe ") and d.symbol == "Fe"

    assert window.open_file(h2o_file)
    o = window.data.structure.symbols.index("O")
    window.set_selection([o])
    seen = {}

    def fake_pick(parent, title, current=None, present=(), scheme="jmol", prompt=""):
        seen.update(current=current, present=set(present), prompt=prompt)
        return "S"

    monkeypatch.setattr(periodic_table, "pick_element", fake_pick)
    window.replace_selected()
    assert window.data.structure.symbols[o] == "S"
    assert seen["current"] == "O" and seen["present"] == {"O", "H"}
    assert "Replace 1 selected atom (O)" in seen["prompt"]

    from PySide6.QtWidgets import QLineEdit

    field = QLineEdit("Pt")
    row = element_row(field, window)
    monkeypatch.setattr(periodic_table, "pick_element", lambda *a, **k: "Pd")
    row.table_button.click()
    assert field.text() == "Pd"


def test_dark_desktop_theme(window):
    """On a dark desktop the ribbon, icons and messages switch to light-on-dark
    colours that stay readable (enabled and disabled tools alike)."""
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui import iconset, theme
    from lumacryst.gui.ribbon import style_sheet

    qapp = QApplication.instance()

    for c in (theme.LIGHT, theme.DARK):
        assert theme.contrast(c.text, c.background) >= 7
        assert theme.contrast(c.muted, c.background) >= 4.5
        assert theme.contrast(c.disabled, c.background) >= 3
        for role in ("accent", "warn", "error", "ok", "icon_disabled"):
            assert theme.contrast(getattr(c, role), c.background) >= 2.5, role

    theme.apply_mode("light")  # a first start is dark since 14 Dec 2026
    qapp.processEvents()
    original = qapp.palette()
    assert not theme.is_dark()
    light_icon = iconset.icon("box").pixmap(24).toImage()
    try:
        dark = QPalette(original)
        for role in (QPalette.ColorRole.Window, QPalette.ColorRole.Base,
                     QPalette.ColorRole.Button):  # fmt: skip
            dark.setColor(role, QColor("#303030"))
        for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text,
                     QPalette.ColorRole.ButtonText):  # fmt: skip
            dark.setColor(role, QColor("#e6e6e6"))
        qapp.setPalette(dark)
        qapp.processEvents()
        assert theme.is_dark() and theme.colours() is theme.DARK
        assert window.ribbon.styleSheet() == style_sheet(theme.DARK)
        assert theme.DARK.background in window.ribbon.styleSheet()
        dark_icon = iconset.icon("box").pixmap(24).toImage()
        assert dark_icon != light_icon  # icons are redrawn in light strokes
        assert theme.DARK.error in theme.span("x", "error")
    finally:
        qapp.setPalette(original)
        qapp.processEvents()
    assert window.ribbon.styleSheet() == style_sheet(theme.LIGHT)


def test_document_tabs(window, chgcar_file, tmp_path, monkeypatch):
    """Each file opens in its own tab with its own structure, selection, style,
    isosurface, undo history and ribbon tab; the tools follow the active tab."""
    from dataclasses import replace

    from ase.build import add_adsorbate, fcc111
    from PySide6.QtWidgets import QMessageBox

    from lumacryst.pipeline.steps import Supercell

    window.close_all_tabs()
    assert window.doc_tabs.count() == 0 and window.data is None
    assert not window.actions["file.export_image"].isEnabled()

    assert window.open_file(chgcar_file)  # tab 1: volumetric data
    assert window.doc_tabs.count() == 1 and window.doc_tabs.tabText(0) == "CHGCAR"
    assert window.ribbon.current_tab() == "Electronic" and window.iso_panel.isVisible()
    level = window.iso_panel.settings().level
    window.iso_panel.value.setValue(level * 0.5)
    window._iso_changed()
    chosen = window.style_.iso.level
    window.set_selection([0, 1])
    window.style_ = replace(window.style_, mode="space-filling")
    window.apply_step(Supercell((2, 1, 1)))
    window.set_selection([3])

    slab = fcc111("Pt", (2, 2, 3), vacuum=8.0)
    add_adsorbate(slab, "O", 1.5, "fcc")
    path = tmp_path / "POSCAR"
    slab.write(path, format="vasp")
    assert window.open_file(path)  # tab 2: a slab
    assert window.doc_tabs.count() == 2 and window.doc_tabs.currentIndex() == 1
    assert window.ribbon.current_tab() == "Surface" and not window.iso_panel.isVisible()
    assert window.selection == set() and len(window.data.structure) == 13
    assert window.actions["surface.sites"].isEnabled()
    assert not window.actions["elec.charge"].isEnabled()
    assert not window.document.can_undo
    window.ribbon.select_tab("Build")

    window.doc_tabs.setCurrentIndex(0)  # back to the CHGCAR tab: everything as it was
    assert len(window.data.structure) == 16 and window.selection == {3}
    assert window.style_.mode == "space-filling" and window.document.can_undo
    assert window.iso_panel.isVisible() and window.style_.iso.level == pytest.approx(chosen)
    assert window.iso_panel.settings().level == pytest.approx(chosen)
    assert window.ribbon.current_tab() == "Electronic"
    assert window.actions["elec.charge"].isEnabled()
    assert window.doc_tabs.tabText(0) == "CHGCAR *" and window.is_modified
    assert "CHGCAR *" in window.windowTitle()

    window.next_tab()
    assert window.doc_tabs.currentIndex() == 1 and window.ribbon.current_tab() == "Build"
    assert window.style_.mode == "space-filling"  # a new tab took the drawing preferences

    # closing: the slab tab goes, the CHGCAR tab is shown; quitting asks about it
    window.actions["file.close"].trigger()
    assert window.doc_tabs.count() == 1 and len(window.data.structure) == 16
    asked = []
    window.confirm_discard = True
    try:
        monkeypatch.setattr(
            QMessageBox, "exec", lambda self: asked.append(1) or QMessageBox.StandardButton.Cancel
        )
        assert not window.maybe_discard_all() and asked == [1]
        monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Discard)
        assert window.close_all_tabs()
    finally:
        window.confirm_discard = False
    assert window.doc_tabs.count() == 0 and window.data is None
    assert not window.doc_tabs.isVisible() and window.windowTitle() == "LumaCryst"
    assert not window.iso_panel.isVisible()


def test_bond_rules_and_coordination(window, tmp_path):
    """E04 rules change the bonds (and survive later edits); H07 counts them."""
    from dataclasses import replace

    from ase import Atoms

    from lumacryst.gui.bond_dialog import BondRulesDialog
    from lumacryst.pipeline.steps import Supercell

    ice = Atoms("OH2OH2", positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0],
                                     [0, 0, 2.80], [0, 0, 1.83], [0, 0.76, 3.39]])  # fmt: skip
    path = tmp_path / "ice.xyz"
    ice.write(path)
    assert window.open_file(path)
    window.style_ = replace(window.style_, mode="ball-and-stick")
    assert len(window.data.bonds) == 4 and (window.data.bonds.kind == 0).all()

    dlg = BondRulesDialog(window)
    assert "4 bonds" in dlg.note.text()
    dlg.hydrogen.setChecked(True)
    assert "5 bonds, 1 of them hydrogen" in dlg.note.text()
    assert window.apply_step(dlg.step())
    bonds = window.data.bonds
    assert len(bonds) == 5 and int((bonds.kind == 1).sum()) == 1
    assert window.document.undo_label.startswith("Bond rules")
    lines = window.graph.render_scene.lines
    assert any(getattr(line, "dashed", False) for line in lines)  # drawn dashed

    w = window.show_coordination()
    assert "mean coordination" in w.summary.text()
    rows = {w.elements.item(r, 0).text(): w.elements.item(r, 2).text()
            for r in range(w.elements.rowCount())}  # fmt: skip
    assert rows == {"H": "1.00", "O": "2.00"}  # hydrogen bonds not counted
    w.hydrogen.setChecked(True)
    rows = {w.elements.item(r, 0).text(): w.elements.item(r, 2).text()
            for r in range(w.elements.rowCount())}  # fmt: skip
    assert rows["O"] == "2.50"
    w.distribution.selectRow(0)
    assert window.selection and len(window.selection) == w.result.atoms_with(
        int(w.distribution.item(0, 0).text())).size  # fmt: skip
    assert "element,atoms,mean" in w.copy()

    # a pair rule, and the rules survive an edit
    dlg = BondRulesDialog(window)
    assert dlg.hydrogen.isChecked() and dlg.table.rowCount() == 0  # reads the current step
    dlg.add_pair("O", "O", 0.0, 3.0)
    assert "bonds" in dlg.note.text()
    assert window.apply_step(dlg.step())
    assert any(window.data.structure.symbols[i] == "O" and window.data.structure.symbols[j] == "O"
               for i, j in window.data.bonds.pairs)  # fmt: skip
    n = len(window.data.bonds)
    window.apply_step(Supercell((1, 1, 1)) if window.data.structure.has_cell else dlg.step())
    assert len(window.data.bonds) == n
    dlg = BondRulesDialog(window)
    dlg.reset()
    assert window.apply_step(dlg.step()) and len(window.data.bonds) == 4


def test_dialogs_block_their_window(window, h2o_file):
    """A dialog must block the window it belongs to (and be above it)."""
    from PySide6.QtCore import Qt

    from lumacryst.gui.bond_dialog import BondRulesDialog
    from lumacryst.gui.dialogs import exec_modal, window_modal
    from lumacryst.gui.periodic_table import PeriodicTableDialog

    assert window.open_file(h2o_file)
    for dlg in (BondRulesDialog(window), PeriodicTableDialog(window)):
        window_modal(dlg)
        assert dlg.isModal()
        assert dlg.windowModality() == Qt.WindowModality.WindowModal
        assert dlg.parent() is window
    orphan = PeriodicTableDialog()
    window.activateWindow()
    window_modal(orphan, window)
    assert orphan.parent() is window and orphan.isModal()

    opened = []
    dlg = PeriodicTableDialog(window)
    dlg.exec = lambda: opened.append(dlg.windowModality()) or dlg.DialogCode.Rejected
    assert not exec_modal(dlg) and opened == [Qt.WindowModality.WindowModal]


def test_colour_by_property_and_safe_palette(window, tmp_path):
    """E09 colouring by a property, A12 properties, G14 the safety check."""
    import numpy as np
    from ase.build import bulk

    from lumacryst.analysis import properties as props
    from lumacryst.gui.color_dialog import ColorDialog
    from lumacryst.visual.elements import SAFE_SCHEME

    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    atoms.set_initial_charges([1.0, -1.0] * 4)
    path = tmp_path / "nacl.xyz"
    atoms.write(path, format="extxyz")
    assert window.open_file(path)

    dlg = ColorDialog(window)
    names = [dlg.by.itemData(i) for i in range(dlg.by.count())]
    assert "" in names and "coordination" in names and "charge" in names
    element_colors = window.graph.render_scene.spheres[0].colors.copy()

    dlg.by.setCurrentIndex(dlg.by.findData("charge"))
    dlg.map.setCurrentIndex(dlg.map.findData("coolwarm"))
    assert window.style_.color_by == "charge" and window.style_.color_map == "coolwarm"
    coloured = window.graph.render_scene.spheres[0].colors
    assert not np.allclose(coloured, element_colors)
    assert "-1 … 1 e" in dlg.info.text()  # diverging map, symmetric about zero
    assert dlg.bar.pixmap() is not None and not dlg.range_row.isEnabled()
    dlg.auto.setChecked(False)
    dlg.low.setValue(0.0)
    dlg.high.setValue(1.0)
    assert window.style_.color_range == (0.0, 1.0)
    assert "outside the range" in dlg.info.text()
    assert "hard to read in greyscale" in dlg.check.text()  # coolwarm is not safe

    dlg.by.setCurrentIndex(dlg.by.findData(""))
    assert window.style_.color_by is None
    assert "Na and Cl" in dlg.check.text() or "stay distinct" in dlg.check.text()
    dlg.scheme.setCurrentIndex(dlg.scheme.findData(SAFE_SCHEME))
    assert window.style_.color_scheme == SAFE_SCHEME and "stay distinct" in dlg.check.text()
    dlg.reject()  # Cancel puts the old colours back
    assert window.style_.color_scheme == "jmol" and window.style_.color_by is None

    # A12: the properties window, importing a column and setting values
    w = window.show_properties()
    assert "8 atoms" in w.summary.text()
    rows = [w.table.item(r, 0).text() for r in range(w.table.rowCount())]
    assert "charge" in rows and "coordination" in rows
    w.table.selectRow(rows.index("charge"))
    assert w.remove.isEnabled() and w.colour.isEnabled()
    w.colour_by()
    assert window.style_.color_by == "charge"
    window.set_selection([0])
    w._enable()
    assert w.set_for_selection(7.5)
    assert props.values_of(window.data, "charge")[0] == 7.5  # ASE's initial_charges
    assert window.document.undo_label.startswith("Set initial_charges")

    csv = tmp_path / "occ.csv"
    csv.write_text("# header\n" + "\n".join(f"{i},{i * 0.1:.1f}" for i in range(8)))
    w.set_data(window.data)
    assert w.import_file(csv, "occupancy")
    assert np.allclose(window.data.structure.get_property("occupancy"),
                       np.arange(8) * 0.1)  # fmt: skip
    w.set_data(window.data)
    w.table.selectRow([w.table.item(r, 0).text()
                       for r in range(w.table.rowCount())].index("occupancy"))  # fmt: skip
    assert w.remove_property()
    assert window.data.structure.get_property("occupancy") is None
    window.set_style(color_by=None)


def test_slice_cuts_the_view(window, tmp_path):
    """E12: a cut plane hides atoms without changing the structure."""
    from ase.build import fcc111

    from lumacryst.gui.cut_dialog import CutDialog

    slab = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    path = tmp_path / "POSCAR"
    slab.write(path, format="vasp")
    assert window.open_file(path)
    drawn = len(window.graph.render_scene.spheres[0])

    dlg = CutDialog(window)
    assert [dlg.direction.itemData(i) for i in range(dlg.direction.count())][:3] == [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ]  # Miller, the cell is there
    dlg.enabled.setChecked(True)
    dlg.direction.setCurrentIndex(2)  # (0 0 1): cut along c
    assert window.style_.cut_normal == (0.0, 0.0, 1.0)
    half = len(window.graph.render_scene.spheres[0])
    assert 0 < half < drawn and len(window.data.structure) == 36  # the structure is intact
    assert "atoms are left" in dlg.note.text()
    assert any(m.role == "cut-plane" for m in window.graph.render_scene.meshes)

    dlg.flip.setChecked(True)
    other = len(window.graph.render_scene.spheres[0])
    assert other == drawn - half
    dlg.flip.setChecked(False)
    dlg.thickness.setValue((dlg._hi - dlg._lo) / 4)
    assert 0 < len(window.graph.render_scene.spheres[0]) <= half
    dlg.show_plane.setChecked(False)
    assert not any(m.role == "cut-plane" for m in window.graph.render_scene.meshes)

    dlg.slider.setValue(0)  # the whole slab is on the far side of a plane below it
    assert dlg.offset.value() == pytest.approx(dlg._lo, abs=1e-3)  # the box rounds
    dlg.enabled.setChecked(False)
    assert window.style_.cut_normal is None
    assert len(window.graph.render_scene.spheres[0]) == drawn

    dlg.enabled.setChecked(True)
    dlg.direction.setCurrentIndex(dlg.direction.count() - 1)  # custom
    dlg.h.setValue(1.0)
    dlg.k.setValue(1.0)
    dlg.l.setValue(0.0)
    assert window.style_.cut_normal == (1.0, 1.0, 0.0)
    dlg.reject()  # Cancel puts the structure back
    assert window.style_.cut_normal is None
    assert len(window.graph.render_scene.spheres[0]) == drawn


def test_structure_tools(window, tmp_path):
    """B12 strain, B15 tidy up, B27 orient, B30 merge, B31 rattle."""
    import numpy as np
    from ase.build import bulk, fcc111

    from lumacryst.gui.structure_dialogs import (
        CleanDialog,
        MergeDialog,
        OrientDialog,
        RattleDialog,
        StrainDialog,
    )

    path = tmp_path / "cu.cif"
    bulk("Cu", "fcc", a=3.61, cubic=True).write(path)
    assert window.open_file(path)
    volume = np.linalg.det(window.data.structure.cell)

    # B12 strain
    dlg = StrainDialog(window)
    assert dlg.preset.currentData() == "hydro" and "+3.030%" in dlg.note.text()
    dlg.amount.setValue(2.0)
    assert [w.value() for w in dlg.components] == [2.0, 2.0, 2.0, 0.0, 0.0, 0.0]
    assert window.apply_step(dlg.step())
    assert np.linalg.det(window.data.structure.cell) == pytest.approx(volume * 1.02**3)
    assert window.document.undo_label == "Strain +2 %"
    window.undo()

    # B15 tidy up: duplicates and renaming
    dlg = CleanDialog(window)
    dlg.action.setCurrentIndex(1)  # duplicates
    assert "No atoms are within" in dlg.note.text() and not dlg.ok.isEnabled()
    dlg.action.setCurrentIndex(2)  # rename
    dlg.new.setCurrentIndex(dlg.new.findData("Ag"))
    assert window.apply_step(dlg.step())
    assert set(window.data.structure.symbols) == {"Ag"}
    window.undo()
    dlg = CleanDialog(window)
    dlg.action.setCurrentIndex(0)  # sort
    dlg.order.setCurrentIndex(dlg.order.findData("z"))
    assert window.apply_step(dlg.step())
    z = np.asarray(window.data.structure.positions)[:, 2]
    assert np.all(np.diff(z) >= -1e-9)
    window.undo()

    # B27 orient: find an orthogonal cell with c along [1 1 1]
    dlg = OrientDialog(window)
    for w, v in zip(dlg.axis, (1, 1, 1), strict=True):
        w.setValue(v)
    assert dlg.find_orthogonal()
    assert dlg.directions()[2] == (1.0, 1.0, 1.0)
    assert "atoms in the new cell" in dlg.note.text()
    assert window.apply_step(dlg.step())
    cell = np.asarray(window.data.structure.cell)
    angles = window.data.structure.to_ase().cell.cellpar()[3:]
    assert np.allclose(angles, 90, atol=0.5) and len(window.data.structure) > 0
    assert cell[2, 2] > 0
    window.undo()

    # B30 merge: stack a slab on itself
    slab = tmp_path / "pt.vasp"
    fcc111("Pt", (2, 2, 2), vacuum=0.0, periodic=True).write(slab, format="vasp")
    assert window.open_file(slab)
    n = len(window.data.structure)
    dlg = MergeDialog(window)
    assert not dlg.ok.isEnabled() and "Choose a structure" in dlg.path.text()
    dlg.set_path(str(slab))
    assert dlg.ok.isEnabled() and f"{n} atoms added" in dlg.note.text()
    height = window.data.structure.cell[2][2]
    assert window.apply_step(dlg.step())
    assert len(window.data.structure) == 2 * n
    assert window.data.structure.cell[2][2] > height
    window.undo()
    dlg = MergeDialog(window)
    dlg.set_path(str(slab))
    dlg.mode.setCurrentIndex(1)  # merge into this cell
    dlg.offset[2].setValue(1.0)
    assert window.apply_step(dlg.step())
    assert len(window.data.structure) == 2 * n
    assert window.data.structure.cell[2][2] == pytest.approx(height)
    window.undo()

    # B31 rattle, then push the atoms apart again
    before = np.asarray(window.data.structure.positions).copy()
    dlg = RattleDialog(window)
    dlg.amplitude.setValue(0.1)
    dlg.seed.setValue(3)
    assert window.apply_step(dlg.step())
    moved = np.asarray(window.data.structure.positions)
    assert 0 < np.abs(moved - before).max() < 1.0
    assert window.document.undo_label.startswith("Rattle all atoms")
    dlg = RattleDialog(window)
    dlg.action.setCurrentIndex(1)  # separate
    dlg.distance.setValue(2.0)
    assert window.apply_step(dlg.step())
    assert window.document.undo_label.startswith("Separate atoms")


def test_dark_canvas_and_command_palette(window, h2o_file):
    """A dark canvas (with readable cell lines and labels) and the Ctrl+K palette."""
    from dataclasses import replace

    from PySide6.QtWidgets import QApplication

    from lumacryst.gui import theme
    from lumacryst.gui.color_dialog import ColorDialog
    from lumacryst.gui.palette import CommandPalette, score
    from lumacryst.visual.build import BACKGROUNDS, foreground_for, is_dark

    assert window.open_file(h2o_file)
    # a first start is dark, window and canvas (the owner's choice, 14 Dec 2026)
    assert theme.DEFAULT == "dark"  # (earlier tests here may have chosen a canvas already)
    theme.apply_mode("light")
    QApplication.processEvents()
    window.set_style(background_mode="white", background=BACKGROUNDS["white"])
    window.update_commands()
    assert not window.actions["view.dark_canvas"].isChecked()

    window.actions["view.dark_canvas"].trigger()
    assert window.style_.background_mode == "dark"
    assert is_dark(window.style_.background)
    assert window.graph.render_scene.background == BACKGROUNDS["dark"]
    window.style_ = replace(window.style_, show_labels=True, show_cell=True)
    window.refresh()
    labels = window.graph.render_scene.labels
    assert labels and labels[0].color == foreground_for(BACKGROUNDS["dark"])  # light on dark
    window.actions["view.dark_canvas"].trigger()
    assert window.style_.background_mode == "white" and not is_dark(window.style_.background)

    dlg = ColorDialog(window)
    modes = [dlg.background.itemData(i) for i in range(dlg.background.count())]
    assert modes == ["white", "light", "grey", "dark", "black", "theme", "custom"]
    dlg.background.setCurrentIndex(modes.index("black"))
    assert window.style_.background == BACKGROUNDS["black"]
    dlg.background.setCurrentIndex(modes.index("theme"))  # the app theme is light in tests
    assert window.style_.background_mode == "theme"
    assert window.style_.background == BACKGROUNDS["white"]
    window.apply_theme()  # a theme change keeps the canvas in step
    assert window.style_.background == BACKGROUNDS["white"]
    dlg.reject()
    assert window.style_.background_mode == "white"

    assert score("bond rules", window.registry["view.bond_rules"]) > score(
        "bond", window.registry["view.bond_rules"])  # fmt: skip
    assert score("nothing at all", window.registry["view.bond_rules"]) == 0
    palette = CommandPalette(window)
    assert palette.list.count() > 10  # everything, when nothing is typed
    found = palette.search("bond")
    titles = [m.command.title for m in found]
    assert found[0].command.title in ("Bonds", "Bond Rules")
    assert "Bond Rules" in titles and "Save" not in titles
    # a tool that needs something this structure has not got says what is missing:
    # water has no cell, so a diffraction pattern is unavailable and explains itself
    unavailable = [m for m in palette.search("xrd")]
    assert unavailable and not unavailable[0].available
    assert "unit cell" in unavailable[0].reason
    # and a tool that is not built yet says that instead. Picked from the registry
    # rather than named, so this keeps testing the behaviour as features land.
    # (every tool is built at the time of writing, so there may be none to pick)
    planned = next((c for c in window.registry if c.planned), None)
    if planned is not None:
        match = next(m for m in palette.search(planned.title) if m.command.id == planned.id)
        assert not match.available and "future version" in match.reason
    palette.search("xrd")
    assert palette.run(palette.list.item(0)) is None  # an unavailable tool does not run

    palette = CommandPalette(window)
    palette.search("coordination")
    assert palette.run() == "analyze.coordination"
    assert palette.chosen == "analyze.coordination"
    assert window.coordination_window is not None and window.coordination_window.isVisible()
    window.coordination_window.hide()


def test_python_script_dialog(window, tmp_path):
    """O03: the dialog writes a script that rebuilds what is open."""
    from ase.build import bulk

    from lumacryst.gui.code_dialog import CodeDialog
    from lumacryst.pipeline.steps import Supercell

    path = tmp_path / "cu.cif"
    bulk("Cu", "fcc", a=3.61, cubic=True).write(path)
    assert window.open_file(path)
    window.apply_step(Supercell((2, 1, 1)))

    dlg = CodeDialog(window)
    code = dlg.text.toPlainText()
    assert "read(" in code and "atoms.repeat((2, 1, 1))" in code
    assert "write('structure.cif', atoms)" in code
    dlg.write.setChecked(False)
    assert "write(" not in dlg.text.toPlainText()
    dlg.write.setChecked(True)
    dlg.output.setText("out.xyz")
    assert "write('out.xyz', atoms)" in dlg.text.toPlainText()

    dlg.flavour.setCurrentIndex(1)  # the pipeline as the app ran it
    assert "Document.open(" in dlg.text.toPlainText()
    dlg.flavour.setCurrentIndex(0)

    assert dlg.copy() == dlg.code()
    saved = dlg.save(tmp_path / "rebuild.py")
    assert saved.exists() and saved.read_text().startswith('"""Written by LumaCryst')
    assert window.actions["file.export_python"].isEnabled()


def test_disordered_cif_in_the_window(window, tmp_path):
    """A02/E14 through the app: the warning, the status line, the tool and the pies."""
    from lumacryst.analysis import properties as props

    path = tmp_path / "alloy.cif"
    path.write_text(
        "data_t\n_cell_length_a 3.6\n_cell_length_b 3.6\n_cell_length_c 3.6\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_space_group_name_H-M 'P 1'\nloop_\n_atom_site_label\n"
        "_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
        "_atom_site_fract_z\n_atom_site_occupancy\n"
        "Fe1 Fe 0.0 0.0 0.0 0.6\nNi1 Ni 0.0 0.0 0.0 0.4\nCu1 Cu 0.5 0.5 0.5 0.75\n"
    )
    assert window.open_file(path)
    assert "disordered site" in window.status_label.text()
    assert "Fe0.6" in window.status_label.text() and "Cu0.75" in window.status_label.text()
    assert [m.role for m in window.graph.render_scene.meshes].count("occupancy") == 4
    assert window.actions["build.resolve_disorder"].isEnabled()
    assert "occupancy" in props.names(window.data)

    window.apply_step(__import__("lumacryst.pipeline.steps", fromlist=["ResolveDisorder"])
                      .ResolveDisorder("majority"))  # fmt: skip
    assert not window.actions["build.resolve_disorder"].isEnabled()
    assert "disordered" not in window.status_label.text()
    assert not [m for m in window.graph.render_scene.meshes if m.role == "occupancy"]
    window.undo()
    assert window.actions["build.resolve_disorder"].isEnabled()


def test_line_art_presets_and_recipes(window, h2o_file, tmp_path):
    """G13 line art, G07 presets and G16 recipes through the window."""
    from lumacryst.gui.recipe_dialog import RecipeDialog
    from lumacryst.visual import recipe as recipes

    assert window.open_file(h2o_file)
    window.actions["render.outline"].trigger()
    assert window.style_.render_mode == "line-art"
    assert window.graph.render_scene.shading.outline > 0
    window.actions["render.outline"].trigger()
    assert window.style_.render_mode == "shaded"

    dlg = RecipeDialog(window)
    names = [dlg.list.item(i).text() for i in range(dlg.list.count())]
    assert names == list(recipes.PRESETS)
    dlg.list.setCurrentRow(names.index("Greyscale print"))
    assert window.style_.render_mode == "line-art"
    assert window.style_.color_scheme == "colorblind"
    assert "colour-blind-safe" in dlg.detail.text()

    dlg.name.setText("Figure 1")
    path = dlg.save(tmp_path / "fig1")
    assert path.exists()
    dlg.list.setCurrentRow(names.index("Dark slide"))
    assert window.style_.background_mode == "dark"
    assert dlg.load(path)
    assert window.style_.render_mode == "line-art" and dlg.name.text() == "Figure 1"
    assert "Figure 1" in dlg.detail.text()

    dlg.reject()  # Cancel puts the original look back
    assert window.style_.render_mode == "shaded" and window.style_.color_scheme == "jmol"
    assert not dlg.load(tmp_path / "missing.lcrecipe")


def test_convert_grid_and_view_directions(window, chgcar_file, tmp_path):
    """F11 grid conversion and G08 view directions through the window."""
    from lumacryst.io.volumetric import read_volumetric

    assert window.open_file(chgcar_file)
    assert window.actions["elec.convert_grid"].isEnabled()
    out = window.convert_grid(tmp_path / "density.cube", channel="density")
    assert out is not None and out.exists()
    _s, back = read_volumetric(out)
    assert np.allclose(back[back.names[0]], window.data.volumetric["density"], atol=1e-4)
    assert window.convert_grid(tmp_path / "spin.xsf", channel="magnetization") is not None
    assert window.convert_grid(tmp_path / "nope.cube", channel="not-a-field") is None

    from lumacryst.gui.view_dialog import ViewDirectionDialog

    before = np.asarray(window.camera_state()["position"], float)
    dlg = ViewDirectionDialog(window)  # opens on [0 0 1] as a preview
    for value, spin in zip((1, 1, 1), dlg.spins, strict=True):
        spin.setValue(value)
    assert dlg.apply()
    along_111 = np.asarray(window.camera.get_state()["position"], float)
    assert not np.allclose(before, along_111)
    cell = window.data.structure.cell
    direction = along_111 / np.linalg.norm(along_111)
    want = (np.ones(3) @ cell) / np.linalg.norm(np.ones(3) @ cell)
    assert np.allclose(direction, want, atol=1e-3)  # looking down [1 1 1]

    dlg.flip.setChecked(True)
    flipped = np.asarray(window.camera.get_state()["position"], float)
    assert np.allclose(flipped / np.linalg.norm(flipped), -direction, atol=1e-3)
    dlg.plane.setChecked(True)
    assert "(1 1 1)" in dlg.note.text()
    for spin in dlg.spins:
        spin.setValue(0)
    assert not dlg.apply() and "non-zero" in dlg.note.text()
    dlg.reject()  # Cancel puts the camera back where it was before the dialog
    assert np.allclose(np.asarray(window.camera_state()["position"], float), before, atol=1e-6)


def test_polyhedra_and_citation_windows(window, tmp_path):
    """H03 polyhedron metrics and O08 "cite what I used" through the window."""
    from ase.build import bulk
    from ase.io import write as ase_write

    from lumacryst.gui.cite_dialog import CiteDialog

    path = tmp_path / "nacl.cif"
    ase_write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert window.open_file(path)

    poly = window.show_polyhedra_metrics()
    assert poly.isVisible() and poly.groups.rowCount() == 1
    assert poly.sites.rowCount() == 4
    assert "polyhedra around <b>Na</b>" in poly.summary.text()
    poly.sites.selectRow(0)
    assert window.selection  # picking a row selects that site
    assert "ECoN" in poly.copy()

    # the citation list follows what was used: the polyhedra window adds its papers
    keys = window.citations().keys
    assert {"lumacryst", "ase", "numpy"} <= set(keys)
    assert "robinson" in keys and "baur" in keys and "crystalnn" in keys
    dlg = CiteDialog(window)
    assert "LumaCryst" in dlg.methods.toPlainText()
    assert "@software{lumacryst" in dlg.bibtex.toPlainText()
    assert "\\cite{robinson1971}" in dlg.methods.toPlainText()
    bib = dlg.save(tmp_path / "refs.bib")
    assert bib.exists() and "@article{" in bib.read_text()
    assert dlg.copy(dlg.bibtex).startswith("@software{lumacryst")
    poly.close()


def test_molecule_valence_and_batch_convert(window, tmp_path):
    """B06 molecules, H04 bond valence and A06 batch conversion in the window."""
    from ase.build import bulk
    from ase.io import write as ase_write

    from lumacryst.gui.builder_dialogs import MoleculeDialog
    from lumacryst.gui.convert_dialog import ConvertDialog

    dlg = MoleculeDialog(window)
    dlg.query.setText("water")
    assert dlg.list.count() == 1
    assert "H2O" in dlg.preview.text() and "3 atoms" in dlg.preview.text()
    dlg.vacuum.setValue(8.0)
    assert "box" in dlg.preview.text()
    assert window.build_new("molecule", **dlg.params())
    assert window.data.structure.to_ase().get_chemical_formula() == "H2O"
    assert window.actions["build.molecule"].isEnabled()
    dlg.smiles.setText("CCO")  # ignored without RDKit, but must not crash the preview
    dlg.query.setText("not a molecule at all")
    assert dlg.list.count() == 0
    assert not dlg.buttons.button(dlg.buttons.StandardButton.Ok).isEnabled() or dlg.smiles.text()

    # bond valence on a crystal
    path = tmp_path / "nacl.cif"
    ase_write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert window.open_file(path)
    valence = window.show_bond_valence()
    assert valence.isVisible() and valence.groups.rowCount() == 2
    assert valence.sites.rowCount() == 8
    assert "total charge +0" in valence.summary.text()
    assert "BVS" in valence.copy()
    valence.sites.selectRow(0)
    assert window.selection
    assert "okeeffe" in window.citations().keys
    valence.close()

    # batch conversion
    ase_write(tmp_path / "second.cif", bulk("MgO", "rocksalt", a=4.21, cubic=True))
    out = tmp_path / "converted"
    out.mkdir()
    batch = ConvertDialog(window)
    batch.add([path, tmp_path / "second.cif", path])  # the same file twice is added once
    assert batch.files.count() == 2
    batch.format.setCurrentIndex(batch.format.findData("vasp"))
    batch.directory.setText(str(out))
    results = batch.convert()
    assert len(results) == 2 and all(r.ok for r in results)
    assert (out / "POSCAR_nacl").is_file() and (out / "POSCAR_second").is_file()
    assert "Converted 2 of 2" in batch.status.text()
    batch.files.selectAll()
    batch.remove_selected()
    assert batch.files.count() == 0 and not batch.run.isEnabled()


def test_figure_composer_and_batch_render(window, tmp_path):
    """G15 composer and G19 batch render through the window."""
    from ase.build import bulk
    from ase.io import write as ase_write
    from PySide6.QtCore import Qt

    from lumacryst.gui.batch_render_dialog import BatchRenderDialog
    from lumacryst.gui.composer_dialog import ComposerDialog

    files = []
    for name, atoms in (("nacl", bulk("NaCl", "rocksalt", a=5.64, cubic=True)),
                        ("si", bulk("Si", "diamond", a=5.43, cubic=True))):  # fmt: skip
        path = tmp_path / f"{name}.cif"
        ase_write(path, atoms)
        files.append(path)
        assert window.open_file(path)
    assert len(window.sessions) >= 2

    dlg = ComposerDialog(window)
    assert dlg.panels.count() == len(window.sessions)
    assert len(dlg.chosen()) == dlg.panels.count()
    assert dlg.refresh() and "dpi" in dlg.size_note.text()
    assert dlg.layout_for().width_mm == 180.0
    sources = [p.source for p in dlg.panel_list()]
    assert str(files[0]) in sources and str(files[1]) in sources

    figure = dlg.save(tmp_path / "figure.png")
    assert figure is not None and figure.exists()
    plan = dlg.save_spec_dialog.__self__ is dlg  # the button exists; the dialog is modal
    assert plan

    # unticking a panel takes it out of the figure
    dlg.panels.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert len(dlg.chosen()) == dlg.panels.count() - 1
    for i in range(dlg.panels.count()):
        dlg.panels.item(i).setCheckState(Qt.CheckState.Unchecked)
    assert not dlg.refresh() and "at least one" in dlg.preview.text()
    assert dlg.save(tmp_path / "nothing.png") is None

    batch = BatchRenderDialog(window)
    batch.add([*files, tmp_path / "missing.cif"])
    assert batch.files.count() == 3
    out = tmp_path / "renders"
    batch.directory.setText(str(out))
    batch.size.setCurrentIndex(0)
    results = batch.render()
    assert len(results) == 3
    assert (out / "nacl.png").is_file() and (out / "si.png").is_file()
    assert sum(1 for _s, target, _e in results if target is None) == 1
    assert "Rendered 2 of 3" in batch.status.text()


def test_moire_alignment_and_wavefunction_windows(window, tmp_path):
    """B23 bilayer builder, F13 alignment and F12 wavefunction windows."""
    from PySide6.QtCore import Qt

    from lumacryst.gui.moire_dialog import MoireDialog

    data = Path(__file__).parent / "data" / "vasp"

    dlg = MoireDialog(window)
    assert dlg.angles.count() > 3
    angles = [dlg.angles.item(i).data(Qt.ItemDataRole.UserRole)
              for i in range(dlg.angles.count())]  # fmt: skip
    assert any(abs(a - 21.7868) < 1e-3 for a in angles)
    dlg.angles.setCurrentRow(angles.index(min(angles, key=lambda a: abs(a - 21.7868))))
    assert "Twist 21.78" in dlg.preview.text()
    assert window.build_new("moire", **dlg.params())
    assert len(window.data.structure) == 28
    dlg.layer.setCurrentIndex(1)  # hBN
    assert dlg.angles.count() > 3 and "B" in dlg.preview.text()

    # F12: a run with projections
    assert window.open_file(data / "lifepo4_spin" / "vasprun.xml.gz")
    waves = window.show_wavefunction()
    assert waves.isVisible() and waves.table.rowCount() > 0
    assert "states" in waves.summary.text()
    first = waves.table.item(0, 7).text()
    assert "%" in first  # the character column
    waves.table.selectRow(0)
    assert window.selection
    incar = waves.write_parchg(tmp_path / "INCAR.parchg")
    assert "LPARD = .TRUE." in incar.read_text() and "IBAND" in incar.read_text()
    assert "IPR" in waves.copy()
    waves.close()

    # F13: alignment needs volumetric data
    assert window.show_alignment() is None  # this tab has no grid


def test_alignment_window_on_a_grid(window, chgcar_file, tmp_path):
    """F13 through the window: a defect cell against a perfect one."""
    import numpy as np
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp.outputs import VolumetricData

    assert window.open_file(chgcar_file)
    align = window.show_alignment()
    assert align is not None and align.isVisible()
    assert "perfect supercell" in align.summary.toPlainText()

    # a perfect cell whose potential is the same grid shifted by a constant
    structure = window.data.structure
    grid = window.data.volumetric
    values = np.asarray(grid[grid.names[0]], float) - 0.25
    reference = tmp_path / "LOCPOT_perfect"
    pmg = AseAtomsAdaptor.get_structure(structure.to_ase())
    VolumetricData(pmg, {"total": values}).write_file(str(reference))
    assert align.load_reference(reference)
    assert align.result is not None
    assert "Potential alignment" in align.summary.toPlainText()
    align.charge.setValue(2.0)
    assert "qΔV" in align.summary.toPlainText()
    assert align.redraw() is None and align.figure.axes  # the plot was drawn

    align.a_edge.setValue(-0.2)
    align.a_reference.setValue(-5.0)
    align.b_edge.setValue(-1.1)
    align.b_reference.setValue(-4.0)
    align.lineup.setValue(0.3)
    assert align.recompute_offset() == pytest.approx(2.2)
    assert "offset" in align.offset_note.text()
    assert "distance" in align.report()
    align.close()


def test_theme_canvas_and_ribbon_fit(window, tmp_path, monkeypatch):
    """Items 1-3: the Dark Theme toggle, the canvas keeping its colour, and the
    ribbon showing its tool names unless it is told not to."""
    import numpy as np

    from lumacryst.gui import theme

    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path))

    # 1: Dark Theme is a built tool now, and it is about the window, not the canvas
    action = window.actions["view.theme"]
    assert action.isEnabled() and "future version" not in action.toolTip()
    assert "canvas" in window.registry["view.theme"].tooltip
    window.set_dark_theme(True)
    assert theme.mode() == "dark" and theme.is_dark()
    window.set_dark_theme(False)
    assert theme.mode() == "light" and not theme.is_dark()

    # 2: the canvas keeps the chosen colour with no structure open, and after closing one
    window.data = None
    window.set_dark_canvas(True)
    assert np.allclose(window.graph.render_scene.background[:3], (0.14, 0.15, 0.17), atol=0.01)
    from ase.build import bulk
    from ase.io import write as ase_write

    path = tmp_path / "nacl.cif"
    ase_write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert window.open_file(path)
    dark = window.graph.render_scene.background
    window.close_tab(0)
    assert window.data is None
    assert np.allclose(window.graph.render_scene.background, dark)
    window.set_dark_canvas(False)

    # 3: the ribbon is an icon grid by default; with names shown, a narrow window
    # must not take them away again
    ribbon = window.ribbon
    assert ribbon.labels == "grid"
    assert ribbon.set_labels("text", remember=False) == "text"
    window.resize(900, 900)
    assert ribbon.compact_tabs() == [], "the window being narrow must not hide names"
    assert ribbon.set_labels("icons", remember=False) == "icons"
    assert len(ribbon.compact_tabs()) == ribbon.tabs.count()
    assert ribbon.set_labels("text", remember=False) == "text"
    assert ribbon.compact_tabs() == []
    with pytest.raises(ValueError):
        ribbon.set_labels("auto", remember=False)  # no automatic mode any more

    # the names themselves are the full ones again
    assert window.registry["build.transform"].title == "Move / Rotate / Mirror"
    assert window.registry["analyze.polyhedra"].title == "Polyhedron Metrics"


def test_isosurfaces_missing_scikit_image(window, chgcar_file, monkeypatch):
    """Item 8: a scikit-image built against another NumPy must not look like a crash."""
    import builtins

    from lumacryst.visual import isosurface as iso

    real_import = builtins.__import__

    def broken(name, *args, **kwargs):
        if name.startswith("skimage"):
            raise ValueError("numpy.dtype size changed, may indicate binary incompatibility")
        return real_import(name, *args, **kwargs)

    iso._cache.clear()
    monkeypatch.setattr(builtins, "__import__", broken)
    assert not iso.available()
    with pytest.raises(iso.IsosurfaceUnavailable, match="scikit-image"):
        iso.isosurface(window.data.volumetric if window.data else None, "x", 0.5)
    monkeypatch.undo()

    from lumacryst.core.data import Structure
    from lumacryst.io.volumetric import read_volumetric
    from lumacryst.visual.build import Style, build_scene

    structure, grid = read_volumetric(chgcar_file)
    from lumacryst.core.data import DataCollection

    data = DataCollection(structure=structure, volumetric=grid)
    monkeypatch.setattr(builtins, "__import__", broken)
    iso._cache.clear()
    scene = build_scene(data, Style(show_iso=True))
    monkeypatch.undo()
    assert scene.n_spheres > 0  # the structure is still drawn
    assert not scene.meshes  # only the surfaces are missing
    assert scene.warnings and "scikit-image" in scene.warnings[0]
    assert "pip install" in scene.warnings[0]
    assert isinstance(Structure.from_ase(structure.to_ase()), Structure)


def test_cleave_preview_and_frame_reset(window, tmp_path):
    """Item 7: the cleave dialog draws the chosen termination. Item 9: the view is
    framed again when a trajectory frame has a different shape."""
    import numpy as np
    from ase import Atoms
    from ase.build import bulk, fcc111
    from ase.io import write as ase_write

    from lumacryst.gui.builder_dialogs import CleaveDialog
    from lumacryst.gui.main_window import _shape_changed

    dlg = CleaveDialog(bulk("Cu", "fcc", a=3.61, cubic=True), window)
    assert dlg.picture is not None
    assert dlg._draw_picture()
    assert dlg.last_image is not None and dlg.last_image.shape[2] == 4
    thin = dlg.last_image.copy()
    dlg.thickness.setValue(25.0)
    dlg._update()
    assert dlg._draw_picture()
    assert np.any(dlg.last_image != thin)  # a thicker slab draws differently
    assert "termination" in dlg.preview.text()

    # a structure too large to draw says so instead of hanging
    from lumacryst.gui import builder_dialogs as bd

    many = Atoms(f"H{bd.PICTURE_MAX_ATOMS + 1}", positions=np.zeros((bd.PICTURE_MAX_ATOMS + 1, 3)))
    dlg.show_structure(many, now=True)
    assert "too many to preview" in dlg.picture.text()

    # item 9: a frame of a different shape resets the camera
    bulk_frame = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    slab_frame = fcc111("Cu", (3, 3, 4), vacuum=10, periodic=True)
    assert _shape_changed(_extent_of_ase(bulk_frame), _extent_of_ase(slab_frame))
    assert not _shape_changed(_extent_of_ase(bulk_frame), _extent_of_ase(bulk_frame))

    path = tmp_path / "mixed.xyz"
    ase_write(path, [bulk_frame, bulk_frame.copy(), slab_frame], format="extxyz")
    assert window.open_file(path)
    window.set_frame(0)
    before = np.asarray(window.camera_state()["position"], float)
    window.set_frame(1)  # same shape: the camera stays put
    assert np.allclose(np.asarray(window.camera_state()["position"], float), before, atol=1e-6)
    window.set_frame(2)  # a slab now: framed again
    after = np.asarray(window.camera_state()["position"], float)
    assert not np.allclose(after, before, atol=1e-3)
    assert np.linalg.norm(after) > np.linalg.norm(before)  # further out, it is bigger


def _extent_of_ase(atoms):
    from lumacryst.core.data import Structure
    from lumacryst.gui.main_window import _extent_of

    return _extent_of(Structure.from_ase(atoms))


def test_large_file_opens_in_the_background(window, tmp_path, monkeypatch):
    """Item 6: a big file is read in a worker thread, with progress and Cancel, so the
    window keeps painting; cancelling leaves the session as it was."""
    import numpy as np
    from ase import Atoms
    from ase.io import write as ase_write

    from lumacryst.core.cancel import Cancelled
    from lumacryst.gui import loader

    rng = np.random.default_rng(6)
    frames = [Atoms("Cu200", positions=rng.random((200, 3)) * 15, cell=[15] * 3, pbc=True)
              for _ in range(30)]  # fmt: skip
    path = tmp_path / "run.xyz"
    ase_write(path, frames, format="extxyz")

    monkeypatch.setattr(loader, "SMALL_FILE", 0)  # treat every file as large
    assert not loader.is_small(path)
    assert window.open_file(path)
    assert window.document.n_frames == 30

    seen = []

    def opener(p, report):
        report(1, 2, "Reading")
        seen.append(p)
        raise Cancelled

    document, error = loader.open_in_background(window, path, opener)
    assert document is None and error is None and seen  # cancelled, no error reported

    def failing(_p, _report):
        raise OSError("disk went away")

    document, error = loader.open_in_background(window, path, failing)
    assert document is None and isinstance(error, OSError)

    # byte counts past 2.1 GB do not fit Qt's int: they used to leave an exception set
    # in shiboken, and the next Qt call then closed the window with a SystemError
    import warnings

    big = []

    def huge(_p, report):
        report(2_586_566_948, 2_586_566_948, "Reading frames")
        report(5 << 30, 0, "Indexing frames")  # a length we do not know yet
        big.append(True)
        return "document"

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # shiboken reports an overflow as a warning
        document, error = loader.open_in_background(window, path, huge)
    assert big and document == "document" and error is None

    # one error that repeats is reported once: a fault inside something that fires
    # again and again used to bury the window under dialogs and crash files
    from lumacryst.gui import crash

    monkeypatch.setattr(crash, "_seen", {})
    written: list[str] = []

    def note(text, directory=None):
        written.append(text)
        return Path("crash.txt")

    monkeypatch.setattr(crash, "write_crash_report", note)

    def boom():
        raise ValueError("the same thing again")

    for _ in range(5):
        try:
            boom()
        except ValueError:
            crash.handle_exception(*sys.exc_info())
    assert len(written) == 1, "only the first of a repeating error is reported"
    assert sum(crash._seen.values()) == 5  # but every one of them is counted

    # a file that cannot be indexed and is far too big to read whole is refused
    from lumacryst.io.readers import HUGE_FILE, ReadError, read_structure

    broken = tmp_path / "broken.xyz"
    broken.write_text("not a trajectory at all\n")
    monkeypatch.setattr("lumacryst.io.readers.HUGE_FILE", 4)
    # the message names the format looked for and does not call the file broken:
    # a name that suggested the wrong format was once the real cause of this
    with pytest.raises(ReadError, match="holds no frames of the extxyz format") as caught:
        read_structure(broken)
    assert "split it" not in str(caught.value)
    assert HUGE_FILE > 0


def test_a_big_trajectory_is_shown_before_its_scan_has_finished(window, tmp_path):
    """The structure appears first; the frames are counted behind it (A05).

    This is what makes a multi-gigabyte run off a cluster usable: indexing it means
    reading all of it, and there is no reason to watch a progress bar before seeing
    the structure that is already there in the first block.
    """
    from lumacryst.gui import loader

    path = tmp_path / "dump.xyz"
    head = '200\nLattice="20 0 0 0 20 0 0 0 20" Properties=species:S:1:pos:R:3\n'
    body = "".join(f"Fe {i % 20}.0 {(i // 20) % 20}.0 0.0\n" for i in range(200))
    with open(path, "w") as out:
        for _ in range(400):
            out.write(head)
            out.write(body)

    assert window.open_file(path)
    assert window.data is not None and len(window.data.structure) == 200
    reader = window.data.trajectory
    assert reader is not None
    assert reader.wait_indexed(timeout=60)
    window._sync_timeline()
    assert window.document.n_frames == 400
    assert window.timeline.isVisible()
    assert loader.SMALL_FILE > 0


def test_playback_does_not_wait_for_symmetry(window, tmp_path):
    """Stepping through a trajectory must not run a symmetry search per frame.

    spglib took tens of seconds on a frame of a few thousand atoms and holds the
    interpreter lock while it does, so every step of a long run stopped the window.
    """
    import time

    import numpy as np
    from ase import Atoms
    from ase.io import write as ase_write

    from lumacryst.analysis import symmetry as sym

    rng = np.random.default_rng(11)
    frames = []
    for _ in range(6):  # a cell with vacancies: spglib's slow case
        atoms = Atoms("Cu300", positions=rng.random((300, 3)) * 18, cell=[18] * 3, pbc=True)
        frames.append(atoms)
    path = tmp_path / "md.extxyz"
    ase_write(path, frames, format="extxyz")

    assert window.open_file(path)
    assert window.document.n_frames == 6
    summary = window._describe(window.data)
    assert "Space group" not in summary, "a trajectory frame must not be searched"

    started = time.perf_counter()
    for frame in (1, 2, 3, 4, 5):
        window.set_frame(frame)
    spent = time.perf_counter() - started
    assert spent < 5.0, f"five frames took {spent:.1f} s"
    assert window._describe(window.data).startswith("Cu300")

    # a single structure still gets its space group, worked out in the background
    from ase.build import bulk

    crystal = tmp_path / "nacl.cif"
    ase_write(crystal, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert window.open_file(crystal)
    window._spacegroup.wait(30_000)
    assert sym.known_spacegroup_label(window.data.structure) == "Fm-3m (225)"
    assert "Space group Fm-3m (225)" in window._describe(window.data)


def test_vectors_and_displacements_dialogs(window, tmp_path):
    """E07 and M04: arrows for what a file carries, and for what moved since a frame."""
    import numpy as np
    from ase.build import bulk
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write as ase_write

    from lumacryst.gui.vectors_dialog import VectorsDialog

    rng = np.random.default_rng(1)
    base = bulk("Cu", cubic=True) * (2, 2, 2)
    frames = []
    for k in range(3):
        atoms = base.copy()
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        atoms.calc = SinglePointCalculator(atoms, energy=-float(k),
                                           forces=rng.normal(size=(len(atoms), 3)))  # fmt: skip
        frames.append(atoms)
    path = tmp_path / "relax.extxyz"
    ase_write(path, frames, format="extxyz")
    assert window.open_file(path)
    # the forces of a frame survive the reader, the cache and the data model
    assert "forces" in window.data.structure.property_names

    dialog = VectorsDialog(window)
    offered = [dialog.source.itemData(i) for i in range(dialog.source.count())]
    assert "forces" in offered and "displacements" in offered

    before = sum(len(c) for c in window.graph.render_scene.cylinders)
    dialog.source.setCurrentIndex(dialog.source.findData("forces"))
    assert window.style_.vector_source == "forces"
    assert sum(len(c) for c in window.graph.render_scene.cylinders) > before
    assert any(m.role == "arrow" for m in window.graph.render_scene.meshes)
    assert "eV/Å" in dialog.summary()

    # displacements from a chosen frame, worked out against the frame on screen
    window.set_frame(2)
    moves = VectorsDialog(window, "displacements")
    assert window.style_.vector_source == "displacements"
    assert "displacements" in (window.style_.vector_extra or {})
    assert "moved more than" in moves.summary()
    assert any(m.role == "arrow" for m in window.graph.render_scene.meshes)

    moves.cancel()  # cancelling puts the view back the way it was
    assert window.style_.vector_source == "forces"


def test_drawing_range_dialog(window, tmp_path):
    """E03: a fractional box to draw, and nothing else changed."""
    from ase.build import bulk

    from lumacryst.gui.range_dialog import DrawingRangeDialog

    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert window.open_file(path)
    atoms_before = sum(len(b.centers) for b in window.graph.render_scene.spheres)
    structure_before = len(window.data.structure)

    dialog = DrawingRangeDialog(window)
    for box in dialog.highs:
        box.setValue(2.0)
    assert window.style_.range_hi == (2.0, 2.0, 2.0)
    assert sum(len(b.centers) for b in window.graph.render_scene.spheres) > atoms_before
    assert len(window.data.structure) == structure_before, "drawing only, not the structure"

    dialog.whole_cells()  # Reset goes back to the repeat count
    assert window.style_.range_lo is None and window.style_.range_hi is None
    assert sum(len(b.centers) for b in window.graph.render_scene.spheres) == atoms_before

    for box in dialog.highs:
        box.setValue(1.5)
    dialog.cancel()
    assert window.style_.range_hi is None
    assert sum(len(b.centers) for b in window.graph.render_scene.spheres) == atoms_before


def test_polarity_dialog_reports_a_polar_slab(window, tmp_path):
    """D03: the check, the report, and the advice that goes with it."""
    from ase.build import bulk
    from ase.io import write as ase_write

    from lumacryst.analysis.polarity import check
    from lumacryst.gui.polarity_dialog import PolarityDialog, report_text

    slab = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (1, 1, 3)
    slab.center(vacuum=8.0, axis=2)
    slab.pbc = (True, True, True)
    height = slab.positions[:, 2]
    del slab[[i for i, a in enumerate(slab) if a.symbol == "Cl" and height[i] > height.max() - 1]]
    path = tmp_path / "polar.cif"
    ase_write(path, slab)
    assert window.open_file(path)

    report = check(window.data.structure)
    assert report.polar
    dialog = PolarityDialog(window, report)
    assert "polar" in dialog.windowTitle().lower() or "Polarity" in dialog.windowTitle()
    body = dialog.body.toPlainText()
    assert "Dipole" in body and "e·Å" in body
    assert "dipole correction" in body
    dialog.copy()
    assert "Dipole" in report_text(report)


def test_feedback_dialog_builds_a_request(window):
    """Q05: Help → Feedback opens a pre-filled request, and sends nothing itself."""
    from lumacryst.gui.feedback_dialog import FeedbackDialog

    dialog = FeedbackDialog(window)
    dialog.title.setText("Nanowire builder")
    dialog.problem.setPlainText("Cut a wire along [110] from a bulk cell")
    dialog.proposal.setPlainText("A dialog with a cross-section")
    request = dialog.build()
    assert request.url.startswith("https://github.com/Lumacryst/lumacryst/issues/new?")
    assert "feature_request.yml" in request.url
    assert "%5BFeature%5D" in request.url  # the title is prefixed once
    assert dialog.last_url is None, "nothing opens until the user asks for it"


def test_bond_distribution_window(window, tmp_path):
    """M06: bond lengths and angles over the frames of a run, with the table."""
    import numpy as np
    from ase.build import bulk
    from ase.io import write as ase_write

    rng = np.random.default_rng(3)
    base = bulk("Si", "diamond", a=5.43, cubic=True)
    frames = []
    for _ in range(4):
        atoms = base.copy()
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        frames.append(atoms)
    path = tmp_path / "si.extxyz"
    ase_write(path, frames, format="extxyz")
    assert window.open_file(path)

    win = window.show_distributions()
    assert win.n_frames == 4
    assert win.compute()
    assert win.result.frames == 4
    assert win.result.total.mean == pytest.approx(2.35, abs=0.05)
    assert "Si–Si" in win.chosen_groups()
    assert "bond lengths over 4 frames" in win.summary.toPlainText()

    win.kind.setCurrentIndex(win.kind.findData("angle"))
    assert win.result is None, "switching what is measured clears the old answer"
    assert win.compute()
    assert win.result.kind == "angle"
    assert win.result.total.mean == pytest.approx(109.5, abs=1.5)

    csv = win.export_data(tmp_path / "dist.csv")
    assert csv is not None and csv.read_text(encoding="utf-8").startswith("angle (°)")
    assert win.export_figure(tmp_path / "dist.png").stat().st_size > 1000


def test_materials_dialog(window, h2o_file):
    """G12: a material per surface and a lighting preset, shown at once."""
    from lumacryst.gui.materials_dialog import MaterialsDialog
    from lumacryst.visual import materials as library

    assert window.open_file(h2o_file)
    before = window.graph.render_scene.shading.specular

    dialog = MaterialsDialog(window)
    assert set(dialog.pickers) == set(library.SURFACES)
    dialog.pickers["atoms"].setCurrentIndex(dialog.pickers["atoms"].findData("matte"))
    assert dict(window.style_.materials)["atoms"] == "matte"
    assert window.graph.render_scene.shading.specular < before

    dialog.pickers["polyhedra"].setCurrentIndex(dialog.pickers["polyhedra"].findData("glass"))
    assert dict(window.style_.materials)["polyhedra"] == "glass"

    dialog.lighting.setCurrentIndex(dialog.lighting.findData("rim"))
    assert window.style_.lighting == "rim"

    dialog.defaults()
    assert dict(window.style_.materials) == library.DEFAULTS
    assert window.style_.lighting == "studio"

    dialog.pickers["atoms"].setCurrentIndex(dialog.pickers["atoms"].findData("metallic"))
    dialog.cancel()  # back to what the style held before the dialog opened
    assert library.as_dict(window.style_.materials) == library.DEFAULTS
    assert window.graph.render_scene.shading.specular == pytest.approx(before)


def test_movie_dialog(window, tmp_path):
    """G05: a run playing and a structure turning, written from the window's style."""
    import numpy as np
    from ase.build import bulk
    from ase.io import write as ase_write
    from PIL import Image, ImageSequence

    from lumacryst.gui.movie_dialog import MovieDialog
    from lumacryst.render.export import movie as movies

    rng = np.random.default_rng(5)
    base = bulk("Cu", cubic=True)
    frames = []
    for _ in range(6):
        atoms = base.copy()
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        frames.append(atoms)
    path = tmp_path / "run.extxyz"
    ase_write(path, frames, format="extxyz")
    assert window.open_file(path)

    dialog = MovieDialog(window)
    assert [dialog.subject.itemData(k) for k in range(dialog.subject.count())] == [
        "trajectory",
        "rotation",
    ]
    assert [dialog.format.itemData(k) for k in range(dialog.format.count())] == list(
        movies.formats()
    )
    dialog.size.setCurrentIndex(0)
    dialog.stride.setValue(2)
    assert dialog.how_many() == 3
    written = dialog.save(tmp_path / "run.gif")
    assert written is not None and written.exists()
    with Image.open(written) as gif:
        assert sum(1 for _ in ImageSequence.Iterator(gif)) == 3

    turning = MovieDialog(window)
    turning.subject.setCurrentIndex(turning.subject.findData("rotation"))
    turning.size.setCurrentIndex(0)
    turning.turns.setValue(0.25)
    assert not turning.range_row.isEnabled() and turning.turns.isEnabled()
    assert turning.how_many() == movies.MovieSpec(turns=0.25).rotation_steps
    spin = turning.save(tmp_path / "spin.gif")
    assert spin is not None and spin.stat().st_size > 500


def test_ambient_occlusion_dialog(window, h2o_file):
    """G01: strength and reach, applied at once, and honest when it cannot run."""
    from lumacryst.gui.occlusion_dialog import OcclusionDialog
    from lumacryst.render.realtime import occlusion

    assert window.open_file(h2o_file)
    assert window.style_.ambient_occlusion == 0.0

    dialog = OcclusionDialog(window)
    usable, why = occlusion.available()
    assert dialog.strength.isEnabled() is usable
    if not usable:
        assert why[:20] in dialog.note.text()

    dialog.strength.setValue(70)
    dialog.radius.setValue(3.5)
    assert window.style_.ambient_occlusion == pytest.approx(0.7)
    assert window.style_.ao_radius == pytest.approx(3.5)
    assert "70%" in dialog.amount.text()

    window._draw()  # the pass is only attached where the backend can run it
    names = [type(p).__name__ for p in window.renderer.effect_passes]
    assert ("AmbientOcclusionPass" in names) is usable

    dialog.cancel()
    assert window.style_.ambient_occlusion == 0.0
    window._draw()
    assert "AmbientOcclusionPass" not in [type(p).__name__ for p in window.renderer.effect_passes]


def test_background_dialog(window, h2o_file):
    """G12: a flat canvas or a gradient, shown at once and remembered."""
    import numpy as np

    from lumacryst.gui.background_dialog import BackgroundDialog
    from lumacryst.render.realtime.view import render_image

    assert window.open_file(h2o_file)
    dialog = BackgroundDialog(window)
    assert dialog.top_mode.itemData(0) == "none"  # no gradient, unless one is chosen
    assert window.graph.render_scene.background_top is None

    dialog.top_mode.setCurrentIndex(dialog.top_mode.findData("dark"))
    assert window.style_.background_top_mode == "dark"
    assert window.graph.render_scene.background_top is not None

    # the canvas really is a gradient: the top of a saved picture differs from the foot
    picture = render_image(window.graph.render_scene, size=(64, 48))
    assert not np.allclose(picture[1, 1, :3], picture[-2, 1, :3], atol=8)

    dialog.mode.setCurrentIndex(dialog.mode.findData("black"))
    assert window.style_.background == (0.0, 0.0, 0.0, 1.0)
    assert not dialog.colour.isEnabled()  # a preset needs no colour of its own

    dialog.cancel()
    assert window.style_.background_top_mode == "none"
    assert window.graph.render_scene.background_top is None

    # the setting is one a session is remembered by
    from lumacryst.visual.build import REMEMBERED_FIELDS

    assert "background_top_mode" in REMEMBERED_FIELDS


def test_low_dimensional_builder_dialog(window):
    """B08, B22, B20, B25: tube, ribbon and wire from one dialog, with a picture."""
    from lumacryst.gui.builder_dialogs import LowDimensionalDialog

    dialog = LowDimensionalDialog(window)
    assert [dialog.kind.itemData(k) for k in range(dialog.kind.count())] == [
        "tube",
        "ribbon",
        "wire",
    ]
    from PySide6.QtWidgets import QDialogButtonBox

    def buildable(dlg) -> bool:
        return dlg.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()

    assert dialog.params()["kind"] == "tube"
    assert buildable(dialog)
    assert "48 atoms" in dialog.preview.text()  # it says what it will build

    window.build_new("lowdim", **dialog.params())
    assert len(window.data.structure) == 48  # a (6, 6) tube two units long

    dialog.kind.setCurrentIndex(dialog.kind.findData("wire"))
    dialog.diameter.setValue(10.0)
    assert dialog.params()["section"] == "round"
    window.build_new("lowdim", **dialog.params())
    wire_atoms = len(window.data.structure)
    assert wire_atoms > 0

    # capping is a step, so it can be undone like any other
    window.passivate_structure()
    assert len(window.data.structure) > wire_atoms
    assert "H" in window.data.structure.to_ase().get_chemical_symbols()
    window.undo()
    assert len(window.data.structure) == wire_atoms

    # the preview follows the settings
    def atom_count(dlg) -> int:
        return int(dlg.preview.text().split(" atoms")[0].split("·")[-1])

    wide = atom_count(dialog)
    dialog.diameter.setValue(6.0)
    assert atom_count(dialog) < wide


# ------------------------------------------------- P1 rows that were never ticked
def test_atom_info_reports_the_selected_atoms(window, h2o_file) -> None:
    """H02: the info panel's contents, which nothing covered before."""
    window.open_file(h2o_file)
    window.set_selection({0, 1})
    table = window.selection_table()
    assert "O" in table and "H" in table
    assert table.count("\n") >= 2  # a header and a row per atom
    assert window.actions["analyze.info"].isEnabled()


def test_safe_mode_is_decided_once_and_reported(window) -> None:
    """Q04: the feature set is chosen at the first call and then never changes.

    Whether safe mode ends up on depends on the machine — a CI runner with a real
    adapter says no, this container's software adapter says yes — so what is checked
    is the contract: one decision, reported consistently, whatever is asked later.
    """
    from lumacryst.render.realtime import gpu

    decided = gpu.configure()  # the window has already configured it
    assert isinstance(decided, bool)
    assert gpu.is_safe_mode() is decided
    assert gpu.configure(True) is decided, "the decision does not change under us"
    assert gpu.configure(False) is decided


# --------------------------------- adlayer and ordering dialogs (D09-D11)
def test_the_adlayer_dialog_makes_patterns_and_a_step(window, tmp_path):
    """The dialog's output has to be a step, so a pattern can be undone and saved."""
    from ase.io import write

    from lumacryst.gui.pattern_dialogs import AdlayerDialog

    path = tmp_path / "slab.xyz"
    write(path, _fcc111("Pt", size=(3, 3, 3), vacuum=10.0))
    window.open_file(path)

    dialog = AdlayerDialog(window.data.structure, window)
    dialog.species.setCurrentText("CO")
    dialog.count.setValue(2)
    dialog.patterns.setValue(3)
    dialog._generate()
    assert dialog.results, dialog.preview.text()
    assert dialog.choices.count() == len(dialog.results)

    before = len(window.data.structure)
    assert window.apply_step(dialog.step_for(0))
    assert len(window.data.structure) == before + 4  # two CO
    assert window.document.undo()
    assert len(window.data.structure) == before


def test_the_adlayer_dialog_reports_a_refusal_rather_than_raising(window, tmp_path):
    from ase.io import write

    from lumacryst.gui.pattern_dialogs import AdlayerDialog

    path = tmp_path / "slab.xyz"
    write(path, _fcc111("Pt", size=(2, 2, 3), vacuum=10.0))
    window.open_file(path)
    dialog = AdlayerDialog(window.data.structure, window)
    dialog.count.setValue(500)
    dialog._generate()  # must not raise
    assert not dialog.results
    assert "sites are available" in dialog.preview.text()


def test_the_ordering_dialog_makes_an_undoable_step(window, tmp_path):
    from ase.io import write

    from lumacryst.gui.pattern_dialogs import OrderingDialog

    path = tmp_path / "slab.xyz"
    write(path, _fcc111("Pt", size=(2, 2, 4), vacuum=10.0))
    window.open_file(path)
    dialog = OrderingDialog(window.data.structure, window)
    dialog.elements.setText("Pt Ni")
    dialog.kind.setCurrentIndex(dialog.kind.findData("shells"))
    dialog._generate()
    assert dialog.results, dialog.preview.text()

    assert window.apply_step(dialog.step_for(0))
    symbols = set(window.data.structure.symbols)
    assert "Ni" in symbols
    assert window.document.undo()
    assert set(window.data.structure.symbols) == {"Pt"}


def test_a_generated_pattern_can_open_in_its_own_tab(window, tmp_path):
    from ase.io import write

    from lumacryst.gui.pattern_dialogs import AdlayerDialog

    path = tmp_path / "slab.xyz"
    write(path, _fcc111("Pt", size=(3, 3, 3), vacuum=10.0))
    window.open_file(path)
    tabs_before = window.doc_tabs.count()
    dialog = AdlayerDialog(window.data.structure, window)
    dialog.count.setValue(1)
    dialog.patterns.setValue(2)
    dialog._generate()
    assert window.apply_step_in_new_tab(dialog.step_for(0), "pattern 1")
    assert window.doc_tabs.count() == tabs_before + 1
    # the new tab keeps the pipeline it came from, so the step undoes back to the slab
    assert window.document.undo()


# ------------------------------------------------- several views at once (G09)
def test_switching_to_four_views_keeps_the_view_you_had(window, tmp_path):
    from ase.io import write as ase_write

    path = tmp_path / "cu.xyz"
    ase_write(path, _fcc111("Cu", size=(2, 2, 2), vacuum=6.0))
    window.open_file(path)
    assert window.layout_name == "single"
    before = tuple(window.camera.local.position)

    window.set_layout("four")
    assert window.layout_name == "four"
    assert len(window.pane_cameras) == 4
    # the first pane is the camera that was already there, not a new one
    assert window.pane_cameras[0] is window.camera
    assert tuple(window.pane_cameras[0].local.position) == before
    # and the others look somewhere else
    assert any(tuple(c.local.position) != before for c in window.pane_cameras[1:])

    window.set_layout("single")
    assert window.layout_name == "single" and window.pane_cameras == []


def test_every_pane_has_its_own_controller(window, tmp_path):
    """Each pane is turned by a controller of its own; the active pane is only the one
    that is outlined and that One View keeps."""
    from ase.io import write as ase_write

    path = tmp_path / "cu.xyz"
    ase_write(path, _fcc111("Cu", size=(2, 2, 2), vacuum=6.0))
    window.open_file(path)
    window.set_layout("four")
    assert window.active_pane == 0
    window.set_active_pane(2)
    assert window.active_pane == 2
    controls = window._pane_controls[:4]
    for (_viewport, controller), camera in zip(controls, window.pane_cameras, strict=True):
        assert list(controller.cameras) == [camera] and controller.enabled
    assert not window.controller.enabled  # the single view's controller stands down
    window.set_active_pane(9)  # out of range: left alone rather than crashing
    assert window.active_pane == 2
    window.set_layout("single")
    assert window.controller.enabled
    assert all(not c.enabled and not list(c.cameras) for _v, c in window._pane_controls)


def test_the_view_layouts_are_one_exclusive_choice(window, h2o_file):
    """They were three independent checkboxes: all three could be lit at once, and
    unchecking the active one left the layout split with the button dark."""
    assert window.open_file(h2o_file)
    actions = {n: window.actions[f"view.viewports.{n}"] for n in ("single", "two", "four")}

    window.set_layout("two")
    assert window.layout_name == "two"
    assert [n for n, a in actions.items() if a.isChecked()] == ["two"]

    window.set_layout("four")
    assert [n for n, a in actions.items() if a.isChecked()] == ["four"]

    window.set_layout("single")
    assert [n for n, a in actions.items() if a.isChecked()] == ["single"]


def test_pressing_in_a_pane_gives_it_the_camera(window, h2o_file):
    """set_active_pane existed and nothing ever called it, so a split view turned
    as one whichever pane the pointer was over."""
    assert window.open_file(h2o_file)
    window.set_layout("four")
    assert len(window.pane_cameras) == 4

    width, height = (int(v) for v in window.canvas.get_physical_size())
    # Top-left and bottom-right of the four-pane grid must be different panes.
    window._activate_pane_at(width * 0.25, height * 0.25)
    first = window.active_pane
    window._activate_pane_at(width * 0.75, height * 0.75)
    assert window.active_pane != first


def test_closing_a_dock_clears_its_ribbon_toggle(window, h2o_file):
    """A dock has its own close button, which never went through the handler the
    ribbon calls, so the tool stayed lit after the console was shut."""
    assert window.open_file(h2o_file)
    action = window.actions["view.console"]
    window.toggle_console(True)
    assert action.isChecked()

    window.console.close()  # the dock's own button, not the ribbon
    assert not action.isChecked()


def test_the_fix_tool_says_which_way_it_will_go(window, h2o_file):
    assert window.open_file(h2o_file)
    action = window.actions["build.fix"]
    window.selection = {0, 1}
    window.update_commands()
    assert action.text() == "Fix Selected"

    window.fix_selected()
    window.selection = {0, 1}
    window.update_commands()
    assert action.text() == "Unfix Selected"


def test_dft_output_does_not_open_a_window_by_itself(window):
    """It covered the structure the user opened the file to look at."""
    from pathlib import Path

    data = Path(__file__).parent / "data" / "vasp"
    if window.electronic_window is not None:
        window.electronic_window.hide()  # an earlier test may have opened it
    assert window.open_file(data / "si_bands" / "vasprun.xml.gz")
    shown = window.electronic_window is not None and window.electronic_window.isVisible()
    assert not shown, "reading DFT output must not open the window by itself"
    assert "electronic structure" in window.statusBar().currentMessage().lower()


# --- interstitials panel (B11) ------------------------------------------------------
def test_interstitial_panel_previews_cycles_and_places(window, tmp_path):
    from ase.build import bulk

    path = tmp_path / "Cu.vasp"
    write(path, bulk("Cu", cubic=True).repeat(2), format="vasp")
    window.open_file(path)
    assert window.actions["build.interstitial"].isEnabled()
    window.show_adsorption_panel()
    panel = window.show_interstitial_panel()
    assert not window.adsorption.isVisible()  # one live session at a time
    assert len(panel.sites) == 96 and "96" in panel.info.text()
    assert len(_markers(window)[0]) == 96 and len(_preview(window)[0]) == 1
    octa = next(panel.target.itemData(i) for i in range(panel.target.count())
                if (panel.target.itemData(i) or "").startswith("octahedral"))  # fmt: skip
    panel.target.setCurrentIndex(panel.target.findData(octa))
    cands = panel.candidates()
    assert len(cands) == 32 and len(_markers(window)[0]) == 32
    assert panel.current == cands[0] and "1 of 32" in panel.where.text()
    panel.next.click()
    assert panel.current == cands[1]
    assert panel.handle_key("ArrowLeft") and panel.current == cands[0]
    panel.element.setText("C")
    ghost = _preview(window)[0].centers[0].copy()
    assert len(window.data.structure) == 32  # nothing is added by looking
    assert panel.handle_key("Enter")
    s = window.data.structure
    assert len(s) == 33 and s.symbols[-1] == "C"
    assert s.positions[-1] == pytest.approx(ghost, abs=1e-5)
    assert window.document.undo_label == "C interstitial (octahedral)"
    # The sites are still the host's: the new atom took one and the preview moved on.
    assert len(panel.sites) == 96 and int(panel.occupied.sum()) == 1
    assert len(panel.candidates()) == 31 and panel.current == cands[1]
    assert "31 free of 32" in panel.target.currentText()
    # A marker click moves the preview; a second click on it places.
    assert not panel.pick(cands[5]) and panel.current == cands[5]
    assert panel.pick(cands[5])
    window.undo()
    assert len(window.data.structure) == 32 and not panel.occupied.any()
    # An element that does not exist cannot be placed, and says so.
    panel.element.setText("Qq")
    assert not panel.place_button.isEnabled() and "not an element" in panel.summary.text()
    assert not window.place_previewed() and _preview(window) == []
    panel.element.setText("H")
    panel.done_button.click()
    assert not panel.isVisible() and _markers(window) == [] and _preview(window) == []


def test_interstitial_fill_and_coordinates(window, tmp_path):
    from ase.build import bulk

    path = tmp_path / "Fe.vasp"
    write(path, bulk("Fe", cubic=True).repeat(3), format="vasp")
    window.open_file(path)
    panel = window.show_interstitial_panel()
    tet = next(panel.target.itemData(i) for i in range(panel.target.count())
               if (panel.target.itemData(i) or "").startswith("tetrahedral"))  # fmt: skip
    panel.target.setCurrentIndex(panel.target.findData(tet))
    panel.fill.setChecked(True)
    assert len(panel.chosen()) == 12 * 27 and panel.place_button.text() == "Place 324"
    panel.spacing.setValue(4.0)
    few = panel.chosen()
    assert 1 < len(few) < 100 and len(_preview(window)[0]) == len(few)
    assert window.place_previewed()
    s = window.data.structure
    assert len(s) == 54 + len(few) and window.document.undo_label.startswith("H interstitial ×")
    added = s.positions[54:]
    for i in range(len(added)):
        d = added[:i] - added[i]
        f = d @ np.linalg.inv(s.cell)
        assert i == 0 or np.linalg.norm((f - np.round(f)) @ s.cell, axis=1).min() >= 4.0
    window.undo()  # the whole fill is one step
    assert len(window.data.structure) == 54
    # Typed coordinates: fractional and Cartesian name the same point.
    panel.fill.setChecked(False)
    panel.manual.setChecked(True)
    panel.fractional.setChecked(True)
    for spin, value in zip(panel.coords, (0.5, 0.25, 0.0), strict=True):
        spin.setValue(value)
    a = s.cell[0, 0]
    assert panel.typed_position() == pytest.approx([0.5 * a, 0.25 * a, 0.0])
    panel.fractional.setChecked(False)
    assert [spin.value() for spin in panel.coords] == pytest.approx(
        [0.5 * a, 0.25 * a, 0], abs=1e-4
    )
    assert _preview(window)[0].centers[0] == pytest.approx([0.5 * a, 0.25 * a, 0.0], abs=1e-4)
    assert window.place_previewed() and len(window.data.structure) == 55
    window.undo()
    # On top of an atom is refused before anything is applied.
    for spin in panel.coords:
        spin.setValue(0.0)
    assert not panel.place_button.isEnabled() and "too close" in panel.summary.text()
    assert not window.place_previewed() and len(window.data.structure) == 54
    panel.manual.setChecked(False)
    panel.close()


def test_interstitial_panel_explains_a_molecule(window, h2o_file):
    window.open_file(h2o_file)
    panel = window.show_interstitial_panel()
    assert panel.sites == [] and "periodic" in panel.info.text()
    assert not panel.place_button.isEnabled()
    panel.close()


# --- ribbon icon grid ---------------------------------------------------------------
def test_ribbon_icon_grid_is_even_and_every_tool_has_its_own_icon(window):
    """The face lift: each group is a full rectangle of icon tiles, no tool is a
    strip of text, and no two tools on a tab share a picture."""
    from collections import Counter

    from PySide6.QtCore import Qt

    from lumacryst.gui.iconset import ICON_DIR
    from lumacryst.gui.ribbon import BIG_TILE, GRID_ROWS, TILE

    ribbon = window.ribbon
    assert ribbon.set_labels("grid", remember=False) == "grid"
    for (tab, title), group in ribbon._groups.items():
        cells = set()
        for button, row, column, rows in group.tiles():
            assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
            assert button.size() == (BIG_TILE if rows > 1 else TILE), (tab, title)
            assert not button.icon().isNull(), button.defaultAction().text()
            assert button.toolTip().startswith("<b>"), "the name lives in the tooltip"
            cells |= {(row + k, column) for k in range(rows)}
        columns = max(c for _r, c in cells) + 1
        assert len(cells) == GRID_ROWS * columns, f"{tab} / {title} has a gap in its grid"
    for command in window.registry:
        assert (ICON_DIR / f"{command.icon}.svg").exists(), command.id
    used = Counter((c.tab, c.icon) for c in window.registry)
    assert [k for k, n in used.items() if n > 1] == []
    # Every tab fits the window as it opens without scrolling (1200 px until 25 Dec,
    # when the owner asked for room for more tools; the window opens at 1290 px).
    from lumacryst.gui.main_window import OPENING_SIZE

    limit = OPENING_SIZE[0]
    window.resize(limit, 800)
    for i in range(ribbon.pages.count()):
        page = ribbon.pages.widget(i).widget()
        name = ribbon.tabs.tabText(i)
        widths = {g.title: (g.sizeHint().width(), g.minimumWidth(), g._holder.sizeHint().width())
                  for g in ribbon._tab_groups[name]}  # fmt: skip
        assert page.sizeHint().width() <= limit - 12, (name, widths)
    # The older layouts are still there for anyone who wants the names.
    assert ribbon.set_labels("text", remember=False) == "text"
    some = next(b for b in ribbon.buttons() if b.property("ribbonSize") == "large")
    assert some.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextUnderIcon
    ribbon.set_labels("grid", remember=False)


def test_fill_dialog_by_count_and_density(window, pt111_file):
    from lumacryst.gui.structure_dialogs import FillDialog

    window.open_file(pt111_file)
    assert window.actions["build.fill"].isEnabled()
    d = FillDialog(window)
    d.region.setCurrentIndex(d.region.findData("above"))
    assert d.lo[2].value() > 0.3 and not d.lo[2].isEnabled()  # starts above the top layer
    d.count.setValue(5)
    assert d.ok.isEnabled() and "5 H2O placed" in d.note.text()
    assert window.apply_step(d.step()) and len(window.data.structure) == 27 + 15
    window.undo()
    d.by.setCurrentIndex(d.by.findData("density"))
    d.density.setValue(1.0)
    assert d.step().count > 5 and d.ok.isEnabled()
    d.species.setText("Zz9")
    assert not d.ok.isEnabled() and "not an element" in d.note.text()
    # A molten salt over the slab, with corrosion impurities.
    d.preset.setCurrentIndex(d.preset.findData("FLiBe (2 LiF : 1 BeF2)"))
    assert d.density.value() == pytest.approx(1.94) and not d.species.isEnabled()
    d._add_impurity(d.add_impurity.findData("CrF2"))
    d._add_impurity(d.add_impurity.findData("HF"))
    assert d.impurities.text() == "CrF2: 1, HF: 1" and d.ok.isEnabled()
    step = d.step()
    names = dict(step.mixture)
    assert names["LiF"] == 2 * names["BeF2"] and names["CrF2"] == 1 and names["HF"] == 1
    assert window.apply_step(step) and "Cr" in window.data.structure.symbols
    assert window.document.undo_label == "Fill with FLiBe with impurities"
    window.undo()
    d.impurities.setText("Kryptonite: 3")
    assert not d.ok.isEnabled()
    d.deleteLater()


def test_energy_graph_follows_playback_and_takes_clicks(window, tmp_path):
    """Dynamics → Run Log on the open trajectory: the marker is on the frame in the
    view, moves with it, and a click on the plot goes to that frame."""
    from types import SimpleNamespace

    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    frames = []
    for k in range(8):
        a = Atoms("Cu2", positions=[(0, 0, 0), (2.2 + 0.05 * k, 0, 0)], cell=[8, 8, 8], pbc=True)
        a.calc = SinglePointCalculator(a, energy=-3.0 + 0.1 * (k - 4) ** 2)
        frames.append(a)
    path = tmp_path / "run.extxyz"
    write(path, frames)
    window.open_file(path)
    window.show_plots(3)
    plots = window.plots_window
    assert plots.log_from_trajectory() and plots.log_follows, plots.log_note.toPlainText()
    plots.log_series.setCurrentIndex(plots.log_series.findData("energy"))
    assert plots._marker is not None and plots._marker.get_xdata()[0] == 0
    window.timeline.set_frame(5)
    assert plots._marker.get_xdata()[0] == 5  # followed, without a replot
    assert plots.frame_at(2.4) == 2 and plots.frame_at(99) == 7
    plots._log_clicked(SimpleNamespace(inaxes=object(), xdata=6.2))
    assert window.document.frame == 6 and plots._marker.get_xdata()[0] == 6
    plots._log_clicked(SimpleNamespace(inaxes=None, xdata=1.0))  # outside the axes
    assert window.document.frame == 6
    # A log read from a file is not the frames: no marker, no jumping.
    (tmp_path / "OSZICAR").write_text(
        "   1 F= -.10000000E+02 E0= -.10000000E+02  d E =-.100000E+02\n"
        "   2 F= -.10100000E+02 E0= -.10100000E+02  d E =-.100000E-00\n"
    )
    assert plots.load_log(tmp_path / "OSZICAR") and not plots.log_follows
    assert plots._marker is None and plots.frame_at(1.0) is None
    plots.close()


def test_constraint_dialog_and_guides_in_the_view(window, pt111_file):
    from lumacryst.gui.structure_dialogs import ConstraintDialog

    window.open_file(pt111_file)
    before = len(window.graph.render_scene.lines)
    d = ConstraintDialog(window)
    assert not d.ok.isEnabled() and "Select" in d.note.text()
    window.set_selection([20, 21])
    d._update()
    assert d.ok.isEnabled() and "line along [0 0 1]" in d.note.text()
    d.kind.setCurrentIndex(d.kind.findData("plane"))
    assert "normal" in d.note.text() and not d.spring.isEnabled()
    assert window.apply_step(d.step())
    assert len(window.graph.render_scene.lines) == before + 1  # the guides are drawn
    window.set_selection([20, 21])  # an edit clears the selection
    d.kind.setCurrentIndex(d.kind.findData("spring"))
    assert d.spring.isEnabled() and d.ok.isEnabled()
    window.set_selection([20])
    d._update()
    assert not d.ok.isEnabled() and "two atoms" in d.note.text()
    window.undo()
    assert len(window.graph.render_scene.lines) == before
    d.deleteLater()


def test_grab_and_rotate_in_the_window(window, pt111_file):
    from types import SimpleNamespace

    window.open_file(pt111_file)
    window.view_along(2)
    key = lambda k: window._on_key(SimpleNamespace(key=k))  # noqa: E731
    before = window.data.structure.positions.copy()
    key("g")
    assert window._manip is None  # nothing selected, nothing to move
    window.set_selection([24, 25])
    key("g")
    assert window._manip["mode"] == "move"
    window._on_move(SimpleNamespace(x=100, y=100))  # where the pointer was
    window._on_move(SimpleNamespace(x=140, y=100))
    shift = window._manip["shift"].copy()
    assert np.linalg.norm(shift) > 0.1 and abs(shift[2]) < 1e-6  # in the plane of the screen
    ghost = [b for b in window.graph.render_scene.spheres if b.role == "preview"]
    assert len(ghost) == 1 and np.allclose(ghost[0].centers, before[[24, 25]] + shift, atol=1e-5)
    assert np.allclose(window.data.structure.positions, before)  # not applied yet
    key("z")  # lock to z: a sideways drag seen along z moves nothing
    assert window._manip["axis"] == "z" and np.allclose(window._manip["shift"], 0, atol=1e-6)
    key("z")  # the same key frees it again
    assert window._manip["axis"] is None and np.allclose(window._manip["shift"], shift)
    key("Enter")
    after = window.data.structure.positions
    assert window._manip is None and np.allclose(after[[24, 25]], before[[24, 25]] + shift)
    assert np.allclose(after[:24], before[:24]) and window.selection == {24, 25}
    assert window.document.undo_label == "Move 2 atoms"
    window.undo()
    # Rotate, then Esc: nothing changes and no step is made.
    window.set_selection([24, 25, 26])
    key("r")
    window._on_move(SimpleNamespace(x=0, y=0))
    window._on_move(SimpleNamespace(x=90, y=0))
    assert window._manip["degrees"] == 45
    window.clear_selection()  # what Esc is bound to
    assert window._manip is None and window.selection == {24, 25, 26}
    assert np.allclose(window.data.structure.positions, before)
    # Rotate and accept with a click: distances inside the group are kept.
    key("r")
    window._on_move(SimpleNamespace(x=0, y=0))
    window._on_move(SimpleNamespace(x=60, y=0))
    assert window.finish_manipulation(True)
    p = window.data.structure.positions[[24, 25, 26]]
    q = before[[24, 25, 26]]
    assert np.allclose(np.linalg.norm(p[0] - p[1]), np.linalg.norm(q[0] - q[1]))
    assert np.allclose(p.mean(0), q.mean(0)) and not np.allclose(p, q)
    assert window.document.undo_label == "Rotate by 30.0°, 3 atoms"
    window.undo()


def test_scene_panel_hides_and_selects(window, tmp_path):
    from ase.build import bulk
    from PySide6.QtCore import Qt

    path = tmp_path / "NaCl.vasp"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True), format="vasp")
    window.open_file(path)
    window.toggle_scene(True)
    panel = window.scene_panel
    assert window.actions["view.scene"].isChecked()
    assert [panel.tree.topLevelItem(i).text(0) for i in range(4)] == [
        "Unit cell", "Bonds", "Cl   (4 atoms)", "Na   (4 atoms)",
    ]  # fmt: skip
    unchecked, checked = Qt.CheckState.Unchecked, Qt.CheckState.Checked
    panel.row("el:Cl").setCheckState(0, unchecked)
    chlorine = {i for i, x in enumerate(window.data.structure.symbols) if x == "Cl"}
    assert window.hidden == chlorine and "4 hidden" in panel.row("el:Cl").text(0)
    panel._picked(panel.row("el:Na"))
    assert window.selection == set(range(8)) - chlorine
    panel.row("cell").setCheckState(0, unchecked)
    assert window.style_.show_cell is False
    panel.row("bonds").setCheckState(0, unchecked)
    assert window.style_.show_bonds is False
    window.show_all()  # hiding here is the ordinary hidden set
    assert panel.row("el:Cl").checkState(0) == checked and not window.hidden
    window.hidden = {next(iter(chlorine))}
    window.refresh()
    assert panel.row("el:Cl").checkState(0) == Qt.CheckState.PartiallyChecked
    window.hidden = set()
    window.set_style(show_cell=True, show_bonds=True)
    assert panel.row("cell").checkState(0) == checked
    # ticking a row redraws the view from inside Qt's handling of that row: the row
    # must be changed in place, not deleted and rebuilt (a use after free on Windows)
    item = panel.row("el:Na")
    item.setCheckState(0, unchecked)
    assert panel.row("el:Na") is item and "4 hidden" in item.text(0)
    item.setCheckState(0, checked)
    assert panel.row("el:Na") is item and not window.hidden
    window.toggle_scene(False)
    assert not window.actions["view.scene"].isChecked()


def test_salt_window_runs_each_analysis(window, tmp_path):
    from ase.build import fcc111

    from lumacryst.builders.fill import fill_mixture

    slab = fcc111("Ni", (3, 3, 3), vacuum=11.0)
    slab.pbc = True
    top = slab.get_scaled_positions()[:, 2].max()
    out, _ = fill_mixture(slab, [("LiF", 8), ("BeF2", 4)], lo=(0, 0, top + 0.08),
                          hi=(1, 1, 0.97), min_distance=1.6, seed=2)  # fmt: skip
    frames = [out.copy() for _ in range(3)]
    frames[2].positions[26, 2] += 5.0  # a nickel atom leaves the surface
    path = tmp_path / "salt.extxyz"
    write(path, frames)
    window.open_file(path)
    assert window.actions["dyn.salt"].isEnabled()
    salt = window.show_salt()
    assert salt.charge_text.text() == "Be: 2, F: -1, Li: 1, Ni: 2" and salt.alloy.text() == "Ni"
    salt.charge_text.setText("Be: 2, F: -1, Li: 1")  # the alloy keeps no charge
    assert salt.result.neutral and "Total charge +0 e" in salt.note.toPlainText()
    assert salt.assign_charges()
    charges = window.data.structure.to_ase().get_initial_charges()
    assert charges[:27].sum() == 0 and charges.sum() == 0 and charges.max() == 2
    salt.set_data(window.data)
    salt.tabs.setCurrentIndex(1)
    assert set(salt.result.density) == {"Be", "F", "Li", "Ni"} and salt.result.frames == 3
    assert "Ni ends at" in salt.note.toPlainText()
    salt.tabs.setCurrentIndex(2)
    assert list(salt.result.counts) == [0, 0, 1] and salt.result.atoms == [26]
    salt.select_dissolved()
    assert window.selection == {26}
    salt.tabs.setCurrentIndex(3)
    assert salt.centre.currentText() == "Be" and len(salt.result.mean) == 3
    salt.centre.setCurrentText("Ni")
    salt.ligand.setCurrentText("Ni")
    salt.cutoff.setValue(0.6)
    assert salt.result is not None  # an odd choice is answered, not a crash
    salt.close()


def test_a_one_line_scene_note_goes_to_the_status_bar_not_a_box(window, monkeypatch):
    """With the Polyhedral style remembered, every file opened put up "No coordination
    polyhedra here" in a message box; only a warning that carries a fix gets one."""
    from PySide6.QtWidgets import QMessageBox

    from lumacryst.visual.isosurface import _HELP
    from lumacryst.visual.scene import RenderScene

    shown = []
    monkeypatch.setattr(QMessageBox, "exec", lambda self: shown.append(self.text()))
    scene = RenderScene()
    scene.warnings.append("No coordination polyhedra here: showing bonds instead.")
    window._warned.clear()
    window._show_scene_warnings(scene)
    assert shown == [] and "No coordination polyhedra" in window.statusBar().currentMessage()
    scene.warnings.append(_HELP)
    window._show_scene_warnings(scene)
    window._show_scene_warnings(scene)  # once per document
    assert shown == [_HELP]


def test_restore_defaults_forgets_the_look_or_everything_and_keeps_a_backup(window):
    import json

    from lumacryst.core import settings
    from lumacryst.visual.build import Style

    settings.set("potcar_library_for_this_test", "/somewhere")
    window.set_style(mode="polyhedral", atom_scale=0.9)
    assert settings.get("style")["mode"] == "polyhedral"
    gone = window.restore_defaults(everything=False)
    assert "style" in gone and "potcar_library_for_this_test" not in gone
    assert window.style_.mode == Style().mode and window.style_.atom_scale == Style().atom_scale
    assert settings.get("style") is None  # nothing remembered: the next start is the default
    assert settings.get("potcar_library_for_this_test") == "/somewhere"
    backup = json.loads(settings.settings_path().with_name(settings.BACKUP_NAME).read_text())
    assert backup["style"]["mode"] == "polyhedral"
    assert window.restore_defaults(everything=False) == []  # already there
    assert "potcar_library_for_this_test" in window.restore_defaults(everything=True)
    assert settings.load() == {}
    assert not window.actions["help.restore_defaults"].toolTip().count("future version")


def test_fading_from_the_colour_dialog_and_by_expression(window, tmp_path):
    """E19: choose the host or type an expression; a mistake is said; Cancel undoes it."""
    from ase.build import bulk

    from lumacryst.gui.color_dialog import ColorDialog
    from lumacryst.gui.edit_dialogs import SelectExpressionDialog

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2)
    atoms.symbols[[0, 3]] = "Mn"
    path = tmp_path / "fe_mn.xyz"
    atoms.write(path)
    assert window.open_file(path)

    dlg = SelectExpressionDialog(window)
    dlg.expression.setText("element == 'Mn'")
    assert dlg.fade_matches() and window.style_.fade == "element == 'Mn'"

    dlg = ColorDialog(window)
    assert dlg.fade.which.currentText() == "Element Mn"
    dlg.fade.which.setCurrentIndex(dlg.fade.which.findText("Element Fe"))
    dlg.fade.left.setValue(20)
    dlg.fade.apply()
    assert window.style_.fade == "element == 'Fe'" and window.style_.fade_opacity == 0.2
    assert "14 atoms" in dlg.fade.note.text()
    dlg.fade.which.setEditText("elephant == 3")
    dlg.fade.apply()
    assert "elephant" in dlg.fade.note.text()
    dlg.fade.which.setCurrentIndex(0)
    dlg.fade.apply()
    assert window.style_.fade == "" and dlg.fade.note.text() == ""
    dlg.reject()
    assert window.style_.fade == "element == 'Mn'"


def test_colour_these_adds_a_rule_and_the_colour_dialog_edits_it(window, tmp_path):
    """E09/E11: By Expression → Colour These…, then View → Colour lists, reorders and
    removes the rule, and Cancel puts the rules back as they were."""
    from ase.build import bulk

    from lumacryst.gui.color_dialog import ColorDialog
    from lumacryst.gui.edit_dialogs import SelectExpressionDialog

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2)
    atoms.symbols[[0, 3]] = "Mn"
    path = tmp_path / "fe_mn.xyz"
    atoms.write(path)
    assert window.open_file(path)

    dlg = SelectExpressionDialog(window)
    dlg.expression.setText("structure == 'other'")
    assert "Identify" in dlg.count.text() and not dlg.paint.isEnabled()
    dlg.expression.setText("element == 'Mn'")
    assert dlg.colour_matches("#ff0000", "Mn solute")
    assert window.style_.colour_rules == (("element == 'Mn'", "#ff0000", "Mn solute"),)

    before = window.style_.colour_rules
    colour = ColorDialog(window)
    rules = colour.rules
    assert rules.table.rowCount() == 1 and rules.table.item(0, 3).text() == "2"
    rules.add_rule("index == 2", "#00ff00", "second")
    assert len(window.style_.colour_rules) == 2
    rules.table.selectRow(1)
    rules.move(-1)
    assert window.style_.colour_rules[0][0] == "index == 2"
    rules.add_rule("element ==", "#0000ff", "broken")
    assert "element ==" in rules.problems.text()
    rules.remove_rows([2])
    rules.choose_colour(0, "#123456")
    assert window.style_.colour_rules[0][1] == "#123456"
    colour.reject()
    assert window.style_.colour_rules == before


def test_double_clicking_a_tab_opens_a_copy_beside_it(window):
    """The copy has the structure, steps, history and look of the original and goes its
    own way: an edit in one is not in the other."""
    from lumacryst.pipeline.steps import Supercell

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.61, cubic=True)
    window.apply_step(Supercell((2, 1, 1)))
    window.set_style(show_legend=True)
    original = window._session
    before = window.doc_tabs.count()
    window.doc_tabs.tabBarDoubleClicked.emit(window.doc_tabs.currentIndex())
    assert window.doc_tabs.count() == before + 1
    copy = window._session
    label = window.doc_tabs.tabText(window.doc_tabs.currentIndex())
    assert copy is not original and label.startswith(original.name) and "(copy)" in label
    assert len(window.data.structure) == 8 and window.style_.show_legend
    assert window.document.undo_depth == original.document.undo_depth >= 1
    assert window.is_modified == original.is_modified
    window.apply_step(Supercell((1, 2, 1)))
    assert len(window.data.structure) == 16
    window.doc_tabs.setCurrentIndex(window._tab_index(original))
    assert len(window.data.structure) == 8
    window.document.undo()
    assert len(window.data.structure) == 4
    window.doc_tabs.setCurrentIndex(window._tab_index(copy))
    assert len(window.data.structure) == 16


def test_double_clicking_an_atom_centres_the_view(window, tmp_path):
    """Qt's real sequence (press, release, double-click, release) centres the view on
    the atom. pygfx makes a double-click only when both clicks hit the same object,
    and the first click redraws the selected atom, so this never worked (24 Dec)."""
    import time

    from ase.build import bulk
    from ase.io import write
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    window.open_file(str(path))
    for _ in range(30):  # picking reads the last drawn frame
        QApplication.processEvents()
        time.sleep(0.02)
    canvas = window.canvas
    target = next(
        (x, y)
        for y in range(60, canvas.height() - 60, 15)
        for x in range(60, canvas.width() - 60, 15)
        if (hit := window.graph.pick(window.renderer.get_pick_info((x, y)))) and hit[0] == "atom"
    )
    centred = []
    window.centre_on = lambda point: centred.append(point) or True

    def send(kind, buttons):
        pos = QPointF(*target)
        event = QMouseEvent(kind, pos, canvas.mapToGlobal(pos), Qt.MouseButton.LeftButton,
                            buttons, Qt.KeyboardModifier.NoModifier)  # fmt: skip
        QApplication.sendEvent(canvas, event)
        for _ in range(3):
            QApplication.processEvents()
            time.sleep(0.01)

    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    send(QEvent.Type.MouseButtonPress, left)
    send(QEvent.Type.MouseButtonRelease, none)
    assert not centred  # a single click selects, it does not move the view
    send(QEvent.Type.MouseButtonDblClick, left)
    send(QEvent.Type.MouseButtonRelease, none)
    # the canvas hands events on when it next draws, which can take a while on Windows
    deadline = time.monotonic() + 3.0
    while not centred and time.monotonic() < deadline:
        canvas.request_draw()
        QApplication.processEvents()
        time.sleep(0.02)
    assert len(centred) == 1


def test_a_double_click_before_the_next_frame_centres_too(window):
    """Both clicks can arrive before the view is drawn again (a slow computer). The first
    replaces the selected atom's object, so the second was looked up in objects that had
    gone: nothing was centred and the atom was deselected (30 Dec)."""
    import time

    from ase.build import bulk
    from PySide6.QtWidgets import QApplication

    window.show_atoms(bulk("NaCl", "rocksalt", a=5.64, cubic=True), "nacl")
    for _ in range(30):
        QApplication.processEvents()
        time.sleep(0.02)
    canvas = window.canvas
    x, y = next(
        (x, y)
        for y in range(60, canvas.height() - 60, 15)
        for x in range(60, canvas.width() - 60, 15)
        if window.pick_atom(x, y) is not None
    )
    atom = window.pick_atom(x, y)
    centred = []
    window.centre_on = lambda point: centred.append(point) or True
    window.click(x, y)  # nothing is drawn from here on
    assert window.selection == {atom} and window.pick_atom(x, y) == atom
    window._on_double({"x": x, "y": y, "button": 1})
    assert len(centred) == 1
    # an edit moves or renumbers atoms: the old picture says nothing about the new ones
    window.show_atoms(bulk("Cu", cubic=True), "cu")
    assert window.pick_atom(x, y) is None


def test_lattice_plane_preview_is_seen_and_says_when_it_is_not(window, tmp_path):
    """24 Dec report: Preview and Add drew nothing until Through Selected Atoms. The
    default (1 1 1) at 1 d was seen edge-on from the default view, and (1 0 0) at 1 d
    lies on a face of the cell. A new (h k l) now goes through the middle of the cell,
    the window opens on (1 1 0), says when a plane is edge-on or misses the cell, and
    Face It turns the view to look at it."""
    from ase.build import bulk
    from ase.io import write

    from lumacryst.gui.display_dialog import distance_range, middle_distance

    assert middle_distance((1, 1, 1)) == 1.5 and middle_distance((1, 0, 0), (2, 1, 1)) == 1.0
    assert distance_range((1, -1, 0)) == (-1.0, 1.0)
    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    window.open_file(str(path))
    dialog = window.display_options("Lattice Planes")
    assert (dialog.h.value(), dialog.k.value(), dialog.l.value()) == (1, 1, 0)
    dialog.preview.click()
    assert window._plane_preview == (1, 1, 0, 1.0)
    dialog.h.setValue(1)
    dialog.k.setValue(0)
    dialog.l.setValue(0)
    assert dialog.distance.value() == 0.5  # the middle, not the face at 1 d
    window.look_towards(np.array([0.0, 1.0, 0.0]))  # along b: (1 0 0) is edge-on
    window.glide.finish()
    dialog._show_preview()
    assert "edge-on" in dialog.through_note.text()
    assert dialog.face_plane() and dialog.through_note.text() == ""
    window.glide.finish()
    assert abs(float(window.view_direction() @ np.array([1.0, 0.0, 0.0]))) > 0.99
    dialog.distance.setValue(3.0)
    note = dialog.through_note.text()
    assert "misses the cell" in note and "0 and 1" in note
    dialog.close()


def test_training_dft_dialog_shares_out_the_cores(window, tmp_path):
    """Owner, 26 Dec: set NCORE from the dialog or leave it out, and give each structure
    a sensible number of cores (32 for a one-atom structure makes no sense)."""
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.gui.ml_windows import MLPotentialsWindow, TrainingDftDialog

    dialog = TrainingDftDialog(window)
    assert dialog.parallel().scale and dialog.parallel().ncore == "auto"
    assert not dialog.ncore.isEnabled()
    dialog.ncore_mode.setCurrentIndex(dialog.ncore_mode.findData("fixed"))
    assert dialog.ncore.isEnabled()
    dialog.ncore.setValue(8)
    dialog.kpar.setValue(2)
    dialog.remember()
    again = TrainingDftDialog(window).parallel()
    assert (again.ncore, again.kpar) == (8, 2)
    win = MLPotentialsWindow(window)
    crystal = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    win.set_data(DataCollection(structure=crystal))
    win.generate()
    win.write_inputs(tmp_path, dialog.vasp_settings(), dialog.job(), dialog.parallel())
    summary = win.set_summary.toPlainText()
    assert "4 tasks on 1 node, NCORE 4: 1 structure (1 atom)" in summary  # 8 lowered to 4
    assert "32 tasks on 1 node, NCORE 8, KPAR 2" in summary
    win.close()


def _until_idle(win, seconds=60.0):
    import time

    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + seconds
    while win.job is not None and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert win.job is None, "the background work did not finish"


def test_ml_window_writes_and_collects_in_the_background(window, tmp_path, monkeypatch):
    """Owner, 26 Dec: writing the DFT folders to HPC storage froze the window, the
    folder dialog still painted on it, until the last file was written. Writing and
    collecting now run in a worker thread with a progress bar and Stop under the
    pages, and the Training Set buttons wait meanwhile."""
    import time

    from ase.build import bulk

    from lumacryst.builders import training_set as ts
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.gui.ml_windows import MLPotentialsWindow

    win = MLPotentialsWindow(window)
    crystal = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    win.set_data(DataCollection(structure=crystal))
    win.generate()
    folders = len(win.training.frames)

    job = win.write_in_background(tmp_path / "runs")
    assert job is not None and not win.busy.isHidden()
    assert not any(b.isEnabled() for b in win.set_actions)
    assert win.write_in_background(tmp_path / "again") is None  # one at a time
    _until_idle(win)
    assert win.busy.isHidden() and all(b.isEnabled() for b in win.set_actions)
    assert f"Wrote {folders} single-point folders" in win.set_summary.toPlainText()
    assert len([p for p in (tmp_path / "runs").iterdir() if p.is_dir()]) == folders

    # Stop: a slow share, stopped part-way
    real = ts.write_dft

    def slow(*args, report=None, **kwargs):
        def slower(done, total, what=""):
            time.sleep(0.02)
            report(done, total, what)

        return real(*args, report=slower, **kwargs)

    monkeypatch.setattr(ts, "write_dft", slow)
    win.write_in_background(tmp_path / "stopped")
    deadline = time.monotonic() + 10
    from PySide6.QtWidgets import QApplication

    while win._job_done < 3 and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    win.stop_background()
    _until_idle(win)
    summary = win.set_summary.toPlainText()
    assert summary.startswith("Stopped after ") and f"of {folders} folders" in summary
    assert not (tmp_path / "stopped" / "structures.extxyz").exists()
    monkeypatch.setattr(ts, "write_dft", real)

    # Collect Runs in the background: nothing finished yet, said in the summary
    assert win.collect_in_background(tmp_path / "runs") is not None
    _until_idle(win)
    assert "no finished runs" in win.set_summary.toPlainText()
    win.close()


def test_training_files_setup_line_and_remembered_job(window, tmp_path):
    """Owner, 26 Dec: his cluster loads modules and then activates a Python environment
    with `source …/bin/activate` (no conda), and the Training Files page had no line for
    it. The batch-job fields are also kept for the next session."""
    import numpy as np
    from ase.build import bulk

    from lumacryst.gui.ml_windows import MLPotentialsWindow

    frames = []
    for k in range(12):
        a = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
        a.rattle(0.02, seed=k)
        a.info.update(config_type="rattle" if k else "IsolatedAtom", REF_energy=-3.0 * len(a))
        a.info["REF_stress"] = np.zeros(6)
        a.arrays["REF_forces"] = np.zeros((len(a), 3))
        frames.append(a)
    win = MLPotentialsWindow(window)
    win.collected = frames
    win.foundation.setCurrentIndex(win.foundation.findData(""))
    win.scheduler.setCurrentIndex(win.scheduler.findData("slurm"))
    win.partition.setText("gpu")
    win.modules.setText("cuda/12.9.1 arch/avx2 gcc/14.3.0 python/3.12.13")
    win.setup.setText("source ~/envs/gbseg_md_env/bin/activate; export MKL_NUM_THREADS=1")
    win.remember_training_job()
    assert win.write_training(tmp_path) is not None, win.files_summary.toPlainText()
    script = (tmp_path / "job.sh").read_text()  # the batch script; it runs train.sh
    order = [script.index(t) for t in ("module load cuda/12.9.1", "python/3.12.13",
                                        "source ~/envs/gbseg_md_env/bin/activate\n",
                                        "export MKL_NUM_THREADS=1", "train.sh")]  # fmt: skip
    assert order == sorted(order), script
    assert "--partition=gpu" in script and "mace_run_train" in (tmp_path / "train.sh").read_text()
    again = MLPotentialsWindow(window)
    assert again.scheduler.currentData() == "slurm" and again.partition.text() == "gpu"
    assert again.modules.text().startswith("cuda/12.9.1")
    assert again.setup.text().startswith("source ~/envs/gbseg_md_env")
    win.close()
    again.close()


def test_the_cesii_cycloid_opens_face_on_with_only_the_moments(window):
    """Examples → CeSiI spin cycloid (L05): CeSiI plus a Spin Spiral step that can be
    changed, the moments drawn, the atoms without a moment hidden, the view facing the
    a*c plane the moments turn in; Undo brings the plain crystal back."""
    from lumacryst.pipeline.steps import SpinSpiral

    assert window.open_example("cesii_cycloid")
    s = window.data.structure
    assert len(s) == 210
    assert isinstance(window.document.state.steps[-1], SpinSpiral)
    assert window.style_.vector_source == "moments" and window.style_.vector_scale > 0
    ce = {i for i, el in enumerate(s.symbols) if el == "Ce"}
    assert window.hidden == set(range(len(s))) - ce
    towards = window.view_direction()  # from the structure towards the viewer
    assert abs(abs(float(towards @ np.array([-0.5, np.sqrt(3) / 2, 0.0]))) - 1) < 1e-3  # along b
    window.undo()  # first the hidden atoms come back, then the spiral goes
    window.undo()
    assert len(window.data.structure) == 6
