"""Faults and requests from the first two users of the 0.1.0 installers (9 Dec 2026)."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.io import write

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt

UNCHECKED = Qt.CheckState.Unchecked


@pytest.fixture(scope="module")
def window():
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False  # no "save changes?" boxes between tests
    win.resize(900, 650)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_a_view_with_nothing_in_it_still_draws(window, tmp_path):
    """Scene panel: untick every element, the cell and the bonds. `build_scene`
    unpacked the bounds of an empty scene (None) and raised a TypeError."""
    path = tmp_path / "NaCl.vasp"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True), format="vasp")
    window.open_file(path)
    window.toggle_scene(True)
    panel = window.scene_panel
    for key in ("el:Na", "el:Cl", "cell"):
        panel.row(key).setCheckState(0, UNCHECKED)
    assert len(window.hidden) == 8 and window.style_.show_cell is False
    window.refresh()  # a slot swallows its exception; this call does not
    panel.row("bonds").setCheckState(0, UNCHECKED)
    panel.row("bonds").setCheckState(0, Qt.CheckState.Checked)
    window.show_all()
    assert not window.hidden


def test_an_empty_scene_has_an_extent():
    from lumacryst.visual.scene import RenderScene

    scene = RenderScene()
    assert scene.bounds() is None
    lo, hi = scene.extent()
    assert np.all(hi > lo)


def test_the_sketch_zooms_moves_and_turns(window):
    """Wheel zoom, zoom buttons, Fit and Turn; a click still lands where it is drawn."""
    from PySide6.QtCore import QPointF

    from lumacryst.gui.sketch_dialog import SketchDialog

    dialog = SketchDialog(window)
    canvas = dialog.canvas
    canvas.resize(520, 380)
    canvas.add_ring(6, True)
    before = np.array([a[1:] for a in canvas.atoms], float)
    spot = QPointF(100.0, 80.0)
    fixed = canvas._model(spot)
    canvas.zoom_by(2.0, spot)
    assert canvas._zoom == pytest.approx(2.0)
    after = canvas._model(spot)
    assert (after.x(), after.y()) == pytest.approx((fixed.x(), fixed.y()))  # stays put
    assert np.allclose(before, [a[1:] for a in canvas.atoms])  # a zoom moves no atom
    # the atom under the pointer is still found once the view is zoomed and moved
    x, y = canvas.atoms[0][1:]
    on_screen = QPointF(
        x * canvas._zoom + canvas._offset.x(), y * canvas._zoom + canvas._offset.y()
    )
    assert canvas.atom_at(canvas._model(on_screen)) == 0
    canvas.rotate(90.0)
    turned = np.array([a[1:] for a in canvas.atoms], float)
    assert not np.allclose(turned, before)
    spans = lambda xy: np.sort(np.linalg.norm(xy - xy.mean(axis=0), axis=1))  # noqa: E731
    assert np.allclose(spans(turned), spans(before))  # a rigid turn
    canvas.undo()
    assert np.allclose(before, [a[1:] for a in canvas.atoms])
    canvas.fit()
    xy = before * canvas._zoom + [canvas._offset.x(), canvas._offset.y()]
    assert xy.min() >= 0 and xy[:, 0].max() <= 520 and xy[:, 1].max() <= 380
    assert dialog.params()["atoms"]


def test_split_views_turn_about_the_structure_and_one_view_keeps_the_active_pane(window, tmp_path):
    """The panes looked at the origin, not at the structure, so turning one swung the
    structure out of sight; and One View always went back to the first pane."""
    path = tmp_path / "slab.vasp"
    write(path, fcc111("Pt", size=(3, 3, 4), vacuum=12.0), format="vasp")
    window.open_file(path)
    centre = window._view_centre()
    assert np.linalg.norm(centre) > 3.0  # the slab is nowhere near the origin
    window.set_layout("four")
    distances = []
    for (_viewport, controller), camera in zip(window._pane_controls, window.pane_cameras,
                                               strict=False):  # fmt: skip
        assert np.allclose(controller.target, centre, atol=1e-3)
        eye = np.asarray(camera.local.position, float)
        distances.append(np.linalg.norm(eye - centre))
        forward = np.asarray(camera.local.forward, float)
        assert np.allclose(forward, (centre - eye) / distances[-1], atol=1e-3)  # looks at it
    assert np.allclose(distances, distances[0], rtol=1e-3)
    # the panes sit where the pointer reports them, whatever the screen's scaling
    boxes = window._pane_boxes()
    width, height = window.canvas.get_logical_size()
    assert boxes[3][0] + boxes[3][2] <= width and boxes[3][1] + boxes[3][3] <= height
    window._activate_pane_at(boxes[3][0] + 5, boxes[3][1] + 5)
    assert window.active_pane == 3
    window.canvas.force_draw()  # four panes and the outline of the active one
    kept = np.array(window.pane_cameras[3].local.position, float)
    rotation = np.array(window.pane_cameras[3].local.rotation, float)
    assert not np.allclose(kept, window.camera.local.position)
    window.set_layout("single")
    assert np.allclose(window.camera.local.position, kept)
    assert np.allclose(window.camera.local.rotation, rotation)


# ------------------------------------------------------------------ add-ons
def test_a_packaged_app_installs_add_ons_into_its_own_folder(monkeypatch):
    """The installed app has a private Python: a package in the user's environment is
    invisible to it, and "pip install ..." was advice that could not work."""
    import json
    import sys

    from lumacryst.core import addons, child

    monkeypatch.setenv(child.COMMAND_ENV, json.dumps([sys.executable, "-m", "lumacryst"]))
    assert addons.into_app()
    command = addons.install_command("mace")
    assert command[:5] == [sys.executable, "-m", "lumacryst", child.CHILD_FLAG, "pip"]
    assert "--target" in command and str(addons.folder()) in command
    assert "--constraint" in command and command[-1] == "mace-torch"
    from pathlib import Path

    limits = Path(command[command.index("--constraint") + 1]).read_text(encoding="utf-8")
    assert "numpy==" in limits.lower()  # the add-on is held to the NumPy the app has
    assert "Help → Add-ons" in addons.hint("icet") and "pip install" not in addons.hint("icet")
    monkeypatch.delenv(child.COMMAND_ENV)
    assert not addons.into_app()
    assert addons.install_command("icet")[:4] == [sys.executable, "-m", "pip", "install"]
    assert "--target" not in addons.install_command("icet")
    assert "pip install icet" in addons.hint("icet")


def test_add_ons_are_found_after_the_app_s_own_packages(monkeypatch, tmp_path):
    import sys

    from lumacryst.core import addons

    assert not addons.activate()  # nothing installed: the import path is left alone
    package = addons.folder() / "lumacryst_addon_probe"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 7\n", encoding="utf-8")
    (addons.folder() / "numpy.py").write_text("raise RuntimeError('shadowed')\n", encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert addons.activate() and sys.path[-1] == str(addons.folder())
    import lumacryst_addon_probe

    assert lumacryst_addon_probe.VALUE == 7
    assert np.__name__ == "numpy" and "addons" not in np.__file__  # never shadowed
    probe = addons.Addon("probe", "Probe", ("x",), "lumacryst_addon_probe", "")
    assert addons.installed(probe)
    assert addons.remove_all() and not addons.folder().exists()


def test_the_add_ons_window_lists_what_is_there_and_asks_before_installing(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from lumacryst.core import addons
    from lumacryst.gui.addons_dialog import AddonsDialog

    assert "help.addons" in window.actions
    dialog = AddonsDialog(window)
    titles = [dialog.table.item(r, 0).text() for r in range(dialog.table.rowCount())]
    assert titles == [a.title for a in addons.ADDONS] and "MACE-MP" in titles
    for row, addon in enumerate(addons.ADDONS):
        want = "Installed" if addons.installed(addon) else "Not installed"
        assert dialog.table.item(row, 1).text() == want
    started = []
    monkeypatch.setattr(dialog, "start", started.append)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Cancel)
    dialog.table.selectRow(titles.index("MACE-MP"))
    dialog.install_selected()
    assert started == []  # Cancel: nothing is downloaded
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Ok)
    dialog.install_selected()
    assert [a.key for a in started] == ["mace"]
    dialog.reject()


def test_tools_that_need_an_add_on_say_where_to_get_it():
    from lumacryst.analysis import calculators
    from lumacryst.gui.calculate_dialogs import _calculator_box

    box = _calculator_box()
    for row in range(box.count()):
        key = box.itemData(row)
        if not calculators.installed(key):
            assert "Add-ons" in box.itemText(row)
            assert "Add-ons" in box.model().item(row).toolTip()
