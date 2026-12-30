"""Faults and requests from the first two users of the 0.1.0 installers (9 Dec 2026)."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.io import write

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt

UNCHECKED = Qt.CheckState.Unchecked


@pytest.fixture(scope="module")
def window():
    from dataclasses import replace

    from lumacryst.gui.app import create_window
    from lumacryst.visual.build import BACKGROUNDS

    app, win = create_window()
    win.confirm_discard = False  # no "save changes?" boxes between tests
    # A first start has a dark canvas (14 Dec 2026); the tests here that measure
    # what is drawn count dark pixels on a white one.
    win.style_ = replace(win.style_, background_mode="white", background=BACKGROUNDS["white"])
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


def _drawn(window):
    """The share of each pane that holds something drawn (not canvas, not the outline)."""
    from PySide6.QtWidgets import QApplication

    for _ in range(3):
        QApplication.processEvents()
        window.canvas.force_draw()
    image = np.asarray(window.renderer.snapshot())[..., :3].astype(int)
    height, width = image.shape[:2]
    outline = (image[..., 2] > 200) & (image[..., 0] < 80)
    ink = (image.sum(-1) < 600) & ~outline
    top, bottom = slice(0, height // 2 - 6), slice(height // 2 + 6, height)
    left, right = slice(0, width // 2 - 6), slice(width // 2 + 6, width)
    if window.layout_name == "single":
        return [float(ink.mean())]
    if window.layout_name == "two":
        return [float(ink[:, left].mean()), float(ink[:, right].mean())]
    return [float(ink[rows, cols].mean()) for rows in (top, bottom) for cols in (left, right)]


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_every_pane_of_a_split_view_shows_the_structure(window, tmp_path, projection):
    """With the orthographic projection remembered, the first pane of a split view was
    blank, so was the single view afterwards, and two of four panes: an orthographic
    camera sits at the structure's centre, and the panes were aimed from its distance
    to that centre (zero), the first by asking it to look at the point it stood on."""
    from lumacryst.pipeline.steps import Supercell

    window.close_all_tabs()
    window.set_style(projection=projection)
    slab, salt = tmp_path / "slab.vasp", tmp_path / "salt.vasp"
    write(slab, fcc111("Pt", size=(3, 3, 4), vacuum=12.0), format="vasp")
    write(salt, bulk("NaCl", "rocksalt", a=5.64, cubic=True), format="vasp")
    window.open_file(slab)
    assert window.layout_name == "single" and min(_drawn(window)) > 0.01
    for layout in ("two", "four"):
        window.set_layout(layout)
        assert min(_drawn(window)) > 0.005, f"{layout}: a pane is blank"
    # each pane turns on its own, about the structure: it stays in view
    for index, (_viewport, controller) in enumerate(window._pane_controls[:4]):
        before = [np.array(c.local.rotation) for c in window.pane_cameras]
        for _ in range(6):
            controller.rotate((0.35, 0.2), (0, 0, 400, 300))
        moved = [not np.allclose(a, c.local.rotation)
                 for a, c in zip(before, window.pane_cameras, strict=True)]  # fmt: skip
        assert moved == [k == index for k in range(4)]
    assert min(_drawn(window)) > 0.005
    # One View keeps the view of the pane that was active, and it is not blank
    boxes = window._pane_boxes()
    window._activate_pane_at(boxes[3][0] + 5, boxes[3][1] + 5)
    assert window.active_pane == 3
    kept = np.array(window.pane_cameras[3].local.rotation)
    window.set_layout("single")
    assert np.allclose(window.camera.local.rotation, kept) and window.controller.enabled
    assert _drawn(window)[0] > 0.01
    for _ in range(4):
        window.controller.rotate((0.3, 0.1), (0, 0, 800, 600))
    assert _drawn(window)[0] > 0.01
    # a new structure while split is framed in every pane
    window.set_layout("four")
    window.apply_step(Supercell((2, 2, 1)))
    assert min(_drawn(window)) > 0.005
    # the layout belongs to the tab: a new tab starts single, the old one keeps four
    window.open_file(salt)
    assert window.layout_name == "single" and _drawn(window)[0] > 0.01
    window.set_layout("two")
    window.doc_tabs.setCurrentIndex(0)
    assert window.layout_name == "four" and min(_drawn(window)) > 0.005
    window.doc_tabs.setCurrentIndex(1)
    assert window.layout_name == "two" and min(_drawn(window)) > 0.005
    # switching the projection while split leaves no pane blank or inside the atoms
    other = "perspective" if projection == "orthographic" else "orthographic"
    window.set_style(projection=other)
    shares = _drawn(window)
    assert min(shares) > 0.005 and max(shares) < 0.4
    # with no tab left the view is single again, and the next file is seen
    window.close_all_tabs()
    assert window.layout_name == "single" and window.actions["view.viewports.single"].isChecked()
    window.open_file(slab)
    assert window.layout_name == "single" and _drawn(window)[0] > 0.01
    window.set_style(projection="perspective")


def _views(window):
    return [(np.array(c.local.rotation), float(c.fov)) for c in window.pane_cameras]


def _changed(before, window):
    return [not (np.allclose(r, c.local.rotation) and f == c.fov)
            for (r, f), c in zip(before, window.pane_cameras, strict=True)]  # fmt: skip


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_view_commands_act_on_the_active_pane_only(window, tmp_path, projection):
    """A split view is several cameras on one structure. Reset View, the Along a/b/c
    buttons and Orthographic belong to the pane outlined in blue; before, they moved
    the first pane whichever was active, and Reset View reset them all."""
    window.close_all_tabs()
    window.set_style(projection=projection)
    slab, salt = tmp_path / "slab.vasp", tmp_path / "salt.vasp"
    write(slab, fcc111("Pt", size=(3, 3, 4), vacuum=12.0), format="vasp")
    write(salt, bulk("NaCl", "rocksalt", a=5.64, cubic=True), format="vasp")
    window.open_file(slab)
    window.set_layout("four")
    for _viewport, controller in window._pane_controls[:4]:  # every pane off its start
        for _ in range(5):
            controller.rotate((0.3, 0.25), (0, 0, 400, 300))
    for active in (2, 0, 3):
        window.set_active_pane(active)
        only = [k == active for k in range(4)]
        # look along a lattice vector
        before = _views(window)
        window.actions["view.along_b"].trigger()
        assert _changed(before, window) == only
        # reset: back to the direction this pane started with, the others untouched
        for _ in range(5):
            window._pane_controls[active][1].rotate((0.2, 0.3), (0, 0, 400, 300))
        before = _views(window)
        window.actions["view.reset"].trigger()
        assert _changed(before, window) == only
        start = window._pane_spec(active)
        forward = -np.asarray(window.pane_cameras[active].world.matrix)[:3, 2]
        assert np.allclose(forward, np.asarray(start.view_dir) / np.linalg.norm(start.view_dir),
                           atol=1e-5)  # fmt: skip
        assert min(_drawn(window)) > 0.005
    # the other projection for one pane only; the button shows the active pane's
    window.set_active_pane(1)
    other = "perspective" if projection == "orthographic" else "orthographic"
    window.set_projection(other)
    kinds = ["orthographic" if c.fov == 0 else "perspective" for c in window.pane_cameras]
    assert kinds == [other if k == 1 else projection for k in range(4)]
    assert window.actions["view.ortho"].isChecked() == (other == "orthographic")
    window.set_active_pane(0)
    assert window.actions["view.ortho"].isChecked() == (projection == "orthographic")
    shares = _drawn(window)
    assert min(shares) > 0.005 and max(shares) < 0.4
    # a change to the structure leaves every pane's view and projection alone
    from lumacryst.pipeline.steps import Supercell

    before = _views(window)
    window.apply_step(Supercell((1, 1, 1)))
    window.refresh()
    assert not any(_changed(before, window))
    # the picture that is saved is the active pane's view
    window.set_active_pane(1)
    assert np.allclose(window.camera_state()["rotation"], window.pane_cameras[1].local.rotation)
    # another tab and back: every pane as it was left, and the same pane active
    before = _views(window)
    window.open_file(salt)
    assert window.layout_name == "single" and window.style_.projection == projection
    window.doc_tabs.setCurrentIndex(0)
    assert window.layout_name == "four" and window.active_pane == 1
    assert not any(_changed(before, window)) and min(_drawn(window)) > 0.005
    # One View keeps the active pane: its view and its projection
    kept = np.array(window.pane_cameras[1].local.rotation)
    window.set_layout("single")
    assert np.allclose(window.camera.local.rotation, kept)
    assert window.style_.projection == other and (window.camera.fov == 0) == (
        other == "orthographic")  # fmt: skip
    assert _drawn(window)[0] > 0.01
    # in a single view the commands are what they always were
    window.actions["view.along_a"].trigger()
    window.actions["view.reset"].trigger()
    assert _drawn(window)[0] > 0.01
    window.close_all_tabs()
    window.set_style(projection="perspective")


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
    assert command[:5] == [sys.executable, "-m", "lumacryst", child.CHILD_FLAG,
                           "lumacryst.core.addon_install"]  # fmt: skip
    assert "--target" in command and str(addons.folder()) in command
    assert "--constraint" in command and command[-2:] == ["mace-torch>=0.3.10", "torch<2.16"]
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
    assert titles == [a.title for a in addons.listed()] and "MACE-MP" in titles
    for row, addon in enumerate(addons.listed()):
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
    from lumacryst.gui.model_choice import CHOOSE

    box = _calculator_box()
    for row in range(box.count()):
        key = box.itemData(row)
        if key == CHOOSE:  # asks for a model file, and then says what that model needs
            assert box.model().item(row).isEnabled()
            continue
        if not calculators.installed(key):
            assert "Add-ons" in box.itemText(row)
            assert "Add-ons" in box.model().item(row).toolTip()


# ------------------------------------------------------------------ small requests
def _copper_points(atoms):
    from ase.calculators.emt import EMT

    from lumacryst.analysis.eos import EosPoint

    points = []
    for f in np.linspace(0.94, 1.06, 7):
        cell = atoms.copy()
        cell.set_cell(atoms.cell[:] * f ** (1 / 3), scale_atoms=True)
        cell.calc = EMT()
        points.append(EosPoint(cell.get_volume(), cell.get_potential_energy(), len(cell)))
    return points


def test_the_equation_of_state_gives_no_lattice_constant():
    """It printed a0, worked out from whatever cell was open: a tungsten fit with a
    larger cell open was given 4.505 A for a crystal whose a0 is 3.185 A. The owner
    asked for it to go; V0 is what the fit determines, and a0 follows from it by hand."""
    from lumacryst.analysis.eos import fit
    from lumacryst.core.data import Structure
    from lumacryst.visual.eos import figure as plot

    for atoms in (bulk("Cu", cubic=True), bulk("Cu"), bulk("W", cubic=True) * (2, 1, 1)):
        points = _copper_points(bulk("Cu"))  # any curve: only the open cell differs
        result = fit(points, "birch_murnaghan", "atom", Structure.from_ase(atoms))
        assert "a0" not in result.text and "a0" not in result.lattice
        assert result.text.startswith("Birch") and "V0 = " in result.text.splitlines()[0]
        drawn = plot(result)
        assert not any("a0" in t.get_text() for ax in drawn.axes for t in ax.texts)
    assert "a0" not in fit(points, "birch_murnaghan", "atom").text


def test_static_inputs_carry_no_relaxation_tags():
    """An equation of state is a set of single-point runs: no ISIF, no IBRION."""
    from lumacryst.core.data import Structure
    from lumacryst.io.vasp_inputs import VaspSettings, prepare

    files = prepare(Structure.from_ase(bulk("Cu")), VaspSettings(task="static"), None)
    incar = str(files[0].incar)
    assert "NSW = 0" in incar and "ISIF" not in incar and "IBRION" not in incar
    relaxed = str(prepare(Structure.from_ase(bulk("Cu")), VaspSettings(task="relax_ions"),
                          None)[0].incar)  # fmt: skip
    assert "IBRION = 2" in relaxed and "ISIF = 2" in relaxed  # asked for: still there


def test_vacuum_can_put_the_slab_at_the_bottom(window, tmp_path):
    from lumacryst.gui.structure_dialogs import VacuumDialog
    from lumacryst.pipeline.steps import SetVacuum, Step

    path = tmp_path / "slab.vasp"
    write(path, fcc111("Pt", size=(2, 2, 3), vacuum=8.0), format="vasp")
    window.open_file(path)
    dialog = VacuumDialog(16.0, "centre", window)
    assert dialog.params() == {"vacuum": 16.0, "position": "centre"}
    dialog.position.setCurrentIndex(dialog.position.findData("bottom"))
    dialog.vacuum.setValue(20.0)
    window.vacuum_dialog(dialog)
    atoms = window.data.structure.to_ase()
    z = atoms.positions[:, 2]
    assert z.min() == pytest.approx(0.0, abs=1e-9)
    assert atoms.cell[2, 2] - z.max() == pytest.approx(20.0, abs=1e-6)  # all of it above
    assert "at the bottom" in window.document.state.steps[-1].describe()
    window.undo()
    window.vacuum_dialog(VacuumDialog(20.0, "centre", window))
    z = window.data.structure.to_ase().positions[:, 2]
    assert z.min() == pytest.approx(10.0, abs=1e-6)  # split above and below
    # a step saved before the position existed reads back as it was
    old = Step.from_dict({"type": "set_vacuum", "vacuum": 12.0})
    assert old == SetVacuum(12.0) and old.position == "centre"
    # a graphene sheet is a slab too
    from ase.build import graphene

    sheet = tmp_path / "graphene.vasp"
    write(sheet, graphene(vacuum=6.0), format="vasp")
    window.open_file(sheet)
    assert window.actions["surface.vacuum"].isEnabled()
    window.vacuum_dialog(VacuumDialog(15.0, "bottom", window))
    assert window.data.structure.to_ase().positions[:, 2].max() == pytest.approx(0.0, abs=1e-9)


def test_clear_adsorbates_leaves_the_surface(window, tmp_path):
    from ase.build import add_adsorbate

    slab = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    add_adsorbate(slab, "O", 1.2, "fcc")
    add_adsorbate(slab, "H", 1.0, "ontop", offset=(1, 1))
    path = tmp_path / "covered.vasp"
    write(path, slab, format="vasp")
    window.open_file(path)
    window.show_adsorption_panel()
    assert window.clear_adsorbates() == 2
    assert set(window.data.structure.symbols) == {"Pt"} and len(window.data.structure) == 27
    assert window.clear_adsorbates() == 0  # nothing left: says so, changes nothing
    window.undo()
    assert len(window.data.structure) == 29
    if window.adsorption is not None:
        assert window.adsorption.clear_button.text() == "Clear Adsorbates"


def test_the_total_dos_can_be_switched_off():
    from lumacryst.gui.electronic_window import ElectronicWindow

    panel = ElectronicWindow()
    assert panel.total_dos.isChecked() and panel.settings().show_total_dos
    panel.total_dos.setChecked(False)
    assert panel.settings().show_total_dos is False


def test_the_lattice_plane_through_chosen_atoms():
    """Three or more atoms give the plane: the user knows the atoms, not the indices."""
    from lumacryst.analysis.slices import plane_through
    from lumacryst.core.data import Structure

    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 2, 2))
    s = Structure.from_ase(nacl)
    f = nacl.get_scaled_positions()

    def on(condition):
        return [i for i, x in enumerate(f) if condition(x)]

    flat = plane_through(s, on(lambda x: abs(x[2] - 0.25) < 1e-6)[:5])
    assert flat.plane.hkl == (0, 0, 1) and flat.plane.position == pytest.approx(0.25)
    assert flat.angle < 1e-6 and flat.farthest < 1e-6
    diagonal = plane_through(s, on(lambda x: abs((x[0] - x[1]) % 1.0) < 1e-6)[:6])
    assert diagonal.plane.hkl == (1, -1, 0) and diagonal.farthest < 1e-6
    body = plane_through(s, on(lambda x: abs((x[0] + x[1] + x[2]) - 0.75) < 1e-6))
    assert body.plane.hkl == (1, 1, 1) and body.plane.position == pytest.approx(0.75)
    # atoms a little off a plane still give that plane, and say how far off they are
    rattled = nacl.copy()
    rattled.rattle(0.03, seed=3)
    near = plane_through(Structure.from_ase(rattled), on(lambda x: abs(x[2] - 0.25) < 1e-6)[:6])
    assert near.plane.hkl == (0, 0, 1) and 0.0 < near.farthest < 0.12
    assert "(0 0 1)" in near.text
    # across the periodic boundary the nearest images are used, not the far ones
    edge = plane_through(s, on(lambda x: abs(x[2]) < 1e-6 and (x[0] < 0.2 or x[0] > 0.7))[:6])
    assert edge.plane.hkl == (0, 0, 1) and edge.plane.position == pytest.approx(0.0)
    with pytest.raises(ValueError, match="three or more"):
        plane_through(s, [0, 1])
    with pytest.raises(ValueError, match="one line"):
        plane_through(s, on(lambda x: abs(x[1]) < 1e-6 and abs(x[2]) < 1e-6))
    # a hexagonal cell: Miller indices come from the reciprocal lattice, not from x, y, z
    mg = bulk("Mg", "hcp", a=3.21, c=5.21).repeat((3, 3, 2))
    basal = [i for i, x in enumerate(mg.get_scaled_positions()) if abs(x[2] - 0.25) < 1e-6]
    assert plane_through(Structure.from_ase(mg), basal[:5]).plane.hkl == (0, 0, 1)


def test_slices_take_the_plane_from_the_selection_and_a_label_size(window, tmp_path):
    from lumacryst.core.data import VolumetricGrid
    from lumacryst.gui.slices_window import SlicesWindow

    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    path = tmp_path / "NaCl.cube"
    grid = np.random.default_rng(0).random((12, 12, 12))
    write(path, atoms, format="cube", data=grid)
    window.open_file(path)
    assert isinstance(window.data.volumetric, VolumetricGrid)
    panel = SlicesWindow(window)
    panel.set_data(window.data)
    f = atoms.get_scaled_positions()
    window.selection = {i for i, x in enumerate(f) if abs((x[0] - x[1]) % 1.0) < 1e-6}
    assert len(window.selection) >= 3 and panel.through_selection()
    assert (panel.h.value(), panel.k.value(), panel.l.value()) == (1, -1, 0)
    assert "(1 -1 0)" in panel.through_note.text()
    window.selection = {0, 1}
    assert not panel.through_selection() and "three or more" in panel.through_note.text().lower()
    panel.label_size.setValue(14.0)
    assert panel.style().label_size == 14.0
    panel.recompute()
    sizes = {t.get_fontsize() for ax in panel.figure.axes for t in ax.texts}
    assert 14.0 in sizes
    window.selection = set()


# ------------------------------------------------------------------ start-up
def test_opening_the_window_does_not_load_matplotlib():
    """Start-up was 6.5 to 9 s for the first users. The plotting library is only needed
    when a plot is opened, so the window must not import it."""
    import subprocess
    import sys

    code = (
        "import sys, lumacryst.gui.main_window\n"
        "loaded = [m for m in sys.modules if m.split('.')[0] == 'matplotlib']\n"
        "assert not loaded, loaded[:5]\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=300)  # fmt: skip
    assert done.returncode == 0, done.stderr[-600:]


def test_a_start_shows_a_splash_and_a_packaged_app_caches_its_bytecode(window, monkeypatch):
    import sys

    from PySide6.QtWidgets import QApplication

    import lumacryst.__main__ as entry
    from lumacryst.gui.app import _splash

    splash = _splash(QApplication.instance())
    assert splash is not None and splash.pixmap().width() == 256
    splash.close()
    monkeypatch.setattr(sys, "pycache_prefix", None)
    entry._cache_bytecode()
    assert sys.pycache_prefix is None  # an ordinary install is left alone
    monkeypatch.setattr(sys, "executable", "/usr/bin/lumacryst")
    entry._cache_bytecode()
    assert sys.pycache_prefix and "bytecode" in sys.pycache_prefix


# ------------------------------------------------------------------ ILMlip
@pytest.fixture
def fake_ilmlip(monkeypatch, tmp_path):
    """A stand-in for the ilmlip package: PyTorch is too large for the test machines.
    It records what it was asked, and "downloading" would be an error."""
    import sys
    import types

    asked = {"loaded": [], "fetched": []}
    models = tmp_path / "models"
    models.mkdir()
    pretrained = types.ModuleType("ilmlip.pretrained")
    pretrained.canonical = lambda name: {
        "oam-s-omat": "OAM-S-omat",
        "oam-l-omat": "OAM-L-omat",
    }.get(str(name).lower())
    pretrained.find = lambda name: next(iter(models.glob(f"{name}.pt")), None)

    def fetch(name):
        asked["fetched"].append(name)
        raise AssertionError("a model was downloaded without being asked for")

    pretrained.fetch = fetch
    package = types.ModuleType("ilmlip")
    package.__path__ = []
    package.pretrained = pretrained

    def load_calculator(model="OAM-S-omat", **options):
        from ase.calculators.emt import EMT

        if pretrained.find(pretrained.canonical(model)) is None:
            fetch(model)
        asked["loaded"].append(model)
        return EMT()

    package.load_calculator = load_calculator
    monkeypatch.setitem(sys.modules, "ilmlip", package)
    monkeypatch.setitem(sys.modules, "ilmlip.pretrained", pretrained)
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "ilmlip" else real(name, *a),
    )
    return asked, models


def test_ilmlip_runs_only_with_a_model_that_is_already_here(fake_ilmlip):
    """ilmlip downloads a missing model by itself at first use. LumaCryst makes no
    network call nobody asked for, so a missing model is an error that says where to
    get it, and the download belongs to the add-on install the user confirmed."""
    from lumacryst.analysis import calculators
    from lumacryst.core import addons

    asked, models = fake_ilmlip
    assert calculators.installed("ilmlip") and calculators.installed("ilmlip-l")
    with pytest.raises(calculators.CalculatorError, match="not on this machine yet"):
        calculators.make("ilmlip")
    assert asked == {"loaded": [], "fetched": []}  # nothing was fetched behind our back
    (models / "OAM-S-omat.pt").write_bytes(b"x")
    assert calculators.make("ilmlip") is not None and asked["loaded"] == ["OAM-S-omat"]
    with pytest.raises(calculators.CalculatorError, match="OAM-L-omat"):
        calculators.make("ilmlip-l")
    for key in ("ilmlip", "ilmlip-l"):
        assert "noncommercial" in calculators.caveat(key).lower()
    addon = addons.by_key("ilmlip")
    assert "NONCOMMERCIAL" in addon.note
    after = addons.after_commands(addon)
    assert after[0][-3:] == ["ilmlip.pretrained", "OAM-S-omat", "OAM-L-omat"]
    assert "ilmlip-models" in addons.shown_command(addon)  # the confirmation says so


def test_the_launcher_runs_only_modules_it_knows():
    from lumacryst.core import child

    assert child.dispatch(["app", child.CHILD_FLAG, "ilmlip.evil"]) == 2
    assert "ilmlip.pretrained" in child.ALLOWED and "pip" in child.ALLOWED


def test_ilmlip_is_cited_when_it_was_used():
    from lumacryst.support import citations

    assert "2611.33538" in citations.REFERENCES["ilmlip"].bibtex


# ------------------------------------------------------------------ plugins as add-ons
def test_the_gpl_plugins_are_offered_only_once_they_are_published(monkeypatch):
    """An entry pip cannot find would be a button that always fails, so the plugins
    were hidden until they were on PyPI: published on 15 December 2026."""
    from lumacryst.core import addons

    monkeypatch.setattr(addons, "PLUGINS_ON_PYPI", False)
    assert not any(a.plugin for a in addons.listed())
    monkeypatch.undo()
    assert addons.PLUGINS_ON_PYPI is True
    offered = {a.key: a for a in addons.listed() if a.plugin}
    assert set(offered) == {"plugin-abtem", "plugin-boltztrap"}
    assert all("GPL-3.0-or-later" in a.note for a in offered.values())
    assert "compiler" in offered["plugin-boltztrap"].note


def test_a_plugin_goes_into_the_app_without_a_second_lumacryst(monkeypatch):
    import json
    import sys

    from lumacryst.core import addons, child

    monkeypatch.setenv(child.COMMAND_ENV, json.dumps([sys.executable, "-m", "lumacryst"]))
    library, plugin = addons.install_commands("plugin-abtem")
    assert library[-1] == "abtem>=1.0.8" and "--no-deps" not in library
    assert plugin[-1] == "lumacryst-abtem" and "--no-deps" in plugin
    assert "--target" in plugin and str(addons.folder()) in plugin
    monkeypatch.delenv(child.COMMAND_ENV)
    (together,) = addons.install_commands("plugin-abtem")  # pip sorts it out itself
    assert together[-2:] == ["abtem>=1.0.8", "lumacryst-abtem"] and "--no-deps" not in together


def test_the_plugins_are_packaged_as_they_will_be_published():
    """Name, licence and entry point of each plugin, and the workflow that publishes."""
    import tomllib
    from pathlib import Path

    import yaml

    from lumacryst.core import addons

    root = Path(__file__).resolve().parents[1]
    for key in ("plugin-abtem", "plugin-boltztrap"):
        addon = addons.by_key(key)
        (name,) = addon.no_deps
        project = tomllib.loads((root / "plugins" / name / "pyproject.toml").read_text())["project"]
        assert project["name"] == name and project["license"] == "GPL-3.0-or-later"
        assert addon.module in project["entry-points"]["lumacryst.plugins"].values()
        assert any(d.startswith("lumacryst>=") for d in project["dependencies"])
        assert (root / "plugins" / name / "LICENSE").is_file()
    workflow = yaml.safe_load((root / ".github" / "workflows" / "publish.yml").read_text())
    triggers = workflow.get("on", workflow.get(True))
    assert list(triggers) == ["workflow_dispatch"]  # never by itself
    for job in workflow["jobs"].values():
        assert "inputs.confirm == 'publish'" in job["if"]
    # PyPI takes one pending publisher per repository + workflow + environment, so
    # each of the three projects publishes through an environment of its own
    assert workflow["jobs"]["lumacryst"]["environment"] == "pypi"
    assert workflow["jobs"]["plugins"]["environment"] == "pypi-${{ matrix.plugin }}"
    guide = (root / "docs" / "publishing.md").read_text(encoding="utf-8")
    for name in workflow["jobs"]["plugins"]["strategy"]["matrix"]["plugin"]:
        assert f"| `{name}` | `pypi-{name}` |" in guide


class _FakeCuda:
    """torch.cuda of a machine with a card; ``archs`` is what the build supports."""

    def __init__(self, capability, archs, works=True):
        self.capability, self.archs, self.works = capability, archs, works

    def is_available(self):
        return True

    def get_device_name(self, _index):
        return "Quadro K2200"

    def get_device_capability(self, _index):
        return self.capability

    def get_arch_list(self):
        return self.archs


class _FakeTorch:
    __version__ = "2.15.0+cu132"

    def __init__(self, cuda):
        self.cuda = cuda

    def ones(self, n, device=None):
        if not self.cuda.works:
            raise RuntimeError(
                "CUDA error: no kernel image is available for execution on the device\nmore"
            )
        return np.ones(n)


def test_a_graphics_card_pytorch_cannot_use_means_the_cpu(monkeypatch, tmp_path):
    """Quick Relax with MACE stopped with "CUDA error: no kernel image is available
    for execution on the device" on a Quadro K2200: PyTorch reports such a card as
    available although it was not built for it. The card is tried first."""
    from lumacryst.analysis import calculators

    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(calculators.DEVICE_ENV, raising=False)
    modern = ["sm_75", "sm_80", "sm_86", "sm_90", "sm_100", "sm_120"]
    # too old for the build: decided without touching the card
    device, why = calculators._probe_cuda(_FakeTorch(_FakeCuda((5, 0), modern, works=False)))
    assert device == "cpu" and "Quadro K2200" in why and "too old" in why
    # too new for the build
    device, why = calculators._probe_cuda(_FakeTorch(_FakeCuda((13, 0), modern)))
    assert device == "cpu" and "too new" in why
    # listed, but the first operation fails all the same: one line of the reason
    device, why = calculators._probe_cuda(_FakeTorch(_FakeCuda((8, 6), modern, works=False)))
    assert device == "cpu" and "no kernel image" in why and "more" not in why
    # a card that works is used
    device, why = calculators._probe_cuda(_FakeTorch(_FakeCuda((8, 6), modern)))
    assert device == "cuda" and "Quadro K2200" in why
    # the user can insist on the CPU; EMT has nothing to say
    monkeypatch.setenv(calculators.DEVICE_ENV, "cpu")
    assert calculators.torch_device(refresh=True)[0] == "cpu"
    assert calculators.device_note("emt") == ""
    monkeypatch.delenv(calculators.DEVICE_ENV)
    calculators.torch_device(refresh=True)


def test_the_potentials_are_given_the_device_that_was_found(monkeypatch, fake_ilmlip):
    from lumacryst.analysis import calculators

    seen = {}
    _asked, models = fake_ilmlip
    (models / "OAM-S-omat.pt").write_bytes(b"model")
    monkeypatch.setattr(calculators, "torch_device", lambda refresh=False: ("cpu", "why"))
    import ilmlip

    real = ilmlip.load_calculator
    monkeypatch.setattr(
        ilmlip, "load_calculator",
        lambda model, **kw: seen.update(kw) or real(model),
    )  # fmt: skip
    calculators.make("ilmlip")
    assert seen == {"device": "cpu"}
    assert calculators.device_note("mace") == "why"


# ------------------------------------------------------- background Quick Relax
#: A force tolerance no run reaches (its square is 0.0 in floating point), so a job
#: runs until it is stopped. 1e-9 was reached in 220 FIRE steps, under half a second
#: on a fast CI machine: the test then found the job already over (21 Dec).
NEVER = 1e-300


def _wait(window, done, seconds=60.0):
    import time

    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()
    return done()


def _rattled(tmp_path, name="cu.vasp", size=3, seed=3):
    atoms = bulk("Cu", cubic=True) * (size, size, size)
    atoms.rattle(0.08, seed=seed)
    path = tmp_path / name
    write(path, atoms, format="vasp")
    return path


def test_quick_relax_runs_in_the_background_and_lands_as_one_step(window, tmp_path):
    """Quick Relax ran inside its dialog and froze the window for as long as it took
    (minutes with a machine-learned potential on a CPU). It is a job of the tab now."""
    from lumacryst.pipeline.steps import Relax, Supercell

    window.close_all_tabs()
    window.open_file(_rattled(tmp_path))
    before = window.data.structure.to_ase().get_positions().copy()
    steps_before = len(window.document.state.steps)
    # FIRE to a tolerance it never reaches: long enough to look at it running
    job = window.start_relax(calculator="emt", optimiser="fire", fmax=NEVER, steps=100000)
    assert job is not None and window._job() is not None
    assert window.start_relax(calculator="emt") is None  # one per tab
    assert _wait(window, lambda: window._job().step >= 3)
    assert window.job_box.isVisible() and "step" in window.job_label.text()
    assert window.job_stop.isVisible() and not window.job_report.isVisible()
    # the tab cannot be edited meanwhile, and says why
    assert not window.apply_step(Supercell((2, 1, 1)), quiet=True)
    assert "being relaxed" in window.last_step_error
    window.undo()
    assert len(window.document.state.steps) == steps_before

    # the view follows the atoms; the document has not changed yet
    # (the first picture is of step 0, before anything has moved: wait for a later one)
    def moved():
        positions = window._job().positions
        return positions is not None and not np.allclose(positions, before)

    assert _wait(window, moved)
    shown = window._drawn_data().structure.to_ase().get_positions()
    assert not np.allclose(shown, before)
    assert np.allclose(window.data.structure.to_ase().get_positions(), before)
    # Stop keeps what it reached, as one step that can be undone
    window.stop_relax()
    assert _wait(window, lambda: window._job() is None)
    assert not job.isRunning() or job.wait(5000)
    last = window.document.state.steps[-1]
    assert isinstance(last, Relax) and len(window.document.state.steps) == steps_before + 1
    assert not np.allclose(window.data.structure.to_ase().get_positions(), before)
    report = window._reports[window._session]
    assert report.stopped and not report.converged
    assert report.max_force_after < report.max_force_before
    assert window.job_report.isVisible() and not window.job_stop.isVisible()
    window.undo()
    assert np.allclose(window.data.structure.to_ase().get_positions(), before)


def test_a_relaxation_belongs_to_its_tab(window, tmp_path):
    from lumacryst.pipeline.steps import Relax, Supercell

    window.close_all_tabs()
    window.open_file(_rattled(tmp_path, "a.vasp"))
    first = window._session
    job = window.start_relax(calculator="emt", fmax=0.02, steps=400)
    # another tab is usable at once, shows no job, and can be edited
    window.open_file(_rattled(tmp_path, "b.vasp", size=2, seed=5))
    assert window._session is not first and not window.job_box.isVisible()
    assert window.apply_step(Supercell((2, 1, 1)), quiet=True)
    # the result lands on the tab it was started on, though another is showing
    assert _wait(window, lambda: first not in window._jobs)
    job.wait(5000)
    assert isinstance(first.document.state.steps[-1], Relax)
    assert not isinstance(window.document.state.steps[-1], Relax)
    window.doc_tabs.setCurrentIndex(0)
    assert window._session is first and window.job_report.isVisible()
    assert window._reports[first].converged and "I08" in first.used
    # closing a tab while it is being relaxed stops the job and applies nothing
    window.close_all_tabs()
    window.open_file(_rattled(tmp_path, "c.vasp"))
    job = window.start_relax(calculator="emt", optimiser="fire", fmax=NEVER, steps=100000)
    assert _wait(window, lambda: window._job().step >= 1)
    window.close_all_tabs()
    assert not window._jobs and job.wait(10000)
    _wait(window, lambda: False, seconds=0.2)  # a late signal must find nothing to do
    assert not window.job_box.isVisible()


def test_a_failed_background_relaxation_says_why(window, tmp_path, monkeypatch):
    window.close_all_tabs()
    window.open_file(_rattled(tmp_path))
    said = []
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: said.append(a[-1]))
    window.start_relax(calculator="emt", optimiser="nonsense")
    assert _wait(window, lambda: window._job() is None)
    assert said and "unknown optimiser" in said[0] and not window.job_box.isVisible()
    window.close_all_tabs()


def test_a_slab_from_the_surface_builder_can_be_handed_to_any_calculator(tmp_path):
    """Quick Relax with MACE failed on every built slab with "The truth value of an
    array with more than one element is ambiguous": MACE compares ``atoms.info`` entry
    by entry, and ASE's surface builders keep a dict of arrays there. Bulk worked."""
    from ase.calculators.emt import EMT

    from lumacryst.analysis import calculators, relax
    from lumacryst.builders import crystals
    from lumacryst.core.data import Structure

    slab = crystals.build_standard_surface("fcc111", "Pt", size=(2, 2, 3))
    slab = slab[0] if isinstance(slab, tuple) else slab
    assert any(not isinstance(v, (str, int, float)) for v in slab.info.values())

    class Fussy(EMT):
        """EMT that looks at ``info`` the way MACE's calculator does."""

        def check_state(self, atoms, tol=1e-15):
            if self.atoms is not None:
                for name in set(self.atoms.info) | set(atoms.info):
                    if self.atoms.info.get(name) != atoms.info.get(name):
                        return ["info"]
            return super().check_state(atoms, tol)

    probe = slab.copy()
    probe.info["stress"] = np.eye(3)  # what a frame of an extended-XYZ run brings
    probe.info["config_type"] = "slab"
    probe.calc = Fussy()
    probe.get_potential_energy()
    with pytest.raises(ValueError, match="ambiguous"):
        probe.get_forces()  # the fault, as the user met it
    cleaned = calculators.plain_info(probe.copy())
    assert cleaned.info == {"config_type": "slab"}
    cleaned.calc = Fussy()
    cleaned.get_potential_energy()
    cleaned.get_forces()
    # the relaxation works on cleaned atoms; the structure itself keeps what it had
    seen = []
    rattled = slab.copy()
    rattled.rattle(0.03, seed=2)
    relax.relax(
        Structure.from_ase(rattled), calculator="emt", steps=3,
        watch=lambda n, f, a: seen.append(dict(a.info)),
    )  # fmt: skip
    assert seen and all("adsorbate_info" not in info for info in seen)
    assert "adsorbate_info" in rattled.info


@pytest.mark.parametrize("projection", ["orthographic", "perspective"])
def test_box_and_lasso_select_through_the_whole_depth(window, tmp_path, projection):
    """In the orthographic view a box or lasso took only the front half of what it
    covered: the camera sits at the centre of the scene there, and atoms "behind"
    it were dropped although they are drawn. A region selects everything in it."""
    from lumacryst.render.realtime.view import view_camera
    from lumacryst.visual import region

    window.close_all_tabs()
    window.set_style(projection=projection)
    path = tmp_path / "slab.vasp"
    write(path, fcc111("Pt", size=(4, 4, 6), vacuum=10.0), format="vasp")
    window.open_file(path)
    n = len(window.data.structure)
    window.actions["view.along_a"].trigger()  # the six layers side on: depth matters
    w, h = (float(v) for v in window.canvas.get_logical_size())
    everything = [(0, 0), (w, 0), (w, h), (0, h)]
    assert window.select_in_region(everything) == list(range(n))
    # half the view (left of the middle) takes the atoms drawn there at every depth
    camera = view_camera(window.camera, (int(w), int(h)))
    centres = np.concatenate([b.centers for b in window.graph.render_scene.spheres
                              if b.role == "atom"])  # fmt: skip
    ids = np.concatenate([b.ids for b in window.graph.render_scene.spheres if b.role == "atom"])
    screen, depth = region.project(centres, camera, (w, h))
    left = sorted({int(i) for i in ids[screen[:, 0] < w / 2]})
    found = window.select_in_region([(0, 0), (w / 2, 0), (w / 2, h), (0, h)])
    assert found == left and 0 < len(found) < n
    if projection == "orthographic":
        assert (depth < 0).any() and (depth > 0).any()  # the case that was lost
        behind = {int(i) for i in ids[(depth < 0) & (screen[:, 0] < w / 2)]}
        assert behind and behind <= set(found)
    window.close_all_tabs()
    window.set_style(projection="perspective")


def test_a_missing_add_on_points_at_the_add_ons_window(monkeypatch, tmp_path):
    """Home -> Find a Structure answered "searching the Materials Project needs
    mp-api: pip install mp-api" in the installed app, which has no pip to run: the
    way there is Help -> Add-ons, and the message has to say so."""
    import builtins

    from lumacryst.builders import molecules
    from lumacryst.core import addons
    from lumacryst.io import databases

    real = builtins.__import__

    def without(name, *args, **kwargs):
        if name.split(".")[0] in ("mp_api", "rdkit"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without)
    monkeypatch.setattr(molecules, "smiles_available", lambda: False)
    for packaged in (True, False):
        monkeypatch.setattr(addons, "into_app", lambda packaged=packaged: packaged)
        with pytest.raises(databases.DatabaseError) as error:
            databases.search_materials_project("mp-8062", key="k" * 32)
        with pytest.raises(molecules.BuildError) as smiles:
            molecules.from_smiles("CCO")
        for message in (str(error.value), str(smiles.value)):
            assert "Help → Add-ons" in message
            assert ("pip install" in message) is (not packaged)


class _FakeOptimade:
    """pymatgen's OptimadeRester, answering from a table instead of the network."""

    answers: ClassVar[dict] = {}
    asked: ClassVar[list] = []

    def __init__(self, providers, timeout=5):
        self.providers = list(providers)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_structures_with_filter(self, text):
        type(self).asked.append(text)
        return {p: dict(type(self).answers.get((p, text), {})) for p in self.providers}


def test_optimade_understands_formulas_systems_and_polytype_names(monkeypatch):
    """Searching OPTIMADE for "3C-SiC" answered "OptimadeRester.get_structures() got
    an unexpected keyword argument 'chemsys'": both branches of the search passed
    arguments pymatgen does not have, so no OPTIMADE search had ever worked."""
    import pymatgen.ext.optimade as optimade
    from pymatgen.core import Lattice
    from pymatgen.core import Structure as PmgStructure

    from lumacryst.io import databases

    cubic = PmgStructure.from_spacegroup("F-43m", Lattice.cubic(4.36), ["Si", "C"],
                                         [[0, 0, 0], [0.25, 0.25, 0.25]])  # fmt: skip
    other = PmgStructure(Lattice.cubic(4.0), ["Si", "C", "C"],
                         [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]])  # fmt: skip
    by_formula = 'chemical_formula_reduced="CSi"'
    by_system = 'elements HAS ALL "C","Si" AND nelements=2'
    monkeypatch.setattr(optimade, "OptimadeRester", _FakeOptimade)
    _FakeOptimade.asked = []
    _FakeOptimade.answers = {("mp", by_formula): {"mp-8062": cubic}}
    report = databases.search_optimade("3C-SiC", providers=("mp", "cod"))
    assert _FakeOptimade.asked == [by_formula]
    assert [(e.identifier, e.formula, e.source, e.spacegroup) for e in report.entries] == [
        ("mp-8062", "SiC", "mp", "F-43m")
    ]
    assert any("polytype" in note and "F-43m" in note for note in report.notes)
    # a provider that does not know formulas: asked again by elements, sorted here
    _FakeOptimade.asked = []
    _FakeOptimade.answers = {("cod", by_system): {"1": cubic, "2": other}}
    report = databases.search_optimade("SiC", providers=("mp", "cod"))
    assert _FakeOptimade.asked == [by_formula, by_system]
    assert [e.identifier for e in report.entries] == ["1"] and not any(
        "polytype" in note for note in report.notes
    )
    # a chemical system takes every compound of exactly those elements
    report = databases.search_optimade("Si-C", providers=("cod",))
    assert [e.formula for e in report.entries] == ["SiC", "SiC2"]
    assert databases.parse_query("TiO2").filter == 'chemical_formula_reduced="O2Ti"'
    assert databases.parse_query("Li-Fe-P-O").filter.endswith("nelements=4")
    # nothing found says so; nonsense is refused before anything is asked
    _FakeOptimade.asked = []
    assert "nothing matched" in databases.search_optimade("NaCl", providers=("mp",)).notes[-1]
    for nonsense in ("", "hello world", "3C-", "Si-Si"):
        with pytest.raises(databases.DatabaseError):
            databases.search_optimade(nonsense)


def test_orient_crystal_offers_a_rectangular_cell_for_a_hexagonal_slab(window, tmp_path):
    """Asked by the owner: a surface cut with a hexagonal (60 or 120 degree) cell made
    rectangular. Orient Crystal did it, but started from [1 1 1], which finds nothing
    useful for a slab; for a slab it starts from the surface normal."""
    from lumacryst.gui.structure_dialogs import OrientDialog

    window.close_all_tabs()
    path = tmp_path / "hex.vasp"
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    write(path, slab, format="vasp")
    window.open_file(path)
    dialog = OrientDialog(window)
    assert [w.value() for w in dialog.axis] == [0, 0, 1]
    assert dialog.find_orthogonal()
    assert window.apply_step(dialog.step(), quiet=True)
    after = window.data.structure.to_ase()
    assert np.allclose(after.cell.angles(), 90.0, atol=1e-6) and len(after) == 2 * len(slab)
    # the same slab: thickness and vacuum as they were
    assert np.ptp(after.positions[:, 2]) == pytest.approx(np.ptp(slab.positions[:, 2]), abs=1e-6)
    assert after.cell.lengths()[2] == pytest.approx(slab.cell.lengths()[2], abs=1e-6)
    window.close_all_tabs()
    path = tmp_path / "bulk.vasp"
    write(path, bulk("Cu", cubic=True), format="vasp")
    window.open_file(path)
    assert [w.value() for w in OrientDialog(window).axis] == [1, 1, 1]
    window.close_all_tabs()


def test_the_polarity_check_is_quick_on_a_slab_that_does_not_balance():
    """Surface -> Polarity Check froze the window for 25 minutes on a 216-atom slab.
    A slab that is not charge balanced (one atom short, a layer taken off) sent
    pymatgen's oxidation-state guesser through every way of sharing charges over the
    atoms as counted. The charges now come from the compound the slab is nearest to."""
    import time

    from lumacryst.analysis import polarity
    from lumacryst.builders import crystals
    from lumacryst.core.data import Structure

    sic = bulk("SiC", "zincblende", a=4.36, cubic=True)
    slab = crystals.cleave(sic, (1, 1, 1), thickness=8.0, vacuum=12.0, repeat=(4, 4))
    short = slab.copy()
    del short[[int(np.argmax(short.positions[:, 2]))]]
    assert len(short) > 150 and len(set(short.get_chemical_symbols())) == 2
    start = time.perf_counter()
    report = polarity.check(Structure.from_ase(short))
    assert time.perf_counter() - start < 10.0  # it was minutes; it is a fraction of a second
    assert report.polar and report.charges == "the charges of SiC"
    whole = polarity.check(Structure.from_ase(slab))
    assert whole.polar and whole.charges == "bond valences"
    # the compound a composition is nearest to, with one whole charge per element
    assert polarity.parent_charges({"Si": 108, "C": 107}) == ({"Si": 4.0, "C": -4.0}, "SiC")
    assert polarity.parent_charges({"Fe": 70, "O": 108})[1] == "Fe2O3"
    assert polarity.parent_charges({"Na": 12, "Cl": 10})[1] == "NaCl"  # not Na6Cl5
    assert polarity.parent_charges({"Sr": 20, "Ti": 18, "O": 56})[1] == "SrTiO3"
    assert polarity.parent_charges({"Pt": 30, "Ni": 10}) is None  # an alloy has none
    assert polarity.parent_charges({"Li": 1, "Fe": 200, "O": 300}) is None


def test_cleaving_a_large_cell_with_a_vacancy_is_quick():
    """The same slow guess as the Polarity Check sat in Cleave Slab: a 143-atom
    supercell with one atom missing took 30 s to cleave, and larger ones minutes."""
    import time

    from lumacryst.builders import crystals

    cell = bulk("SiC", "zincblende", a=4.36, cubic=True) * (3, 3, 2)
    del cell[[0]]
    start = time.perf_counter()
    slab = crystals.cleave(cell, (0, 0, 1), thickness=8.0, vacuum=10.0)
    assert time.perf_counter() - start < 10.0 and len(slab) >= len(cell)
    # a unit cell is cleaved as before, polarity judged from the same charges
    small = crystals.cleave(bulk("NaCl", "rocksalt", a=5.64, cubic=True), (0, 0, 1),
                            thickness=8.0, vacuum=10.0)  # fmt: skip
    assert set(small.get_chemical_symbols()) == {"Na", "Cl"}


# ------------------------------------------- window behaviour asked for on 10 Dec
def test_the_menu_bar_is_hidden_until_asked_for(window, monkeypatch, tmp_path):
    """The menu bar repeated the ribbon and took a row from the view. It is hidden
    unless the box in Help -> Restore Defaults is ticked, and nothing was only there."""
    import sys

    from PySide6.QtWidgets import QCheckBox, QMessageBox

    from lumacryst.core import settings
    from lumacryst.gui.main_window import MENU_BAR_SETTING

    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path))
    if sys.platform != "darwin":
        assert not window.menu_bar_wanted()
    window.show_menu_bar(False)
    assert window.menuBar().isHidden() and settings.get(MENU_BAR_SETTING) is False
    # what the menus alone held is a tool now, and their shortcuts still belong to the window
    assert {"file.recent", "help.about"} <= set(window.actions)
    assert not window.actions["file.recent"].property("planned")
    from PySide6.QtWidgets import QWidget

    owned = QWidget.actions(window)  # (window.actions is the dict of commands)
    keys = {a.shortcut().toString() for a in owned if not a.shortcut().isEmpty()}
    assert {"Ctrl+Tab", "Ctrl+Shift+Tab"} <= keys
    titles = [a.text() for m in window.menuBar().actions() for a in m.menu().actions()]
    assert not any("Window" in t for t in titles)  # one window: New Window is gone
    # the switch is a tick box in Restore Defaults, and acts at once
    seen = {}

    def answer(box):
        seen["box"] = box.checkBox()
        box.checkBox().setChecked(True)
        return 0  # no button chosen: nothing is reset

    monkeypatch.setattr(QMessageBox, "exec", answer)
    assert window.restore_defaults() == []
    assert isinstance(seen["box"], QCheckBox) and not window.menuBar().isHidden()
    assert settings.get(MENU_BAR_SETTING) is True
    window.show_menu_bar(False)


_SECOND_COPY = """
import sys
from PySide6.QtCore import QCoreApplication
from lumacryst.gui import single_instance
app = QCoreApplication([])
single_instance.server_name = lambda: sys.argv[1]
print("handed over" if single_instance.hand_over(sys.argv[2:]) else "nobody there")
"""


def test_a_second_start_hands_its_files_to_the_running_window(window, tmp_path, monkeypatch):
    """Starting LumaCryst while it is running opened a second copy. The second start
    now gives its files to the first and leaves. The second copy here is a real
    second process, as it is in use."""
    import subprocess
    import sys
    import time

    from PySide6.QtWidgets import QApplication

    from lumacryst.gui import single_instance

    name = f"lumacryst-test-{id(window)}"
    monkeypatch.setattr(single_instance, "server_name", lambda: name)

    def second_copy(*files):
        child = subprocess.Popen([sys.executable, "-c", _SECOND_COPY, name, *map(str, files)],
                                 stdout=subprocess.PIPE, text=True)  # fmt: skip
        end = time.monotonic() + 60
        while child.poll() is None and time.monotonic() < end:
            QApplication.processEvents()  # the running copy keeps answering meanwhile
            time.sleep(0.01)
        assert child.poll() == 0
        QApplication.processEvents()
        return child.stdout.read().strip()

    assert second_copy() == "nobody there"  # nothing is running: start normally
    listener = single_instance.Listener()
    try:
        assert listener.listening
        got = []
        listener.asked.connect(got.append)
        listener.asked.connect(window.second_start)
        path = tmp_path / "cu.vasp"
        write(path, bulk("Cu", cubic=True), format="vasp")
        window.close_all_tabs()
        assert second_copy(path) == "handed over"
        assert got == [[str(path.resolve())]]
        assert window.doc_tabs.count() == 1 and len(window.data.structure) == 4
        assert second_copy() == "handed over" and got[-1] == []  # just "come forward"
        # a second listener takes over a socket left by a copy that died
        assert single_instance.Listener().listening
    finally:
        listener.close()
    assert single_instance.parse(b"not json") == []
    assert single_instance.parse(b'{"open": "x"}') == []
    assert single_instance.parse(b'{"open": ["a", 3, "b"]}') == ["a", "b"]
    monkeypatch.setenv(single_instance.ALLOW_ENV, "1")
    assert single_instance.allowed_second()
    window.close_all_tabs()


def test_a_blocking_dialog_can_be_moved_and_still_blocks(window, monkeypatch):
    """Dialogs that block the window were modal to the window manager, which on GNOME
    pins them to the middle of their window, over the picture they change. They are
    ordinary windows now, and the blocking is ours."""
    from PySide6.QtCore import QEvent, QPoint, QTimer
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication, QDialog

    from lumacryst.gui import dialogs

    monkeypatch.setenv(dialogs.MODE_ENV, "movable")
    assert dialogs.movable()
    seen = {}

    def press(widget):
        at = QPoint(5, 5)
        event = QMouseEvent(QEvent.Type.MouseButtonPress, at, widget.mapToGlobal(at),
                            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                            Qt.KeyboardModifier.NoModifier)  # fmt: skip
        return QApplication.sendEvent(widget, event)

    class Probe(QDialog):
        pass

    dialog = Probe(window)
    clicks = []
    real = window.ribbon.mousePressEvent
    window.ribbon.mousePressEvent = lambda e: clicks.append(1) or real(e)

    def while_open():
        seen["modal"] = dialog.isModal()
        seen["modality"] = dialog.windowModality()
        seen["visible"] = dialog.isVisible()
        press(window.ribbon)  # the window underneath takes no click
        seen["blocked"] = list(clicks)
        dialog.move(40, 60)  # and the dialog goes where it is put
        seen["moved"] = (dialog.x(), dialog.y())
        window.close()  # nor can the window be closed from under it
        seen["window open"] = window.isVisible() or not window.isHidden()
        dialog.accept()

    QTimer.singleShot(50, while_open)
    window.show()
    assert dialogs.exec_modal(dialog) is True
    assert seen["visible"] and not seen["modal"]
    assert seen["modality"] == Qt.WindowModality.NonModal
    assert seen["blocked"] == [] and seen["window open"]
    press(window.ribbon)  # afterwards the window is itself again
    assert clicks == [1]
    del window.ribbon.mousePressEvent
    monkeypatch.setenv(dialogs.MODE_ENV, "modal")
    assert not dialogs.movable()


def test_the_interface_builder_searches_once_and_builds_the_match_chosen():
    """Build -> Interface ran the lattice search three times to open (the list, the
    terminations, the first build) and once more for every change of gap, vacuum or
    layers: seconds each. And the match selected in the list was not the one built.
    One search is kept, and the selected match is what is built."""
    import time

    from lumacryst.builders import interfaces
    from lumacryst.core.data import Structure
    from lumacryst.pipeline.steps import BuildInterface

    film = Structure.from_ase(bulk("Cu", cubic=True))
    substrate = Structure.from_ase(bulk("Si", cubic=True))
    interfaces._SEARCHES.clear()
    interfaces._BUILDERS.clear()
    found, pairs = interfaces.survey(film, substrate)
    assert len(found) >= 4 and pairs
    ranks = [round(m.strain, 5) for m in found]
    assert ranks == sorted(ranks)  # least strained first
    assert len(interfaces._SEARCHES) == 1
    # the same list as the stand-alone search gives
    alone = interfaces.matches(film, substrate)
    assert [(round(m.area, 6), round(m.strain, 9)) for m in alone] == [
        (round(m.area, 6), round(m.strain, 9)) for m in found
    ]
    # each match in the list is what building it gives: its cell and its strain
    start = time.perf_counter()
    for index in (0, 1, 3):
        atoms, report = interfaces.build_interface(film, substrate, match=index)
        assert report.area == pytest.approx(found[index].area, rel=1e-6)
        assert report.strain == pytest.approx(found[index].strain, abs=1e-9)
        assert set(atoms.get_chemical_symbols()) == {"Cu", "Si"}
    # and a change of gap, vacuum or layers does not search again
    thicker, _ = interfaces.build_interface(film, substrate, match=0, film_layers=3, gap=2.4)
    first, _ = interfaces.build_interface(film, substrate, match=0)
    assert len(thicker) > len(first)
    assert time.perf_counter() - start < 5.0 and len(interfaces._SEARCHES) <= 2
    # a step saved before there was a match rebuilds the old way; a new one carries it
    old = BuildInterface.of(film.to_ase(), "Cu")
    assert old.match == -1 and BuildInterface.from_dict(old.to_dict()).match == -1
    data = {k: v for k, v in old.to_dict().items() if k != "match"}
    assert BuildInterface.from_dict(data).match == -1
    new = BuildInterface.of(film.to_ase(), "Cu", match=1)
    assert BuildInterface.from_dict(new.to_dict()).match == 1


def test_an_add_on_takes_only_what_the_app_does_not_have(monkeypatch, tmp_path):
    """Installing the Materials Project client failed with "Could not install packages
    due to an OSError: [Errno 13] Permission denied". ``pip install --target`` ignores
    what is installed, so it fetched the client's whole tree, the app's own packages
    included, and tried to build one of them (bibtexparser, which the app already has)
    from source, which an installed app cannot do. Now pip is first asked what is
    missing, and only that is fetched, ready-made."""
    import json
    import sys

    from lumacryst.core import addon_install, child

    monkeypatch.setenv(child.COMMAND_ENV, json.dumps([sys.executable, "-m", "lumacryst"]))
    ran = []

    def pip(command):
        ran.append(command)
        if "--dry-run" in command:
            report = command[command.index("--report") + 1]
            Path(report).write_text(json.dumps({"install": [
                {"metadata": {"name": "mp-api", "version": "0.47.2"}},
                {"metadata": {"name": "emmet-core", "version": "0.88.3"}},
            ]}), encoding="utf-8")  # fmt: skip
        return 0

    target = tmp_path / "addons"
    limits = tmp_path / "limits.txt"
    limits.write_text("numpy==2.5.3\n", encoding="utf-8")
    code = addon_install.main(["--target", str(target), "--constraint", str(limits),
                               "--log", str(tmp_path / "pip.log"), "mp-api"], run=pip)  # fmt: skip
    assert code == 0 and len(ran) == 2
    asked, fetched = ran
    # the question is put without --target, so pip sees what the app has
    assert "--dry-run" in asked and "--target" not in asked and asked[-1] == "mp-api"
    assert asked[asked.index("--constraint") + 1] == str(limits)
    # what is fetched is exactly the answer, and no requirements of its own
    assert fetched[-2:] == ["mp-api==0.47.2", "emmet-core==0.88.3"]
    assert "--no-deps" in fetched and fetched[fetched.index("--target") + 1] == str(target)
    for command in ran:
        assert "--prefer-binary" in command and "--only-binary" not in command
        assert command[:5] == [sys.executable, "-m", "lumacryst", child.CHILD_FLAG, "pip"]
    # nothing missing: nothing fetched; a failed question: nothing fetched either
    ran.clear()
    nothing = lambda c: Path(c[c.index("--report") + 1]).write_text("{}") and 0  # noqa: E731
    assert addon_install.main(["--target", str(target), "--constraint", str(limits), "x"],
                              run=lambda c: ran.append(c) or nothing(c)) == 0  # fmt: skip
    assert len(ran) == 1
    ran.clear()
    assert addon_install.main(["--target", str(target), "--constraint", str(limits), "x"],
                              run=lambda c: ran.append(c) or 1) == 1  # fmt: skip
    assert len(ran) == 1
    assert addon_install.needed({"install": [{"metadata": {"name": "a"}}, {}]}) == []


# ------------------------------------------------ the second list of reports, 11 Dec
def test_every_window_has_the_lumacryst_icon(window):
    """On Windows the title bar showed the blank default icon."""
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui import app as gui_app

    assert gui_app.app_icon() is not None
    assert gui_app.set_app_icon(QApplication.instance())
    assert not QApplication.instance().windowIcon().isNull()
    assert not window.windowIcon().isNull()  # windows take the application's


def test_find_a_structure_shows_the_result_before_it_is_opened(window):
    """A search result was a line of text until Open put it on the canvas. The
    highlighted one is drawn beside the list, with its cell and space group."""
    from pymatgen.core import Lattice
    from pymatgen.core import Structure as PmgStructure

    from lumacryst.gui.database_window import DatabaseWindow
    from lumacryst.io import databases

    cubic = PmgStructure.from_spacegroup("F-43m", Lattice.cubic(4.36), ["Si", "C"],
                                         [[0, 0, 0], [0.25, 0.25, 0.25]])  # fmt: skip
    salt = PmgStructure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"],
                                        [[0, 0, 0], [0.5, 0.5, 0.5]])  # fmt: skip
    report = databases.SearchReport(source="test", query="x")
    report.entries = [
        databases.Entry("mp-8062", "SiC", "mp", cubic, spacegroup="F-43m"),
        databases.Entry("mp-22862", "NaCl", "mp", salt, spacegroup="Fm-3m"),
    ]
    dialog = DatabaseWindow(window)
    assert dialog.last_image is None and dialog.details.text() == ""
    dialog._run(lambda: report)
    first = dialog.last_image
    assert first is not None and first[..., :3].std() > 1  # something was drawn
    assert "SiC" in dialog.details.text() and "F-43m" in dialog.details.text()
    assert "4.360" in dialog.details.text() and "mp-8062" in dialog.details.text()
    dialog.results.setCurrentRow(1)
    assert "NaCl" in dialog.details.text() and not np.array_equal(first, dialog.last_image)
    structure, entry = dialog.selected()
    assert entry.identifier == "mp-22862" and len(structure) == 8
    dialog._run(lambda: databases.SearchReport(source="test", query="none"))
    assert dialog.last_image is None and dialog.details.text() == ""


def test_a_large_structure_opens_solid_and_that_is_not_a_preference(window, tmp_path, monkeypatch):
    """A polycrystal was seen through: small ball-and-stick atoms showed the far side
    and the grain-boundary atoms inside it. A large structure opens space-filling;
    that is the tab's style, and neither the next structure nor the next session
    inherits it."""
    from lumacryst.core import settings
    from lumacryst.gui import main_window as mw

    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(mw, "SOLID_FROM_ATOMS", 400)
    window.close_all_tabs()
    window.set_style(mode="ball-and-stick")
    big, small = tmp_path / "big.vasp", tmp_path / "small.vasp"
    write(big, bulk("Fe", cubic=True) * (6, 6, 6), format="vasp")  # 432 atoms
    write(small, bulk("Fe", cubic=True), format="vasp")
    window.open_file(big)
    assert window.style_.mode == "space-filling" and window._session.solid_from == "ball-and-stick"
    assert window.actions["view.style.space-filling"].isChecked()
    # another setting changed in this tab does not make space-filling the preference
    window.set_style(show_cell=not window.style_.show_cell)
    assert settings.get("style")["mode"] == "ball-and-stick"
    # the next, small structure opens as the user likes it; the big tab stays solid
    window.open_file(small)
    assert window.style_.mode == "ball-and-stick" and window._session.solid_from is None
    window.doc_tabs.setCurrentIndex(0)
    assert window.style_.mode == "space-filling"
    # choosing a style for the big tab is respected, and is then a choice like any other
    window.set_style(mode="ball-and-stick")
    assert window.style_.mode == "ball-and-stick" and window._session.solid_from is None
    window.close_all_tabs()
    # a structure already opened in another style is left in it
    window.set_style(mode="stick")
    window.open_file(big)
    assert window.style_.mode == "stick"
    window.close_all_tabs()
    window.set_style(mode="ball-and-stick")


def test_the_right_click_menu_has_the_view_directions(window, tmp_path):
    """Along x, y, z are listed only where they differ from along a, b, c: in an
    orthogonal cell in the usual orientation the six were three views twice."""
    from ase.build import molecule
    from PySide6.QtWidgets import QMenu

    def views():
        menu = window.context_menu(None)
        (view,) = [a.menu() for a in menu.actions() if a.menu() is not None and a.text() == "View"]
        assert isinstance(view, QMenu)
        assert view.actions()[0] is window.actions["view.along_a"]
        return view, [a.text() for a in view.actions() if not a.isSeparator()]

    window.close_all_tabs()
    path = tmp_path / "cubic.vasp"
    write(path, bulk("Cu", cubic=True), format="vasp")
    window.open_file(path)
    view, names = views()
    assert len(names) == 3 and not any(a.isSeparator() for a in view.actions())

    path = tmp_path / "slab.vasp"  # hexagonal: a along x, c along z, b at 60 degrees
    write(path, fcc111("Pt", size=(2, 2, 3), vacuum=8.0), format="vasp")
    window.open_file(path)
    view, names = views()
    assert names[3:] == ["Along y"]
    view.actions()[-1].trigger()
    forward = -np.asarray(window.active_camera.world.matrix)[:3, 2]
    assert np.allclose(forward, [0, -1, 0], atol=1e-6)  # the axis points at the viewer

    path = tmp_path / "water.xyz"  # no cell: only the fixed axes mean anything
    write(path, molecule("H2O"), format="xyz")
    window.open_file(path)
    view, names = views()
    assert names[3:] == ["Along x", "Along y", "Along z"]
    for axis, action in zip(np.eye(3), view.actions()[-3:], strict=True):
        action.trigger()
        forward = -np.asarray(window.active_camera.world.matrix)[:3, 2]
        assert np.allclose(forward, -axis, atol=1e-6)
    window.close_all_tabs()


def test_a_lattice_plane_can_be_fitted_to_atoms_and_previewed(window, tmp_path):
    """Display Options -> Lattice Planes took typed indices only, and the only way to
    look at a plane was to add it. The plane through the selected atoms can be asked
    for, and Preview draws a plane before it is added."""
    from lumacryst.gui.display_dialog import DisplayOptionsDialog as DisplayDialog

    window.close_all_tabs()
    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", cubic=True) * (2, 2, 2), format="vasp")
    window.open_file(path)
    atoms = window.data.structure.to_ase()
    frac = atoms.get_scaled_positions() * 2  # in units of the cubic cell
    on_plane = [i for i, f in enumerate(frac) if abs(f.sum() - 1.0) < 1e-6][:4]
    assert len(on_plane) >= 3
    dialog = DisplayDialog(window)
    planes_before = window.style_.planes
    assert dialog.through_selection(on_plane)
    h, k, l_ = dialog.h.value(), dialog.k.value(), dialog.l.value()
    assert (h, k, l_) == (1, 1, 1)
    # the plane passes through those very atoms
    scaled = atoms.get_scaled_positions()[on_plane]
    assert np.allclose(scaled @ [h, k, l_], dialog.distance.value(), atol=1e-6)
    # it is shown, and not yet in the list
    assert dialog.preview.isChecked() and window._plane_preview == (
        1,
        1,
        1,
        dialog.distance.value(),
    )
    assert window.style_.planes == planes_before
    drawn = [m for m in window.graph.render_scene.meshes if m.role == "lattice-plane"]
    assert len(drawn) == 1
    # the preview follows the numbers, and goes when it is switched off
    dialog.distance.setValue(dialog.distance.value() + 0.5)
    assert window._plane_preview[3] == dialog.distance.value()
    dialog.preview.setChecked(False)
    assert window._plane_preview is None
    assert not [m for m in window.graph.render_scene.meshes if m.role == "lattice-plane"]
    # Add makes it real; closing the window never leaves a preview behind
    dialog.preview.setChecked(True)
    assert dialog.add_plane() and len(window.style_.planes) == len(planes_before) + 1
    assert window._plane_preview is None
    dialog.preview.setChecked(True)
    dialog.reject()
    assert window._plane_preview is None
    assert not dialog.through_selection([0, 1])  # two atoms fix no plane, and it says so
    assert "three" in dialog.through_note.text()
    window.set_style(planes=planes_before)
    window.close_all_tabs()


def test_a_feature_can_be_proposed_from_the_update_window(window, monkeypatch):
    from lumacryst.gui import dialogs
    from lumacryst.gui.feedback_dialog import FeedbackDialog
    from lumacryst.gui.update_dialog import UpdateDialog

    dialog = UpdateDialog(window)
    assert dialog.propose.text() == "Propose a Feature"
    monkeypatch.setattr(FeedbackDialog, "exec", lambda self: 0)
    monkeypatch.setenv(dialogs.MODE_ENV, "modal")
    feedback = dialog.propose_feature()
    assert isinstance(feedback, FeedbackDialog)
    feedback.title.setText("Twin boundaries")
    feedback.problem.setPlainText("Build a coherent twin")
    assert "contact=" not in feedback.build().url  # nothing unless it is typed
    feedback.contact.setText("  a.user@example.org ")
    assert "contact=a.user%40example.org" in feedback.build().url


def test_the_wire_dialog_opens_on_its_own_kind_with_the_open_crystal(window, tmp_path):
    """Build -> Nanowire opened the dialog on Nanotube, and its wire was silicon
    whatever crystal was open."""
    from lumacryst.gui.builder_dialogs import LowDimensionalDialog

    window.close_all_tabs()
    path = tmp_path / "w.vasp"
    write(path, bulk("W", a=3.185, cubic=True), format="vasp")
    window.open_file(path)
    wire = LowDimensionalDialog(window, kind="wire")
    assert wire.kind.currentData() == "wire" and wire.pages.currentIndex() == 2
    assert wire.from_open == ("W", "bcc", pytest.approx(3.185, abs=1e-6))
    params = wire.params()
    assert params["bulk_name"] == "W" and params["bulk_crystalstructure"] == "bcc"
    assert params["bulk_a"] == pytest.approx(3.185, abs=1e-6)
    assert LowDimensionalDialog(window, kind="ribbon").kind.currentData() == "ribbon"
    assert LowDimensionalDialog(window).kind.currentData() == "tube"
    # the three tools each open their own page
    opened = []
    real = window.lowdim_dialog
    window.lowdim_dialog = lambda kind="tube": opened.append(kind)
    try:
        for cid in ("build.nanotube", "build.ribbon", "build.nanowire"):
            window.actions[cid].trigger()
    finally:
        window.lowdim_dialog = real
    assert opened == ["tube", "ribbon", "wire"]
    # a compound, or nothing open, leaves the dialog's own example
    window.close_all_tabs()
    assert LowDimensionalDialog(window, kind="wire").wire_symbol.text() == "Si"


def test_multiwalled_tubes_from_the_nanotube_page(window):
    """R52: walls chosen at a spacing, or typed, from the Nanotube page."""
    from lumacryst.gui.builder_dialogs import LowDimensionalDialog

    dlg = LowDimensionalDialog(window, kind="tube")
    assert not dlg.wall_spacing.isEnabled() and not dlg.wall_list.isEnabled()
    dlg.n.setValue(5)
    dlg.m.setValue(5)
    dlg.walls.setValue(3)
    assert dlg.wall_spacing.isEnabled() and dlg.wall_spacing.value() == pytest.approx(3.4)
    assert "(5,5) @ (10,10) @ (15,15)" in dlg.preview.text()
    assert dlg.params()["kind"] == "walls"
    dlg.symbol.setText("Si")
    assert dlg.wall_spacing.value() == pytest.approx(3.3)
    dlg.symbol.setText("C")
    dlg.wall_mode.setCurrentIndex(dlg.wall_mode.findData("typed"))
    dlg.wall_list.setText("10 0, 10 10")
    assert "strain" in dlg.preview.text() and dlg.wall_list.isEnabled()
    dlg.wall_list.setText("10 10, 5 5")
    assert "inside out" in dlg.preview.text()
    dlg.wall_list.setText("6 6, 11 11")
    assert window.build_new("lowdim", **dlg.params())
    assert len(window.data.structure) == 2 * (24 + 44)


def test_walls_of_several_materials_from_the_nanotube_page(window, tmp_path):
    """R52 for 0.1.2: carbon in BN in MoS2 by name, typed with materials, and a wall of
    the sheet that is open, saved with the tube so the project rebuilds it."""
    from ase.build import mx2
    from ase.io import write

    from lumacryst.gui.builder_dialogs import LowDimensionalDialog

    dlg = LowDimensionalDialog(window, kind="tube")
    dlg.n.setValue(5)
    dlg.m.setValue(5)
    dlg.wall_spacing.setValue(3.3)
    dlg.wall_materials.setText("C BN MoS2")
    assert not dlg.walls.isEnabled() and dlg.max_length.isEnabled()
    assert "C (5,5) @ BN (10,10) @ MoS2 (13,13)" in dlg.preview.text()
    assert "axial strain" in dlg.preview.text()
    dlg.max_length.setValue(15.0)
    dlg.length.setValue(1)
    assert window.build_new("lowdim", **dlg.params())
    assert window.data.structure.symbols.count("Mo") == 104
    # typed, with the material before n m
    dlg.wall_materials.setText("")
    dlg.wall_mode.setCurrentIndex(dlg.wall_mode.findData("typed"))
    dlg.wall_list.setText("C 6 6, BN 11 11")
    assert dlg.params()["walls"] == (("C", 6, 6), ("BN", 11, 11))
    # a wall of the sheet that is open
    path = tmp_path / "ws2.xyz"
    write(path, mx2("WS2", a=3.155, thickness=3.14, vacuum=5.0), format="extxyz")
    window.open_file(path)
    dlg = LowDimensionalDialog(window, kind="tube")
    dlg.n.setValue(6)
    dlg.m.setValue(6)
    dlg.wall_materials.setText("C sheet")
    params = dlg.params()
    assert "sheet" in params["sheets"] and params["walls"][1][0] == "sheet"
    assert window.build_new("lowdim", **params)
    assert set(window.data.structure.symbols) == {"C", "W", "S"}


def test_a_status_message_is_not_written_over_the_structure_line(window):
    """Since the relax progress box was added to the status bar, a message (an
    example's description, a note) was drawn on top of the structure's line: two
    texts in one place. Found on the guide's own screenshot."""
    from PySide6.QtWidgets import QApplication

    window.close_all_tabs()
    window.show()
    window.open_example("co_pt")
    for _ in range(30):
        QApplication.processEvents()
    assert window.statusBar().currentMessage().startswith("CO on Pt(111)")
    assert not window.status_label.isVisible()
    window.statusBar().clearMessage()
    for _ in range(10):
        QApplication.processEvents()
    assert window.status_label.isVisible()  # and it comes back when the message goes
    window.close_all_tabs()


def test_a_helper_can_start_the_launcher_again(monkeypatch):
    """Every add-on install in the 11 Dec build ended with "code 250" and an empty
    report: the installer is a helper that starts pip as a helper of its own, and by
    then ``sys.argv[0]`` was the installer's own file (the launcher's
    ``sys.executable`` is empty on Linux), so it tried to execute a ``.py`` file."""
    import os
    import sys

    from lumacryst.core import child

    monkeypatch.setenv(child.LAUNCHER_ENV, "x")  # so that it is put back after the test
    monkeypatch.delenv(child.LAUNCHER_ENV)
    monkeypatch.setattr(sys, "executable", "/opt/app/bin/lumacryst")
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    code = child.dispatch(
        ["/opt/app/bin/lumacryst", child.CHILD_FLAG, "lumacryst.core.addon_install", "--help"]
    )
    assert code == 0
    assert os.environ[child.LAUNCHER_ENV] == "/opt/app/bin/lumacryst"

    # as it is inside the helper: no executable, argv[0] a module's file
    monkeypatch.setattr(sys, "executable", "")
    monkeypatch.setattr(sys, "argv", ["/opt/app/lumacryst/core/addon_install.py"])
    monkeypatch.setattr(child, "packaged", lambda: True)
    monkeypatch.delenv(child.COMMAND_ENV, raising=False)
    assert child.command("pip", "--version")[:3] == [
        "/opt/app/bin/lumacryst", child.CHILD_FLAG, "pip",
    ]  # fmt: skip


def test_an_add_on_never_replaces_what_the_app_ships(tmp_path):
    """The Materials Project client needs botocore, which asks for python-dateutil
    below 3; the app has a newer one. Pinning every app package made pip search
    thousands of versions; now only compiled packages are pinned, and a package the
    app ships is kept and reported, never fetched."""
    from lumacryst.core import addon_install, addons

    pins = {line.split("==")[0].lower() for line in addons.constraints().splitlines()}
    assert "numpy" in pins
    assert "ase" not in pins and "packaging" not in pins
    assert "ase" in {line.split("==")[0].lower() for line in addons.constraints(True).splitlines()}

    mine = addon_install.shipped(tmp_path / "addons")
    assert "numpy" in mine and "ase" in mine
    plan = {
        "install": [
            {"metadata": {"name": "botocore", "version": "1.44.23"}},
            {"metadata": {"name": "Python_Dateutil", "version": "2.9.0"}},
            {"metadata": {"name": "numpy", "version": mine["numpy"]}},
        ]
    }
    shipped = dict(mine, **{"python-dateutil": "4.0.0"})
    assert addon_install.needed(plan, shipped) == ["botocore==1.44.23"]
    notes = addon_install.kept(plan, shipped)
    assert len(notes) == 1 and "Python_Dateutil" in notes[0] and "4.0.0" in notes[0]

    # what is in the add-ons folder itself is not "the app's": it may be replaced
    (tmp_path / "addons" / "demo-1.0.dist-info").mkdir(parents=True)
    (tmp_path / "addons" / "demo-1.0.dist-info" / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: demo\nVersion: 1.0\n", encoding="utf-8"
    )
    import sys

    sys.path.append(str(tmp_path / "addons"))
    try:
        assert "demo" not in addon_install.shipped(tmp_path / "addons")
        assert "demo" in addon_install.shipped(tmp_path / "elsewhere")
    finally:
        sys.path.remove(str(tmp_path / "addons"))


def test_a_failed_install_says_why_in_the_report(tmp_path):
    """The Add-ons window shows the log file. A failure of the installer itself, or
    a helper that was killed, left the file empty and the odd exit code 250."""
    from lumacryst.core import addon_install

    log = tmp_path / "pip.log"
    limits = tmp_path / "limits.txt"
    limits.write_text("", encoding="utf-8")
    base = ["--target", str(tmp_path / "t"), "--constraint", str(limits), "--log", str(log)]

    def broken(command):
        raise PermissionError(13, "Permission denied", command[0])

    assert addon_install.main([*base, "demo"], run=broken) == 1
    text = log.read_text(encoding="utf-8")
    assert "the installer itself failed" in text and "Permission denied" in text

    log.unlink()
    assert addon_install.main([*base, "demo"], run=lambda command: -6) == 1
    text = log.read_text(encoding="utf-8")
    assert "code -6" in text and "nothing was installed" in text
    assert not (tmp_path / "t").exists()


def test_the_launcher_stands_in_for_python_while_pip_runs(monkeypatch, tmp_path, capsys):
    """MACE needs python-hostlist and CHGNet nvidia-ml-py3, both published only as
    source. pip prepares such a package by starting "python" with scripts of its
    own; a packaged app has none, so the launcher answers to those command lines,
    but only for processes started by the installer."""
    import os
    import sys

    from lumacryst.core import child

    for name in ("argv", "path", "executable"):
        value = getattr(sys, name)
        monkeypatch.setattr(sys, name, list(value) if isinstance(value, list) else value)
    monkeypatch.setattr(child, "own_program", lambda: "/opt/app/bin/lumacryst")
    monkeypatch.delenv("PYTHONPATH", raising=False)

    # an ordinary start is untouched, with or without the mark, outside a packaged app
    monkeypatch.delenv(child.AS_PYTHON_ENV, raising=False)
    assert child.dispatch(["lumacryst", "file.cif"]) is None
    monkeypatch.setenv(child.AS_PYTHON_ENV, "1")
    assert child.dispatch(["lumacryst", "file.cif"]) is None
    monkeypatch.delenv(child.AS_PYTHON_ENV)
    monkeypatch.setattr(child, "packaged", lambda: True)
    assert child.dispatch(["lumacryst", "file.cif"]) is None

    # inside pip's tree of processes
    monkeypatch.setenv(child.AS_PYTHON_ENV, "1")
    script = tmp_path / "hook.py"
    script.write_text(
        "import sys, helper\nprint('ran', sys.argv[1:], helper.WORD, sys.executable)\n"
        "sys.exit(3)\n",
        encoding="utf-8",
    )
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "helper.py").write_text("WORD = 'found'\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "lib"))
    assert child.dispatch(["lumacryst", "-u", "-W", "ignore", str(script), "a", "b"]) == 3
    assert "ran ['a', 'b'] found /opt/app/bin/lumacryst" in capsys.readouterr().out
    assert child.dispatch(["lumacryst", "-c", "import sys; print('code', sys.argv)", "x"]) == 0
    assert "code ['-c', 'x']" in capsys.readouterr().out
    assert child.dispatch(["lumacryst", "-m", "lumacryst.core.addon_install", "--help"]) == 0
    assert "--target" in capsys.readouterr().out
    # never a window: nothing to run, or a flag it does not know, is an error
    assert child.dispatch(["lumacryst"]) == 2
    assert child.dispatch(["lumacryst", "--safe-mode"]) == 2
    assert os.environ.get(child.AS_PYTHON_ENV) == "1"


def test_a_build_keeps_the_standard_library_and_a_locked_scripts_folder_is_no_failure(
    tmp_path, monkeypatch, capsys
):
    """Windows, the evening before 0.1.0. MACE: pip's build environment takes the
    interpreter's site folders off the path; on Windows the first is the installation
    folder, where the installed app keeps _socket.pyd, so setuptools could not be
    imported and python-hostlist was not prepared. Materials Project: every package
    was copied, then pip could not delete the old scripts folder ("Access is
    denied ... bin") and the add-on was reported as failed."""
    import json
    import sys
    from importlib import machinery

    from lumacryst.core import addon_install, child

    for name in ("argv", "path", "executable"):
        value = getattr(sys, name)
        monkeypatch.setattr(sys, name, list(value) if isinstance(value, list) else value)
    monkeypatch.setattr(child, "own_program", lambda: "/opt/app/bin/lumacryst")
    monkeypatch.setattr(child, "packaged", lambda: True)
    monkeypatch.setenv(child.AS_PYTHON_ENV, "1")
    monkeypatch.delitem(sys.modules, "sitecustomize", raising=False)

    home = tmp_path / "install"  # as on Windows: compiled modules in a "site" folder
    home.mkdir()
    (home / f"_fast{machinery.EXTENSION_SUFFIXES[0]}").write_bytes(b"")
    (home / "plainmod.py").write_text("WORD = 'std'\n", encoding="utf-8")
    other = tmp_path / "site-packages"  # an ordinary site folder: stays hidden
    other.mkdir()
    (other / "hidden.py").write_text("", encoding="utf-8")
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "sitecustomize.py").write_text(
        "import sys\n"
        f"sys.path[:] = [p for p in sys.path if p not in ({str(home)!r}, {str(other)!r})]\n",
        encoding="utf-8",
    )
    sys.path.extend([str(home), str(other)])
    monkeypatch.setenv("PYTHONPATH", str(overlay))
    script = tmp_path / "hook.py"
    script.write_text(
        "import sys, plainmod\n"
        "try:\n    import hidden\n    seen = 'seen'\nexcept ImportError:\n    seen = 'hidden'\n"
        "print('build', plainmod.WORD, seen, sys.path[-1] == sys.argv[1])\n",
        encoding="utf-8",
    )
    assert child.dispatch(["lumacryst", str(script), str(home)]) == 0
    assert "build std hidden True" in capsys.readouterr().out
    monkeypatch.delitem(sys.modules, "sitecustomize", raising=False)

    # the scripts folder is cleared before pip runs, or moved aside
    target = tmp_path / "addons"
    (target / "bin").mkdir(parents=True)
    (target / "bin" / "tool.exe").write_bytes(b"x")
    (target / "bin.old-1").mkdir()
    addon_install.clear_scripts(target)
    assert not (target / "bin").exists() and not (target / "bin.old-1").exists()
    (target / "bin").mkdir()
    real = addon_install.Path.rename
    monkeypatch.setattr("shutil.rmtree", lambda *a, **k: None)  # as when it is in use
    addon_install.clear_scripts(target)
    assert not (target / "bin").exists() and (target / "bin.old-1").is_dir()
    monkeypatch.undo()
    assert real is addon_install.Path.rename

    # pip failing after every package is in place is an installed add-on
    info = target / "mp_api-0.45.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: mp-api\nVersion: 0.45.0\n")
    assert addon_install.missing(["mp_api==0.45.0"], target) == []
    assert addon_install.missing(["mp-api==0.46.0", "boto3==1.0"], target) == [
        "mp-api==0.46.0", "boto3==1.0"]  # fmt: skip
    report = {"install": [{"metadata": {"name": "mp-api", "version": "0.45.0"}}]}
    log = tmp_path / "log.txt"

    def pip(code_of_fetch):
        def run(command):
            if "--dry-run" in command:
                at = command.index("--report") + 1
                addon_install.Path(command[at]).write_text(json.dumps(report), encoding="utf-8")
                return 0
            return code_of_fetch

        return run

    monkeypatch.setattr(addon_install, "shipped", lambda target: {})
    args = ["--target", str(target), "--constraint", str(tmp_path / "c.txt"),
            "--log", str(log), "mp-api"]  # fmt: skip
    assert addon_install.main(args, run=pip(2)) == 0
    assert "the add-on is installed" in log.read_text(encoding="utf-8")
    report["install"].append({"metadata": {"name": "boto3", "version": "1.0"}})
    assert addon_install.main(args, run=pip(2)) == 2
    assert "Missing: boto3==1.0" in log.read_text(encoding="utf-8")


def test_space_filling_atoms_touch_in_a_solid():
    """With van der Waals radii the atoms of a metal ran into each other (tungsten
    was drawn 2.6 A wide in a lattice with 1.37 A to the middle of a bond), and a
    grain boundary could not be read. In a solid, nearest neighbours just touch; a
    molecule keeps van der Waals radii."""
    import numpy as np
    from ase import Atoms
    from ase.build import molecule

    from lumacryst.core.data import Structure
    from lumacryst.visual.build import Style, atom_radii, is_solid, touching_scale

    style = Style(mode="space-filling")

    def radii(atoms):
        s = Structure.from_ase(atoms)
        return atom_radii(np.asarray(s.numbers), style, s)

    for atoms, apart in (
        (bulk("W", cubic=True), 3.165 * 3**0.5 / 2),
        (bulk("Cu"), 3.61 / 2**0.5),  # one atom in the cell: its neighbours are images
        (bulk("Si"), 5.43 * 3**0.5 / 4),
        (bulk("Fe", cubic=True) * (18, 18, 18), 2.87 * 3**0.5 / 2),  # sampled, not all
    ):
        assert radii(atoms) == pytest.approx(apart / 2, rel=0.01), atoms.get_chemical_formula()
    salt = radii(bulk("NaCl", "rocksalt", a=5.64))
    assert salt.sum() == pytest.approx(2.82, rel=0.01) and salt[0] > salt[1]  # Na, Cl

    # a slab is a solid; a molecule is not, and neither is a single atom in a box
    slab = bulk("Al", cubic=True) * (2, 2, 2)
    slab.pbc = (True, True, False)
    assert radii(slab)[0] == pytest.approx(4.05 / 2**0.5 / 2, rel=0.01)
    water = Structure.from_ase(molecule("H2O"))
    assert not is_solid(water)
    assert list(radii(molecule("H2O"))) == pytest.approx([1.52, 1.2, 1.2])
    # atoms far apart never grow beyond their van der Waals size
    gas = Atoms("Ar2", positions=[(0, 0, 0), (9, 0, 0)], cell=[30, 30, 30], pbc=True)
    assert list(radii(gas)) == pytest.approx([1.88, 1.88])
    assert touching_scale(Structure.from_ase(Atoms("Ar"))) is None
    # the other styles are as they were
    s = Structure.from_ase(bulk("W", cubic=True))
    balls = Style(mode="ball-and-stick")
    assert list(atom_radii(np.asarray(s.numbers), balls, s)) == list(
        atom_radii(np.asarray(s.numbers), balls)
    )


def test_a_structure_built_large_is_solid_too(window, tmp_path, monkeypatch):
    """The polycrystal builder's result was still seen through: only a structure
    *opened* large was switched to full-size atoms, not one that grew by an edit."""
    from lumacryst.gui import main_window as mw
    from lumacryst.pipeline.steps import Supercell

    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(mw, "SOLID_FROM_ATOMS", 400)
    window.close_all_tabs()
    window.set_style(mode="ball-and-stick")
    small = tmp_path / "small.vasp"
    write(small, bulk("Fe", cubic=True), format="vasp")
    window.open_file(small)
    assert window.style_.mode == "ball-and-stick"
    assert window.apply_step(Supercell((6, 6, 6)))  # 432 atoms
    assert window.style_.mode == "space-filling" and window._session.solid_from == "ball-and-stick"
    assert window.actions["view.style.space-filling"].isChecked()
    window.undo()  # small again: as the user likes it
    assert window.style_.mode == "ball-and-stick" and window._session.solid_from is None
    window.redo()
    assert window.style_.mode == "space-filling"
    # a style chosen for the large structure survives the next edit
    window.set_style(mode="ball-and-stick")
    assert window.apply_step(Supercell((1, 1, 2)))
    assert window.style_.mode == "ball-and-stick"
    window.close_all_tabs()
    window.set_style(mode="ball-and-stick")


def test_a_button_never_hands_its_click_to_an_optional_argument(window, tmp_path):
    """Through Selected Atoms raised "'bool' object is not iterable" when pressed:
    a button's ``clicked`` passes False, which went into ``indices=None``. The tests
    had called the method, never pressed the button. The same wiring made Set for
    Selection write 0 without asking and Select Top pick a single atom."""
    import ast
    import re
    from pathlib import Path

    import lumacryst.gui
    from lumacryst.gui.display_dialog import DisplayOptionsDialog

    found = []
    for path in sorted(Path(lumacryst.gui.__file__).parent.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        for cls in [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef)]:
            methods = {f.name: f for f in cls.body if isinstance(f, ast.FunctionDef)}
            text = ast.get_source_segment(source, cls)
            for hit in re.finditer(r"\.(clicked|triggered)\.connect\(self\.(\w+)\)", text):
                method = methods.get(hit.group(2))
                if method is None or len(method.args.args) < 2:
                    continue
                first = method.args.args[1]
                kind = ast.unparse(first.annotation) if first.annotation else ""
                if kind != "bool":  # a method that takes the click as a bool means to
                    found.append(f"{path.name}: {cls.name}.{method.name}({first.arg})")
    assert not found, found

    window.close_all_tabs()
    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", cubic=True) * (2, 2, 2), format="vasp")
    window.open_file(path)
    z = window.data.structure.positions[:, 2]
    window.set_selection([int(i) for i in np.flatnonzero(np.abs(z - z.min()) < 0.1)])
    dialog = DisplayOptionsDialog(window)
    dialog.through.click()  # the button itself
    assert (dialog.h.value(), dialog.k.value(), abs(dialog.l.value())) == (0, 0, 1)
    dialog.reject()
    window.close_all_tabs()


def test_bicrystal_is_a_tool_of_its_own(window, tmp_path):
    """Build -> Bicrystal: the dialog says what will be built, and OK adds one step
    that can be undone and written out as Python."""
    from lumacryst.gui.structure_dialogs import BicrystalDialog
    from lumacryst.pipeline.steps import BuildBicrystal

    window.close_all_tabs()
    assert not window.actions["build.bicrystal"].isEnabled()  # needs a crystal
    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", cubic=True), format="vasp")
    window.open_file(path)
    assert window.actions["build.bicrystal"].isEnabled()
    dialog = BicrystalDialog(window)
    for box, value in zip(dialog.sides, (50.0, 24.0, 16.0), strict=True):
        box.setValue(value)
    dialog.angle.setValue(25.0)
    assert dialog.ok.isEnabled() and "tilt boundary" in dialog.note.text()
    assert "14.44" in dialog.note.text()  # 16 fitted to four cells of 3.61
    dialog.axis.setCurrentIndex(0)  # x, the normal: a twist boundary
    assert "twist boundary" in dialog.note.text()
    dialog.axis.setCurrentIndex(2)
    for box in dialog.sides:
        box.setValue(600.0)
    assert not dialog.ok.isEnabled() and "smaller box" in dialog.note.text()
    for box, value in zip(dialog.sides, (50.0, 24.0, 16.0), strict=True):
        box.setValue(value)
    step = dialog.step()
    assert step == BuildBicrystal((50.0, 24.0, 16.0), "x", "z", 25.0, True, True, 0.0)
    dialog.reject()
    assert window.apply_step(step)
    structure = window.data.structure
    assert 1400 < len(structure) < 1500 and "grain" in structure.to_ase().arrays
    assert "Tilt bicrystal" in window.data.metadata["bicrystal"]
    assert step.describe() == "Tilt bicrystal: 25° about z"
    assert "bicrystal(atoms, box=(50.0, 24.0, 16.0)" in "\n".join(step.python())
    window.undo()
    assert len(window.data.structure) == 4
    window.close_all_tabs()


def test_the_grain_boundary_tools_work_together(window, tmp_path):
    """Asked for before 0.1.0: the axis as [u v w], a rigid shift with a grid of
    shifted cells to run, the boundary energy from their energies, and a cell edited
    by its lengths and angles."""
    from lumacryst.gui.structure_dialogs import BicrystalDialog, CellDialog
    from lumacryst.pipeline.steps import SetCell

    window.close_all_tabs()
    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", cubic=True, a=3.61), format="vasp")
    window.open_file(path)

    dialog = BicrystalDialog(window)
    for box, value in zip(dialog.sides, (50.0, 24.0, 16.0), strict=True):
        box.setValue(value)
    dialog.direction.setText("[1 1 0]")
    assert dialog.ok.isEnabled() and "[1 1 0] lies along z, [0 0 1] along x" in dialog.note.text()
    dialog.reference.setText("1 1 1")
    assert not dialog.ok.isEnabled() and "perpendicular" in dialog.note.text()
    dialog.reference.setText("one")
    assert not dialog.ok.isEnabled() and "three whole numbers" in dialog.note.text()
    dialog.reference.setText("")
    dialog.shift[1].setValue(0.4)
    step = dialog.step()
    assert step.direction == (1, 1, 0) and step.reference is None and step.shift == (0.0, 0.4, 0.0)
    assert step.describe() == "Tilt bicrystal: 20° about [1 1 0]"
    dialog.grid[0].setValue(2)
    dialog.grid[1].setValue(2)
    paths = dialog.save_grid(str(tmp_path / "scan"))
    assert len(paths) == 4 and (tmp_path / "scan" / "shifts.csv").exists()
    assert "4 structures written" in dialog.note.text()
    dialog.reject()
    assert window.apply_step(step)
    assert "[1 1 0] along z" in window.data.metadata["bicrystal"]

    energy = window.show_boundary_energy()
    cell = np.asarray(window.data.structure.cell, float)
    assert energy.across.currentText() == "a"  # the long side: the boundary is across it
    assert energy.area.value() == pytest.approx(cell[1, 1] * cell[2, 2], rel=1e-6)
    energy.across.setCurrentIndex(2)
    assert energy.area.value() == pytest.approx(cell[0, 0] * cell[1, 1], rel=1e-6)
    energy.across.setCurrentIndex(0)
    energy.text.setPlainText("as built  1500  -5240.0\nshifted  1500  -5242.0\n")
    energy.bulk.setText("-3.5")
    energy.run.click()  # the button itself
    area = energy.area.value()
    assert energy.result.gamma == pytest.approx([10.0 / (2 * area), 8.0 / (2 * area)])
    assert "Lowest: shifted" in energy.summary.toPlainText()
    energy.close()
    window.undo()

    cell_dialog = CellDialog(window)
    assert [w.value() for w in cell_dialog.lengths] == pytest.approx([3.61] * 3)
    assert "+0.00 %" in cell_dialog.note.text()
    cell_dialog.lengths[0].setValue(3.70)
    cell_dialog.angles[2].setValue(80.0)
    assert "strained" in cell_dialog.note.text()
    before = window.data.structure.to_ase()
    assert window.apply_step(cell_dialog.step())
    after = window.data.structure.to_ase()
    assert after.cell.cellpar() == pytest.approx([3.7, 3.61, 3.61, 90, 90, 80])
    assert np.allclose(after.get_scaled_positions(), before.get_scaled_positions())
    window.undo()
    cell_dialog.scale.setChecked(False)
    assert "stay where they are" in cell_dialog.note.text()
    assert window.apply_step(cell_dialog.step())
    assert np.allclose(window.data.structure.positions, before.positions)
    window.undo()
    cell_dialog.angles[0].setValue(170.0)
    cell_dialog.angles[1].setValue(170.0)
    assert not cell_dialog.ok.isEnabled() and "no cell has" in cell_dialog.note.text()
    cell_dialog.reject()

    # the cell keeps its orientation in space, whatever it was
    turned = bulk("Cu", cubic=True, a=3.61)
    turned.rotate(33.0, (1, 2, 3), rotate_cell=True)
    new = SetCell((4.0, 3.61, 3.61), (90.0, 90.0, 90.0)).new_cell(turned.cell)
    assert np.allclose(new[0] / 4.0, turned.cell[0] / 3.61) and np.allclose(
        new[1:], turned.cell[1:]
    )
    window.close_all_tabs()


def _wait_until(done, seconds=90.0):
    import time

    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    return done()


def test_the_search_runs_in_the_background_of_its_tab(window, tmp_path):
    pytest.importorskip("icet")
    from lumacryst.gui.alloy_dialogs import SqsDialog, SqsResultsWindow
    from lumacryst.gui.dialogs import exec_modal

    window.close_all_tabs()
    path = tmp_path / "ni.vasp"
    write(path, bulk("Ni", cubic=True, a=3.56), format="vasp")
    window.open_file(path)

    dialog = SqsDialog(window.data.structure, window)
    assert not dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()  # one element
    dialog.composition.setText("Co Cr Fe Ni")
    assert "Co 8 (25.0 %)" in dialog.preview.text() and "32 atoms" in dialog.preview.text()
    dialog.composition.setText("Co 1 Cr 1 Fe 1")
    assert "rounded to whole atoms" in dialog.preview.text()
    dialog.engine.setCurrentIndex(1)  # ATAT, which this machine does not have
    dialog.atat.setText(str(tmp_path))
    assert "not found" in dialog.preview.text() and not dialog.steps.isEnabled()
    dialog.engine.setCurrentIndex(0)
    dialog.composition.setText("Co Cr Fe Ni")
    dialog.pair_cutoff.setValue(5.0)
    dialog.triplet_cutoff.setValue(0.0)
    dialog.steps.setValue(400)
    settings = dialog.settings()
    assert settings["engine"] == "icet" and settings["cutoffs"] == [5.0] and settings["count"] == 3
    dialog.close()
    dialog.deleteLater()
    # a dialog that keeps something in ``result`` no longer breaks the blocking call
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QDialog

    probe = QDialog(window)
    probe.result = "anything"
    QTimer.singleShot(0, probe.accept)
    assert exec_modal(probe) is True
    probe.deleteLater()  # left alive, it crashed the test process when it exited

    job = window.start_sqs(**settings)
    assert job is not None and window.start_sqs(**settings) is None  # one search per tab
    assert window.job_box.isVisibleTo(window) and window.job_label.text().startswith("SQS:")
    assert not window._busy()  # the tab is not locked: a search edits nothing
    assert _wait_until(lambda: window._session not in window._sqs_jobs)
    found = window._sqs_results[window._session]
    assert len(found) == 3 and found[0].atoms.get_chemical_formula() == "Co8Cr8Fe8Ni8"
    results = window.sqs_window
    assert isinstance(results, SqsResultsWindow) and results.table.rowCount() == 3
    assert results.last_image is not None and "32 atoms" in results.details.text()
    assert window.job_sqs.isVisibleTo(window) and not window.job_stop.isVisibleTo(window)
    tabs = window.doc_tabs.count()
    results.table.selectRow(1)
    assert results.open_selected() and window.doc_tabs.count() == tabs + 1
    assert len(window.data.structure) == 32 and "SQS 2" in window._session.title
    results.close()
    job.wait(5000)
    assert not job.folder.exists()  # the helper's files are cleaned up

    # Stop ends it at once and leaves nothing half made
    window.doc_tabs.setCurrentIndex(0)
    slow = window.start_sqs(**{**settings, "steps": 400_000, "repeat": [3, 3, 3]})
    assert slow is not None
    assert _wait_until(lambda: slow.isRunning() and (slow.folder / "request.json").exists())
    window.job_stop.click()
    assert _wait_until(lambda: window._session not in window._sqs_jobs, 30.0)
    slow.wait(5000)
    window.close_all_tabs()


def test_the_add_ons_window_removes_the_selected_one(window, tmp_path, monkeypatch):
    from lumacryst.core import addons
    from lumacryst.gui.addons_dialog import AddonsDialog

    folder = tmp_path / "addons" / "py"
    (folder / "rdkit").mkdir(parents=True)
    (folder / "rdkit" / "__init__.py").write_text("")
    info = folder / "rdkit-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: rdkit\nVersion: 1.0\n")
    (info / "RECORD").write_text("rdkit/__init__.py,,\nrdkit-1.0.dist-info/METADATA,,\n")
    monkeypatch.setattr(addons, "folder", lambda: folder)
    dialog = AddonsDialog(window)
    keys = [a.key for a in dialog.addons]
    dialog.table.selectRow(keys.index("phonopy"))
    assert not dialog.remove_one_button.isEnabled()  # part of LumaCryst, not an add-on here
    dialog.table.selectRow(keys.index("rdkit"))
    assert dialog.remove_one_button.isEnabled()
    dialog.remove_selected(ask=False)
    assert "RDKit is removed (1 packages)" in dialog.status.text()
    assert not (folder / "rdkit").exists() and not dialog.remove_one_button.isEnabled()
    dialog.close()


def test_a_plane_goes_through_the_corners_that_were_clicked(window, tmp_path):
    """Asked by the owner with a picture from VESTA: a plane through the centre of
    the cell and two of its corners. The corners are one atom, drawn eight times; the
    selection knew the atom and not which corner, so the plane collapsed onto a face.
    A click now remembers the image clicked, and only that image is highlighted."""
    from lumacryst.analysis.slices import plane_through
    from lumacryst.gui.display_dialog import DisplayOptionsDialog
    from lumacryst.visual.build import build_scene

    window.close_all_tabs()
    path = tmp_path / "bcc.vasp"
    write(path, bulk("Fe", cubic=True, a=2.87), format="vasp")  # corner atom 0, centre atom 1
    window.open_file(path)
    window.set_style(boundary=True, repeat=(1, 1, 1))
    a = 2.87
    corner, opposite, centre = np.zeros(3), np.array([a, a, 0.0]), np.array([a, a, a]) / 2

    window._click_select(0, corner, extend=False)
    assert window.selection == {0} and len(window._picked[0]) == 1
    window._click_select(0, opposite, extend=True)  # the same atom, another corner
    assert window.selection == {0} and len(window._picked[0]) == 2
    window._click_select(1, centre, extend=True)
    points = window.picked_points()
    assert [i for i, _ in points] == [0, 0, 1]

    # only the two clicked corners carry the highlight, not all eight
    scene = build_scene(window.data, window.style_, window.selection, picked=window._picked)
    plain = build_scene(window.data, window.style_)
    batch, bare = scene.spheres[0], plain.spheres[0]
    corners = np.flatnonzero(batch.ids == 0)
    lit = [k for k in corners if not np.allclose(batch.colors[k], bare.colors[k])]
    assert len(corners) == 8 and len(lit) == 2
    where = sorted(tuple(round(float(v), 2) for v in batch.centers[k]) for k in lit)
    assert where == [(0.0, 0.0, 0.0), (a, a, 0.0)]
    everywhere = build_scene(window.data, window.style_, window.selection)
    assert not any(np.allclose(everywhere.spheres[0].colors[k], bare.colors[k]) for k in corners)

    found = plane_through(window.data.structure, [0, 0, 1], points=[p for _, p in points])
    assert found.plane.hkl == (1, -1, 0) and found.level == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="three or more"):
        plane_through(window.data.structure, [0, 0], points=[corner, opposite])
    dialog = DisplayOptionsDialog(window)
    dialog.through.click()
    assert (dialog.h.value(), dialog.k.value(), dialog.l.value()) == (1, -1, 0)
    assert dialog.distance.value() == pytest.approx(0.0, abs=1e-6)
    dialog.reject()

    # the same image clicked again goes out; the last one deselects the atom
    window._click_select(0, opposite, extend=True)
    assert window.selection == {0, 1} and len(window._picked[0]) == 1
    window._click_select(0, corner, extend=True)
    assert window.selection == {1} and 0 not in window._picked
    # a box, an expression or Select All choose whole atoms: every image is lit again
    window.select_all()
    assert window._picked == {}
    # and a real click in the view records where it landed
    window.set_selection([])
    window.set_style(mode="space-filling")
    from PySide6.QtWidgets import QApplication

    window.canvas.force_draw()
    QApplication.processEvents()
    spot = np.append(window.data.structure.positions[1], 1.0)  # the centre atom
    ndc = window.camera.camera_matrix @ spot
    ndc = ndc[:3] / ndc[3]
    width, height = window.canvas.get_logical_size()
    window.click((ndc[0] + 1) / 2 * width, (1 - ndc[1]) / 2 * height)
    assert len(window.selection) == 1
    (atom,) = window.selection
    assert len(window._picked[atom]) == 1 and window._picked[atom][0].shape == (3,)
    window.close_all_tabs()


def test_phonons_run_in_the_background_and_never_stop_for_a_path(window, tmp_path, monkeypatch):
    """From the owner's test: the window froze while a 2x2x2 supercell was computed
    with MACE; three button labels were cut off; there was no way to clear the plots
    or to export the modes; and an fcc tungsten cell stopped with pymatgen's "Failed
    to find rotation boundaries", which is only about where the bands are drawn."""
    pytest.importorskip("phonopy")
    from lumacryst.analysis import kpath
    from lumacryst.analysis import phonons as ph
    from lumacryst.gui.phonon_window import PhononWindow

    # no standard path at all: the cell's own is used, and the calculation goes on
    real = kpath.standard_kpath

    def refuses(structure, convention="setyawan_curtarolo"):
        raise RuntimeError("Failed to find rotation boundaries.")

    monkeypatch.setattr(kpath, "standard_kpath", refuses)
    from lumacryst.core.data import Structure

    crystal = Structure.from_ase(bulk("Cu", cubic=True))
    setup = ph.setup(crystal, (2, 2, 2), 0.01)
    assert setup.kpath.convention == "cell" and setup.n_displacements >= 1
    result = ph.compute(setup, ph.forces_from_calculator(setup, "emt", crystal))
    assert [label for _, label in result.labels][:3] == ["Γ", "X", "M"]
    assert np.isfinite(result.frequencies).all()
    monkeypatch.setattr(kpath, "standard_kpath", real)

    window.close_all_tabs()
    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", cubic=True), format="vasp")
    window.open_file(path)
    phonons = PhononWindow(window)
    phonons.set_data(window.data)
    phonons.show()
    # the four buttons are one under the other and wide enough for their labels
    for button in (phonons.run_button, phonons.reset_button):
        needed = button.fontMetrics().horizontalAdvance(button.text())
        assert button.width() >= needed + 8, button.text()
    for box in phonons.cells:
        box.setValue(2)
    phonons.calculator.setCurrentIndex(phonons.calculator.findData("emt"))
    job = phonons.start()
    assert job is not None and phonons.start() is None  # one at a time
    assert not phonons.run_button.isEnabled() and phonons.stop_button.isVisibleTo(phonons)
    assert window.job_label.text().startswith("Phonons:")  # and in the main status bar
    assert not window._busy()
    assert _wait_until(lambda: phonons.job is None)
    job.wait(5000)
    assert phonons.result is not None and phonons.modes.count() == 3
    assert phonons.run_button.isEnabled() and not phonons.progress.isVisibleTo(phonons)
    assert _wait_until(lambda: window._session not in window._sqs_jobs, 5.0)

    paths = phonons.export_modes(str(tmp_path / "modes"))
    names = sorted(p.name for p in paths)
    assert names == ["mode-001.extxyz", "mode-002.extxyz", "mode-003.extxyz", "modes.csv"]
    rows = (tmp_path / "modes" / "modes.csv").read_text().splitlines()
    assert rows[0].startswith("mode,frequency_THz") and len(rows) == 1 + 3 * 1
    assert "3 modes written" in phonons.summary.text()

    phonons.reset_button.click()
    assert phonons.result is None and phonons.modes.count() == 0
    assert not phonons.bands_figure.axes and phonons.summary.text() == ""
    assert phonons.export_modes(str(tmp_path / "none")) is None  # nothing to export

    # Stop ends it between two cells and leaves no result
    for box in phonons.cells:
        box.setValue(3)
    slow = phonons.start()
    phonons.stop_button.click()
    assert _wait_until(lambda: phonons.job is None, 60.0)
    slow.wait(5000)
    assert phonons.result is None and "Stopped" in phonons.summary.text()
    phonons.close()
    phonons.deleteLater()
    window.close_all_tabs()


def test_final_corrections_of_14_december(window, tmp_path, monkeypatch):
    """The owner's last list before 0.1.0."""
    import logging
    import sys

    from lumacryst.builders.lowdim import SHEET_ELEMENTS, wire_elements
    from lumacryst.core import child
    from lumacryst.gui import theme
    from lumacryst.gui.builder_dialogs import LowDimensionalDialog
    from lumacryst.gui.periodic_table import PeriodicTableDialog
    from lumacryst.io import databases
    from lumacryst.visual.build import BACKGROUNDS, Style, build_scene, first_style
    from lumacryst.visual.decorations import LatticePlane, plane_polygon

    # a plane through four corners of a primitive bcc cell is a four-sided figure: the
    # corner (1 1 1) used to be left out and a triangle was drawn
    cell = bulk("Fe").cell.array
    assert len(plane_polygon(cell, LatticePlane((1, -1, 0), 0.0))) == 4
    assert len(plane_polygon(cell, LatticePlane((1, 1, 1), 3.0))) == 0  # only touches a corner
    assert len(plane_polygon(np.eye(3) * 3, LatticePlane((1, 1, 1), 1.0))) == 3
    assert len(plane_polygon(np.eye(3) * 3, LatticePlane((1, 1, 0), 1.0))) == 4

    # hiding atoms can be undone and redone, and takes its turn with real edits
    window.close_all_tabs()
    path = tmp_path / "cu.vasp"
    write(path, bulk("Cu", cubic=True) * (2, 1, 1), format="vasp")
    window.open_file(path)
    undo, redo = window.actions["edit.undo"], window.actions["edit.redo"]
    assert not undo.isEnabled()
    window.set_selection([0, 1])
    window.hide_selected()
    assert window.hidden == {0, 1} and undo.isEnabled()
    window.set_selection([2])
    window.hide_selected()
    undo.trigger()
    assert window.hidden == {0, 1}
    undo.trigger()
    assert window.hidden == set() and not undo.isEnabled() and redo.isEnabled()
    redo.trigger()
    assert window.hidden == {0, 1}
    window.show_all()
    assert window.hidden == set()
    undo.trigger()
    assert window.hidden == {0, 1}
    window.set_selection([5])
    window.delete_selected()  # a real edit after the hiding
    n = len(window.data.structure)
    undo.trigger()  # first the edit...
    assert len(window.data.structure) == n + 1
    undo.trigger()  # ...then the hiding before it
    assert window.hidden == set()
    window.close_all_tabs()

    # the reference no longer lists a shortcut for a second window
    from importlib import resources

    shortcuts = (resources.files("lumacryst.help") / "reference" / "shortcuts.md").read_text(
        encoding="utf-8"
    )
    assert "Ctrl+Shift+N" not in shortcuts

    # a first start is dark, window and canvas; scripts keep the white canvas
    assert theme.DEFAULT == "dark" and theme.mode() in theme.MODES
    assert first_style().background == BACKGROUNDS["dark"] and Style().background_mode == "white"

    # a windowed program on Windows has no stdout or stderr; pymatgen's OPTIMADE
    # client draws a progress bar on stderr, failed, and reported nothing found
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(sys, "stdout", None)
    child.ensure_streams()
    sys.stderr.write("x")
    sys.stdout.write("x")
    monkeypatch.undo()

    class Silent:  # every provider fails the way pymatgen reports it: in its log only
        def __init__(self, providers, timeout=0):
            self.providers = providers

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_structures_with_filter(self, text):
            for name in self.providers:
                try:
                    raise AttributeError("'NoneType' object has no attribute 'write'")
                except AttributeError:
                    logging.getLogger("pymatgen.ext.optimade").exception(
                        f"Could not retrieve required information from provider {name} and url=x"
                    )
            return {}

    import pymatgen.ext.optimade as optimade

    monkeypatch.setattr(optimade, "OptimadeRester", Silent)
    with pytest.raises(databases.DatabaseError, match=r"mp: AttributeError.*write"):
        databases.search_optimade("Si", providers=("mp", "cod"))
    monkeypatch.undo()

    # the periodic table in the wire and ribbon dialogs
    wires = wire_elements()
    assert wires["Fe"] == ("bcc", 2.87) and wires["Si"][0] == "diamond" and "N" not in wires
    dialog = LowDimensionalDialog(window, "wire")
    assert set(dialog.table_buttons) == {"sheet", "wire"}
    assert dialog.choose_element("wire", "W") == "W"
    assert dialog.wire_symbol.text() == "W" and dialog.structure.currentData() == "bcc"
    assert dialog.a.value() == pytest.approx(wires["W"][1])
    assert dialog.params()["bulk_name"] == "W"
    assert dialog.choose_element("wire", "N") is None and dialog.wire_symbol.text() == "W"
    assert dialog.choose_element("sheet", "Si") == "Si"
    assert dialog.symbol.text() == dialog.ribbon_symbol.text() == "Si"
    assert dialog.choose_element("sheet", "Fe") is None
    table = PeriodicTableDialog(dialog, allowed=set(SHEET_ELEMENTS))
    assert table.table.buttons["C"].isEnabled() and not table.table.buttons["Fe"].isEnabled()
    assert table.choose("Fe") is False and table.symbol is None
    table.deleteLater()
    dialog.reject()
    dialog.deleteLater()

    # atoms of a solid touch, and it is lit evenly instead of glossily
    iron = bulk("Fe", cubic=True, a=2.87) * (3, 3, 3)
    from lumacryst.core.data import DataCollection, Structure

    def _collection(atoms):
        return DataCollection(structure=Structure.from_ase(atoms))

    solid = build_scene(_collection(iron), Style(mode="space-filling"))
    assert float(solid.spheres[0].radii[0]) == pytest.approx(2.87 * 3**0.5 / 4, rel=0.01)
    sticks = build_scene(_collection(iron), Style())
    assert solid.shading.specular < sticks.shading.specular
    assert solid.shading.frontal > sticks.shading.frontal  # lit from beside the camera


def test_radiation_damage_tools_in_the_window(window, tmp_path):
    """R37-R40, asked for by the owner on 13 December: a recoil atom from the ribbon,
    Frenkel pairs through a run with the clusters of the last frame, and the dpa
    estimate."""
    from ase.io import write as write_frames

    from lumacryst.analysis import radiation as rad
    from lumacryst.gui.radiation_windows import CascadeWindow, RecoilDialog

    window.close_all_tabs()
    perfect = bulk("Fe", cubic=True, a=2.87) * (4, 4, 4)
    crystal = tmp_path / "fe.vasp"
    write(crystal, perfect, format="vasp")
    window.open_file(crystal)
    assert window.actions["dyn.recoil"].isEnabled() and window.actions["dyn.cascade"].isEnabled()

    # the dialog starts on the atom nearest the middle, or on the selected one
    dialog = RecoilDialog(window.data.structure, window)
    middle = perfect.cell.array.sum(axis=0) / 2
    nearest = int(np.argmin(np.linalg.norm(perfect.positions - middle, axis=1)))
    assert dialog.params()["atom"] == nearest and dialog.params()["energy"] == 1000.0
    dialog.unit.setCurrentIndex(dialog.unit.findText("eV"))
    dialog.energy.setValue(300.0)
    assert dialog.params()["energy"] == 300.0 and "300 eV" in dialog.preview.text()
    dialog.random_direction(seed=1)
    direction = np.array(dialog.params()["direction"])
    assert dialog.params()["crystal"] is False and np.linalg.norm(direction) == pytest.approx(
        1.0, abs=1e-3
    )
    dialog.energy.setValue(0.0)
    assert not dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()
    dialog.reject()
    dialog.deleteLater()
    chosen = RecoilDialog(window.data.structure, window, atom=7)
    assert chosen.params()["atom"] == 7
    params = chosen.params()
    chosen.reject()
    chosen.deleteLater()

    from lumacryst.pipeline.steps import SetRecoil

    window.apply_step(SetRecoil(**params))
    atoms = window.data.structure.to_ase()
    v = atoms.get_velocities()[7]
    assert 0.5 * atoms.get_masses()[7] * float(v @ v) == pytest.approx(1000.0)
    assert "Recoil of 1 keV on atom 8" in window.document.undo_label
    window.undo()
    assert window.data.structure.to_ase().get_velocities() is None or not np.any(
        window.data.structure.to_ase().get_velocities()
    )

    # a run: nothing, one pair, two pairs, one pair
    def damaged(atoms, donor, host):
        out = atoms.copy()
        p = out.get_positions()
        p[donor] = p[host] - (0.5, 0, 0)
        p[host] = p[host] + (0.5, 0, 0)
        out.set_positions(p)
        return out

    one = damaged(perfect, 10, 100)
    two = damaged(one, 12, 102)
    run = tmp_path / "cascade.extxyz"
    write_frames(run, [perfect, one, two, one])
    window.open_file(run)
    cascade = window.show_cascade()
    assert isinstance(cascade, CascadeWindow) and cascade.last.value() == 4
    assert cascade.reference.currentData() == "frame"
    assert 2.87 < cascade.cutoff.value() < 2.87 * 1.42
    cascade.dt.setValue(100.0)
    cascade.run_button.click()
    assert cascade.series.vacancies.tolist() == [0, 1, 2, 1]
    assert "peak: 2 Frenkel pairs (frame 3, 0.2 ps)" in cascade.summary.text()
    assert "surviving at the end: 1" in cascade.summary.text()
    assert cascade.clusters.vacancy_sizes.tolist() == [1]
    assert len(cascade.figure.axes) == 2 and cascade.run_button.isEnabled()
    cascade.log_time.setChecked(True)
    out = cascade.export_data(tmp_path / "fp.csv")
    assert out.read_text().splitlines()[0] == "frame,time_ps,vacancies,interstitials"
    assert (tmp_path / "fp_clusters.csv").is_file()
    assert cascade.export_figure(tmp_path / "fp.png").stat().st_size > 2000

    window.set_frame(2)
    cascade.select_button.click()
    assert window.selection == {10, 12, 100, 102}

    # the perfect crystal from a file as the reference; a wrong name is said, not raised
    cascade.reference.setCurrentIndex(cascade.reference.findData("file"))
    cascade.path.setText(str(tmp_path / "nothing.vasp"))
    cascade.run_button.click()
    assert "there is no file" in cascade.summary.text()
    cascade.path.setText(str(crystal))
    cascade.first.setValue(2)
    cascade.run_button.click()
    assert cascade.series.vacancies.tolist() == [1, 2, 1] and cascade.series.frames[0] == 1

    # displacements per atom
    cascade.tabs.setCurrentIndex(1)
    cascade.element.setText("fe")
    cascade.element.editingFinished.emit()
    assert cascade.threshold.value() == rad.ARC_DPA["Fe"][0] and cascade.use_arc.isChecked()
    cascade.dpa_energy.setValue(13.7)
    assert cascade.report.nrt == pytest.approx(100.0, rel=0.005)
    assert "arc-dpa: 33." in cascade.dpa_summary.text()
    cascade.is_damage.setChecked(True)
    assert cascade.report.damage == 13700.0
    cascade.element.setText("Si")
    cascade.element.editingFinished.emit()
    assert not cascade.use_arc.isChecked() and "no constants" in cascade.dpa_summary.text()
    cascade.element.setText("Qq")
    cascade.element.editingFinished.emit()
    assert "not an element" in cascade.dpa_summary.text() and cascade.report is None
    cascade.close()
    window.close_all_tabs()


def test_the_start_does_not_wait_for_libraries_it_does_not_need():
    """R43: the owner wants the window as soon as OVITO's or VESTA's. Importing the
    main window used to load pymatgen (for one colour table), SciPy's sparse matrices
    (for bond detection) and ASE's whole table of file formats (for two dialog
    filters): none is needed before a structure is open or a dialog shown."""
    import os
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import lumacryst.gui.main_window\n"
        "late = [m for m in ('pymatgen', 'scipy.sparse', 'ase.io.formats', 'ase.neighborlist',"
        " 'matplotlib', 'spglib', 'phonopy', 'torch') if m in sys.modules]\n"
        "print('loaded:', late)\n"
        "from lumacryst.io import readers, writers\n"
        "from lumacryst.visual.elements import COLOR_SCHEMES\n"
        "assert sorted(COLOR_SCHEMES) == ['cpk', 'jmol', 'vesta']\n"
        "assert 'pymatgen' not in sys.modules\n"
        "assert COLOR_SCHEMES['vesta'].shape[1] == 3 and len(COLOR_SCHEMES.items()) == 3\n"
        "assert 'POSCAR' in readers.FILE_FILTER and readers.FILE_FILTER == readers.file_filter()\n"
        "assert writers.SAVE_FILTER == writers.save_filter() and '*.cif' in writers.SAVE_FILTER\n"
        "print('filters ok')\n"
    )
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         timeout=120)  # fmt: skip
    assert out.returncode == 0, out.stderr[-800:]
    assert "loaded: []" in out.stdout and "filters ok" in out.stdout


def test_an_icon_is_drawn_in_every_state_from_three_readings_of_its_file(window):
    from PySide6.QtGui import QIcon

    from lumacryst.gui import iconset

    iconset._icon.cache_clear()
    made = []
    real = iconset._renderer

    def counted(svg, colour):
        made.append(colour)
        return real(svg, colour)

    iconset._renderer = counted
    try:
        icon = iconset.icon("box")
    finally:
        iconset._renderer = real
    assert len(made) == 3  # normal, active, disabled: it was twenty
    sizes = {s.width() for s in icon.availableSizes()}
    assert sizes == set(iconset.SIZES)
    normal = icon.pixmap(24, QIcon.Mode.Normal, QIcon.State.Off).toImage()
    active = icon.pixmap(24, QIcon.Mode.Normal, QIcon.State.On).toImage()
    grey = icon.pixmap(24, QIcon.Mode.Disabled, QIcon.State.Off).toImage()
    grey_on = icon.pixmap(24, QIcon.Mode.Disabled, QIcon.State.On).toImage()
    assert normal != active and normal != grey and grey == grey_on
    assert not normal.isNull() and iconset.icon(None).isNull()


def test_small_items_of_0_1_1(window, tmp_path):
    """R29 set a distance or angle, R30 vibrations in the background, R34 a wire or
    ribbon from the open structure, R35 a rectangular cell for a hexagonal surface."""
    from ase.build import fcc111, molecule, mx2
    from ase.neighborlist import natural_cutoffs, neighbor_list

    from lumacryst.builders import geometry, lowdim
    from lumacryst.builders.orient import rectangular_surface_cell
    from lumacryst.gui.builder_dialogs import LowDimensionalDialog
    from lumacryst.gui.calculate_dialogs import VibrationsDialog
    from lumacryst.gui.edit_dialogs import GeometryDialog
    from lumacryst.pipeline.steps import CutRibbon, CutWire, SetGeometry

    # ---------------------------------------------------------------- R29
    ethanol = molecule("CH3CH2OH")
    i, j = neighbor_list("ij", ethanol, natural_cutoffs(ethanol, mult=1.1))
    bonds = np.c_[i, j][i < j]
    assert geometry.measure(ethanol, (0, 1)) == ("distance", pytest.approx(1.5119, abs=1e-3))
    longer = geometry.set_geometry(ethanol, (0, 1), 1.80, "fragment", bonds)
    assert longer.get_distance(0, 1) == pytest.approx(1.80)
    assert longer.get_distance(1, 2) == pytest.approx(ethanol.get_distance(1, 2))  # O came along
    assert np.allclose(longer.positions[[0, 6, 7, 8]], ethanol.positions[[0, 6, 7, 8]])
    alone = geometry.set_geometry(ethanol, (0, 1), 1.80, "atom", bonds)
    assert alone.get_distance(1, 2) != pytest.approx(ethanol.get_distance(1, 2))
    bent = geometry.set_geometry(ethanol, (0, 1, 2), 100.0, "fragment", bonds)
    assert bent.get_angle(0, 1, 2) == pytest.approx(100.0)
    assert bent.get_distance(2, 3) == pytest.approx(ethanol.get_distance(2, 3))  # H with its O
    turned = geometry.set_geometry(ethanol, (3, 2, 1, 0), 60.0, "fragment", bonds)
    assert turned.get_dihedral(3, 2, 1, 0) == pytest.approx(60.0)
    assert turned.get_distance(0, 6) == pytest.approx(ethanol.get_distance(0, 6))
    benzene = molecule("C6H6")
    ring = np.c_[neighbor_list("ij", benzene, natural_cutoffs(benzene, mult=1.1))]
    with pytest.raises(geometry.GeometryError, match="ring"):
        geometry.set_geometry(benzene, (0, 1), 1.6, "fragment", ring)
    assert geometry.set_geometry(benzene, (0, 1), 1.6, "atom", ring).get_distance(0, 1) == (
        pytest.approx(1.6)
    )
    with pytest.raises(geometry.GeometryError, match="two atoms for a distance"):
        geometry.measure(ethanol, (0,))
    # across a periodic boundary the nearest images are used
    cell = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    assert geometry.measure(cell, (0, 1))[1] == pytest.approx(2.82)
    assert geometry.set_geometry(cell, (0, 1), 2.5, "atom").get_distance(0, 1, mic=True) == (
        pytest.approx(2.5)
    )

    window.close_all_tabs()
    path = tmp_path / "ethanol.xyz"
    write(path, ethanol)
    window.open_file(path)
    assert not window.actions["analyze.set_geometry"].isEnabled()
    window.set_selection([0])
    window.set_selection([1], "add")
    assert window.actions["analyze.set_geometry"].isEnabled()
    dialog = GeometryDialog(window)
    assert dialog.kind == "distance" and "1.5119" in dialog.now.text()
    assert "5 atoms will move" in dialog.note.text()
    dialog.value.setValue(1.75)
    step = dialog.step()
    assert step == SetGeometry((0, 1), 1.75, "fragment")
    dialog.move.setCurrentIndex(dialog.move.findData("atom"))
    assert "1 atom will move" in dialog.note.text()
    dialog.reject()
    dialog.deleteLater()
    window.apply_step(step)
    assert window.data.structure.to_ase().get_distance(0, 1) == pytest.approx(1.75)
    assert window.document.undo_label == "Set distance 1-2 to 1.75 Å"
    window.undo()
    assert window.data.structure.to_ase().get_distance(0, 1) == pytest.approx(1.5119, abs=1e-3)
    scope = {"atoms": ethanol.copy()}
    exec("\n".join(step.python()), scope)
    assert scope["atoms"].get_distance(0, 1) == pytest.approx(1.75)

    # ---------------------------------------------------------------- R30
    water = tmp_path / "h2o.xyz"
    write(water, molecule("H2O"))
    window.open_file(water)
    vib = window.vibrations_dialog()
    assert isinstance(vib, VibrationsDialog) and not vib.isModal()
    vib.calculator.setCurrentIndex(vib.calculator.findData("emt"))
    vib.run_button.click()
    assert vib.job is not None and not vib.run_button.isEnabled()
    assert vib.stop_button.isVisibleTo(vib)
    assert window.job_label.text().startswith("Vibrations:")
    job = vib.job
    assert _wait_until(lambda: vib.job is None, 60.0)
    job.wait(5000)
    assert vib.report is not None and len(vib.report.real) + len(vib.report.imaginary) == 9
    assert vib.run_button.isEnabled() and "moving atom(s), with EMT" in vib.output.toPlainText()
    assert job.total == 6 * 3 + 1
    slow = vib.start()
    vib.stop_button.click()
    assert _wait_until(lambda: vib.job is None, 60.0)
    slow.wait(5000)
    assert "Stopped" in vib.output.toPlainText() or vib.report is not None
    assert vib.compute_here() is not None  # the direct way, for scripts
    vib.close()
    vib.deleteLater()
    assert _wait_until(lambda: window._session not in window._sqs_jobs, 5.0)

    # ---------------------------------------------------------------- R34
    salt = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    wire = lowdim.wire_from(salt, (0, 0, 1), 14.0, 2)
    assert set(wire.get_chemical_symbols()) == {"Na", "Cl"} and wire.pbc.tolist() == [
        False, False, True]  # fmt: skip
    assert wire.get_chemical_symbols().count("Na") == wire.get_chemical_symbols().count("Cl")
    sheet = mx2("MoS2", vacuum=8.0)
    sheet.pbc = True  # as it comes from a file
    assert lowdim.as_sheet(sheet).pbc.tolist() == [True, True, False]
    assert lowdim.as_sheet(salt) is None
    ribbon = lowdim.ribbon_from(sheet, width=4, length=3, axis=0)
    assert ribbon.get_chemical_formula() == "Mo12S24" and int(ribbon.pbc.sum()) == 1
    with pytest.raises(lowdim.BuildError, match="sheet"):
        lowdim.ribbon_from(salt)
    with pytest.raises(lowdim.BuildError, match="all three"):
        lowdim.wire_from(molecule("H2O"))

    salt_file = tmp_path / "nacl.vasp"
    write(salt_file, salt, format="vasp")
    window.open_file(salt_file)
    nano = LowDimensionalDialog(window, kind="wire")
    assert nano.wire_source.count() == 2 and nano.wire_source.currentData() == "open"
    assert "ClNa" in nano.wire_source.currentText() or "NaCl" in nano.wire_source.currentText()
    assert not nano.wire_symbol.isEnabled() and not nano.a.isEnabled()
    nano.diameter.setValue(14.0)
    cut = nano.step()
    assert isinstance(cut, CutWire) and cut.diameter == 14.0 and cut.direction == (0, 0, 1)
    assert "Cl" in nano.preview.text() and "Na" in nano.preview.text()
    nano.wire_source.setCurrentIndex(nano.wire_source.findData("element"))
    assert nano.step() is None and nano.wire_symbol.isEnabled()
    nano.reject()
    nano.deleteLater()
    window.apply_step(cut)
    made = window.data.structure.to_ase()
    assert set(made.get_chemical_symbols()) == {"Na", "Cl"} and made.pbc.tolist()[:2] == [
        False, False]  # fmt: skip
    assert window.document.undo_label == "Cut a 14 Å wire along [0 0 1]"

    sheet_file = tmp_path / "mos2.vasp"
    write(sheet_file, sheet, format="vasp")
    window.open_file(sheet_file)
    nano = LowDimensionalDialog(window, kind="ribbon")
    assert nano.wire_source.count() == 1  # a sheet is not a crystal to cut a wire from
    assert nano.ribbon_source.currentData() == "open" and not nano.edge.isEnabled()
    strip = nano.step()
    assert isinstance(strip, CutRibbon) and strip.width == nano.width.value()
    nano.reject()
    nano.deleteLater()
    window.apply_step(strip)
    assert int(window.data.structure.to_ase().pbc.sum()) == 1

    # with an element crystal open, or nothing, the dialog is as it was
    window.close_all_tabs()
    plain = LowDimensionalDialog(window, kind="wire")
    assert plain.wire_source.count() == 1 and plain.ribbon_source.count() == 1
    assert plain.step() is None and plain.params()["bulk_name"] == "Si"
    plain.reject()
    plain.deleteLater()

    # ---------------------------------------------------------------- R35
    slab = fcc111("Pt", (1, 1, 4), vacuum=8.0)
    assert rectangular_surface_cell(slab.cell.array) == ((1, 0, 0), (-1, 2, 0), (0, 0, 1))
    assert rectangular_surface_cell(np.diag([3.0, 4.0, 20.0])) is None
    slab_file = tmp_path / "pt111.vasp"
    write(slab_file, slab, format="vasp")
    window.open_file(slab_file)
    assert window.actions["surface.rectangular"].isEnabled()
    found = window.rectangular_surface()
    assert found == ((1, 0, 0), (-1, 2, 0), (0, 0, 1))
    after = window.data.structure.to_ase()
    assert len(after) == 8 and np.allclose(after.cell.angles(), 90.0, atol=1e-6)
    lengths = after.cell.lengths()
    a = slab.cell.lengths()[0]
    assert lengths[0] == pytest.approx(a) and lengths[1] == pytest.approx(a * 3**0.5)
    assert lengths[2] == pytest.approx(slab.cell.lengths()[2])
    layers = np.unique(np.round(after.positions[:, 2] - after.positions[:, 2].min(), 3))
    assert len(layers) == 4  # the four layers, each now with two atoms
    assert window.rectangular_surface() is None  # rectangular already
    assert "rectangular already" in window.statusBar().currentMessage()
    window.undo()
    assert len(window.data.structure) == 4
    window.close_all_tabs()


def test_cascade_inputs_and_a_dump_that_names_no_elements(window, tmp_path):
    """R41 from the window, and the element question for a types-only dump."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui.radiation_windows import CascadeInputsDialog, DumpSpeciesDialog
    from lumacryst.io import trajectory as tr
    from lumacryst.pipeline.steps import SetRecoil

    window.close_all_tabs()
    crystal = tmp_path / "fe.vasp"
    write(crystal, bulk("Fe", cubic=True, a=2.87) * (8, 8, 8), format="vasp")
    window.open_file(crystal)
    assert window.actions["dyn.cascade_inputs"].isEnabled()
    dialog = CascadeInputsDialog(window.data.structure, window, folder=tmp_path / "run")
    ok = dialog.buttons.button(dialog.buttons.StandardButton.Ok)
    assert not ok.isEnabled() and "no velocities" in dialog.preview.text()
    dialog.reject()
    dialog.deleteLater()
    window.apply_step(SetRecoil(atom=500, energy=500.0, direction=(1.0, 3.0, 5.0),
                                crystal=True))  # fmt: skip
    dialog = CascadeInputsDialog(window.data.structure, window, folder=tmp_path / "run")
    assert "give the potential file" in dialog.preview.text()
    dialog.potential.setText("Fe_2.eam.fs")
    dialog.style.setCurrentIndex(dialog.style.findData("eam/fs"))
    assert dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()
    assert "First time step" in dialog.preview.text()
    dialog.style.setCurrentIndex(dialog.style.findData("custom"))
    assert not dialog.potential.isEnabled() and dialog.custom.isEnabled()
    dialog.custom.setText("pair_style eam/fs; pair_coeff * * Fe_2.eam.fs Fe")
    result = dialog.write()
    dialog.reject()
    dialog.deleteLater()
    script = (tmp_path / "run" / "in.lammps").read_text()
    assert "pair_style eam/fs\npair_coeff * * Fe_2.eam.fs Fe" in script
    assert result.border_atoms > 0

    # a dump of types: the element is asked once, then remembered
    dump = tmp_path / "dump.cascade"
    dump.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\nITEM: BOX BOUNDS pp pp pp\n"
        "0 5\n0 5\n0 5\nITEM: ATOMS id type x y z\n1 1 0 0 0\n2 1 2.5 2.5 2.5\n"
    )
    (tmp_path / "in.cascade").write_text("pair_coeff * * Fe_2.eam.fs Fe\n")
    seen = {}

    def answer():
        found = [w for w in QApplication.topLevelWidgets()
                 if isinstance(w, DumpSpeciesDialog) and w.isVisible()]  # fmt: skip
        seen["guess"] = found[0].boxes[1].text() if found else None
        if found:
            found[0].accept()

    QTimer.singleShot(50, answer)
    assert window.open_file(dump)
    assert seen["guess"] == "Fe"
    assert window.data.structure.symbols == ["Fe", "Fe"]
    assert tr.remembered_species(dump) == {1: "Fe"}
    assert window.open_file(dump)  # no question the second time
    window.close_all_tabs()


def test_near_surface_alloy_cleavage_and_stacking_faults_from_the_window(window, tmp_path):
    """R23, R24 and R33 through their dialog and windows."""
    from ase.build import fcc111

    from lumacryst.gui.surface_tools_windows import (
        CleavageWindow,
        NearSurfaceDialog,
        StackingFaultWindow,
    )
    from lumacryst.pipeline.steps import NearSurfaceAlloy

    window.close_all_tabs()
    slab = tmp_path / "pt.vasp"
    write(slab, fcc111("Pt", (2, 2, 5), vacuum=8.0), format="vasp")
    window.open_file(slab)
    for command in ("surface.near_surface", "surface.cleavage", "surface.stacking_fault"):
        assert window.actions[command].isEnabled(), command
    dialog = NearSurfaceDialog(window.data.structure, window)
    dialog.layers.setText("2-3")
    assert dialog.params()["layers"] == (2, 3)
    assert "8 Pt → Cu" in dialog.preview.text()
    dialog.layers.setText("9")
    assert not dialog.buttons.button(dialog.buttons.StandardButton.Ok).isEnabled()
    dialog.layers.setText("2")
    params = dialog.params()
    dialog.reject()
    dialog.deleteLater()
    window.apply_step(NearSurfaceAlloy(**params))
    assert window.data.structure.symbols.count("Cu") == 4
    window.undo()

    # cleavage of a fault cell of copper, computed now with EMT
    cells = StackingFaultWindow(window)
    cu = tmp_path / "cu.vasp"
    write(cu, bulk("Cu", "fcc", a=3.61), format="vasp")
    window.open_file(cu)
    cells.set_data(window.data)
    cells.layers.setValue(6)
    built = cells.build()
    assert len(built) == 6 and len(window.data.structure) == 6
    cleave = window.show_cleavage()
    assert isinstance(cleave, CleavageWindow) and cleave.plane.count() == 5
    cleave.steps.setValue(6)
    cleave.youngs.setText("130")
    result = cleave.compute_now()
    assert result is not None and 1.5 < result.work < 2.5 and result.toughness > 0
    assert "unrelaxed" in cleave.summary.toPlainText() and cleave.figure.axes
    folders = cleave.write_inputs(tmp_path / "gaps")
    assert len(folders) == 6 and (folders[0] / "POSCAR").is_file()
    cleave.gap.setValue(12.0)
    cleave.apply()
    assert window.data.structure.to_ase().cell[2][2] == pytest.approx(built.cell[2][2] + 12.0)
    window.undo()

    # the gamma line along a + b of the bulk crystal, and the inputs for it
    window.open_file(cu)
    faults = window.show_stacking_faults()
    faults.set_data(window.data)
    faults.layers.setValue(6)
    faults.points.setValue(7)
    line = faults.compute_now()
    assert line is not None and line.intrinsic() is not None
    assert "stable fault energy" in faults.summary.toPlainText()
    made = faults.write_inputs(tmp_path / "gsf")
    assert len(made.names) == 7
    faults.line.setCurrentIndex(faults.line.findText("Whole cell (grid)"))
    faults.points.setValue(3)
    assert len(faults.displacements()) == 9
    assert faults.read_runs(tmp_path / "gsf") is None  # written, not run
    assert "no finished runs" in faults.summary.toPlainText()
    cells.close()
    cells.deleteLater()
    window.close_all_tabs()


def test_step_paths_window(window, tmp_path):
    from lumacryst.builders.stepped import build_stepped, stepped_miller
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import Document

    slab = build_stepped("Pt", stepped_miller("111x100", 4), thickness=8, repeat=(3, 1))
    doc = Document.from_data(DataCollection(structure=Structure.from_ase(slab), source="Pt"), "Pt")
    window.activate(doc, "Pt")
    w = window.show_step_paths()
    assert w.build() is not None
    assert "adatom" in w.summary.toPlainText()
    written = w.write_inputs(tmp_path)
    assert len(written) == 3 and (tmp_path / "descent_hop" / "00" / "POSCAR").is_file()
    w.images.setValue(3)
    w.paths = None
    result = w.compute()
    assert result is not None and "Ehrlich-Schwoebel" in w.summary.toPlainText()
    assert "Estimated with" in w.summary.toPlainText()
    assert w.figure.axes and len(w.figure.axes[0].lines) == 3


def test_soft_mode_and_tc_windows(window, tmp_path):
    w = window.show_tc()
    w.lam.setValue(0.73)
    w.mu.setValue(0.13)
    w.omega_log.setValue(60.9)
    assert w.compute() is not None and "Allen-Dynes" in w.summary.toPlainText()
    table = tmp_path / "a2f.dat"
    x = np.linspace(0.5, 40, 400)
    table.write_text("\n".join(f"{a} {b}" for a, b in zip(x, 0.02 * x, strict=True)))
    assert w.read_moments(str(table)) is not None and w.use_omega2.isChecked()
    soft = window.show_soft_modes()
    assert "Compute the phonons first" in soft.summary.toPlainText()


def test_soft_mode_window_follows_a_mode(window):
    pytest.importorskip("phonopy")
    from types import SimpleNamespace

    from ase import Atoms

    from lumacryst.analysis import phonons as ph
    from lumacryst.analysis import soft_modes as sm
    from lumacryst.core.data import Structure
    from test_lattice_dynamics import CageModel

    unit = Atoms("BaTi", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=np.eye(3) * 3.0,
                 pbc=True)  # fmt: skip
    setup = ph.setup(Structure.from_ase(unit), (3, 3, 3), amplitude=0.01)
    forces = []
    for cell in setup.supercells:
        cell = cell.copy()
        cell.calc = CageModel()
        forces.append(cell.get_forces())
    result = ph.compute(setup, np.array(forces))
    window.phonon_window = SimpleNamespace(result=result)
    w = window.show_soft_modes()
    assert w.modes and w.modes_list.count() == len(w.modes)
    # the model is not a built-in calculator: give the window's calls one
    original = sm._calculator
    sm._calculator = lambda calculator, atoms: CageModel()
    try:
        w.direction.setCurrentIndex(1)  # along x
        w.largest.setValue(0.6)
        w.points.setValue(13)
        w.compute()
        assert w.wait() and w.result is not None and w.result.double_well
        tabs = window.doc_tabs.count()
        w.follow()
        assert w.wait() and w.followed is not None
        assert w.followed.after.startswith("P4mm")
        assert window.doc_tabs.count() == tabs + 1
    finally:
        sm._calculator = original
        window.phonon_window = None


def test_ml_potentials_window(window, tmp_path):
    from ase.build import bulk
    from ase.io import write

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import Document
    from test_ml_potentials import _fake_runs

    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    doc = Document.from_data(DataCollection(structure=Structure.from_ase(cu), source="Cu"), "Cu")
    window.activate(doc, "Cu")
    w = window.show_ml_potentials("set")
    assert w.tabs.currentIndex() == 0
    for k in range(w.families.count()):  # a small set for the test
        item = w.families.item(k)
        keep = item.data(Qt.ItemDataRole.UserRole) in ("equilibrium", "volume", "isolated")
        item.setCheckState(Qt.CheckState.Checked if keep else Qt.CheckState.Unchecked)
    assert w.generate() is not None and "volume: 8" in w.set_summary.toPlainText()
    runs = tmp_path / "runs"
    assert len(w.write_inputs(runs)) == 10 and (runs / "recipe.json").is_file()
    _fake_runs(w.training, runs)
    assert w.collect_runs(runs) is not None and (runs / "collected.extxyz").is_file()
    window.show_ml_potentials("files")
    assert w.tabs.currentIndex() == 1
    w.scheduler.setCurrentIndex(1)  # SLURM
    assert w.write_training(tmp_path / "mace") is not None
    assert (tmp_path / "mace" / "job.sh").is_file()
    w.code.setCurrentIndex(1)  # NEP
    assert w.write_training(tmp_path / "nep") is not None
    w.run_kind.setCurrentIndex(1)
    w.model_path.setText("nep.txt")
    assert w.write_run(tmp_path / "run") is not None
    frames = []
    for f in w.collected:
        g = f.copy()
        g.info = dict(f.info)
        g.arrays["REF_forces"] = f.arrays["REF_forces"]
        g.info["MACE_energy"] = f.info["REF_energy"] + 0.001 * len(f)
        g.arrays["MACE_forces"] = f.arrays["REF_forces"]
        frames.append(g)
    write(tmp_path / "pred.xyz", frames, format="extxyz", write_results=False)
    window.show_ml_potentials("errors")
    p = w.read_predictions(tmp_path / "pred.xyz")
    assert p is not None and p.energy.stats()["rmse"] == pytest.approx(1.0, abs=1e-6)
    assert len(w.figure.axes) >= 2


def test_constant_potential_and_double_layer_windows(window, tmp_path):
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import Document
    from test_double_layer import _slab, fake_series, interface

    slab = Structure.from_ase(_slab())
    window.activate(Document.from_data(DataCollection(structure=slab, source="Pt"), "Pt"), "Pt")
    w = window.show_constant_potential()
    assert "Debye length 3.04 Å" in w.debye_label.text()
    series = w.write_inputs(tmp_path / "series")
    assert series is not None and (tmp_path / "series" / "dN_+1.000" / "INCAR").is_file()
    w.code.setCurrentIndex(1)
    assert w.write_inputs(tmp_path / "environ") is not None
    fake_series(tmp_path / "runs")
    result = w.read_runs(tmp_path / "runs")
    assert result is not None and "/dU 20.00" in w.summary.toPlainText()
    both = Structure.from_ase(interface())
    window.activate(Document.from_data(DataCollection(structure=both, source="W"), "W"), "W")
    d = window.show_double_layer()
    assert d.compute() and d.result.first_layer.size == 18
    for k in range(3):
        d.view.setCurrentIndex(k)
        assert d.figure.axes
    d.table.setPlainText("-0.5 -5\n0 2\n0.5 9\n")
    assert d.capacitance() is not None and "14.00" in d.summary.toPlainText()
    assert d.export_data(tmp_path / "dl.csv").is_file()


def test_unsaved_tabs_are_recovered_after_a_crash(window):
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.io import recovery
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import Supercell

    doc = Document.from_data(DataCollection(structure=Structure.from_ase(bulk("Al")),
                                            source="Al"), "Al")  # fmt: skip
    window.activate(doc, "Aluminium")
    window._mark_clean()
    assert window.autosave() == 0  # nothing unsaved
    assert window.apply_step(Supercell((2, 2, 2)))
    # a copy is written a few seconds after the edit, not only every two minutes
    assert window.is_modified and window._autosave_soon.isActive()
    window._autosave_soon.stop()
    assert window.autosave() == 1
    assert window.autosave() == 0  # unchanged since
    # the run "crashes": its lock goes, the folder stays
    # (let go of first: after a bare close, Windows frees a lock when it gets to it)
    recovery._unlock(window._autosave._handle)
    window._autosave._handle.close()
    window._autosave._handle = None
    window._autosave.folder = None
    tabs = window.doc_tabs.count()
    assert window.offer_recovery("recover") == 1
    assert window.doc_tabs.count() == tabs + 1
    assert "(recovered)" in window.doc_tabs.tabText(window.doc_tabs.currentIndex())
    assert window.is_modified and len(window.data.structure) == 8
    assert recovery.orphans() == []


def test_new_windows_do_not_cut_button_labels(window):
    """Four buttons in one form row came out as "ompute Nov" and "et Up the Path"."""
    from ase.build import fcc111
    from PySide6.QtWidgets import QApplication, QPushButton

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import Document

    slab = Structure.from_ase(fcc111("Pt", (2, 2, 4), vacuum=8.0))
    window.activate(Document.from_data(DataCollection(structure=slab, source="Pt"), "Pt"), "Pt")
    for opener in ("show_cleavage", "show_stacking_faults", "show_step_paths",
                   "show_segregation", "show_hydrogen",
                   "show_soft_modes", "show_tc", "show_constant_potential",
                   "show_double_layer", "show_potentiostat", "show_learning", "show_qe_inputs",
                   "potentiostat:run",
                   "potentiostat:results", "learning:models", "learning:explain",
                   "learning:predict"):  # fmt: skip
        if ":" in opener:
            name, page = opener.split(":")
            w = getattr(window, f"show_{name}")(page=page)
        else:
            w = getattr(window, opener)()
        for _ in range(10):
            QApplication.processEvents()
        cut = [b.text() for b in w.findChildren(QPushButton)
               if b.isVisible() and b.width() < b.sizeHint().width() - 2]  # fmt: skip
        w.close()
        assert not cut, f"{opener}: {cut}"
