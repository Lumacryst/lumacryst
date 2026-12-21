"""The idle showcase: the structure turns with captions when the window is left alone,
and the first touch puts everything back exactly."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")  # the core jobs install no GUI

from lumacryst.gui.showcase import (
    Fact,
    Showcase,
    _quaternion,
    _rotation,
    _rotation_matrix,
    facts,
)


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


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _copper(window, solutes=True):
    from lumacryst.pipeline.steps import SetElement, Supercell

    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.61, cubic=True)
    window.apply_step(Supercell((3, 3, 3)))
    if solutes:
        window.apply_step(SetElement(indices=(0, 5), symbol="Ni"))


def test_rotation_helpers_agree() -> None:
    m = _rotation(np.array([0.3, -1.0, 0.4]), 37.0)
    assert np.allclose(m @ m.T, np.eye(3))
    assert np.allclose(_rotation_matrix(_quaternion(m)), m)
    for axis in np.eye(3):  # the branches of the conversion
        r = _rotation(axis, 179.0)
        assert np.allclose(_rotation_matrix(_quaternion(r)), r)


def test_facts_name_what_is_known_without_computing(window) -> None:
    _copper(window)
    found = facts(window.data, "copper")
    titles = [f.title for f in found]
    assert titles[0] == "copper" and "108 atoms" in found[0].detail
    assert any("g/cm³" in f.detail for f in found)
    ni = next(f for f in found if f.title == "Ni atoms")
    assert ni.atoms == (0, 5) and "2 of 108" in ni.detail


def test_facts_include_the_structure_identification(window) -> None:
    from lumacryst.pipeline.steps import IdentifyStructure

    _copper(window, solutes=False)
    window.apply_step(IdentifyStructure(method="cna"))
    found = facts(window.data)
    assert any(f.title.startswith("Local structure") and "fcc 100.0 %" in f.detail
               for f in found)  # fmt: skip


@pytest.fixture
def show(window, monkeypatch):
    clock = Clock()
    window.showcase.shut_down()
    showcase = Showcase(window, clock=clock)
    window.showcase = showcase
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    return showcase, clock


def test_it_turns_and_puts_the_view_back_exactly(window, show) -> None:
    showcase, clock = show
    _copper(window)
    window.set_selection([7])
    before = {k: np.array(v, copy=True) for k, v in window.camera.get_state().items()
              if isinstance(v, np.ndarray)}  # fmt: skip
    pivot = np.asarray(window.graph.render_scene.camera.center)
    distance = np.linalg.norm(np.asarray(window.camera.local.position) - pivot)
    assert showcase.start(manual=True), showcase.can_start(manual=True)
    assert showcase.running
    clock.now += 6.0
    showcase.turn(6.0)
    moved = np.asarray(window.camera.local.position)
    assert not np.allclose(moved, before["position"])
    assert np.linalg.norm(moved - pivot) == pytest.approx(distance, rel=1e-9)
    # the camera still looks at the centre of the structure
    forward = -_rotation_matrix(np.asarray(window.camera.local.rotation))[:, 2]
    to_pivot = (pivot - moved) / np.linalg.norm(pivot - moved)
    assert forward @ to_pivot == pytest.approx(
        -_rotation_matrix(before["rotation"])[:, 2]
        @ ((pivot - before["position"]) / distance), abs=1e-9)  # fmt: skip
    # a caption about the Ni atoms lights them up and dims the rest; the selection
    # is not touched
    showcase._facts = [Fact("Ni atoms", "2 of 108", (0, 5))]
    showcase._fact = -1
    showcase._caption(1.0)
    assert window.spotlight == {0, 5} and window.graph.has_caption and window.selection == {7}
    # the first touch stops it: the press is used up, everything is put back
    clock.now += 2.0
    assert showcase.user_input(pressed=True) is True
    assert not showcase.running and not window.graph.has_caption
    after = window.camera.get_state()
    for key, value in before.items():
        assert np.allclose(after[key], value), key
    assert window.selection == {7} and window.spotlight is None
    # the rest of that press (its release) is used up too, then input passes again
    assert showcase.user_input(pressed=False) is True
    clock.now += 1.0
    assert showcase.user_input(pressed=True) is False
    assert not window.is_modified or window.document.undo_depth  # the document is untouched


def test_it_starts_by_itself_after_the_idle_time_and_only_then(window, show, monkeypatch) -> None:
    showcase, clock = show
    _copper(window, solutes=False)
    monkeypatch.setenv("LUMACRYST_SHOWCASE", "1")
    showcase._last_input = clock.now
    clock.now += showcase.seconds() - 1
    showcase._tick()
    assert not showcase.running
    clock.now += 2
    showcase._tick()
    assert showcase.running, showcase.can_start()
    showcase.stop()
    # not behind another program, and not when turned off
    monkeypatch.setattr(window, "isActiveWindow", lambda: False)
    clock.now += 100
    showcase._tick()
    assert not showcase.running
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    window.set_showcase(False)
    monkeypatch.delenv("LUMACRYST_SHOWCASE")
    clock.now += 100
    showcase._tick()
    assert not showcase.running and not Showcase.enabled()
    window.set_showcase(True)
    assert Showcase.enabled()


def test_showcase_now_and_its_grace(window, show) -> None:
    showcase, clock = show
    assert not window.showcase_now()  # nothing open
    _copper(window, solutes=False)
    assert window.showcase_now(), showcase.can_start(manual=True)
    assert showcase.running
    assert showcase.user_input(pressed=False) is False and showcase.running  # the click
    clock.now += 2.0
    showcase.user_input()
    assert not showcase.running


def test_the_spotlight_dims_the_rest_and_enlarges_its_atoms() -> None:
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.visual.build import SPOTLIGHT_DIM, SPOTLIGHT_SCALE, build_scene

    data = DataCollection(structure=Structure.from_ase(bulk("Cu", cubic=True)), source="t")
    plain = build_scene(data).spheres[0]
    lit = build_scene(data, spotlight={1}).spheres[0]
    order = {int(i): k for k, i in enumerate(plain.ids)}
    k1, k0 = order[1], order[0]
    assert lit.radii[k1] == pytest.approx(plain.radii[k1] * SPOTLIGHT_SCALE)
    assert np.allclose(lit.colors[k0, :3], plain.colors[k0, :3] * SPOTLIGHT_DIM)
    assert np.allclose(lit.colors[k1, :3], plain.colors[k1, :3])


def test_a_dialog_of_this_window_holds_it_back_and_one_of_another_does_not(window, show):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QDialog, QWidget

    showcase, _clock = show
    _copper(window, solutes=False)
    other = QWidget()  # stands for a window closed earlier whose dialog stayed open
    stray = QDialog(other)
    stray.setWindowModality(Qt.WindowModality.ApplicationModal)
    stray.show()
    QApplication.processEvents()
    try:
        assert showcase.can_start(manual=True) == ""
        mine = QDialog(window)
        mine.setWindowModality(Qt.WindowModality.ApplicationModal)
        mine.show()
        QApplication.processEvents()
        assert showcase.can_start(manual=True) == "a dialog is open"
        mine.close()
    finally:
        stray.close()
        other.deleteLater()
