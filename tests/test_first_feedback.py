"""Faults and requests from the first two users of the 0.1.0 installers (9 Dec 2026)."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.io import write

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402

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
