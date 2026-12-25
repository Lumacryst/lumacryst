"""Stacking faults put into a crystal by changing its stacking (R54)."""

import os

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.builders.planar_fault import insert_fault
from lumacryst.builders.stacking_fault import FaultError


@pytest.mark.parametrize(
    ("kind", "extra", "stacking"),
    [("intrinsic", {}, "ABCABCACABCA"), ("extrinsic", {}, "ABCABCACBCAB"),
     ("twin", {}, "ABCABCACBACB"), ("hcp", {"hcp_layers": 2}, "ABCABCACABCA")],
)  # fmt: skip
def test_fcc_faults_have_the_stacking_asked_for(kind, extra, stacking):
    atoms, report = insert_fault(bulk("Cu", "fcc", a=3.61), kind, layers=12, **extra)
    assert report.stacking == stacking
    assert report.faults == (2 if kind == "twin" else 1)
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    assert d.min() == pytest.approx(3.61 / np.sqrt(2), abs=1e-6)


def test_hcp_faults_and_slabs():
    hc = bulk("Mg", "hcp", a=3.21, c=5.21)
    for kind in ("I1", "I2", "E"):
        atoms, report = insert_fault(hc, kind, layers=14, slab=True, vacuum=10)
        assert report.lattice == "hcp" and report.faults == 1
        assert atoms.pbc.tolist() == [True, True, False]
        assert atoms.cell[2, 2] == pytest.approx(report.layers * 5.21 / 2 + 10, abs=1e-6)
    with pytest.raises(FaultError, match="takes these faults"):
        insert_fault(hc, "intrinsic")
    with pytest.raises(FaultError, match="one element"):
        insert_fault(bulk("NaCl", "rocksalt", a=5.64), "intrinsic")
    with pytest.raises(FaultError, match="fcc crystal"):
        insert_fault(bulk("Fe", "bcc", a=2.87), "intrinsic")  # {111} stacks ABC, not close


def test_step_dialog_and_python():
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import InsertStackingFault, Step

    data = DataCollection(structure=Structure.from_ase(bulk("Al", "fcc", a=4.05, cubic=True)))
    step = InsertStackingFault(kind="extrinsic", layers=12, repeat=(2, 2))
    out = step.apply(data)
    assert len(out.structure) == 12 * 4
    assert "Extrinsic" in out.metadata["stacking_fault"]
    assert Step.from_dict(step.to_dict()) == step
    space = {"atoms": data.structure.to_ase()}
    exec("\n".join(step.python()), space)
    assert np.allclose(space["atoms"].positions, out.structure.to_ase().positions)


@pytest.fixture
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


def test_stacking_fault_dialog(window):
    from lumacryst.gui.structure_dialogs import StackingFaultDialog

    assert window.build_new("bulk", name="Cu", cubic=True)
    assert window.actions["build.stacking_fault"].isEnabled()
    dialog = StackingFaultDialog(window)
    assert dialog.ok.isEnabled() and "ABCABCACABCA" in dialog.note.text()
    assert not dialog.hcp_layers.isEnabled()
    dialog.kind.setCurrentIndex(dialog.kind.findData("twin"))
    assert "2 in the cell" in dialog.note.text()
    dialog.slab.setChecked(True)
    assert "a slab" in dialog.note.text() and dialog.vacuum.isEnabled()
    assert window.apply_step(dialog.step())
    assert window.data.structure.to_ase().pbc.tolist() == [True, True, False]
    window.undo()
    assert window.build_new("bulk", name="Mg")
    dialog = StackingFaultDialog(window)
    assert [dialog.kind.itemData(k) for k in range(dialog.kind.count())] == ["I1", "I2", "E"]
    assert dialog.ok.isEnabled()
    assert window.build_new("bulk", name="Fe")  # bcc: no close-packed stacking
    dialog = StackingFaultDialog(window)
    assert not dialog.ok.isEnabled() and "fcc crystal" in dialog.note.text()
