"""Cracks (B32), straining by a stress (B33) and the notebook view (O06)."""

import os

import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.builders import crack as ck
from lumacryst.pipeline.steps import InsertCrack, Step, StepError, Strain


def cubic(c11=176.0, c12=121.0, c44=82.0):
    c = np.zeros((6, 6))
    c[:3, :3] = c12
    np.fill_diagonal(c, [c11, c11, c11, c44, c44, c44])
    return c


# ------------------------------------------------------------------ B32
def test_crack_field_shapes_and_symmetry():
    u = ck.crack_field(np.array([3.0, -3.0]), np.array([[1.0], [-1.0]]), "I", 0.5, 50.0, 0.3)
    assert u.shape == (2, 2, 3)
    assert u[0, :, 1] == pytest.approx(-u[1, :, 1])  # mirror in the crack plane
    assert u[0, :, 0] == pytest.approx(u[1, :, 0])
    assert np.all(u[..., 2] == 0)
    tearing = ck.crack_field(-5.0, np.array([1e-9, -1e-9]), "III", 0.5, 50.0, 0.3)
    assert tearing[0, 2] == pytest.approx(-tearing[1, 2]) and tearing[0, 2] > 0
    assert ck.crack_field(0.0, 0.0, "II", 1.0, 50.0, 0.3) == pytest.approx(0)
    twice = ck.crack_field(4.0, 2.0, "II", 2.0, 50.0, 0.3)
    assert twice == pytest.approx(2 * ck.crack_field(4.0, 2.0, "II", 1.0, 50.0, 0.3))


def test_crack_field_refuses_nonsense():
    for bad in (dict(mode="IV"), dict(mu=0.0), dict(nu=0.5), dict(nu=-1.0)):
        arguments = dict(mode="I", k=1.0, mu=50.0, nu=0.3) | bad
        with pytest.raises(ck.CrackError):
            ck.crack_field(1.0, 1.0, **arguments)
    assert ck.kappa(0.25) == pytest.approx(2.0) and ck.kappa(0.25, True) == pytest.approx(2.2)
    assert ck.griffith_k(2.0, 200.0, 0.3, plane_stress=True) == pytest.approx(0.8944, abs=1e-4)
    with pytest.raises(ck.CrackError):
        ck.griffith_k(-1.0, 200.0, 0.3)


def test_insert_crack_in_a_block():
    block = bulk("Cu", cubic=True) * (10, 10, 1)
    block.positions += 0.3
    out, report = ck.insert_crack(block, "I", 0.4, 48.0, 0.34, vacuum=10.0)
    assert len(out) == len(block) and report.closest > 2.0 and report.opening > 1.0
    assert out.cell.lengths()[2] == pytest.approx(block.cell.lengths()[2])  # front untouched
    assert out.cell.lengths()[0] > block.cell.lengths()[0] + 5
    assert "Mode I (opening)" in report.summary() and not report.notes
    raw, bare = ck.insert_crack(block, "I", 0.4, 48.0, 0.34)
    assert np.allclose(raw.cell.array, block.cell.array) and "add vacuum" in bare.notes[0]
    # the crack along another pair of axes is the same field turned
    turned, _ = ck.insert_crack(block, "I", 0.4, 48.0, 0.34, front="z", normal="x")
    shift, other = raw.positions - block.positions, turned.positions - block.positions
    assert np.abs(shift[:, 2]).max() == 0 and np.abs(other[:, 2]).max() == 0
    assert np.abs(other[:, 0]).max() == pytest.approx(np.abs(shift[:, 1]).max(), rel=0.2)
    with pytest.raises(ck.CrackError):
        ck.insert_crack(block, front="z", normal="z")
    with pytest.raises(ck.CrackError):
        ck.insert_crack(molecule("H2O"))
    _, wild = ck.insert_crack(block, "I", 30.0, 48.0, 0.34, vacuum=10.0)
    assert any("far beyond" in n for n in wild.notes)


def test_crack_step_round_trip_and_script():
    from lumacryst.pipeline.document import Document

    document = Document.build("bulk", name="Cu", cubic=True)
    from lumacryst.pipeline.steps import Supercell

    document.apply(Supercell((8, 8, 1)))
    step = InsertCrack("II", 0.3, 48.0, 0.34, vacuum=8.0)
    again = Step.from_dict(step.to_dict())
    assert again == step and "mode II" in step.describe()
    before = len(document.data.structure)
    document.apply(step)
    assert len(document.data.structure) == before
    assert "sliding" in document.data.metadata["crack"]
    assert "insert_crack(atoms, mode='II'" in step.python()[1]
    document.undo()
    assert "crack" not in document.data.metadata
    with pytest.raises(StepError):
        Document.build("molecule", name="H2O").apply(InsertCrack())


# ------------------------------------------------------------------ B33
def test_strain_for_stress_closed_forms():
    c = cubic()
    young = (176 - 121) * (176 + 242) / (176 + 121)
    r = ck.strain_for_stress([1, 0, 0, 0, 0, 0], c)
    assert r.strain[0] == pytest.approx(1 / young)
    assert r.strain[1] == pytest.approx(-121 / 297 / young)
    assert r.volume_change > 0 and not r.notes and "xx +" in r.summary()
    p = ck.strain_for_stress([-3, -3, -3, 0, 0, 0], c)
    assert p.strain[:3] == pytest.approx([-3 / (176 + 242)] * 3) and p.volume_change < 0
    assert ck.strain_for_stress([0, 0, 0, 0.82, 0, 0], c).strain[3] == pytest.approx(0.01)
    assert ck.strain_for_stress([0] * 6, c).summary().startswith("Strain: none")
    assert ck.strain_for_stress([20, 0, 0, 0, 0, 0], c).notes  # 26 %: no longer linear


def test_strain_for_stress_refuses_bad_input():
    with pytest.raises(ck.CrackError, match="positive definite"):
        ck.strain_for_stress([1, 0, 0, 0, 0, 0], cubic(100, 120, 50))
    with pytest.raises(ck.CrackError):
        ck.strain_for_stress([1, 0, 0], cubic())
    with pytest.raises(ck.CrackError):
        ck.strain_for_stress([1, 0, 0, 0, 0, 0], np.eye(3))
    mu, nu, young = ck.isotropic_moduli(cubic(140, 60, 40))
    assert (mu, nu, young) == pytest.approx((40.0, 0.3, 104.0))


# ------------------------------------------------------------------ O06
def test_notebook_view_of_ase_pymatgen_and_files(tmp_path):
    from ase.io import write
    from pymatgen.core import Lattice, Molecule, Structure

    from lumacryst.jupyter import StructureView, view

    salt = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    v = view(salt, mode="space-filling", repeat=(2, 1, 1), title="Rock <salt>", height=300)
    assert isinstance(v, StructureView) and "Cl4Na4" in repr(v)
    frame = v._repr_html_()
    assert frame.startswith("<iframe srcdoc=") and "height:300px" in frame
    assert 'sandbox="allow-scripts"' in frame and "Rock &lt;salt&gt;" in frame
    assert "<script" not in frame  # the page is escaped inside the attribute
    assert "http://" not in v.html.replace("http://www.w3.org", "") and "https://" not in v.html
    assert v.html.lstrip().startswith("<!DOCTYPE html>")
    saved = v.save(tmp_path / "salt.html")
    assert saved.read_text(encoding="utf-8") == v.html

    assert "ClCs" in repr(view(Structure(Lattice.cubic(4.2), ["Cs", "Cl"],
                                         [[0, 0, 0], [0.5, 0.5, 0.5]])))  # fmt: skip
    assert "CO" in repr(view(Molecule(["C", "O"], [[0, 0, 0], [0, 0, 1.13]])))
    path = tmp_path / "water.xyz"
    write(path, molecule("H2O"))
    from_file = view(path, width=480)
    assert "width:480px" in from_file._repr_html_()
    assert len(from_file.data.bonds.pairs) == 2  # bonds are found for a bare Atoms too
    assert len(view(molecule("H2O")).data.bonds.pairs) == 2


def test_notebook_view_errors_are_plain():
    from lumacryst.jupyter import view

    with pytest.raises(TypeError, match="did you mean 'mode'"):
        view(bulk("Cu"), moed="stick")
    with pytest.raises(TypeError, match="cannot show a int"):
        view(3)
    from ase import Atoms

    empty = view(Atoms())
    assert empty._repr_html_().startswith("<pre>")  # said in the cell, not raised


# ------------------------------------------------------------------ the dialogs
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


def test_crack_dialog(window):
    from lumacryst.gui.structure_dialogs import CrackDialog
    from lumacryst.pipeline.steps import Supercell

    assert window.build_new("bulk", name="Cu", cubic=True)
    assert window.apply_step(Supercell((8, 8, 1)))
    assert window.actions["build.crack"].isEnabled()
    dialog = CrackDialog(window)
    assert dialog.ok.isEnabled() and "Mode I" in dialog.note.text()
    dialog.mode.setCurrentIndex(2)
    assert "Mode III" in dialog.note.text()
    dialog.mu.setValue(48.0)
    dialog.nu.setValue(0.34)
    dialog.gamma.setValue(1.8)
    dialog.use_griffith()
    assert dialog.k.value() == pytest.approx(ck.griffith_k(1.8, 2 * 48 * 1.34, 0.34), abs=1e-3)
    dialog.normal.setCurrentIndex(2)  # the same axis as the front
    assert not dialog.ok.isEnabled()
    dialog.normal.setCurrentIndex(1)
    assert dialog.use_fit() is False and "no fit yet" in dialog.note.text()
    dialog.mode.setCurrentIndex(0)
    step = dialog.step()
    assert isinstance(step, InsertCrack) and step.vacuum == 10.0
    before = len(window.data.structure)
    assert window.apply_step(step) and len(window.data.structure) == before
    window.undo()


def test_stress_dialog(window):
    from lumacryst.gui.structure_dialogs import StressDialog

    assert window.build_new("bulk", name="Cu", cubic=True)
    assert window.actions["build.stress"].isEnabled()
    dialog = StressDialog(window)
    assert dialog.ok.isEnabled() and "Strain: xx +" in dialog.note.text()
    step = dialog.step()
    assert isinstance(step, Strain) and step.voigt[0] > 0 > step.voigt[1]
    dialog.preset.setCurrentIndex(1)  # a pressure compresses
    dialog.amount.setValue(5.0)
    assert all(v < 0 for v in dialog.step().voigt[:3])
    volume = window.data.structure.to_ase().get_volume()
    assert window.apply_step(dialog.step())
    assert window.data.structure.to_ase().get_volume() < volume
    window.undo()
    dialog.matrix.setPlainText("not a matrix")
    assert not dialog.ok.isEnabled()
    dialog.matrix.setPlainText(dialog.EXAMPLE)
    assert dialog.ok.isEnabled()
    assert dialog.use_fit() is False
