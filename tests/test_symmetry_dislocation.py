"""Symmetry elements (C04) and the dislocation builder (B19)."""

import os

import numpy as np
import pytest
from ase.build import bulk, molecule
from ase.spacegroup import crystal

from lumacryst.analysis import symmetry_elements as se
from lumacryst.builders.crystals import BuildError
from lumacryst.builders.dislocation import (
    build_dislocation,
    burgers_closure,
    displacement,
    zener_ratio,
)
from lumacryst.core.data import DataCollection, Structure


def test_elements_of_p21c_and_refusals():
    atoms = crystal(["C", "O"], [(0.1, 0.2, 0.3), (0.3, 0.1, 0.25)], spacegroup=14,
                    cellpar=[5, 6, 7, 90, 100, 90])  # fmt: skip
    found = se.elements(atoms)
    n = se.counts(found, atoms.cell.array)
    assert n["screw"] == 6 and n["glide"] == 2 and n["inversion"] == 27
    assert {e.symbol for e in found if e.kind == "screw"} == {"2_1"}
    b = np.array([0.0, 1.0, 0.0])
    assert all(abs(abs(e.direction @ b) - 1) < 1e-9 for e in found if e.kind == "screw")
    with pytest.raises(se.SymmetryElementError):
        se.elements(molecule("H2O"))


def test_scene_draws_elements():
    from lumacryst.visual.build import Style, build_scene

    data = DataCollection(structure=Structure.from_ase(bulk("Mg", "hcp")))
    plain = build_scene(data, Style())
    drawn = build_scene(data, Style(symmetry_kinds=("3", "screw", "mirror", "inversion")))
    assert len(drawn.lines) > len(plain.lines)
    assert any(m.role == "symmetry-plane" for m in drawn.meshes)
    assert any(b.role == "marker" for b in drawn.spheres)
    # a molecule has no space group: a warning, not an error
    mol = DataCollection(structure=Structure.from_ase(molecule("CH4")))
    build_scene(mol, Style(symmetry_kinds=("2",)))


def test_dislocation_fields_close_on_b():
    b = np.array([1.2, 0.0, 0.8])
    closure = burgers_closure(lambda p: displacement(p, b, nu=0.3))
    assert np.allclose(closure, b, atol=1e-8)
    with pytest.raises(BuildError):
        displacement(np.zeros((1, 3)), np.array([0, 1.0, 0]), nu=0.3)  # climb
    assert zener_ratio(168.4, 121.4, 75.4) == pytest.approx(3.21, abs=0.01)


def test_build_dislocation_and_step():
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    out, report = build_dislocation(cu, (1, 1, -2), (1, 1, 1), (-0.5, 0.5, 0), radius=15,
                                    nu=0.34, fixed_shell=4)  # fmt: skip
    assert report.character == "edge" and report.edge_part == pytest.approx(3.615 / np.sqrt(2))
    assert out.pbc.tolist() == [False, False, True]
    assert 0 < report.n_fixed < len(out)
    with pytest.raises(BuildError):  # the line is not in the plane
        build_dislocation(cu, (1, 1, 1), (1, 1, 1), (-0.5, 0.5, 0))
    with pytest.raises(BuildError):  # b is not in the glide plane
        build_dislocation(cu, (1, 1, -2), (1, 1, 1), (0.5, 0.5, 0.5))
    from lumacryst.pipeline.steps import InsertDislocation

    step = InsertDislocation(radius=12, cubic=(168.4, 121.4, 75.4))
    data = step.apply(DataCollection(structure=Structure.from_ase(cu)))
    assert "anisotropic" in data.metadata["dislocation"]
    assert data.structure.fixed.any()
    assert "build_dislocation" in step.python()[1]
    assert "Dislocation along [1 1 -2]" in step.describe()


# --------------------------------------------------------------------- the window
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
    win.resize(800, 600)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_symmetry_and_dislocation_windows(window, tmp_path):
    from ase.io import write

    path = tmp_path / "cu.cif"
    write(path, bulk("Cu", "fcc", a=3.615, cubic=True))
    window.open_file(path)
    w = window.show_symmetry_elements()
    assert "Fm-3m" in w.space_group.text()
    assert set(window.style_.symmetry_kinds) >= {"4", "mirror"}
    w.choose(("inversion",))
    assert window.style_.symmetry_kinds == ("inversion",)
    w.choose(())
    assert window.style_.symmetry_kinds == ()
    w.close()

    from lumacryst.gui.deform_dialogs import DislocationDialog

    dlg = DislocationDialog(window.data.structure, window)
    assert dlg.elastic.currentData() == "cubic"  # Cu's constants are known
    dlg.preset.setCurrentIndex(2)  # fcc screw
    dlg.radius.setValue(12.0)
    assert dlg.params()["line"] == (-1, 1, 0)
    n_before = len(window.data.structure)
    window.dislocation_dialog(dialog=dlg)
    assert len(window.data.structure) > n_before
    assert "dislocation" in window.data.metadata
    window.undo()

    # a loop from the same dialog (R53)
    from lumacryst.pipeline.steps import InsertLoop, Supercell

    assert window.apply_step(Supercell((8, 8, 8)))
    dlg = DislocationDialog(window.data.structure, window)
    assert not dlg.loop_radius.isVisible() or not dlg.isVisible()
    dlg.what.setCurrentIndex(dlg.what.findData("loop"))
    assert dlg.form.labelForField(dlg.line).isHidden()
    assert not dlg.form.labelForField(dlg.loop_radius).isHidden()
    dlg.loop_radius.setValue(7.0)
    assert "Frank loop" in dlg.preview.text() and "intrinsic" in dlg.preview.text()
    dlg.loop_kind.setCurrentIndex(1)
    assert "extrinsic" in dlg.preview.text()
    assert isinstance(dlg.step(), InsertLoop)
    n_before = len(window.data.structure)
    window.dislocation_dialog(dialog=dlg)
    assert len(window.data.structure) > n_before
    assert "Interstitial Frank loop" in window.data.metadata["dislocation"]
