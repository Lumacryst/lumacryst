"""Core-shell models (B35), space-group settings (C06), Berry curvature and spin
texture (J09)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis import berry
from lumacryst.builders import coreshell as cs
from lumacryst.builders import settings as st
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import ChangeSetting, CoreShell, Step, StepError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))


def mgo():
    atoms = bulk("MgO", "rocksalt", a=4.212, cubic=True)
    atoms.set_initial_charges([2.0 if s == "Mg" else -2.0 for s in atoms.get_chemical_symbols()])
    return atoms


def data_of(atoms):
    from lumacryst.analysis.bonding import detect_bonds

    s = Structure.from_ase(atoms)
    return DataCollection(structure=s, bonds=detect_bonds(s))


# ------------------------------------------------------------------ B35
def test_add_and_remove_shells():
    atoms = mgo()
    out, report = cs.add_shells(atoms, ["O"], {"O": -2.86})
    assert len(out) == 12 and report.shells == 4 == report.cores
    assert out.get_initial_charges().sum() == pytest.approx(0)
    assert out.get_masses().sum() == pytest.approx(atoms.get_masses().sum())
    assert cs.pairs(out) == [(1, 8), (3, 9), (5, 10), (7, 11)]
    assert "4 shell(s) on 4 core(s): O" in report.summary()
    with pytest.raises(cs.CoreShellError, match="already have a shell"):
        cs.add_shells(out, ["O"])
    with pytest.raises(cs.CoreShellError, match="no Ti"):
        cs.add_shells(atoms, ["Ti"])
    with pytest.raises(cs.CoreShellError):
        cs.add_shells(atoms, [])
    both, r2 = cs.add_shells(out, ["Mg"])
    assert r2.shells == 8 and "no shell charge was given for Mg" in r2.summary()
    only_o, _ = cs.remove_shells(both, ["Mg"])
    assert len(only_o) == 12 and cs.shell_mask(only_o).sum() == 4
    back, _ = cs.remove_shells(out)
    assert len(back) == 8 and "shell" not in back.arrays
    assert back.get_initial_charges().tolist() == atoms.get_initial_charges().tolist()
    with pytest.raises(cs.CoreShellError, match="no shells"):
        cs.remove_shells(back)


def test_bind_and_guess():
    out, _ = cs.add_shells(mgo(), ["O"], {"O": -2.86})
    shell = cs.shell_mask(out)
    out.positions[shell] += [0.04, 0.0, 0.0]
    away = out.copy()
    away.positions[shell] += away.cell.array[1]
    bound, report = cs.bind_shells(away)
    assert report.largest == pytest.approx(0.04) and "4 moved" in report.action
    assert np.allclose(bound.positions, out.positions)
    bare = out.copy()
    del bare.arrays["shell"], bare.arrays["cs_id"]
    found, _ = cs.bind_shells(bare)  # nothing labelled: found from the distances
    assert (cs.shell_mask(found) == shell).all() and len(cs.pairs(found)) == 4
    with pytest.raises(cs.CoreShellError, match="no shells to find"):
        cs.guess_shells(mgo())


def test_shells_draw_no_bonds_and_export(tmp_path):
    from lumacryst.io.codes import CodeError, write_input

    plain = data_of(mgo())
    step = CoreShell("add", ("O",), (("O", -2.86),))
    built = step.apply(plain)
    assert len(built.structure) == 12
    assert len(built.bonds.pairs) == len(plain.bonds.pairs)  # the shells add none
    assert "4 shell(s)" in built.metadata["core_shell"] and step.describe() == "Add shells (O)"
    assert Step.from_dict(step.to_dict()) == step
    report = write_input(built, tmp_path / "cs.data", "lammps-cs")
    text = (tmp_path / "cs.data").read_text()
    assert "CS-Info" in text and "4 bonds" in text and "3 atom types" in text
    assert "4 shell(s) on 4 core(s)" in " ".join(report.prepared)
    write_input(built, tmp_path / "s.gin", "gulp")
    assert (tmp_path / "s.gin").read_text().count(" shel ") == 4
    with pytest.raises(CodeError, match="add shells first"):
        write_input(plain, tmp_path / "no.data", "lammps-cs")
    removed = CoreShell("remove").apply(built)
    assert len(removed.structure) == 8
    with pytest.raises(StepError):
        CoreShell("melt").apply(plain)


# ------------------------------------------------------------------ C06
def test_settings_of_silicon_and_origin_choice():
    si = bulk("Si", "diamond", a=5.431, cubic=True)
    found = st.settings(si)
    assert [s.choice for s in found] == ["1", "2"] and found[0].current
    assert "origin choice 1" in found[0].label and "(current)" in found[0].label
    out, report = st.change_setting(si, found[1].hall_number)
    assert st.identify(out) == found[1].hall_number and len(out) == 8
    assert "origin choice 2" in report.summary()
    assert np.allclose(np.mod(out.get_scaled_positions(), 0.25), 0.125)
    with pytest.raises(st.SettingError, match="space group 1 "):
        st.change_setting(si, 1)
    with pytest.raises(st.SettingError):
        st.settings(bulk("Cu").repeat(1) * (1, 1, 1) if False else _molecule())


def _molecule():
    from ase.build import molecule

    return molecule("H2O")


def test_primitive_cell_goes_to_the_conventional_setting():
    prim = bulk("Si")
    assert st.identify(prim) == 0 and "not in a tabulated setting" in st.setting_name(prim)
    out, report = st.change_setting(prim, st.settings(prim)[0].hall_number)
    assert len(out) == 8 and "the cell changed size" in report.summary()


def test_typed_transformations():
    q, p = st.parse_transformation("a-b, a+b, c; 0,0,1/4")
    assert q.tolist() == [[1, 1, 0], [-1, 1, 0], [0, 0, 1]] and p.tolist() == [0, 0, 0.25]
    assert st.format_transformation(q, p) == "a-b,a+b,c;0,0,1/4"
    assert st.parse_transformation("1/2a+1/2b,-b,2c")[0][:, 0].tolist() == [0.5, 0.5, 0]
    for bad in ("a,b", "a,b,x", "a+1,b,c", "a,b,c;1,2", "a,b,c;a,0,0"):
        with pytest.raises(st.SettingError):
            st.parse_transformation(bad)
    si = bulk("Si", "diamond", a=5.431, cubic=True)
    si.set_array("label", np.arange(8))
    doubled, _report = st.transform(si, "a-b,a+b,c")
    assert len(doubled) == 16 and sorted(doubled.arrays["label"].tolist()) == sorted(
        [*range(8)] * 2
    )
    assert doubled.cell.volume == pytest.approx(2 * si.cell.volume)
    for bad, word in (("b,a,c", "mirror"), ("1/2a,b,c", "lattice vector"), ("a,b,a+b", "plane")):
        with pytest.raises(st.SettingError, match=word):
            st.transform(si, bad)
    assert st.describe_choice("-cba") == "axes -cba" and st.describe_choice("H").startswith("hex")
    assert st.describe_choice("b1") == "unique axis b, cell choice 1"
    assert st.describe_choice("2cab") == "origin choice 2, axes cab"


def test_change_setting_step():
    si = data_of(bulk("Si", "diamond", a=5.431, cubic=True))
    step = ChangeSetting(526)
    out = step.apply(si)
    assert "origin choice 2" in out.metadata["setting"] and out.bonds is not None
    assert Step.from_dict(step.to_dict()) == step and "526" in step.describe()
    typed = ChangeSetting(0, "c,a,b")
    assert "c,a,b" in typed.describe() and len(typed.apply(si).structure) == 8
    with pytest.raises(StepError):
        ChangeSetting().apply(si)
    with pytest.raises(StepError, match="mirror"):
        ChangeSetting(0, "b,a,c").apply(si)


# ------------------------------------------------------------------ J09
def models():
    import later_core as checks

    return checks


def test_hr_file_and_bands(tmp_path):
    checks = models()
    model = checks.haldane(0.2, 0.1, np.pi / 2)
    assert model.size == 2 and model.hermitian_error() < 1e-12
    berry.write_hr(model, tmp_path / "x_hr.dat")
    again = berry.read_hr(tmp_path / "x_hr.dat")
    k = np.random.default_rng(0).random((6, 3))
    assert np.allclose(again.bands(k), model.bands(k), atol=1e-8) and again.name == "x_hr.dat"
    (tmp_path / "bad.dat").write_text("nothing\nhere\n")
    with pytest.raises(berry.BerryError, match="not a Wannier90 hr file"):
        berry.read_hr(tmp_path / "bad.dat")
    with pytest.raises(berry.BerryError, match="could not read"):
        berry.read_hr(tmp_path / "missing.dat")
    with pytest.raises(berry.BerryError):
        berry.TightBinding(np.zeros((2, 3)), np.zeros((1, 2, 2)))


def test_chern_numbers_and_curvature_map():
    checks = models()
    topological = berry.from_function(checks.qwz(1.0), 2, reach=1)
    trivial = berry.from_function(checks.qwz(3.0), 2, reach=1)
    c = berry.chern_number(topological, 1, 20)
    assert abs(c) == pytest.approx(1) and berry.chern_number(trivial, 1, 20) == pytest.approx(0)
    assert berry.chern_number(berry.from_function(checks.qwz(-1.0), 2, reach=1), 1, 20) == (
        pytest.approx(-c)
    )
    result = berry.curvature_map(topological, 1, 60)
    assert result.chern == pytest.approx(c) and result.integral == pytest.approx(c, abs=0.02)
    assert "Chern number" in result.summary() and result.unit == "(reduced units)"
    with_cell = berry.curvature_map(topological, 1, 40, lattice=np.diag([3.0, 3.0, 10.0]))
    assert with_cell.unit == "Å²" and with_cell.hall is not None
    assert "S/cm" in with_cell.summary()
    full = berry.curvature_map(topological, 2, 16)
    assert full.chern is None and abs(full.integral) < 1e-9
    gapless = berry.from_function(checks.qwz(2.0), 2, reach=1)  # the gap closes at m = 2
    with pytest.raises(berry.BerryError, match="touch"):
        berry.chern_number(gapless, 1, 20)
    assert "no Chern number" in berry.curvature_map(gapless, 1, 20).summary()
    with pytest.raises(berry.BerryError):
        berry.chern_number(topological, 2)
    with pytest.raises(berry.BerryError):
        berry.plane_mesh(1)
    hall = berry.anomalous_hall(topological, 0.0, np.diag([3.0, 3.0, 10.0]), mesh=24)
    assert hall[2] == pytest.approx(with_cell.hall, rel=0.2) and abs(hall[0]) < 1e-6


def test_spin_texture_of_the_rashba_model(tmp_path):
    checks = models()
    model = berry.from_function(checks.rashba(), 2, reach=1)
    texture = berry.model_texture(model, 1, berry.ring(0.05, 36))
    assert texture.length.min() == pytest.approx(1)
    assert berry.winding_number(texture.spin[:, 0], texture.spin[:, 1]) == 1
    assert "100 % of the spin" in texture.summary()
    assert berry.winding_number([1, 0, -1, 0], [0, -1, 0, 1]) == -1
    with pytest.raises(berry.BerryError):
        berry.model_texture(model, 3, berry.ring(0.05))
    with pytest.raises(berry.BerryError, match="odd"):
        berry.spin_matrices(3)
    with pytest.raises(berry.BerryError):
        berry.spin_matrices(2, "sideways")
    k = berry.plane_mesh(5, 2, 0.0, shift=0.3)
    checks.write_procar(tmp_path / "PROCAR", k, model.bands(k), berry.spin_expectation(model, k))
    read = berry.read_procar_spin(tmp_path / "PROCAR")
    assert read.spin.shape == (25, 2, 3) and read.highest_filled() == 1
    assert berry.plane_of(read.kpoints) == 2 and berry.plane_of(berry.ring(0.1)) == 2
    assert berry.plane_of(np.array([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]])) is None
    assert "below 1" in read.texture(1).summary()
    (tmp_path / "POSCAR").write_text("not a procar\n")
    with pytest.raises(berry.BerryError, match="not a PROCAR"):
        berry.read_procar_spin(tmp_path / "POSCAR")


# ------------------------------------------------------------------ the window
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


def test_commands_are_built(window):
    for cid in ("build.core_shell", "analyze.setting", "elec.berry", "elec.spin_texture"):
        assert not window.registry[cid].planned, cid
    assert window.actions["elec.berry"].isEnabled()  # needs no structure


def test_core_shell_dialog(window):
    from lumacryst.gui.structure_dialogs import CoreShellDialog

    assert window.build_new("bulk", name="MgO", crystalstructure="rocksalt", a=4.21, cubic=True)
    dialog = CoreShellDialog(window)
    assert dialog.elements.text() == "O" and dialog.ok.isEnabled()
    assert "4 shell(s) on 4 core(s)" in dialog.note.text()
    dialog.charges.setText("O -2.86")
    assert dialog.step().charges == (("O", -2.86),)
    dialog.charges.setText("O")
    assert not dialog.ok.isEnabled()
    dialog.charges.setText("")
    assert window.apply_step(dialog.step()) and len(window.data.structure) == 12
    again = CoreShellDialog(window)
    assert not again.ok.isEnabled() and "already have a shell" in again.note.text()
    again.action.setCurrentIndex(1)
    assert again.ok.isEnabled() and not again.charges.isEnabled()
    assert window.apply_step(again.step()) and len(window.data.structure) == 8


def test_setting_dialog(window):
    from lumacryst.gui.structure_dialogs import SettingDialog

    assert window.build_new("bulk", name="Si", cubic=True)
    assert window.actions["analyze.setting"].isEnabled()
    dialog = SettingDialog(window)
    assert dialog.choice.count() == 2 and "origin choice 2" in dialog.choice.currentText()
    assert dialog.ok.isEnabled() and "origin choice 2" in dialog.note.text()
    dialog.typed.setText("b,a,c")
    assert not dialog.ok.isEnabled() and not dialog.choice.isEnabled()
    dialog.typed.setText("")
    assert window.apply_step(dialog.step())
    assert "origin choice 2" in window.data.metadata["setting"]


def test_berry_and_spin_windows(window, tmp_path):
    checks = models()
    berry.write_hr(berry.from_function(checks.qwz(1.0), 2, reach=1), tmp_path / "qwz_hr.dat")
    w = window.show_berry()
    assert w.compute.__self__ is w and w.result is None
    w.mesh.setValue(24)
    result = w.open(tmp_path / "qwz_hr.dat")
    assert result is not None and abs(result.chern) == pytest.approx(1)
    assert "Chern number" in w.summary.toPlainText() and w.occupied.value() == 1
    w.occupied.setValue(2)
    assert w.result.chern is None
    assert w.open(tmp_path / "nothing_hr.dat") is None
    assert "could not read" in w.summary.toPlainText()
    model = berry.from_function(checks.rashba(), 2, reach=1)
    berry.write_hr(model, tmp_path / "rashba_hr.dat")
    s = window.show_spin_texture()
    texture = s.open(tmp_path / "rashba_hr.dat")
    assert texture is not None and len(texture.k) == 21 * 21
    k = berry.plane_mesh(5, 2, 0.0, shift=0.3)
    checks.write_procar(tmp_path / "PROCAR", k, model.bands(k), berry.spin_expectation(model, k))
    assert s.open(tmp_path / "PROCAR") is not None and s.band.value() == 1
    assert "PROCAR" in s.file.text()
    path = np.column_stack([np.linspace(0.02, 0.3, 9), np.zeros(9), np.zeros(9)])
    checks.write_procar(tmp_path / "PROCAR.path", path, model.bands(path),
                        berry.spin_expectation(model, path))  # fmt: skip
    assert s.open(tmp_path / "PROCAR.path") is not None  # a path: drawn as curves
    w.close()
    s.close()


def test_core_shell_format_is_offered_only_with_shells():
    from lumacryst.io.codes import codes_for

    plain = data_of(mgo())
    assert "lammps-cs" not in [c.key for c in codes_for(plain.structure)]
    assert "gulp" in [c.key for c in codes_for(plain.structure)]
    built = CoreShell("add", ("O",)).apply(plain)
    assert "lammps-cs" in [c.key for c in codes_for(built.structure)]
