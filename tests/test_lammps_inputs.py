"""LAMMPS Inputs (R56): the scripts for each task, the potentials, held atoms, slabs,
and the window. The physics is checked by running LAMMPS in validation/lammps_inputs.py."""

import numpy as np
import pytest
from ase.build import bulk, fcc100
from ase.constraints import FixAtoms

from lumacryst.io import lammps_inputs as li

POT = {"potential": "Cu_mishin1.eam.alloy"}


@pytest.fixture
def copper():
    return bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2)


@pytest.fixture
def slab():
    s = fcc100("Cu", (2, 2, 4), vacuum=6.0)
    z = s.positions[:, 2]
    s.set_constraint(FixAtoms(indices=np.flatnonzero(z < z.min() + 0.5)))
    return s


def test_minimise_with_and_without_the_cell(copper):
    text = li.script(copper, li.LammpsSettings(**POT))
    assert "boundary p p p" in text and "read_data structure.data" in text
    assert "pair_coeff * * Cu_mishin1.eam.alloy Cu" in text
    assert "minimize 0.0 1e-06 10000 100000" in text and "box/relax" not in text
    assert "write_dump all custom final.dump id type element x y z" in text
    text = li.script(copper, li.LammpsSettings(relax_cell=True, cell_freedom="tri",
                                               pressure=1.5, **POT))  # fmt: skip
    assert "change_box all triclinic" in text
    assert "fix relax all box/relax tri 15000 vmax 0.001" in text  # GPa to bar
    assert text.count("minimize") == 2


def test_md_tasks(copper):
    s = li.LammpsSettings(task="nvt", temperature=500, timestep_fs=2, run_time=4, **POT)
    text = li.script(copper, s)
    assert "timestep 0.002" in text and "run 2000" in text
    assert "velocity all create 500 12345 mom yes rot no dist gaussian" in text
    assert "fix md all nvt temp 500 500 0.2" in text
    assert "dump frames all custom 50 dump.lammpstrj id type element x y z" in text
    text = li.script(copper, li.LammpsSettings(task="npt", barostat="aniso", pressure=2,
                                               **POT))  # fmt: skip
    assert "fix md all npt temp 300 300 0.1 aniso 20000 20000 1" in text
    text = li.script(copper, li.LammpsSettings(task="nve", dump_every=0, **POT))
    assert "fix md all nve" in text and "dump frames" not in text


def test_velocities_in_the_structure_are_kept(copper, tmp_path):
    copper.set_momenta(np.ones((len(copper), 3)))
    text = li.script(copper, li.LammpsSettings(task="nvt", **POT))
    assert "velocity all create" not in text
    li.write(copper, tmp_path, li.LammpsSettings(task="nvt", **POT))
    assert "Velocities" in (tmp_path / li.DATA_NAME).read_text()
    text = li.script(copper, li.LammpsSettings(task="nvt", keep_velocities=False, **POT))
    assert "velocity all create" in text


def test_tensile_and_shear(copper):
    s = li.LammpsSettings(task="tensile", axis="y", strain_rate=1e9, max_strain=0.1,
                          equilibrate=2, **POT)  # fmt: skip
    assert li.steps_of(s) == (2000, 100000)
    text = li.script(copper, s)
    assert "fix eq all npt temp 300 300 0.1 aniso 0 0 1" in text
    assert "variable L0 equal $(ly)" in text and "variable stress equal -pyy/10000" in text
    assert "fix load all npt temp 300 300 0.1 x 0 0 1 z 0 0 1 drag 1.0" in text
    assert "fix pull all deform 1 y erate 0.001 units box remap x" in text
    assert "ave/time 1 500 500 v_strain v_stress file stress_strain.txt" in text
    s.sides_free = False
    assert "fix load all nvt" in li.script(copper, s)
    text = li.script(copper, li.LammpsSettings(task="shear", plane="xz", max_strain=0.2,
                                               **POT))  # fmt: skip
    assert "change_box all triclinic" in text
    assert "variable strain equal (xz-v_T0)/lz" in text and "-pxz/10000" in text
    assert "deform 1 xz erate 0.001 units box remap x flip no" in text
    with pytest.raises(li.LammpsInputError, match="half the box"):
        li.check(copper, li.LammpsSettings(task="shear", max_strain=0.6, **POT))
    with pytest.raises(li.LammpsInputError, match="per second"):
        li.check(copper, li.LammpsSettings(task="tensile", strain_rate=1e3, **POT))


def test_held_atoms_and_a_slab(slab):
    held = li.held_atoms(slab)
    assert held and li.id_ranges([0, 1, 2, 5, 7, 8]) == "1:3 6 8:9"
    text = li.script(slab, li.LammpsSettings(task="nvt", **POT))
    assert "boundary p p s" in text
    assert f"group held id {li.id_ranges(held)}" in text
    assert "fix hold held setforce 0.0 0.0 0.0" in text and "fix md mobile nvt" in text
    assert "velocity mobile create" in text
    notes = li.check(slab, li.LammpsSettings(task="nvt", **POT))
    assert any("shrink-wrapped" in n for n in notes) and any("held" in n for n in notes)
    with pytest.raises(li.LammpsInputError, match="held atoms cannot move with the box"):
        li.check(slab, li.LammpsSettings(task="npt", **POT))
    free = slab.copy()
    free.set_constraint()
    text = li.script(free, li.LammpsSettings(task="npt", **POT))
    assert "npt temp 300 300 0.1 x 0 0 1 y 0 0 1 couple xy" in text
    text = li.script(free, li.LammpsSettings(relax_cell=True, cell_freedom="tri", **POT))
    assert "box/relax x 0 y 0 xy 0.0 vmax" in text
    with pytest.raises(li.LammpsInputError, match="not periodic along z"):
        li.check(free, li.LammpsSettings(task="tensile", axis="z", **POT))
    with pytest.raises(li.LammpsInputError, match="periodic along x and z"):
        li.check(free, li.LammpsSettings(task="shear", plane="xz", **POT))


def test_potentials(copper):
    alloy = copper.copy()
    alloy.symbols[::2] = "Ni"
    order = li.type_order(alloy, ("Ni", "Cu"))
    assert order == ["Ni", "Cu"]
    with pytest.raises(li.LammpsInputError, match="leaves out Cu"):
        li.type_order(alloy, ("Ni",))

    def lines(style, potential, **kw):
        return li.pair_lines(li.LammpsSettings(pair_style=style, potential=potential, **kw),
                             order)  # fmt: skip

    assert lines("meam", "library.meam NiCu.meam")[1] == [
        "pair_style meam",
        "pair_coeff * * library.meam Ni Cu NiCu.meam Ni Cu",
    ]
    assert lines("meam", "library.meam")[1][1].endswith("NULL Ni Cu")
    assert lines("eam", "Ni_u3.eam Cu_u3.eam")[1] == [
        "pair_style eam",
        "pair_coeff 1 1 Ni_u3.eam",
        "pair_coeff 2 2 Cu_u3.eam",
    ]
    with pytest.raises(li.LammpsInputError, match="one funcfl file per element"):
        lines("eam", "Cu_u3.eam")
    head, pair = lines("mace", "cu.model-lammps.pt")
    assert head == ["atom_modify map yes", "newton on"]
    assert pair[0] == "pair_style mace no_domain_decomposition"
    assert lines("nep", "nep.txt")[1] == ["pair_style nep", "pair_coeff * * nep.txt Ni Cu"]
    _head, pair = lines("custom", "", custom_lines="pair_style lj/cut 8\n\npair_coeff * * 1 2\n")
    assert pair == ["pair_style lj/cut 8", "pair_coeff * * 1 2"]
    with pytest.raises(li.LammpsInputError, match="pair_style line"):
        lines("custom", "", custom_lines="pair_coeff * * 1 2")
    with pytest.raises(li.LammpsInputError, match="give the potential file"):
        lines("tersoff", "")
    text = li.script(alloy, li.LammpsSettings(pair_style="mace", potential="m.pt",
                                              elements=("Ni", "Cu")))  # fmt: skip
    assert text.index("atom_modify map yes") < text.index("read_data")
    assert "modify element Ni Cu sort id" in text


def test_charges_hydrogen_and_bad_input(copper):
    from ase import Atoms

    ionic = bulk("NaCl", "rocksalt", a=5.64)
    ionic.set_initial_charges([1, -1])
    lines = "pair_style born/coul/long 10\nkspace_style ewald 1e-6"
    notes = li.check(ionic, li.LammpsSettings(pair_style="custom", custom_lines=lines))
    assert any("atom_style charge" in n for n in notes)
    text = li.script(ionic, li.LammpsSettings(pair_style="custom", custom_lines="pair_style "
                                              "born/coul/long 10"))  # fmt: skip
    assert "atom_style charge" in text
    assert "Atoms # charge" in li.data_text(ionic, ["Na", "Cl"], False)

    hydride = copper.copy()
    hydride.append("H")
    notes = li.check(hydride, li.LammpsSettings(task="nvt", **POT))
    assert any("0.5 fs" in n for n in notes)
    with pytest.raises(li.LammpsInputError, match="needs a box"):
        li.check(Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.5]]), li.LammpsSettings(**POT))
    with pytest.raises(li.LammpsInputError, match="above 0 K"):
        li.check(copper, li.LammpsSettings(task="nvt", temperature=0, **POT))
    tilted = bulk("Cu", "fcc", a=3.615)
    tilted.pbc = (True, True, False)
    with pytest.raises(li.LammpsInputError, match="right angles"):
        li.check(tilted, li.LammpsSettings(**POT))


def test_write_with_a_job_script(copper, tmp_path):
    from lumacryst.io.jobscripts import JobSpec

    s = li.LammpsSettings(task="tensile", **POT)
    result = li.write(copper, tmp_path / "run", s, job=JobSpec(walltime="02:00:00"))
    names = sorted(p.name for p in result.files)
    assert names == ["in.lammps", "job.sh", "structure.data"]
    assert "lmp -in in.lammps" in (tmp_path / "run" / "job.sh").read_text()
    data = (tmp_path / "run" / "structure.data").read_text()
    assert "1 atom types" in data and "Masses" in data
    summary = result.summary()
    assert "205,000 MD steps" in summary and "copy Cu_mishin1.eam.alloy" in summary


# ------------------------------------------------------------------ the window
def test_the_window(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from lumacryst.core import settings as stored
    from lumacryst.core.data import Structure
    from lumacryst.gui.lammps_dialog import SETTING, LammpsInputsDialog

    QApplication.instance() or QApplication([])
    structure = Structure.from_ase(bulk("Cu", "fcc", a=3.615, cubic=True).repeat(2))
    dlg = LammpsInputsDialog(structure, folder=tmp_path / "out")
    ok = dlg.buttons.button(dlg.buttons.StandardButton.Ok)
    assert not ok.isEnabled() and "give the potential file" in dlg.preview.text()
    dlg.potential.setText("Cu_mishin1.eam.alloy")
    assert ok.isEnabled()
    assert not dlg.form.isRowVisible(dlg.temperature)
    dlg.task.setCurrentIndex(dlg.task.findData("tensile"))
    assert dlg.form.isRowVisible(dlg.strain_rate) and dlg.form.isRowVisible(dlg.axis)
    assert not dlg.form.isRowVisible(dlg.plane)
    assert "stress_strain.txt" in dlg.preview.text()
    dlg.style.setCurrentIndex(dlg.style.findData("custom"))
    assert dlg.form.isRowVisible(dlg.custom) and not dlg.form.isRowVisible(dlg.potential)
    dlg.custom.setPlainText("pair_style eam/alloy\npair_coeff * * Cu.eam.alloy Cu")
    assert dlg.job_fields.isHidden()
    dlg.job_box.setChecked(True)
    assert not dlg.job_fields.isHidden()
    result = dlg.write()
    assert (tmp_path / "out" / "job.sh").exists() and result.steps > 0
    saved = stored.get(SETTING)
    assert saved["task"] == "tensile" and saved["write_job"] is True
    again = LammpsInputsDialog(structure, folder=tmp_path / "out")
    assert again.task.currentData() == "tensile" and again.job_box.isChecked()
    # GPUMD (R57): the potential follows the program
    again.program.setCurrentIndex(again.program.findData("gpumd"))
    assert again.style.currentData() == "nep" and not again.style.isEnabled()
    assert again.potential.text() and "make_curve.py" in again.preview.text()
    assert "job.sh (one GPU)" in again.preview.text()
    result = again.write()
    names = {p.name for p in result.files}
    assert {"model.xyz", "run.in", "make_curve.py", "job.sh"} <= names
    job = (tmp_path / "out" / "job.sh").read_text()
    assert "gpumd" in job and "--gpus-per-node=1" in job
    for d in (dlg, again):
        d.deleteLater()


def test_the_command_is_in_the_dynamics_tab():
    from lumacryst.commands.catalog import standard_commands

    command = next(c for c in standard_commands() if c.id == "dyn.lammps_inputs")
    assert command.title == "LAMMPS Inputs" and "R56" in command.tooltip
