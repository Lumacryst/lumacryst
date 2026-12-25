"""GPUMD runs from LAMMPS Inputs (R57)."""

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.io import read

from lumacryst.io import gpumd_inputs as gi
from lumacryst.io.lammps_inputs import LammpsInputError, LammpsSettings, steps_of, write


def settings(**kw):
    base = {"pair_style": "nep", "potential": "nep.txt", "program": "gpumd", "run_time": 1.0,
            "equilibrate": 0.5, "strain_rate": 1e9, "max_strain": 0.1}  # fmt: skip
    return LammpsSettings(**{**base, **kw})


def test_every_task_writes_gpumd_keywords(tmp_path):
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((3, 3, 3))
    for task, extra, wanted in (
        ("minimise", {"relax_cell": True}, "minimize      fire 1e-06 10000 1 1"),
        ("nvt", {}, "ensemble      nvt_nhc 300 300 100"),
        ("nve", {}, "ensemble      nve"),
        ("npt", {"barostat": "aniso"}, "npt_scr 300 300 100 0 0 0 100 100 100 1000"),
        ("tensile", {}, "deform        xx "),
        ("shear", {}, "deform        xy "),
    ):
        text = gi.script(cu, settings(task=task, **extra))
        assert "potential     nep.txt" in text and wanted in text, task
        assert "dump_exyz" not in text  # gone from GPUMD: dump_xyz
        assert text.rstrip().endswith("run           1")  # the final structure
    out = write(cu, tmp_path / "t", settings(task="tensile"))
    assert {p.name for p in out.files} == {"model.xyz", "run.in", "make_curve.py"}
    assert any("make_curve.py" in n for n in out.notes)


def test_the_deform_rate_gives_the_strain_asked_for():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((4, 3, 3))
    s = settings(task="tensile", axis="x", timestep_fs=2.0)
    text = gi.script(cu, s)
    per_step = float(next(line for line in text.splitlines()
                          if line.startswith("deform")).split()[2])  # fmt: skip
    _eq, main = steps_of(s)
    assert per_step * main / cu.cell[0, 0] == pytest.approx(0.1, rel=1e-6)


def test_model_xyz_reads_back(tmp_path):
    slab = fcc111("Pt", (2, 2, 3), vacuum=8.0)
    from ase.constraints import FixAtoms

    slab.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
    slab.set_velocities(np.full((len(slab), 3), 0.01))
    path = tmp_path / "model.xyz"
    path.write_text(gi.model_text(slab, velocities=True))
    back = read(path, format="extxyz")
    assert np.allclose(back.positions, slab.positions) and back.pbc.tolist() == [True, True, False]
    assert back.arrays["group"].tolist() == [1, 1, 1, 1] + [0] * 8
    from ase import units

    assert np.allclose(back.arrays["vel"][4:], 0.01 * units.fs)  # Å/fs
    assert np.allclose(back.arrays["vel"][:4], 0.0)  # held atoms do not move
    text = gi.script(slab, settings(task="nvt"))
    assert "fix           0 1" in text and "the velocities are those in model.xyz" in text


def test_gpumd_refuses_what_it_cannot_run():
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    with pytest.raises(LammpsInputError, match="NEP"):
        gi.check(cu, settings(pair_style="eam/alloy", potential="Cu.eam.alloy"))
    with pytest.raises(LammpsInputError, match="zero stress"):
        gi.check(cu, settings(task="minimise", relax_cell=True, pressure=1.0))
    tilted = bulk("Cu", "fcc", a=3.61).repeat((3, 3, 3))  # a primitive, tilted cell
    with pytest.raises(LammpsInputError, match="orthogonal"):
        gi.check(tilted, settings(task="tensile"))


def test_the_curve_from_thermo_out():
    s = settings(task="tensile", axis="y")
    rows = np.zeros((5, 18))
    rows[:, 13] = 10.0 * (1 + 0.01 * np.arange(5))  # by grows 1 % a row
    rows[:, 4] = -0.5 * np.arange(5)  # Pyy: tension is negative pressure
    curve = gi.curve(rows, s)
    assert np.allclose(curve[:, 0], 0.01 * np.arange(5))
    assert np.allclose(curve[:, 1], 0.5 * np.arange(5))
    code = gi.curve_script(s, skip=2)
    assert "rows[2:]" in code and "row[13]" in code and "row[4]" in code
