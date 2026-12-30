"""R58: DeePMD-kit training files, LAMMPS lines, new structures and the calculator."""

import json
import sys

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import write

from lumacryst.analysis import calculators, ml_errors
from lumacryst.analysis import deepmd_calculator as dp
from lumacryst.analysis import new_structures as ns
from lumacryst.io import deepmd_files as df
from lumacryst.io import lammps_inputs as li
from lumacryst.io.ml_training import TrainingFilesError, lammps_run


def frames(count=6, seed=0):
    """Rattled Cu and Cu-Ni cells with their atoms in any order, and EMT's numbers."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        atoms = bulk("Cu", cubic=True)
        if k % 2:
            atoms.symbols[[0, 2]] = "Ni"
        atoms.set_cell(atoms.cell.array @ (np.eye(3) + rng.uniform(-0.02, 0.02, (3, 3))),
                       scale_atoms=True)  # fmt: skip
        atoms.rattle(0.05, seed=k)
        atoms = atoms[rng.permutation(4)]
        atoms.calc = EMT()
        info = {"config_type": "alloy" if k % 2 else "pure",
                "REF_energy": atoms.get_potential_energy(),
                "REF_stress": atoms.get_stress(voigt=False).ravel()}  # fmt: skip
        forces = atoms.get_forces()
        atoms.calc = None
        atoms.info = info
        atoms.arrays["REF_forces"] = forces
        out.append(atoms)
    return out


# ------------------------------------------------------------------ the training files
def test_the_systems_hold_the_same_structures(tmp_path):
    data = frames()
    del data[0].info["REF_stress"]
    names, virial = df.write_systems(data, tmp_path, ["Ni", "Cu"])
    assert sorted(names) == ["Cu4", "Cu4_no_virial", "Ni2Cu2"] and virial
    assert not (tmp_path / "Cu4_no_virial" / "set.000" / "virial.npy").exists()
    where = tmp_path / "Ni2Cu2"
    assert (where / "type.raw").read_text().split() == ["0", "0", "1", "1"]
    assert (where / "type_map.raw").read_text().split() == ["Ni", "Cu"]
    box, coord, energy, force, virial = (
        np.load(where / "set.000" / f"{n}.npy")
        for n in ("box", "coord", "energy", "force", "virial")
    )
    assert coord.shape == (3, 12) and energy.shape == (3, 1) and virial.shape == (3, 9)
    from ase import Atoms

    for k in range(3):  # rebuilt from the files alone, EMT gives the same numbers
        atoms = Atoms(
            "Ni2Cu2", positions=coord[k].reshape(4, 3), cell=box[k].reshape(3, 3), pbc=True
        )
        atoms.calc = EMT()
        assert atoms.get_potential_energy() == pytest.approx(energy[k, 0])
        assert np.allclose(atoms.get_forces().ravel(), force[k])
        assert np.allclose(-atoms.get_volume() * atoms.get_stress(voigt=False).ravel(), virial[k])


def test_the_inputs_of_a_committee_and_the_presets(tmp_path):
    from ase import Atoms

    from lumacryst.io.jobscripts import JobSpec

    alone = Atoms("Cu", cell=np.eye(3) * 15, pbc=True)
    alone.info = {"config_type": "IsolatedAtom", "REF_energy": 0.0}
    alone.arrays["REF_forces"] = np.zeros((1, 3))
    settings = df.preset("ito2025", steps=2000, models=3)
    written = df.write_deepmd([*frames(4), alone], frames(2, 9), tmp_path, settings,
                              JobSpec(scheduler="slurm", walltime="01:00:00"))  # fmt: skip
    told = [json.loads((tmp_path / f"model_{k}" / "input.json").read_text()) for k in (1, 2, 3)]
    one = told[0]
    assert one["model"]["type_map"] == ["Ni", "Cu"]
    assert one["model"]["descriptor"]["neuron"] == [20, 40, 80]
    assert one["model"]["descriptor"]["rcut"] == 6.5 and one["training"]["numb_steps"] == 2000
    assert one["loss"]["start_pref_v"] > 0
    assert len({t["model"]["fitting_net"]["seed"] for t in told}) == 3
    for t in told:
        for part in ("training_data", "validation_data"):
            assert all((tmp_path / "model_1" / p).is_dir() for p in t["training"][part]["systems"])
    script = (tmp_path / "model_2" / "train.sh").read_text()
    assert "dp --pt freeze -o ../model_2.pth" in script and "dp --pt test" in script
    assert "model_3" in (tmp_path / "submit_all.sh").read_text()
    assert "1 isolated atoms left out" in written.summary()
    for bad in ({"rcut_smth": 9.0}, {"models": 0}, {"backend": "jax"}):
        with pytest.raises(TrainingFilesError):
            df.write_deepmd(frames(2), [], tmp_path / "x", df.preset("standard", **bad))
    with pytest.raises(TrainingFilesError, match="preset"):
        df.preset("other")


def test_a_left_handed_cell_is_turned_round(tmp_path):
    atoms = frames(1)[0]
    atoms.set_cell(atoms.cell.array[[1, 0, 2]], scale_atoms=False)
    df.write_deepmd([atoms], [], tmp_path, df.preset("standard", models=1))
    box = np.load(tmp_path / "data" / "train" / "Cu4" / "set.000" / "box.npy")
    assert np.linalg.det(box.reshape(3, 3)) > 0


# --------------------------------------------------------------------------- LAMMPS
def test_lammps_runs_one_model_or_a_committee():
    copper = bulk("Cu", cubic=True)
    text = li.script(copper, li.LammpsSettings(task="nvt", pair_style="deepmd",
                                               potential="model_1.pth"))  # fmt: skip
    assert "pair_style deepmd model_1.pth\npair_coeff * * Cu" in text
    both = li.LammpsSettings(task="nvt", pair_style="deepmd", timestep_fs=0.5, dump_every=0.05,
                             potential="a.pth b.pth")  # fmt: skip
    text = li.script(copper, both)
    assert "pair_style deepmd a.pth b.pth out_file model_devi.out out_freq 100" in text
    assert "dump frames all custom 100 " in text  # the same steps
    script, _data = lammps_run(copper, "deepmd", "a.pth b.pth", ["Ni", "Cu"])
    assert "out_freq 100" in script and "pair_coeff    * * Ni Cu" in script


# --------------------------------------------------------------------- new structures
HEADER = "#       step         max_devi_f         min_devi_f         avg_devi_f\n"


def make_run(folder, values, every=100, closest=None):
    folder.mkdir(parents=True)
    rows = [f"{every * k} {v:.6e} 1e-3 1e-2\n" for k, v in enumerate(values)]
    (folder / ns.DEVIATION).write_text(HEADER + "".join(rows) + f"{every * len(values)} 1.0")
    with open(folder / "dump.lammpstrj", "w") as f:
        for k in range(len(values)):
            x = 0.4 if k == closest else 2.5
            f.write(f"ITEM: TIMESTEP\n{every * k}\nITEM: NUMBER OF ATOMS\n2\n"
                    "ITEM: BOX BOUNDS pp pp pp\n0 9\n0 9\n0 9\n"
                    f"ITEM: ATOMS id type element x y z\n1 1 Cu 0 0 {0.01 * k}\n"
                    f"2 1 Cu {x} 0 0\n")  # fmt: skip


def test_the_window_and_the_choice(tmp_path):
    rng = np.random.default_rng(0)
    make_run(tmp_path / "300K", np.full(200, 0.01))
    make_run(tmp_path / "900K", rng.uniform(0.0, 0.3, 200))
    make_run(tmp_path / "hot" / "1500K", rng.uniform(0.1, 0.5, 200))
    (tmp_path / "300K" / "final.dump").write_text("not a trajectory")
    runs = ns.read_runs(tmp_path)
    assert [r.run for r in runs] == ["300K", "900K", "hot/1500K"] or sys.platform == "win32"
    choice = ns.choose(runs, count=30, low=0.05, high=0.2, gap=4)
    every = np.concatenate([r.largest for r in runs])
    assert choice.known == (every < 0.05).sum() and choice.failed == (every >= 0.2).sum()
    assert choice.known + choice.candidates + choice.failed == 600
    assert len(choice.frames) == 30
    by_run: dict[str, list[int]] = {}
    for f in choice.frames:
        assert 0.05 <= f.info["deviation"] < 0.2
        run = next(r for r in runs if r.run == f.info["run"])
        # it is that frame of that run, and the deviation is that frame's
        assert f.positions[0, 2] == pytest.approx(0.01 * f.info["frame"])
        assert run.largest[f.info["frame"]] == pytest.approx(f.info["deviation"], abs=1e-4)
        by_run.setdefault(run.run, []).append(f.info["frame"])
    assert len(by_run) == 2  # nothing from the cold run
    assert all(np.diff(sorted(v)).min() >= 4 for v in by_run.values())
    spread = [f.info["deviation"] for f in choice.frames]
    assert min(spread) < 0.08 and max(spread) > 0.17
    assert ns.as_training_set(choice).counts() == {"new": 30}
    none = ns.choose(runs[:1], low=0.05, high=0.2)
    assert not none.frames and "converged" in none.summary()
    with pytest.raises(ns.SelectionFailed):
        ns.as_training_set(none)


def test_what_cannot_be_chosen_from(tmp_path):
    with pytest.raises(ns.SelectionFailed, match=r"model_devi\.out"):
        ns.read_runs(tmp_path)
    make_run(tmp_path / "a", [0.1, 0.1, 0.1], closest=1)
    choice = ns.choose(ns.read_runs(tmp_path), low=0.05, high=0.2, gap=1)
    assert len(choice.frames) == 2 and "on top of each other" in choice.summary()
    (tmp_path / "a" / ns.DEVIATION).write_text("7 0.1\n13 0.1\n")
    with pytest.raises(ns.SelectionFailed, match="same interval"):
        ns.read_runs(tmp_path)


def test_a_committee_of_any_calculators():
    class Shifted(EMT):
        def __init__(self, by):
            super().__init__()
            self.by = by

        def get_forces(self, atoms=None):
            f = super().get_forces(atoms).copy()
            f[0, 0] += self.by
            return f

    got = ns.deviation([bulk("Cu", cubic=True)] * 2, [Shifted(0.3), Shifted(-0.3)])
    assert got == pytest.approx([0.3, 0.3])
    with pytest.raises(ns.SelectionFailed, match="two models"):
        ns.deviation([], [EMT()])


# ------------------------------------------------------------------------- the errors
def test_dp_test_output_and_the_learning_curve(tmp_path):
    systems = tmp_path / "data" / "test"
    df.write_systems(frames(4), systems, ["Ni", "Cu"])
    out = tmp_path / "model_1"
    out.mkdir()
    energy, force, virial = [], [], []
    for name in ("Cu4", "Ni2Cu2"):
        # dp test names the first system only
        head = "# ../data/test/Cu4: data pred\n" if name == "Cu4" else ""
        e = np.load(systems / name / "set.000" / "energy.npy") / 4
        f = np.load(systems / name / "set.000" / "force.npy").reshape(-1, 3)
        v = np.load(systems / name / "set.000" / "virial.npy") / 4
        for part, data, off in ((energy, e, 0.01), (force, f, 0.1), (virial, v, 0.02)):
            part.append(head + "".join(" ".join(f"{x:.12e}" for x in [*r, *(r + off)]) + "\n"
                                       for r in data))  # fmt: skip
    for which, part in (("e_peratom", energy), ("f", force), ("v_peratom", virial)):
        (out / f"test.{which}.out").write_text("".join(part))
    parity = ml_errors.from_deepmd(out)
    assert parity.energy.stats()["rmse"] == pytest.approx(10, rel=1e-3)
    assert parity.forces.stats()["rmse"] == pytest.approx(100, rel=1e-3)
    assert parity.stress.stats()["rmse"] == pytest.approx(20, rel=1e-3)
    assert set(parity.forces.kinds) == {"pure", "alloy"} == set(parity.energy.kinds)
    with pytest.raises(ml_errors.ErrorsError, match="dp test"):
        ml_errors.from_deepmd(tmp_path)
    (out / "lcurve.out").write_text("# step rmse_val rmse_trn rmse_e_val rmse_e_trn rmse_f_val "
                                    "rmse_f_trn lr\n# a note\n1 9 9 3 2 1 1 1e-3\n"
                                    "100 5 5 0.3 0.2 0.1 0.05 1e-5\n")  # fmt: skip
    curve = ml_errors.learning_curve(out)
    assert curve.label == "step" and curve.series["force, train"][-1] == 0.05


# --------------------------------------------------------------------- the calculator
FAKE = '''
import numpy as np
class DeepPot:
    """Atoms on springs to the origin: E = k r^2 / 2, k by type."""
    def __init__(self, model):
        if "broken" in model: raise ValueError("not a model")
        print("noise on standard output")
    def get_type_map(self): return ["Ni", "Cu"]
    def get_rcut(self): return 6.0
    def eval(self, r, cell, types):
        if cell is not None and cell[0, 0] > 90: import os; os._exit(3)
        r = np.array(r).reshape(-1, 3); k = np.array([1.0, 2.0])[types][:, None]
        return (np.array([[0.5 * (k * r * r).sum()]]), (-k * r)[None],
                -np.einsum("ij,ik->jk", k * r, r).reshape(1, 9))
'''


@pytest.fixture
def kit(tmp_path, monkeypatch):
    """A Python with a DeePMD-kit of our own making."""
    package = tmp_path / "site" / "deepmd"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "infer.py").write_text(FAKE)
    source = tmp_path / "model.pth"
    source.write_text("frozen")
    # the worker drops PYTHONPATH, as it must, so the stand-in is put in by its command
    real = dp.subprocess.Popen

    def popen(command, **options):
        extra = f"import sys; sys.path.insert(0, {str(tmp_path / 'site')!r})\n"
        return real([command[0], "-c", extra + command[2], *command[3:]], **options)

    monkeypatch.setattr(dp.subprocess, "Popen", popen)
    monkeypatch.setenv(dp.ENV, sys.executable)
    yield source
    dp.shutdown()


def test_the_worker_answers_and_its_crash_is_an_error(kit):
    from lumacryst.core.data import Structure

    atoms = bulk("Cu", cubic=True)
    atoms.symbols[1] = "Ni"
    atoms.rattle(0.1, seed=1)
    key = calculators.model_key(kit)
    assert calculators.installed(key) and calculators.device_note(key) == ""
    atoms.calc = calculators.make(key, Structure.from_ase(atoms))
    r, k = atoms.positions, np.array([2, 1, 2, 2])[:, None]
    assert atoms.get_potential_energy() == pytest.approx(0.5 * (k * r * r).sum())
    assert atoms.get_forces() == pytest.approx(-k * r)
    strain = 1e-5
    grown = atoms.copy()
    grown.calc = atoms.calc
    grown.set_cell(atoms.cell.array * [1, 1, 1 + strain], scale_atoms=True)
    slope = (grown.get_potential_energy() - atoms.get_potential_energy()) / strain
    assert atoms.get_stress()[2] == pytest.approx(slope / atoms.get_volume(), rel=1e-3)

    with pytest.raises(calculators.CalculatorError, match="without Au"):
        calculators.make(key, Structure.from_ase(bulk("Au")))
    slab = atoms.copy()
    slab.pbc = (True, True, False)
    slab.calc = calculators.make(key)
    with pytest.raises(calculators.CalculatorError, match="all three"):
        slab.get_potential_energy()
    slab.pbc = False
    assert slab.get_potential_energy() == pytest.approx(0.5 * (k * r * r).sum())
    huge = atoms.copy()
    huge.set_cell(np.eye(3) * 99)
    huge.calc = calculators.make(key)
    with pytest.raises(calculators.CalculatorError, match="stopped"):
        huge.get_potential_energy()
    atoms.positions[0] += 0.01  # and the next one starts a new worker
    assert atoms.get_potential_energy() > 0


def test_a_model_that_cannot_be_loaded_and_a_python_without_the_kit(kit, tmp_path, monkeypatch):
    broken = tmp_path / "broken.pb"
    broken.write_text("x")
    with pytest.raises(calculators.CalculatorError, match="not a model"):
        calculators.make(calculators.model_key(broken))
    with pytest.raises(calculators.CalculatorError, match=r"not installed for|could not be run"):
        dp.set_python(sys.executable if not _has_kit() else tmp_path / "nothing")
    monkeypatch.delenv(dp.ENV)
    if not _has_kit():
        assert dp.python() == ""
        with pytest.raises(calculators.CalculatorError, match="environment of its own"):
            calculators.make(calculators.model_key(kit))


def _has_kit() -> bool:
    import importlib.util

    return importlib.util.find_spec("deepmd") is not None


# -------------------------------------------------------------------------- the window
def test_the_window_writes_deepmd_files_and_picks_new_structures(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui.ml_windows import MLPotentialsWindow

    app = QApplication.instance() or QApplication([])
    win = MLPotentialsWindow()
    win.show_page("files")
    write(tmp_path / "set.extxyz", frames(8), write_results=False)
    win.choose_set(tmp_path / "set.extxyz")
    win.code.setCurrentIndex(win.code.findData("deepmd"))
    assert win._files_form.isRowVisible(win._code_rows["deepmd"][0])
    assert not win._files_form.isRowVisible(win._code_rows["mace"][0])
    win.dp_preset.setCurrentIndex(win.dp_preset.findData("ito2025"))
    assert win.dp_rcut.value() == 6.5
    win.dp_models.setValue(2)
    assert win.write_training(tmp_path / "train") is not None
    assert (tmp_path / "train" / "model_2" / "input.json").is_file()
    assert win.model_path.text() == "model_1.pth model_2.pth"
    assert win.run_kind.currentData() == "deepmd"

    win.show_page("new")
    assert win.use_new() is None and "first" in win.new_summary.toPlainText()
    make_run(tmp_path / "runs" / "900K", np.linspace(0.0, 0.3, 60))
    win.how_many.setValue(5)
    assert win.read_deviation(tmp_path / "runs") is not None
    assert "5 structures chosen" in win.new_summary.toPlainText()
    assert win.use_new() is win.training and len(win.training.frames) == 5
    assert win.tabs.currentIndex() == 0
    win.close()
    app.processEvents()
