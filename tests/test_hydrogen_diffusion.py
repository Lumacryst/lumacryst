"""R59: hydrogen in a metal, its MD runs, D(T) and the activation energy."""

import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write

from lumacryst.analysis import hydrogen_diffusion as hd
from lumacryst.builders import hydrogen_diffusion as hb
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.lammps_inputs import LammpsSettings

NICKEL = bulk("Ni", "fcc", a=3.52, cubic=True)


# -------------------------------------------------------------------------- the runs
@pytest.mark.parametrize(
    ("metal", "site", "neighbours", "distance"),
    [
        (NICKEL, "octahedral", 6, 3.52 / 2),
        (NICKEL, "tetrahedral", 4, 3.52 * np.sqrt(3) / 4),
        (bulk("Fe", "bcc", a=2.87, cubic=True), "tetrahedral", 4, 2.87 * np.sqrt(5) / 4),
        (bulk("Fe", "bcc", a=2.87, cubic=True), "octahedral", 2, 2.87 / 2),
    ],
)
def test_hydrogen_sits_where_it_is_asked_to(metal, site, neighbours, distance):
    scan = hb.plan(metal, [800], site=site, copies=2)
    for run in scan.runs:
        d = np.sort(run.atoms.get_distances(-1, range(len(run.atoms) - 1), mic=True))
        assert d[:neighbours] == pytest.approx([distance] * neighbours, abs=1e-3)
        assert d[neighbours] > distance + 0.1


def test_the_plan_repeats_the_cell_and_keeps_hydrogens_apart():
    scan = hb.plan(NICKEL, [1000, 700, 850], count=6, copies=2, seed=4)
    assert scan.repeat == (3, 3, 3) and scan.host_atoms == 108
    assert [r.name for r in scan.runs][:3] == ["T0700K_1", "T0700K_2", "T0850K_1"]
    one, two = (r.atoms for r in scan.runs[:2])
    assert not np.allclose(one.positions[-6:], two.positions[-6:])
    own = one.get_all_distances(mic=True)[-6:, -6:]
    assert own[~np.eye(6, dtype=bool)].min() >= 2.1
    assert "5.26 at.%" in scan.summary()
    for bad, words in (({"temperatures": []}, "above 0 K"), ({"count": 500}, "fit"),
                       ({"site": "hexagonal"}, "one of"),
                       ({"temperatures": [700.1, 700.2]}, "whole kelvin")):  # fmt: skip
        with pytest.raises(hb.HydrogenError, match=words):
            hb.plan(NICKEL, **{"temperatures": [700], **bad})
    with pytest.raises(hb.HydrogenError, match="already holds H"):
        hb.plan(one, [700])


def test_the_folders_share_one_potential(tmp_path):
    from lumacryst.io.jobscripts import JobSpec

    potential = tmp_path / "NiH.eam.alloy"
    potential.write_text("a potential\n")
    scan = hb.plan(NICKEL, [700, 900, 1100], copies=1)
    settings = LammpsSettings(task="npt", potential=str(potential), timestep_fs=0.5,
                              run_time=20.0, dump_every=0.1)  # fmt: skip
    out = tmp_path / "runs"
    folders = hb.write(scan, out, settings, JobSpec(scheduler="slurm", walltime="01:00:00"), 0.3)
    assert len(folders) == 3 and (out / "NiH.eam.alloy").is_file()
    texts = [(f / "in.lammps").read_text() for f in folders]
    assert all("../NiH.eam.alloy" in t for t in texts)
    assert "fix md all npt temp 700 700" in texts[0] and "temp 1100 1100" in texts[2]
    assert len({t.split("velocity all create ")[1].split()[1] for t in texts}) == 3  # seeds
    assert (out / "submit_all.sh").is_file() and (folders[0] / "job.sh").is_file()
    told = json.loads((out / hb.MANIFEST).read_text())
    assert told["frame_ps"] == pytest.approx(0.1) and told["skip"] == 0.3
    with pytest.raises(hb.HydrogenError, match="frames"):
        hb.write(scan, out, LammpsSettings(task="nvt", dump_every=0.0))
    with pytest.raises(hb.HydrogenError, match="NPT or NVT"):
        hb.write(scan, out, LammpsSettings(task="tensile"))


# ----------------------------------------------------------------------- the analysis
def walk(rate, frames, atoms, rng, jump=2.5):
    """Hops of ``jump`` Å along x, y or z, ``rate`` a frame: D = rate jump²/6 a frame."""
    step = np.zeros((frames, atoms, 3))
    hop = rng.random((frames, atoms)) < rate
    n = int(hop.sum())
    way = np.zeros((n, 3))
    way[np.arange(n), rng.integers(0, 3, n)] = jump * rng.choice([-1, 1], n)
    step[hop] = way
    return np.cumsum(step, axis=0)


def test_unwrapping_and_the_drift_of_the_crystal():
    rng = np.random.default_rng(0)
    cell = np.diag([8.0, 9.0, 10.0])
    host = rng.random((12, 3)) @ cell
    path = 4.0 + walk(0.2, 300, 1, rng, jump=1.5)[:, 0]
    tracker = hd.Tracker(["Ni"] * 12 + ["H"], [58.7] * 12 + [1.0])
    for k in range(300):
        drift = np.array([0.05, 0.0, -0.03]) * k
        r = np.vstack([host, path[k]]) + drift
        tracker.add((np.linalg.solve(cell.T, r.T).T % 1) @ cell, cell)
    out = tracker.paths()[:, 0]
    assert np.allclose(out - out[0], path - path[0], atol=1e-9)
    with pytest.raises(hd.DiffusionError, match="no H"):
        hd.Tracker(["Ni"], [58.7])


def test_the_barrier_comes_back_and_runs_that_did_not_move_are_left_out():
    rng = np.random.default_rng(2)
    barrier, paths = 0.40, {}
    for t in (400.0, 800.0, 950.0, 1100.0, 1300.0):
        rate = 6.0 * np.exp(-barrier / (hd.KB * t))
        paths[t] = {f"{t:g}K_{c}": walk(rate, 3000, 4, rng) for c in range(2)}
    r = hd.from_paths(paths, 0.1)
    assert not r.points[0].usable and all(p.usable for p in r.points[1:])
    assert "left out: too few hops" in r.summary()
    f = r.fit
    assert abs(f.barrier - barrier) < 3 * f.barrier_error and f.barrier_error < 0.05
    want = 6.0 * np.exp(-barrier / (hd.KB * 1100)) * 2.5**2 / 6 / 0.1
    assert r.points[3].d == pytest.approx(want, rel=0.25)
    assert r.table().count("\n") == 6
    exact = hd.arrhenius([500, 700, 900], [2 * np.exp(-0.3 / (hd.KB * t)) for t in (500, 700, 900)],
                         [1e-3, 1e-3, 1e-3])  # fmt: skip
    assert exact.barrier == pytest.approx(0.3) and exact.prefactor == pytest.approx(2.0)
    with pytest.raises(hd.DiffusionError):
        hd.arrhenius([500], [1.0], [0.1])


def frames_of(path, cell, host):
    for r in path:
        atoms = Atoms("Ni" * len(host) + "H", positions=np.vstack([host, r]), cell=cell, pbc=True)
        atoms.wrap()
        yield atoms


def test_folders_of_ones_own_are_read_by_the_temperature_in_their_names(tmp_path):
    rng = np.random.default_rng(6)
    cell, host = np.eye(3) * 12.0, rng.random((3, 3)) * 12
    for t, rate in ((700, 0.05), (900, 0.15), (1200, 0.4)):
        (tmp_path / f"run_{t}K").mkdir()
        frames = list(frames_of(walk(rate, 400, 1, rng)[:, 0], cell, host))
        write(tmp_path / f"run_{t}K" / "movie.xyz", frames, format="extxyz")
    (tmp_path / "1000K").mkdir()  # not run yet
    with pytest.raises(hd.DiffusionError, match="time between frames"):
        hd.read(tmp_path)
    r = hd.read(tmp_path, frame_ps=0.1, skip=0.0)
    assert [p.temperature for p in r.points] == [700, 900, 1200] and r.fit.barrier > 0.05
    assert any("No frames yet in 1000K" in n for n in r.notes)
    with pytest.raises(hd.DiffusionError, match="temperature in its name"):
        hd.read(tmp_path / "1000K")


# ------------------------------------------------------------------------- the window
def test_the_hydrogen_window(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui.hydrogen_window import DiffusionRunsDialog, HydrogenWindow

    app = QApplication.instance() or QApplication([])
    win = HydrogenWindow()
    win.compute()
    assert "Open the metal" in win.summary.toPlainText()
    win.set_data(DataCollection(structure=Structure.from_ase(NICKEL)))
    win.temperatures.setText("700, 900, 1200")
    win.copies.setValue(1)
    win.compute()
    assert "3 temperatures, 1 copy" in win.summary.toPlainText()

    first = win.plan().runs[0].atoms
    dialog = DiffusionRunsDialog(Structure.from_ase(first), win, tmp_path)
    assert dialog.task.count() == 2 and dialog.settings().task == "npt"
    assert dialog.settings().timestep_fs == 0.5
    assert not dialog.form.isRowVisible(dialog.temperature)
    dialog.potential.setText("NiH.eam.alloy")
    assert len(win.write_runs(tmp_path, dialog.settings())) == 3
    assert "Put NiH.eam.alloy into the top folder" in win.summary.toPlainText()
    assert win.read_runs(tmp_path) is None and "enough frames" in win.summary.toPlainText()

    rng = np.random.default_rng(1)
    cell, host = np.eye(3) * 12.0, rng.random((3, 3)) * 12
    for name, rate in (("T0700K_1", 0.05), ("T0900K_1", 0.15), ("T1200K_1", 0.4)):
        frames = list(frames_of(walk(rate, 400, 1, rng)[:, 0], cell, host))
        write(tmp_path / name / "movie.xyz", frames, format="extxyz")
    result = win.read_runs(tmp_path)
    assert result is not None and result.fit is not None, win.summary.toPlainText()
    assert "Activation energy" in win.summary.toPlainText() and len(win.figure.axes) == 2
    assert win.save_table(tmp_path / "d.csv").read_text().startswith("temperature_K")
    win.close()
    app.processEvents()
