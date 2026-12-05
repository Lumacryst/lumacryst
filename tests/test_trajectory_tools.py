"""Trajectory processing, distributions, run logs and trails (M07, M08, M12, E15).

The numbers are checked against known walks and closed forms in
``validation/trajectory.py``; these are the contracts the app depends on.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, fcc111

from lumacryst.analysis.property_plots import (
    REDUCTIONS,
    DistributionError,
    correlation,
    histogram,
    profile,
    time_series,
)
from lumacryst.analysis.trajectory_tools import (
    TrajectoryToolError,
    process,
    remove_drift,
    smooth,
    time_average,
    trails,
    unwrap,
)
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.runlog import RunLogError, read, read_lammps_log
from lumacryst.pipeline.steps import STEP_TYPES, ProcessTrajectory, Step, StepError

SIDE = 12.0


def walk(frames=120, atoms=6, seed=0, drift=None):
    generator = np.random.default_rng(seed)
    moves = generator.normal(0.0, 0.3, (frames, atoms, 3))
    if drift is not None:
        moves += np.asarray(drift, float)[None, None, :]
    true = np.cumsum(moves, axis=0) + SIDE / 2
    cells = np.repeat((np.eye(3) * SIDE)[None], frames, axis=0)
    return true, true % SIDE, cells


# ------------------------------------------------------------------ unwrapping
def test_unwrapping_restores_the_walk():
    true, wrapped, cells = walk()
    back = unwrap(wrapped, cells)
    assert np.allclose(back - back[0], true - true[0], atol=1e-9)


def test_unwrapping_removes_the_box_sized_steps():
    _true, wrapped, cells = walk()
    before = np.linalg.norm(np.diff(wrapped, axis=0), axis=2).max()
    after = np.linalg.norm(np.diff(unwrap(wrapped, cells), axis=0), axis=2).max()
    assert before > 0.5 * SIDE > after


# --------------------------------------------------------------------- drift
def test_removing_the_drift_stops_the_centre_moving():
    drifting, _w, _c = walk(drift=(0.2, 0.0, 0.0))
    held, moved = remove_drift(drifting)
    centre = held.mean(axis=1)
    assert np.abs(centre - centre[0]).max() < 1e-9
    assert moved > 10.0


def test_the_drift_is_mass_weighted():
    drifting, _w, _c = walk(atoms=4)
    masses = np.array([1000.0, 1.0, 1.0, 1.0])
    plain, _ = remove_drift(drifting)
    weighted, _ = remove_drift(drifting, masses)
    assert not np.allclose(plain, weighted)


def test_silly_drift_arguments_are_refused():
    drifting, _w, _c = walk(atoms=4)
    with pytest.raises(TrajectoryToolError, match="one mass per atom"):
        remove_drift(drifting, [1.0, 2.0])
    with pytest.raises(TrajectoryToolError, match="add up to nothing"):
        remove_drift(drifting, np.zeros(4))
    with pytest.raises(TrajectoryToolError, match=r"\(frames, atoms, 3\)"):
        remove_drift(np.zeros((4, 3)))


# ----------------------------------------------------------------- smoothing
@pytest.mark.parametrize("window", [3, 5, 11])
def test_smoothing_is_the_windows_mean(window):
    values, _w, _c = walk(frames=40, atoms=3, seed=2)
    smoothed = smooth(values, window)
    half = window // 2
    for frame in (0, 7, 20, 39):
        low, high = max(0, frame - half), min(len(values) - 1, frame + half)
        assert np.allclose(smoothed[frame], values[low : high + 1].mean(axis=0), atol=1e-12)


def test_an_even_window_is_made_odd():
    values, _w, _c = walk(frames=20, atoms=2)
    assert np.allclose(smooth(values, 4), smooth(values, 5))


def test_a_window_of_one_changes_nothing():
    values, _w, _c = walk(frames=10, atoms=2)
    assert np.array_equal(smooth(values, 1), values)


def test_silly_smoothing_is_refused():
    values, _w, _c = walk(frames=10, atoms=2)
    with pytest.raises(TrajectoryToolError, match="at least one frame"):
        smooth(values, 0)


# -------------------------------------------------------------- time average
def test_the_time_average_is_the_mean():
    values, _w, _c = walk(frames=50, atoms=4)
    mean, spread = time_average(values)
    assert np.allclose(mean, values.mean(axis=0), atol=1e-12)
    assert spread > 0


def test_an_empty_trajectory_cannot_be_averaged():
    with pytest.raises(TrajectoryToolError):
        time_average(np.zeros((0, 3, 3)))


# ------------------------------------------------------------------- process
def test_process_applies_the_corrections_in_order():
    _true, wrapped, cells = walk(frames=80, atoms=5, seed=4)
    out, report = process(wrapped, cells, unwrap_jumps=True, centre=True, window=5)
    assert out.shape == wrapped.shape
    assert report.unwrapped and report.centred and report.smoothed == 5
    assert report.largest_jump > 1.0
    assert "unwrapped" in report.summary()


def test_averaging_after_unwrapping_differs_from_averaging_wrapped():
    _true, wrapped, cells = walk(frames=100, atoms=4, seed=6)
    averaged, report = process(wrapped, cells, unwrap_jumps=True, average=True)
    assert averaged.shape == (1, 4, 3)
    assert report.averaged
    assert not np.allclose(averaged[0], wrapped.mean(axis=0), atol=0.5)


def test_a_wide_spread_is_called_out():
    _true, wrapped, cells = walk(frames=200, atoms=3, seed=8)
    _out, report = process(wrapped, cells, average=True)
    assert report.warnings and "smear" in report.warnings[0]


# -------------------------------------------------------------------- trails
def test_trails_are_the_unwrapped_paths():
    _true, wrapped, cells = walk(frames=40, atoms=3)
    paths = trails(wrapped, cells)
    assert len(paths) == 3
    assert paths.segments().shape == (3 * 39 * 2, 3)
    assert np.allclose(paths.paths, unwrap(wrapped, cells).transpose(1, 0, 2), atol=1e-9)


def test_trails_can_be_limited_to_some_atoms():
    _true, wrapped, cells = walk(frames=20, atoms=6)
    assert len(trails(wrapped, cells, atoms=[1, 4])) == 2
    with pytest.raises(TrajectoryToolError, match="outside the trajectory"):
        trails(wrapped, cells, atoms=[99])


def test_one_frame_is_not_a_trail():
    _true, wrapped, cells = walk(frames=1, atoms=3)
    with pytest.raises(TrajectoryToolError, match="at least two frames"):
        trails(wrapped, cells)


# ------------------------------------------------------------- distributions
def test_the_histogram_counts_every_atom():
    values = np.random.default_rng(1).normal(0, 1, 500)
    result = histogram(values, bins=25, name="charge", units="e")
    assert result.counts.sum() == 500
    assert abs(result.mean - values.mean()) < 1e-12
    assert "charge" in result.describe() and "e" in result.describe()
    assert len(result.centres) == 25


def test_a_constant_property_still_histograms():
    result = histogram(np.full(50, 2.0))
    assert result.counts.sum() == 50


def test_an_empty_property_is_refused():
    with pytest.raises(DistributionError, match="no finite values"):
        histogram([np.nan, np.inf])
    with pytest.raises(DistributionError, match="at least one bin"):
        histogram([1.0, 2.0], bins=0)


@pytest.mark.parametrize("reduction", list(REDUCTIONS))
def test_every_reduction_works(reduction):
    slab = fcc111("Pt", (2, 2, 3), vacuum=6.0)
    positions = slab.get_positions()
    values = positions[:, 2]
    result = profile(positions, values, axis=2, bins=10, reduction=reduction,
                     cell=slab.cell)  # fmt: skip
    assert len(result.values) == 10
    assert result.describe()


def test_a_density_profile_integrates_to_the_atom_count():
    cell = np.diag([10.0, 10.0, 20.0])
    positions = np.random.default_rng(2).uniform(0, 1, (300, 3)) @ cell
    result = profile(positions, axis=2, bins=20, reduction="density", cell=cell)
    width = float(result.positions[1] - result.positions[0])
    assert abs(float(np.nansum(result.values)) * width * 100.0 - 300) < 1e-6


def test_a_profile_without_values_needs_a_counting_reduction():
    positions = np.random.default_rng(3).uniform(0, 10, (20, 3))
    with pytest.raises(DistributionError, match="of what"):
        profile(positions, None, reduction="mean")


def test_silly_profile_arguments_are_refused():
    positions = np.random.default_rng(4).uniform(0, 10, (20, 3))
    with pytest.raises(DistributionError, match="unknown reduction"):
        profile(positions, reduction="median")
    with pytest.raises(DistributionError, match="axis is 0, 1 or 2"):
        profile(positions, axis=7, reduction="count")
    with pytest.raises(DistributionError, match="one value per atom"):
        profile(positions, [1.0, 2.0], reduction="mean")
    with pytest.raises(DistributionError, match="no atoms"):
        profile(np.zeros((0, 3)), reduction="count")


def test_empty_bins_are_reported():
    slab = fcc111("Pt", (1, 1, 2), vacuum=15.0)
    result = profile(slab.get_positions(), slab.get_positions()[:, 2], axis=2, bins=40,
                     reduction="mean", cell=slab.cell)  # fmt: skip
    assert result.empty_bins > 0
    assert result.warnings


def test_correlation_matches_numpy():
    line = np.arange(40, dtype=float)
    assert abs(correlation(line, 3 * line) - 1.0) < 1e-12
    assert abs(correlation(line, -line) + 1.0) < 1e-12
    assert np.isnan(correlation(line, np.ones(40)))
    with pytest.raises(DistributionError, match="one value per atom"):
        correlation(line, line[:5])


def test_a_time_series_reduces_each_frame():
    frames = [np.arange(5.0), np.arange(5.0) + 1, np.arange(5.0) + 2]
    assert np.allclose(time_series(frames, "mean"), [2.0, 3.0, 4.0])
    assert np.allclose(time_series(frames, "max"), [4.0, 5.0, 6.0])
    with pytest.raises(DistributionError, match="unknown reduction"):
        time_series(frames, "median")


# ------------------------------------------------------------------ run logs
LAMMPS_LOG = """LAMMPS (2 Aug 2023)
   Step          Temp          E_pair         TotEng
         0   300            -1000.5        -995.2
       100   305.2          -1001.1        -994.8
Loop time of 1.2 on 1 procs
WARNING: something (src/x.cpp:1)
   Step          Temp          E_pair         TotEng
       200   298.7          -1000.9        -995.4
Total wall time: 0:00:02
"""


def test_a_lammps_log_parses(tmp_path):
    path = tmp_path / "log.lammps"
    path.write_text(LAMMPS_LOG)
    parsed = read_lammps_log(path)
    assert len(parsed) == 3
    assert set(parsed.names) == {"Step", "Temperature", "E_pair", "Total energy"}
    assert np.allclose(parsed.series["Temperature"].values, [300, 305.2, 298.7])
    assert parsed.series["Temperature"].units == "K"
    assert parsed.warnings  # it says the log held two runs
    assert "LAMMPS" in parsed.describe()


def test_a_log_is_found_by_its_name_or_its_contents(tmp_path):
    named = tmp_path / "log.run1"
    named.write_text(LAMMPS_LOG)
    assert read(named).kind == "LAMMPS"
    unnamed = tmp_path / "whatever.txt"
    unnamed.write_text(LAMMPS_LOG)
    assert read(unnamed).kind == "LAMMPS"


def test_a_log_with_no_table_says_so(tmp_path):
    path = tmp_path / "log.empty"
    path.write_text("LAMMPS (2 Aug 2023)\nReading data file ...\n")
    with pytest.raises(RunLogError, match="no thermo table"):
        read_lammps_log(path)


def test_an_unrecognisable_file_is_refused(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("shopping list\nmilk\n")
    with pytest.raises(RunLogError, match="recognise"):
        read(path)
    with pytest.raises(RunLogError, match="does not exist"):
        read(tmp_path / "nothing.log")
    (tmp_path / "blank.log").write_text("")
    with pytest.raises(RunLogError, match="empty"):
        read(tmp_path / "blank.log")


def test_a_series_describes_itself(tmp_path):
    path = tmp_path / "log.lammps"
    path.write_text(LAMMPS_LOG)
    series = read_lammps_log(path).series["Temperature"]
    text = series.describe()
    assert "Temperature" in text and "drift" in text
    assert series.label() == "Temperature (K)"


# -------------------------------------------------------------------- step
def test_the_step_is_registered():
    assert STEP_TYPES["process_trajectory"] is ProcessTrajectory


def test_the_step_needs_a_trajectory():
    structure = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    with pytest.raises(StepError, match="trajectory"):
        ProcessTrajectory().apply(DataCollection(structure=structure))


def test_the_step_serialises_and_describes_itself():
    step = ProcessTrajectory(unwrap=True, centre=True, window=7, average=False)
    assert Step.from_dict(step.to_dict()) == step
    assert "unwrapped" in step.describe() and "smoothed over 7" in step.describe()
    assert any("process" in line for line in step.python())


def test_the_step_reads_only_the_window_it_needs():
    """Smoothing alone needs the window; unwrapping needs everything up to here."""
    smoothing = ProcessTrajectory(unwrap=False, centre=False, window=5)
    assert smoothing._range(50, 500) == (48, 53, 1)
    unwrapping = ProcessTrajectory(unwrap=True)
    assert unwrapping._range(50, 500) == (0, 500, 1)


# ------------------------------------------------------------------ the window
@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_the_plots_window_offers_the_built_in_properties(window):
    window.build_new("bulk", name="NaCl", crystalstructure="rocksalt", a=5.64, cubic=True)
    win = window.show_plots()
    assert win is not None
    found = win.properties()
    assert {"x", "y", "z", "number", "mass"} <= set(found)
    assert all(len(v) == len(window.data.structure) for v in found.values())
    assert "mean" in win.hist_note.toPlainText() or "atoms" in win.hist_note.toPlainText()


def test_every_tab_draws(window, tmp_path):
    window.build_new("surface", symbol="Pt", surface="fcc111", size=(2, 2, 3), vacuum=6.0)
    win = window.show_plots()
    for index in range(4):
        win.tabs.setCurrentIndex(index)
        win.redraw()
    win.tabs.setCurrentIndex(0)
    win.redraw()
    written = win.write_csv(tmp_path / "plot.csv")
    assert written and (tmp_path / "plot.csv").read_text().count("\n") > 2


def test_the_profile_tab_shows_a_density(window):
    window.build_new("surface", symbol="Pt", surface="fcc111", size=(2, 2, 3), vacuum=8.0)
    win = window.show_plots()
    win.tabs.setCurrentIndex(2)
    win.profile_reduction.setCurrentIndex(list(REDUCTIONS).index("density"))
    win.redraw()
    assert "density" in win.profile_note.text().lower()


def test_the_run_log_tab_reads_a_file(window, tmp_path):
    path = tmp_path / "log.lammps"
    path.write_text(LAMMPS_LOG)
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.6, cubic=True)
    win = window.show_plots(3)
    assert win.load_log(path)
    assert win.runlog is not None and len(win.runlog) == 3
    assert win.log_series.count() == 4
    win.log_smooth.setValue(3)
    win.redraw()
    assert "LAMMPS" in win.log_note.toPlainText()


def test_a_bad_log_is_reported_in_the_window(window, tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not a log\n")
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.6, cubic=True)
    win = window.show_plots(3)
    assert not win.load_log(path)
    assert "recognise" in win.log_note.toPlainText()


def test_trails_need_a_trajectory(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.6, cubic=True)
    assert window.toggle_trails(True) is False
    assert not window.show_trails
    assert "trajectory" in window.statusBar().currentMessage()


def _write_trajectory(path, frames=12, atoms=4):
    """A small multi-frame file whose atoms wander across the boundary."""
    from ase import Atoms
    from ase.io import write as ase_write

    generator = np.random.default_rng(5)
    base = generator.uniform(0, SIDE, (atoms, 3))
    images = []
    for step in range(frames):
        positions = (base + step * 1.5) % SIDE
        images.append(Atoms("Ar" * atoms, positions=positions, cell=[SIDE] * 3, pbc=True))
    ase_write(path, images, format="extxyz")
    return path


def test_trails_are_drawn_for_a_real_trajectory(window, tmp_path):
    path = _write_trajectory(tmp_path / "md.extxyz")
    assert window.open_file(path)
    assert window.data.trajectory is not None
    assert window.toggle_trails(True) is True
    overlay = window._trail_overlay()
    assert overlay is not None and len(overlay.points) > 0
    assert window.toggle_trails(False) is False
    assert window._trail_overlay() is None


def test_the_trajectory_step_processes_a_real_run(window, tmp_path):
    path = _write_trajectory(tmp_path / "md.extxyz", frames=10)
    assert window.open_file(path)
    before = window.data.structure.positions.copy()
    window.document.set_frame(5)
    window.apply_step(ProcessTrajectory(unwrap=True, centre=False, window=1))
    assert window.last_step_error is None
    assert "unwrapped" in window.data.metadata["trajectory"]
    assert not np.allclose(window.data.structure.positions, before)


def test_the_cleanup_dialog_describes_what_it_will_do(window, tmp_path):
    from lumacryst.gui.trajectory_dialog import TrajectoryDialog

    path = _write_trajectory(tmp_path / "md.extxyz")
    assert window.open_file(path)
    dlg = TrajectoryDialog(window.data, window)
    assert "unwrapped" in dlg.preview.text()
    dlg.unwrap.setChecked(False)
    dlg.window.setValue(1)
    dlg.average.setChecked(False)
    dlg.centre.setChecked(False)
    assert "at least one correction" in dlg.preview.text()
    assert not dlg.buttons.buttons()[0].isEnabled()
    dlg.deleteLater()


def test_cleaning_up_needs_a_trajectory(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.6, cubic=True)
    assert window.process_trajectory_dialog() is None


def test_the_commands_are_bound(window):
    for cid in ("dyn.plots", "dyn.runlog", "dyn.trails", "dyn.process"):
        assert window.registry[cid].handler is not None
        assert not window.registry[cid].planned
