"""Validation for trajectory processing, distributions and run logs (M07, M08, M12, E15).

Each of these is checked against something whose answer is known in advance, because
the whole point of the corrections is that they change numbers people then quote:

1. **Unwrapping restores a known walk.** A random walk is generated, wrapped into a
   cell, and unwrapped again: the result must equal the original walk exactly (up to a
   whole-cell offset), and the largest single-frame step must drop from about the width
   of the box to the real step size. The mean-square displacement of the wrapped
   coordinates is then compared with the truth to show what skipping this costs.
2. **A diffusion coefficient needs both corrections.** A walk with a known diffusion
   coefficient is given a constant drift. Fitted from the raw coordinates the answer is
   far too large; with the centre-of-mass correction it comes back to the true value.
   This is the concrete reason the correction exists, so it is measured rather than
   asserted: ``D = <r²> / 6t`` for a three-dimensional walk.
3. **Smoothing is an average, and conserves the mean.** A moving average over a window
   must leave the mean of the whole trajectory unchanged, must reduce the variance of
   white noise by about the window length, and must leave a straight-line drift exactly
   where it was (a centred average of a linear function is the function).
4. **The time average is the mean.** Checked against ``numpy.mean`` directly, and the
   reported spread against the root-mean-square deviation.
5. **Histograms and profiles count what is there.** Every atom lands in exactly one
   bin, the counts sum to the number of atoms, a number-density profile integrates back
   to the atom count, and the mean of a per-bin mean weighted by the counts is the
   overall mean.
6. **Pearson's r is Pearson's r**, checked against a straight line (exactly ±1), a
   constant (undefined, reported as NaN) and numpy's own ``corrcoef``.
7. **The run logs parse.** A LAMMPS log with two runs, warnings, and a timing line is
   written and read back: the columns are the ones in the header, the rows are the
   numeric ones, and the warning and timing lines are skipped rather than guessed at.
   A VASP OSZICAR written in VASP's own format is read and its energies compared with
   what went in.
8. **Trails are the unwrapped paths.** One polyline per atom, with one segment fewer
   than the frames, matching the unwrapped positions exactly.

Run: python validation/trajectory.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from lumacryst.analysis.md import msd_direct
from lumacryst.analysis.property_plots import correlation, histogram, profile
from lumacryst.analysis.trajectory_tools import (
    process,
    remove_drift,
    smooth,
    time_average,
    trails,
    unwrap,
)
from lumacryst.io.runlog import RunLogError, read, read_lammps_log

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


SIDE = 12.0
STEP = 0.35


def walk(frames: int = 400, atoms: int = 8, seed: int = 0, drift=None):
    """A random walk, its wrapped version, and the cells."""
    generator = np.random.default_rng(seed)
    moves = generator.normal(0.0, STEP, (frames, atoms, 3))
    if drift is not None:
        moves += np.asarray(drift, float)[None, None, :]
    true = np.cumsum(moves, axis=0) + SIDE / 2
    cells = np.repeat((np.eye(3) * SIDE)[None], frames, axis=0)
    return true, true % SIDE, cells


# ---------------------------------------------------------------- 1. unwrapping
def unwrapping() -> bool:
    ok = True
    true, wrapped, cells = walk()
    back = unwrap(wrapped, cells)
    # unwrapping fixes the jumps but not the absolute origin, so compare displacements
    error = float(np.abs((back - back[0]) - (true - true[0])).max())
    ok &= check("unwrapping restores the walk exactly", "< 1e-9 Å",
                f"largest error {error:.2e} Å", error < 1e-9)  # fmt: skip
    wrapped_step = float(np.linalg.norm(np.diff(wrapped, axis=0), axis=2).max())
    true_step = float(np.linalg.norm(np.diff(true, axis=0), axis=2).max())
    back_step = float(np.linalg.norm(np.diff(back, axis=0), axis=2).max())
    ok &= check("a wrapped step can be the width of the box", f"~{SIDE:.0f} Å",
                f"{wrapped_step:.2f} Å", wrapped_step > 0.5 * SIDE)  # fmt: skip
    ok &= check("an unwrapped step is the real step", f"{true_step:.4f} Å",
                f"{back_step:.4f} Å", abs(back_step - true_step) < 1e-9)  # fmt: skip
    # and what skipping it costs: the MSD of wrapped coordinates is nonsense
    # msd_direct is per atom, so average over atoms to get the MSD curve
    true_msd = float(msd_direct(true - true[0]).mean(axis=1)[-1])
    wrapped_msd = float(msd_direct(wrapped - wrapped[0]).mean(axis=1)[-1])
    ok &= check("the MSD of wrapped coordinates is wrong", "far from the truth",
                f"{wrapped_msd:.1f} vs {true_msd:.1f} Å²",
                abs(wrapped_msd / true_msd - 1.0) > 0.3)  # fmt: skip
    fixed_msd = float(msd_direct(back - back[0]).mean(axis=1)[-1])
    ok &= check("the MSD of unwrapped coordinates is right", f"{true_msd:.4f} Å²",
                f"{fixed_msd:.4f} Å²", abs(fixed_msd - true_msd) < 1e-6)  # fmt: skip
    return ok


# ------------------------------------------------------- 2. drift and diffusion
def diffusion() -> bool:
    ok = True
    frames, atoms = 600, 24
    true, _wrapped, _cells = walk(frames, atoms, seed=3)
    # the true diffusion coefficient of this walk, from the step size it was built with
    expected = 3 * STEP**2 / (6 * 1.0)  # <r^2> = 6 D t, one unit of time a frame
    curve = msd_direct(true - true[0]).mean(axis=1)
    measured = float(np.polyfit(np.arange(frames), curve, 1)[0] / 6.0)
    ok &= check("the walk has the diffusion coefficient it was built with",
                f"{expected:.5f} Å²/frame", f"{measured:.5f} Å²/frame",
                abs(measured / expected - 1.0) < 0.1)  # fmt: skip

    drifting, _wrapped, _cells = walk(frames, atoms, seed=3, drift=(0.25, 0.0, 0.0))
    raw_curve = msd_direct(drifting - drifting[0]).mean(axis=1)
    raw = float(np.polyfit(np.arange(frames), raw_curve, 1)[0] / 6.0)
    held, moved = remove_drift(drifting)
    fixed_curve = msd_direct(held - held[0]).mean(axis=1)
    fixed = float(np.polyfit(np.arange(frames), fixed_curve, 1)[0] / 6.0)
    ok &= check("drift inflates the diffusion coefficient", "much too large",
                f"{raw:.4f} vs {expected:.4f} Å²/frame", raw > 3 * expected)  # fmt: skip
    ok &= check("removing the drift recovers it", f"{expected:.5f} Å²/frame",
                f"{fixed:.5f} Å²/frame", abs(fixed / expected - 1.0) < 0.15)  # fmt: skip
    ok &= check("the drift that was removed is reported", f"~{0.25 * (frames - 1):.0f} Å",
                f"{moved:.1f} Å", abs(moved - 0.25 * (frames - 1)) < 5.0)  # fmt: skip
    centre = (held * np.ones(atoms)[None, :, None]).sum(axis=1) / atoms
    ok &= check("the centre of mass no longer moves", "< 1e-9 Å",
                f"{float(np.abs(centre - centre[0]).max()):.2e} Å",
                float(np.abs(centre - centre[0]).max()) < 1e-9)  # fmt: skip

    # mass weighting is not the same as a plain centroid
    masses = np.ones(atoms)
    masses[0] = 1000.0
    weighted, _ = remove_drift(drifting, masses)
    ok &= check("mass weighting changes the answer", "different from a plain centroid",
                f"largest difference {float(np.abs(weighted - held).max()):.2f} Å",
                float(np.abs(weighted - held).max()) > 1e-6)  # fmt: skip
    return ok


# ------------------------------------------------------------- 3-4. smoothing
def smoothing() -> bool:
    ok = True
    generator = np.random.default_rng(7)
    frames, atoms = 300, 10
    noise = generator.normal(0.0, 1.0, (frames, atoms, 3))
    for window in (3, 9, 25):
        smoothed = smooth(noise, window)
        # the definition, checked frame by frame against a brute-force average. The
        # window shrinks at the two ends rather than being padded, because padding
        # bends the ends towards the pad and that looks like a real drift — so the
        # overall mean is conserved only to within those end windows, which is why
        # the exact test is this one and not a test on the mean.
        half = window // 2
        worst = 0.0
        for frame in range(len(noise)):
            low = max(0, frame - half)
            high = min(len(noise) - 1, frame + half)
            wanted = noise[low : high + 1].mean(axis=0)
            worst = max(worst, float(np.abs(smoothed[frame] - wanted).max()))
        ok &= check(f"smoothing over {window} is the window's mean, frame by frame",
                    "< 1e-12", f"largest error {worst:.2e}", worst < 1e-12)  # fmt: skip
        shift = abs(float(smoothed.mean() - noise.mean()))
        ok &= check(f"smoothing over {window} moves the mean only by the end windows",
                    f"< {window / len(noise):.4f}", f"{shift:.6f}",
                    shift < window / len(noise))  # fmt: skip
        # a moving average of white noise reduces the variance by about the window
        ratio = float(noise.var() / smoothed.var())
        ok &= check(f"smoothing over {window} cuts the variance by about {window}",
                    f"~{window}", f"{ratio:.2f}", 0.6 * window < ratio < 1.4 * window)  # fmt: skip
    # a straight line is its own moving average, away from the ends
    line = (np.arange(frames)[:, None, None] * np.ones((1, atoms, 3))) * 0.1
    smoothed = smooth(line, 11)
    inner = slice(6, -6)
    ok &= check("a straight line is unchanged by smoothing", "< 1e-9",
                f"{float(np.abs(smoothed[inner] - line[inner]).max()):.2e}",
                float(np.abs(smoothed[inner] - line[inner]).max()) < 1e-9)  # fmt: skip
    ok &= check("a window of one changes nothing", "identical",
                "identical" if np.array_equal(smooth(noise, 1), noise) else "changed",
                bool(np.array_equal(smooth(noise, 1), noise)))  # fmt: skip

    mean, spread = time_average(noise)
    ok &= check("the time average is the mean", "< 1e-12",
                f"{float(np.abs(mean - noise.mean(axis=0)).max()):.2e}",
                float(np.abs(mean - noise.mean(axis=0)).max()) < 1e-12)  # fmt: skip
    expected = float(np.sqrt(((noise - noise.mean(axis=0)[None]) ** 2).sum(axis=2).mean()))
    ok &= check("the reported spread is the RMS deviation", f"{expected:.6f} Å",
                f"{spread:.6f} Å", abs(spread - expected) < 1e-12)  # fmt: skip

    # the order matters: process must unwrap before averaging
    _true, wrapped, cells = walk(200, 4, seed=11)
    averaged, report = process(wrapped, cells, unwrap_jumps=True, average=True)
    naive = wrapped.mean(axis=0)
    ok &= check("averaging after unwrapping differs from averaging wrapped frames",
                "different", f"largest difference "
                f"{float(np.abs(averaged[0] - naive).max()):.2f} Å",
                float(np.abs(averaged[0] - naive).max()) > 1.0)  # fmt: skip
    ok &= check("a wide spread is called out", "a warning",
                f"{len(report.warnings)} warning(s)", bool(report.warnings))  # fmt: skip
    return ok


# ------------------------------------------------------- 5-6. the distributions
def distributions() -> bool:
    ok = True
    generator = np.random.default_rng(5)
    values = generator.normal(2.0, 0.5, 5000)
    result = histogram(values, bins=50)
    ok &= check("the histogram counts every value", f"{len(values)}",
                f"{int(result.counts.sum())}", int(result.counts.sum()) == len(values))  # fmt: skip
    ok &= check("its mean is the mean", f"{values.mean():.6f}", f"{result.mean:.6f}",
                abs(result.mean - values.mean()) < 1e-12)  # fmt: skip
    same_spread = abs(result.deviation - values.std()) < 1e-12
    ok &= check("its spread is the standard deviation", f"{values.std():.6f}",
                f"{result.deviation:.6f}", same_spread)  # fmt: skip
    same = histogram(np.full(100, 3.0))
    ok &= check("a constant property gives one spike, not an error", "100 in one bin",
                f"{int(same.counts.max())} in one bin", int(same.counts.max()) == 100)  # fmt: skip

    # a number-density profile integrates back to the atom count
    cell = np.diag([10.0, 10.0, 30.0])
    positions = generator.uniform(0, 1, (800, 3)) @ cell
    density = profile(positions, axis=2, bins=30, reduction="density", cell=cell)
    width = float(density.positions[1] - density.positions[0])
    area = 100.0
    total = float(np.nansum(density.values) * width * area)
    ok &= check("a density profile integrates to the atom count", "800",
                f"{total:.1f}", abs(total - 800) < 1e-6)  # fmt: skip
    counted = profile(positions, axis=2, bins=30, reduction="count", cell=cell)
    ok &= check("a count profile counts every atom", "800",
                f"{int(counted.values.sum())}", int(counted.values.sum()) == 800)  # fmt: skip

    # the counts-weighted mean of per-bin means is the overall mean
    heights = positions[:, 2]
    binned = profile(positions, heights, axis=2, bins=20, reduction="mean", cell=cell)
    good = np.isfinite(binned.values) & (binned.counts > 0)
    weighted = float((binned.values[good] * binned.counts[good]).sum() / binned.counts[good].sum())
    ok &= check("the weighted mean of the bins is the overall mean",
                f"{heights.mean():.6f} Å", f"{weighted:.6f} Å",
                abs(weighted - heights.mean()) < 1e-9)  # fmt: skip
    summed = profile(positions, heights, axis=2, bins=20, reduction="sum", cell=cell)
    ok &= check("the sums add up to the total", f"{heights.sum():.4f}",
                f"{float(np.nansum(summed.values)):.4f}",
                abs(float(np.nansum(summed.values)) - heights.sum()) < 1e-6)  # fmt: skip

    line = np.arange(50, dtype=float)
    ok &= check("r of a rising straight line is +1", "+1.000000",
                f"{correlation(line, 2 * line + 1):+.6f}",
                abs(correlation(line, 2 * line + 1) - 1.0) < 1e-12)  # fmt: skip
    ok &= check("r of a falling straight line is -1", "-1.000000",
                f"{correlation(line, -3 * line):+.6f}",
                abs(correlation(line, -3 * line) + 1.0) < 1e-12)  # fmt: skip
    ok &= check("r of a constant is undefined", "nan",
                f"{correlation(line, np.ones(50))}",
                bool(np.isnan(correlation(line, np.ones(50)))))  # fmt: skip
    first = generator.normal(0, 1, 200)
    second = first + generator.normal(0, 1, 200)
    theirs = float(np.corrcoef(first, second)[0, 1])
    ours = correlation(first, second)
    ok &= check("r matches numpy's corrcoef", f"{theirs:+.9f}", f"{ours:+.9f}",
                abs(ours - theirs) < 1e-12)  # fmt: skip
    return ok


# ------------------------------------------------------------- 7. the run logs
LAMMPS_LOG = """LAMMPS (2 Aug 2023)
Reading data file ...
  orthogonal box = (0 0 0) to (10 10 10)
Per MPI rank memory allocation (min/avg/max) = 3.1 | 3.1 | 3.1 Mbytes
   Step          Temp          E_pair         TotEng         Press
         0   300            -1000.5        -995.2          1200.3
       100   305.2          -1001.1        -994.8          1198.7
       200   298.7          -1000.9        -995.4          1201.2
Loop time of 1.234 on 1 procs for 200 steps with 500 atoms
WARNING: Inconsistent image flags (src/domain.cpp:1234)
   Step          Temp          E_pair         TotEng         Press
       200   298.7          -1000.9        -995.4          1201.2
       300   301.4          -1000.2        -995.0          1199.8
Loop time of 0.617 on 1 procs for 100 steps with 500 atoms
Total wall time: 0:00:02
"""

OSZICAR = """       N       E                     dE             d eps       ncg     rms
DAV:   1     0.114235433291E+04    0.11424E+04   -0.33674E+04  3888   0.106E+03
DAV:   2     0.123456789012E+03   -0.10189E+04   -0.98765E+03  4248   0.213E+02
   1 F= -.10234567E+02 E0= -.10234567E+02  d E =-.102346E+02  mag=     0.0000
DAV:   1    -0.102345678901E+02   -0.33674E+00   -0.12345E+00  3888   0.106E+01
   2 F= -.10456789E+02 E0= -.10456789E+02  d E =-.222222E-01  mag=     0.0000
DAV:   1    -0.104567890123E+02   -0.12345E-01   -0.23456E-02  3888   0.106E+00
   3 F= -.10478901E+02 E0= -.10478901E+02  d E =-.221120E-02  mag=     0.0000
"""


def logs(folder: Path) -> bool:
    ok = True
    path = folder / "log.lammps"
    path.write_text(LAMMPS_LOG)
    parsed = read_lammps_log(path)
    ok &= check("LAMMPS: the columns are the header's", "Step, Temperature, E_pair, "
                "Total energy, Pressure", ", ".join(parsed.names),
                set(parsed.names) == {"Step", "Temperature", "E_pair", "Total energy",
                                      "Pressure"})  # fmt: skip
    ok &= check("LAMMPS: both runs' rows are read", "5 rows", f"{len(parsed)} rows",
                len(parsed) == 5)  # fmt: skip
    ok &= check("LAMMPS: the warning and timing lines are skipped", "no stray rows",
                f"{len(parsed)} rows for 5 numeric lines", len(parsed) == 5)  # fmt: skip
    temperatures = parsed.series["Temperature"].values
    ok &= check("LAMMPS: the temperatures are the ones in the file",
                "300, 305.2, 298.7, 298.7, 301.4",
                ", ".join(f"{v:g}" for v in temperatures),
                bool(np.allclose(temperatures, [300, 305.2, 298.7, 298.7, 301.4])))  # fmt: skip
    ok &= check("LAMMPS: it says the log held two runs", "a warning",
                f"{len(parsed.warnings)} warning(s)", bool(parsed.warnings))  # fmt: skip
    ok &= check("LAMMPS: the units are recognised", "K for temperature",
                parsed.series["Temperature"].units,
                parsed.series["Temperature"].units == "K")  # fmt: skip

    oszicar = folder / "OSZICAR"
    oszicar.write_text(OSZICAR)
    parsed = read(oszicar)
    ok &= check("OSZICAR: recognised from its name", "VASP", parsed.kind,
                parsed.kind == "VASP")  # fmt: skip
    ok &= check("OSZICAR: one row per ionic step", "3 steps", f"{len(parsed)} steps",
                len(parsed) == 3)  # fmt: skip
    energies = parsed.series.get("Energy (sigma->0)")
    ok &= check("OSZICAR: the energies are the ones in the file",
                "-10.2346, -10.4568, -10.4789",
                ", ".join(f"{v:.4f}" for v in energies.values) if energies else "missing",
                energies is not None
                and bool(np.allclose(energies.values, [-10.234567, -10.456789, -10.478901],
                                     atol=1e-5)))  # fmt: skip

    nonsense = folder / "random.txt"
    nonsense.write_text("this is not a run log at all\n")
    refused = False
    try:
        read(nonsense)
    except RunLogError as error:
        refused = "recognise" in str(error)
    ok &= check("a file that is not a log is refused", "refused",
                "refused" if refused else "accepted", refused)  # fmt: skip
    return ok


# ------------------------------------------------------------------ 8. trails
def the_trails() -> bool:
    ok = True
    _true, wrapped, cells = walk(120, 6, seed=2)
    paths = trails(wrapped, cells)
    ok &= check("one path per atom", "6", f"{len(paths)}", len(paths) == 6)
    ok &= check("one segment fewer than the frames", f"{6 * 119} segments",
                f"{paths.segments().shape[0] // 2} segments",
                paths.segments().shape[0] // 2 == 6 * 119)  # fmt: skip
    unwrapped = unwrap(wrapped, cells)
    error = float(np.abs(paths.paths - unwrapped.transpose(1, 0, 2)).max())
    ok &= check("the paths are the unwrapped positions", "< 1e-9 Å",
                f"largest error {error:.2e} Å", error < 1e-9)  # fmt: skip
    chosen = trails(wrapped, cells, atoms=[0, 3])
    ok &= check("a subset of atoms can be asked for", "2 paths", f"{len(chosen)} paths",
                len(chosen) == 2)  # fmt: skip
    return ok


def main() -> int:
    with tempfile.TemporaryDirectory() as name:
        ok = (unwrapping() & diffusion() & smoothing() & distributions()
              & logs(Path(name)) & the_trails())  # fmt: skip
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
