"""Does the diffusion analysis return the barrier that was put in? (R59)

Hydrogen hopping between the octahedral sites of nickel is simulated with a known hop rate
Γ = Γ₀ exp(−E_a / k_B T) to each of its 12 neighbours, so that D = 12 Γ l² / 6 exactly, with
l = a/√2. The analysis never sees the rate:

* **the error bars mean what they say**: over 60 made-up experiments (five temperatures,
  three copies, one hydrogen, 400 ps each), the true E_a lies within one standard error
  about 68 % of the time and within two about 95 %, and the average is not off;
* **the whole way through files**: positions wrapped into a cell that grows with
  temperature, the lattice vibrating and drifting, written as LAMMPS dumps in the folders
  the writer makes, and read back;
* **the drift of the crystal** is taken off: the same paths with and without it agree;
* **the fit against SciPy's**, with errors, and its extrapolation error by Monte Carlo;
* **hops that never happened** are not reported as a diffusion coefficient.

Still open, as it needs a trained potential: pure Ni, E_a ≈ 0.40–0.44 eV (experiment, and
Ito et al., Commun. Mater. 6, 195 (2025)).

Run: python validation/hydrogen_diffusion.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from ase.build import bulk
from scipy.optimize import curve_fit

from lumacryst.analysis import hydrogen_diffusion as hd
from lumacryst.builders import hydrogen_diffusion as builder
from lumacryst.io.lammps_inputs import DUMP_NAME, LammpsSettings

PASS: list[bool] = []
A = 3.52
JUMP = A / np.sqrt(2)
BARRIER, RATE0 = 0.42, 12.0  # eV; hops per ps to each neighbour at infinite temperature
STEPS = A / 2 * np.array([(i, j, 0) for i in (1, -1) for j in (1, -1)]
                         + [(i, 0, j) for i in (1, -1) for j in (1, -1)]
                         + [(0, i, j) for i in (1, -1) for j in (1, -1)])  # fmt: skip
TEMPERATURES = (700.0, 850.0, 1000.0, 1200.0, 1500.0)


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<60} {got:>28}  (want {want})")


def true_d(t: float) -> float:
    return 12 * RATE0 * np.exp(-BARRIER / (hd.KB * t)) * JUMP**2 / 6


def walk(t: float, frames: int, frame_ps: float, atoms: int, rng) -> np.ndarray:
    """(frames, atoms, 3): the sites hopped through."""
    rate = 12 * RATE0 * np.exp(-BARRIER / (hd.KB * t))
    hops = rng.poisson(rate * frame_ps, (frames, atoms))
    step = np.zeros((frames, atoms, 3))
    for k in range(int(hops.max())):
        go = hops > k
        step[go] += STEPS[rng.integers(0, 12, int(go.sum()))]
    return np.cumsum(step, axis=0)


def error_bars() -> None:
    print("60 made-up experiments with a barrier of 0.42 eV")
    print("-" * 110)
    rng = np.random.default_rng(3)
    pulls, barriers, ds = [], [], []
    for _ in range(60):
        paths = {t: {f"T{t:.0f}_{c}": walk(t, 4000, 0.1, 1, rng) for c in range(3)}
                 for t in TEMPERATURES}  # fmt: skip
        r = hd.from_paths(paths, 0.1)
        barriers.append(r.fit.barrier)
        pulls.append((r.fit.barrier - BARRIER) / r.fit.barrier_error)
        ds += [(p.d - true_d(p.temperature)) / p.error for p in r.points]
    pulls, ds = np.abs(pulls), np.array(ds)
    one, two = float((pulls < 1).mean()), float((pulls < 2).mean())
    check("the true barrier within one standard error", f"{100 * one:.0f} %", "55-85 %",
          0.55 <= one <= 0.85)  # fmt: skip
    check("within two", f"{100 * two:.0f} %", "at least 88 %", two >= 0.88)
    mean, spread = np.mean(barriers), np.std(barriers)
    check("the average of the 60", f"{mean:.4f} ± {spread / np.sqrt(60):.4f} eV", "0.42 eV",
          abs(mean - BARRIER) < 3 * spread / np.sqrt(60) + 0.003)  # fmt: skip
    check("the D of single temperatures, spread in standard errors", f"{ds.std():.2f}", "0.8-1.3",
          0.8 < ds.std() < 1.3)  # fmt: skip
    print()


def through_files() -> None:
    print("Through wrapped, vibrating, drifting, expanding LAMMPS dumps")
    print("-" * 110)
    rng = np.random.default_rng(8)
    host = bulk("Ni", "fcc", a=A, cubic=True)
    plan = builder.plan(host, TEMPERATURES, count=4, copies=1, repeat=(3, 3, 3))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        settings = LammpsSettings(task="npt", pair_style="eam/alloy", potential="NiH.eam.alloy",
                                  timestep_fs=0.5, run_time=250.0, dump_every=0.1)  # fmt: skip
        builder.write(plan, folder, settings)
        still = {}
        for run in plan.runs:
            t, n = run.temperature, 2500
            hops = walk(t, n, 0.1, plan.count, rng)
            grow = 1 + 1.6e-5 * t
            cell = run.atoms.cell.array * grow
            start = run.atoms.positions * grow
            drift = np.outer(np.arange(n), (0.01, -0.004, 0.002))
            order = np.arange(len(start)) + 1
            types = np.where(run.atoms.numbers == 1, "H", "Ni")
            with open(folder / run.name / DUMP_NAME, "w") as f:
                for k in range(n):
                    r = start + 0.02 * np.sqrt(t / 300) * rng.normal(size=start.shape) + drift[k]
                    r[-plan.count :] += hops[k] * grow
                    r = (np.linalg.solve(cell.T, r.T).T % 1.0) @ cell
                    f.write(f"ITEM: TIMESTEP\n{200 * k}\nITEM: NUMBER OF ATOMS\n{len(r)}\n"
                            "ITEM: BOX BOUNDS pp pp pp\n")  # fmt: skip
                    f.writelines(f"0.0 {cell[a, a]:.8f}\n" for a in range(3))
                    f.write("ITEM: ATOMS id type element x y z\n")
                    rows = zip(order, types, r, strict=True)
                    f.writelines(f"{i} {1 + (e == 'H')} {e} {x:.6f} {y:.6f} {z:.6f}\n"
                                 for i, e, (x, y, z) in rows)  # fmt: skip
            still[t] = hops * grow
        r = hd.read(folder)
        worst = 0.0
        for p in r.points:
            alone = hd.point(p.temperature, {"x": still[p.temperature][500:]}, 0.1)
            worst = max(worst, abs(p.d - alone.d) / p.error)
        check("D from the dumps against the bare hops", f"{worst:.3f} standard errors", "< 0.15",
              worst < 0.15)  # fmt: skip
        f = r.fit
        close = abs(f.barrier - BARRIER) < 2.5 * f.barrier_error
        check("the barrier", f"{f.barrier:.3f} ± {f.barrier_error:.3f} eV", "0.42 within 2.5",
              close and f.barrier_error < 0.07)  # fmt: skip
    print()


def fit() -> None:
    print("The Arrhenius fit")
    print("-" * 110)
    rng = np.random.default_rng(5)
    t = np.array(TEMPERATURES)
    d = np.array([true_d(x) for x in t]) * np.exp(rng.normal(0, 0.1, len(t)))
    e = d * np.array([0.2, 0.12, 0.1, 0.08, 0.05])
    ours = hd.arrhenius(t, d, e)
    p, cov = curve_fit(lambda x, a, b: a - b / (hd.KB * x), t, np.log(d), sigma=e / d,
                       absolute_sigma=True, p0=(1, 0.4))  # fmt: skip
    scale = max(1.0, ours.chi2) ** 0.5
    off = max(abs(p[1] - ours.barrier), abs(np.sqrt(cov[1, 1]) * scale - ours.barrier_error))
    check("barrier and its error against SciPy's", f"{off:.1e} eV", "< 1e-7", off < 1e-7)
    draws = rng.multivariate_normal([np.log(ours.prefactor), ours.barrier], ours.covariance, 200000)
    direct = float(np.exp(np.std(draws[:, 0] - draws[:, 1] / (hd.KB * 300.0))))
    check("the uncertainty at 300 K, by drawing lines", f"{ours.spread(300.0)[0]:.3f}",
          f"{direct:.3f}", abs(ours.spread(300.0)[0] / direct - 1) < 0.02)  # fmt: skip
    vibrating = {300.0: {"a": 0.1 * rng.normal(size=(4000, 2, 3))}}
    stuck = hd.from_paths(vibrating, 0.1)
    check("hydrogen that only vibrates", "left out" if stuck.fit is None else "fitted", "left out",
          stuck.fit is None and not stuck.points[0].usable)  # fmt: skip
    print()


if __name__ == "__main__":
    error_bars()
    through_files()
    fit()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
