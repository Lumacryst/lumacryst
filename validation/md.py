"""Validation for trajectories and MD analysis (A05, M02, M03).

1. Reading. Every frame of extended-XYZ, XDATCAR, ASE .traj and LAMMPS dump files read
   by random access equals ASE's sequential reading (positions, cells, elements); a
   variable-cell XDATCAR as VASP writes it (a header per frame) gives each frame's cell.
2. RDF. Total and partial g(r) of a disordered NaCl supercell equal ASE's ``get_rdf``
   (the LAMMPS normalisation); the partials add up to the total (g = Σ c_a c_b g_ab);
   the running coordination numbers of a perfect fcc crystal are 12, 18 and 42 at its
   first three shells, also with r_max beyond half the cell; an ideal gas has g = 1.
3. MSD. The FFT algorithm equals the definition; unwrapping recovers trajectories that
   cross the cell many times; ballistic motion gives v²t² exactly; Brownian particles
   with known diffusion coefficients (isotropic, and anisotropic per direction) give D
   back within 3 %; a uniform drift is removed.

Run: python validation/md.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.geometry.rdf import get_rdf
from ase.io import read, write

from lumacryst.analysis.md import msd, msd_direct, msd_fft, rdf, unwrap
from lumacryst.io.trajectory import TrajectoryReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_md import frames, lammps_dump, variable_xdatcar

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def reading() -> bool:
    ok = True
    images = frames(30)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = {"extended XYZ": tmp / "md.extxyz", "XDATCAR": tmp / "XDATCAR",
                 "ASE .traj": tmp / "md.traj", "LAMMPS dump": tmp / "dump.lammpstrj"}  # fmt: skip
        for name, path in files.items():
            if name == "LAMMPS dump":
                lammps_dump(path, images)
            else:
                write(path, images, format="vasp-xdatcar" if name == "XDATCAR" else None)
            reader = TrajectoryReader(path)
            fmt = {"LAMMPS dump": "lammps-dump-text", "XDATCAR": "vasp-xdatcar"}.get(name)
            ref = read(path, index=":", format=fmt)
            order = np.random.default_rng(1).permutation(len(ref))
            worst = max(
                max(np.abs(reader[k].positions - ref[k].positions).max(),
                    np.abs(reader[k].cell[:] - ref[k].cell[:]).max())
                for k in order
            )  # fmt: skip
            same = all(reader[k].get_chemical_symbols() == ref[k].get_chemical_symbols()
                       for k in order)  # fmt: skip
            ok &= check(f"{name}: 30 frames, random order", "ASE sequential read",
                        f"max difference {worst:.1e} Å", worst < 1e-5 and same)  # fmt: skip
        vc = frames(6)
        for k, a in enumerate(vc):
            a.set_cell(a.cell[:] * (1 + 0.02 * k), scale_atoms=True)
        reader = TrajectoryReader(variable_xdatcar(tmp / "XDATCAR_npt", vc))
        worst = max(np.abs(reader[k].cell.lengths() - vc[k].cell.lengths()).max()
                    for k in range(6))  # fmt: skip
        ok &= check("variable-cell XDATCAR", "cell of each frame", f"max difference {worst:.1e} Å",
                    len(reader) == 6 and worst < 1e-5)  # fmt: skip
    return ok


def rdfs() -> bool:
    ok = True
    a = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(3)
    a.rattle(0.1, seed=5)
    res = rdf([a], rmax=8.0, nbins=160)
    worst = max(np.abs(res.g["total"] - get_rdf(a, 8.0, 160)[0]).max(),
                *(np.abs(res.g[f"{x}-{y}"] - get_rdf(a, 8.0, 160, elements=(x, y))[0]).max()
                  for x, y in (("Na", "Na"), ("Na", "Cl"), ("Cl", "Cl"))))  # fmt: skip
    ok &= check("NaCl 3×3×3, rattled: total and partials", "ASE get_rdf",
                f"max difference {worst:.1e}", worst < 1e-10)  # fmt: skip
    total = 0.25 * (res.g["Na-Na"] + res.g["Cl-Cl"]) + 0.5 * res.g["Na-Cl"]
    err = np.abs(total - res.g["total"]).max()
    ok &= check("sum rule g = Σ c_a c_b g_ab", "exact", f"{err:.1e}", err < 1e-10)

    cu = bulk("Cu", "fcc", a=3.6, cubic=True)  # 4 atoms: r_max far beyond half the cell
    res = rdf([cu], rmax=6.0, nbins=600)
    shells = [3.6 / np.sqrt(2), 3.6, 3.6 * np.sqrt(1.5)]
    n = [np.interp(r + 0.05, res.r, res.coordination["total"]) for r in shells]
    ok &= check("fcc coordination at 3 shells (r_max = 1.7 × cell)", "12, 18, 42",
                ", ".join(f"{x:.2f}" for x in n), np.allclose(n, [12, 18, 42]))  # fmt: skip

    rng = np.random.default_rng(2)
    gas = [Atoms("Ar2000", positions=rng.random((2000, 3)) * 30.0, cell=[30.0] * 3, pbc=True)
           for _ in range(3)]  # fmt: skip
    g = rdf(gas, rmax=10.0, nbins=20).g["total"][5:]
    ok &= check("ideal gas (2000 random atoms, 3 frames)", "g = 1 within 3 %",
                f"{g.min():.3f} – {g.max():.3f}", np.abs(g - 1).max() < 0.03)  # fmt: skip
    return ok


def msds() -> bool:
    ok = True
    rng = np.random.default_rng(3)
    x = rng.normal(size=(500, 20, 3)).cumsum(axis=0)
    err = np.abs(msd_fft(x) - msd_direct(x)).max() / msd_direct(x).max()
    ok &= check("FFT MSD vs the definition", "same", f"relative {err:.1e}", err < 1e-10)

    v = np.array([0.37, -0.81, 0.12])
    t = np.arange(400)
    traj = (t[:, None] * v)[:, None, :] + rng.random((1, 10, 3)) * 4
    cells = np.tile(np.diag([4.0, 3.0, 5.0]), (400, 1, 1))
    wrapped = traj % np.array([4.0, 3.0, 5.0])
    u = unwrap(wrapped, cells)
    err_u = np.abs((u - u[0]) - (traj - traj[0])).max()
    res = msd(u, 1000.0, {"all": np.arange(10)}, remove_drift=False)
    err_b = np.abs(res.msd["all"] - (v @ v) * t**2).max() / ((v @ v) * t[-1] ** 2)
    ok &= check("ballistic motion across 100 cells", "exact unwrapping, MSD = v²t²",
                f"{err_u:.1e} Å, relative {err_b:.1e}", err_u < 1e-9 and err_b < 1e-9)  # fmt: skip

    d_true, dt, n, nf = 0.5, 2.0, 2000, 2000
    walk = rng.normal(0, np.sqrt(2 * d_true * dt / 1000), size=(nf, n, 3)).cumsum(axis=0)
    box = 25.0
    u = unwrap(walk % box, np.tile(np.eye(3) * box, (nf, 1, 1)))
    d = msd(u, dt, {"all": np.arange(n)}).diffusion["all"].d
    ok &= check("Brownian, D = 0.5 Å²/ps (2000 atoms, wrapped)", "0.500 within 3 %",
                f"{d:.4f}", abs(d - d_true) / d_true < 0.03)  # fmt: skip

    dx = np.array([0.6, 0.2, 0.0])
    walk = rng.normal(0, 1, size=(nf, n, 3)) * np.sqrt(2 * dx * dt / 1000)
    walk = walk.cumsum(axis=0)
    got = [msd(walk, dt, {"all": np.arange(n)}, dims=k).diffusion["all"].d for k in "xyz"]
    good = abs(got[0] - 0.6) < 0.018 and abs(got[1] - 0.2) < 0.006 and abs(got[2]) < 1e-12
    ok &= check("anisotropic D (x, y, z) = 0.6, 0.2, 0", "within 3 %",
                ", ".join(f"{g:.4f}" for g in got), good)  # fmt: skip

    drift = walk + (np.arange(nf) * 0.01)[:, None, None]
    d0 = msd(walk, dt, {"all": np.arange(n)}).diffusion["all"].d
    d1 = msd(drift, dt, {"all": np.arange(n)}).diffusion["all"].d
    ok &= check("uniform drift removed", f"{d0:.4f}", f"{d1:.4f}", abs(d1 - d0) < 1e-9)
    return ok


def main() -> int:
    ok = reading() & rdfs() & msds()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<32}  {ours:<36}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
