"""Are the GPUMD inputs right? (R57)

GPUMD needs an NVIDIA GPU, which neither this workspace nor CI has, so the inputs
are not run here. They are checked against what can be checked without it:

* **the manual's grammar** (gpumd.org, read 25 Dec 2026): every line of every
  run.in written (all six tasks; a slab; held atoms; velocities kept) uses a
  keyword the manual lists, with the number and kind of parameters its syntax gives
  (ensembles: nve none; nvt_* three; npt_* three plus 3, 7 or 13; couplings ≥ 1;
  minimize with the box only under FIRE; deform as component and Å per step pairs,
  each component once; fix a group; dump_xyz an interval and a file); minimize comes
  after potential, and every run starts with an ensemble;
* **the LAMMPS writer for the same task**: the same number of steps in each stage,
  the same temperature, pressure, time step and coupling times (LAMMPS damps over
  100 and 1000 steps; GPUMD's T_coup and p_coup count steps);
* **the deform rate**: the box grows by exactly the final strain over the loading
  run, so the engineering strain rate is the one asked for;
* **model.xyz** reads back with ASE's extended XYZ reader: positions, pbc, masses,
  velocities in Å/fs (ASE's units converted), and group 1 for held atoms;
* **make_curve.py** is run on a thermo.out made for the purpose (GPUMD's 18
  columns, with the equilibration rows first) and gives back the strain and stress
  put in, stress being minus the pressure.

Done when one of the owner's cluster runs per task agrees with the same task in
LAMMPS with the same NEP model.

Run: python validation/gpumd_inputs.py   (exit status 1 on failure)
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ase import units
from ase.build import bulk, fcc111
from ase.constraints import FixAtoms
from ase.io import read

from lumacryst.io import gpumd_inputs as gi
from lumacryst.io import lammps_inputs as li

PASS: list[bool] = []
COMPONENTS = {"xx", "yy", "zz", "xy", "xz", "yz"}


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<64} {got:>18}  (want {want})")


def number(text) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def grammar(text: str) -> list[str]:
    """The lines of a run.in that break the manual's syntax, with the reason."""
    errors, seen_potential, in_run = [], False, False
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].split()
        if not line:
            continue
        key, args = line[0], line[1:]
        ok = True
        if key == "potential":
            ok = 1 <= len(args) <= 2 and (len(args) == 1 or args[1] in ("x", "y", "z"))
            seen_potential = True
        elif key == "velocity":
            ok = (len(args) == 1 and number(args[0])) or (
                len(args) == 3 and args[1] == "seed" and args[2].isdigit()
            )
        elif key == "time_step":
            ok = 1 <= len(args) <= 2 and all(number(a) and float(a) >= 0 for a in args)
        elif key == "ensemble":
            name, rest = args[0], args[1:]
            if name == "nve":
                ok = not rest
            elif name.startswith("nvt_"):
                ok = len(rest) == 3 and all(map(number, rest)) and float(rest[2]) >= 1
            elif name in ("npt_ber", "npt_scr"):
                ok = len(rest) in (6, 10, 16) and all(map(number, rest))
                ok = ok and float(rest[2]) >= 1 and float(rest[-1]) >= 1
            else:
                ok = False
            in_run = True
        elif key == "minimize":
            ok = seen_potential and len(args) in (3, 4, 5) and args[0] in ("sd", "fire")
            ok = ok and number(args[1]) and args[2].isdigit()
            ok = ok and (len(args) == 3 or args[0] == "fire")  # the box only with FIRE
        elif key == "deform":
            pairs = list(zip(args[::2], args[1::2], strict=False))
            ok = len(args) % 2 == 0 and pairs and all(c in COMPONENTS and number(v)
                                                       for c, v in pairs)  # fmt: skip
            ok = ok and len({c for c, _v in pairs}) == len(pairs)
        elif key == "fix":
            ok = 1 <= len(args) <= 2 and all(a.isdigit() for a in args)
        elif key == "dump_thermo":
            ok = len(args) == 1 and args[0].isdigit() and int(args[0]) >= 1
        elif key == "dump_xyz":
            ok = len(args) >= 2 and args[0].isdigit() and int(args[0]) >= 1
        elif key == "run":
            ok = len(args) == 1 and args[0].isdigit() and int(args[0]) >= 1 and in_run
            in_run = False
        else:
            ok = False
        if key in ("time_step", "fix", "deform", "dump_thermo", "dump_xyz", "run") and not (
                in_run or key == "time_step" or key == "run"):  # fmt: skip
            ok = False  # these belong to a run, after its ensemble
        if not ok:
            errors.append(f"line {n}: {raw.strip()}")
    return errors


def settings(task, **kw):
    base = {"pair_style": "nep", "potential": "nep.txt", "run_time": 2.0, "equilibrate": 1.0,
            "strain_rate": 5e8, "max_strain": 0.05, "timestep_fs": 1.0}  # fmt: skip
    return li.LammpsSettings(task=task, **{**base, **kw})


def grammar_checks() -> None:
    print("run.in against the manual's grammar")
    print("-" * 104)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((4, 4, 4))
    slab = fcc111("Pt", (3, 4, 4), vacuum=10.0, orthogonal=True)
    held = slab.copy()
    held.set_constraint(FixAtoms(indices=list(range(12))))
    moving = cu.copy()
    moving.set_velocities(np.random.default_rng(1).normal(0, 0.01, (len(cu), 3)))
    cases = [
        ("minimise, atoms", cu, settings("minimise")),
        ("minimise, box iso", cu, settings("minimise", relax_cell=True)),
        ("minimise, box aniso", cu, settings("minimise", relax_cell=True, cell_freedom="aniso")),
        ("NVT", cu, settings("nvt")),
        ("NVT, velocities kept", moving, settings("nvt")),
        ("NVE, slab with held atoms", held, settings("nve")),
        ("NPT iso", cu, settings("npt", barostat="iso")),
        ("NPT aniso, slab", slab, settings("npt", barostat="aniso")),
        ("NPT triclinic", bulk("Cu", "fcc", a=3.61).repeat(4), settings("npt", barostat="tri")),
        ("tensile, sides free", cu, settings("tensile", axis="z")),
        ("tensile, sides held", cu, settings("tensile", sides_free=False)),
        ("shear xz", cu, settings("shear", plane="xz")),
        ("NVT, slab with held atoms", held, settings("nvt")),
    ]
    for label, atoms, s in cases:
        text = gi.script(atoms, s)
        errors = grammar(text)
        check(f"{label}: every line in the manual's syntax", f"{len(errors)} errors", "0",
              not errors)  # fmt: skip
        for e in errors:
            print("        ", e)
    print()


def against_lammps() -> None:
    print("Against the LAMMPS writer for the same task")
    print("-" * 104)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((4, 4, 4))
    for task in ("nvt", "npt", "nve", "tensile", "shear"):
        s = settings(task, barostat="aniso", temperature=450.0, pressure=0.5, timestep_fs=2.0)
        if task == "shear":
            s = settings(task, temperature=450.0, timestep_fs=2.0)
        lam, gpu = li.script(cu, s), gi.script(cu, s)
        runs = [int(line.split()[1]) for line in gpu.splitlines() if line.startswith("run ")]
        lam_runs = [int(line.split()[1]) for line in lam.splitlines() if line.startswith("run ")]
        check(f"{task}: steps in each stage", " + ".join(map(str, runs[:-1])),
              " + ".join(map(str, lam_runs)), runs[:-1] == lam_runs)  # fmt: skip
        ens = next(line.split() for line in gpu.splitlines() if line.startswith("ensemble")
                   and "nve" not in line) if task != "nve" else None  # fmt: skip
        if ens:
            ok = float(ens[2]) == 450.0 and float(ens[3]) == 450.0 and float(ens[4]) == 100
            check(f"{task}: temperature and its coupling (100 steps)", " ".join(ens[2:5]),
                  "450 450 100", ok)  # fmt: skip
            if ens[1].startswith("npt") and task == "npt":
                ok = ens[5] == "0.5" and ens[-1] == "1000"
                check(f"{task}: pressure and its coupling (1000 steps)",
                      f"{ens[5]} … {ens[-1]}", "0.5 … 1000", ok)  # fmt: skip
        dt = next(line.split()[1] for line in gpu.splitlines() if line.startswith("time_step"))
        check(f"{task}: time step", f"{dt} fs", "2 fs", dt == "2")
    print()


def deform_rate() -> None:
    print("The deform rate")
    print("-" * 104)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((5, 4, 3))
    for task, kw, length in (("tensile", {"axis": "y"}, cu.cell[1, 1]),
                             ("shear", {"plane": "xz"}, cu.cell[2, 2])):  # fmt: skip
        s = settings(task, **kw)
        text = gi.script(cu, s)
        per_step = float(next(line.split()[2] for line in text.splitlines()
                              if line.startswith("deform")))  # fmt: skip
        _eq, main = li.steps_of(s)
        strain = per_step * main / length
        ok = abs(strain - s.max_strain) < 1e-6 * s.max_strain + 1e-12
        check(f"{task}: box change over the loading / length", f"{strain:.9f}",
              f"{s.max_strain:g}", ok)  # fmt: skip
    print()


def model_and_curve() -> None:
    print("model.xyz and make_curve.py")
    print("-" * 104)
    slab = fcc111("Pt", (3, 4, 4), vacuum=10.0, orthogonal=True)
    slab.set_constraint(FixAtoms(indices=list(range(12))))
    v = np.random.default_rng(2).normal(0, 0.02, (len(slab), 3))
    slab.set_velocities(v)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.xyz"
        path.write_text(gi.model_text(slab, velocities=True))
        back = read(path, format="extxyz")
        check("positions read back", f"{np.abs(back.positions - slab.positions).max():.1e} Å",
              "< 1e-9", np.allclose(back.positions, slab.positions, atol=1e-9))  # fmt: skip
        check("pbc read back", str(back.pbc.tolist()), "[True, True, False]",
              back.pbc.tolist() == [True, True, False])  # fmt: skip
        check("masses read back", f"{np.abs(back.get_masses() - slab.get_masses()).max():.1e}",
              "< 1e-5", np.allclose(back.get_masses(), slab.get_masses(), atol=1e-5))  # fmt: skip
        want = slab.get_velocities() * units.fs
        check("velocities in Å/fs", f"{np.abs(back.arrays['vel'] - want).max():.1e}", "< 1e-12",
              np.allclose(back.arrays["vel"], want, atol=1e-12))  # fmt: skip
        groups = back.arrays["group"]
        check("held atoms are group 1", f"{int(groups.sum())} of {len(groups)}", "12",
              groups[:12].tolist() == [1] * 12 and not groups[12:].any())  # fmt: skip

        cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((4, 4, 4))
        s = settings("tensile", axis="x", thermo_every=100)
        out = li.write(cu, Path(tmp) / "run", replace_program(s))
        script = out.folder / gi.CURVE_SCRIPT
        eq, main = li.steps_of(s)
        n_eq, n_load = eq // 100, main // 100
        rows = np.zeros((n_eq + n_load, 18))
        rows[:, 9] = 14.44  # ax
        rows[:n_eq, 3] = 0.01  # Pxx while equilibrating
        strain = np.linspace(0.0, 0.05, n_load)
        rows[n_eq:, 9] = 14.44 * (1 + strain)
        rows[n_eq:, 3] = -100.0 * strain  # tension: negative pressure
        np.savetxt(out.folder / "thermo.out", rows)
        subprocess.run([sys.executable, str(script)], cwd=out.folder, check=True)
        got = np.loadtxt(out.folder / gi.CURVE_NAME)
        check("make_curve.py: strain after the equilibration rows",
              f"{np.abs(got[:, 0] - strain).max():.1e}", "< 1e-7",
              len(got) == n_load and np.allclose(got[:, 0], strain, atol=1e-7))  # fmt: skip
        off = np.abs(got[:, 1] - 100 * strain).max()
        check("make_curve.py: stress = −Pxx, in GPa", f"{off:.1e}", "< 1e-6", off < 1e-6)
        mine = gi.curve(out.folder / "thermo.out", s, skip=n_eq)
        off = np.abs(mine - got).max()
        check("the in-app reader agrees with make_curve.py", f"{off:.1e}", "< 1e-7", off < 1e-7)
    print()


def replace_program(s):
    from dataclasses import replace

    return replace(s, program="gpumd")


if __name__ == "__main__":
    grammar_checks()
    against_lammps()
    deform_rate()
    model_and_curve()
    print(f"{sum(PASS)}/{len(PASS)} checks passed (GPUMD itself not run: no GPU here)")
    sys.exit(0 if all(PASS) else 1)
