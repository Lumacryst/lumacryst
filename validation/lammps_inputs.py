"""Validation of LAMMPS inputs (R56) by running them in LAMMPS.

Every folder here is written by ``lumacryst.io.lammps_inputs`` and run by LAMMPS as
written; the numbers are read from LAMMPS's own log, dump and stress-strain files
and compared with ASE's calculators on the same potential files (EAM, Tersoff),
which share no code with LAMMPS. Needs the ``lmp`` program (``LUMACRYST_LMP``,
else the PATH) and the potentials that come with LAMMPS (``LUMACRYST_LAMMPS_POTENTIALS``:
a folder holding Cu_mishin1.eam.alloy, CuNi.eam.alloy and Si.tersoff). Without them
it says so and stops, passing. LAMMPS is GPL: it is run as a separate program here
and is no dependency of LumaCryst.

1. **The data file and the type order.** A rattled, strained Cu-Ni alloy in a
   triclinic cell, with the types in the reverse of the order of appearance: the
   energy LAMMPS reports at step 0 equals ASE's EAM energy, and the pressure tensor
   has ASE's principal values (the box is rotated, the physics must not be).
2. **Tersoff, a many-body style.** The same for rattled silicon in the primitive
   (triclinic) cell; the relaxed diamond crystal has Tersoff's -4.63 eV/atom.
3. **Box relaxation** of copper from a = 3.70 Å, with the cell free as one scale
   and as a full triclinic cell: the lattice constant is the minimum of an equation
   of state fitted to ASE's EAM energies, to 0.002 Å.
4. **Held atoms in a slab.** A Cu(100) slab with its bottom layer held, minimised
   and run at 300 K: the held atoms do not move at all, the free ones do, and the
   vacuum stays (shrink-wrapped boundary).
5. **NVT and NVE.** The mean temperature over the second half of an NVT run is the
   one asked for, to 5 %; NVE conserves energy to 1e-4 eV per atom.
6. **NPT** at 0 GPa and 300 K: the mean pressure is zero to 0.1 GPa and the
   crystal has expanded from its 0 K volume by a plausible 0.5-2.5 %.
7. **Tensile test** along [100] at 1 K: the slope of ``stress_strain.txt`` is
   Young's modulus E100 = (C11 - C12)(C11 + 2 C12)/(C11 + C12) from ASE's elastic
   constants, to 5 %; with the sides held it is C11.
8. **Shear test** in xy: the slope is C44, to 5 %.

Run: python validation/lammps_inputs.py   (exit status 1 on failure)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

rows: list[tuple[str, str, str, bool]] = []
GPA = 160.21766208  # eV/Å^3 in GPa


def check(name, reference, ours, good) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def tools() -> tuple[str | None, Path | None]:
    lmp = os.environ.get("LUMACRYST_LMP") or shutil.which("lmp")
    folder = os.environ.get("LUMACRYST_LAMMPS_POTENTIALS")
    return lmp, Path(folder) if folder else None


class Runner:
    def __init__(self, lmp: str, potentials: Path, tmp: Path):
        self.lmp, self.potentials, self.tmp = lmp, potentials, tmp

    def __call__(self, name: str, atoms, **settings) -> Path:
        from lumacryst.io import lammps_inputs as li

        folder = self.tmp / name
        files = settings.pop("files")
        settings["potential"] = " ".join(str(self.potentials / f) for f in files.split())
        li.write(atoms, folder, li.LammpsSettings(**settings))
        done = subprocess.run([self.lmp, "-in", li.SCRIPT_NAME, "-screen", "none"],
                              cwd=folder, capture_output=True, text=True, timeout=1800,
                              env={**os.environ, "OMP_NUM_THREADS": "1"})  # fmt: skip
        if done.returncode != 0:
            log = (folder / "log.lammps").read_text(errors="replace")[-2000:]
            raise RuntimeError(f"{name}: LAMMPS failed\n{done.stderr[-1500:]}\n{log}")
        return folder


def thermo(folder: Path) -> list[dict[str, float]]:
    """Every thermo row of every run in the log, as dicts."""
    out: list[dict[str, float]] = []
    header = None
    for line in (folder / "log.lammps").read_text().splitlines():
        words = line.split()
        if words[:1] == ["Step"]:
            header = words
            continue
        if header and len(words) == len(header):
            try:
                out.append(dict(zip(header, map(float, words), strict=True)))
            except ValueError:
                header = None
        elif header:
            header = None
    return out


def printed(folder: Path, label: str) -> float:
    for line in (folder / "log.lammps").read_text().splitlines():
        if line.startswith(label):
            return float(line.split(":")[1].split()[0])
    raise RuntimeError(f"{label} not printed")


def pressure_tensor(row) -> np.ndarray:
    return np.array([[row["Pxx"], row["Pxy"], row["Pxz"]],
                     [row["Pxy"], row["Pyy"], row["Pyz"]],
                     [row["Pxz"], row["Pyz"], row["Pzz"]]]) / 1.0e4  # fmt: skip


def ase_pressure(atoms) -> np.ndarray:
    from ase.stress import voigt_6_to_full_3x3_stress

    return -voigt_6_to_full_3x3_stress(atoms.get_stress()) * GPA


def dump_positions(path: Path) -> np.ndarray:
    lines = path.read_text().splitlines()
    n = int(lines[3])
    start = next(i for i, ln in enumerate(lines) if ln.startswith("ITEM: ATOMS")) + 1
    table = np.array([ln.split() for ln in lines[start : start + n]])
    order = np.argsort(table[:, 0].astype(int))
    return table[order][:, 3:6].astype(float)


def slope(folder: Path, lo: float, hi: float) -> float:
    data = np.loadtxt(folder / "stress_strain.txt", comments="#")
    strain, stress = data[:, 1], data[:, 2]
    keep = (strain >= lo) & (strain <= hi)
    return float(np.polyfit(strain[keep], stress[keep], 1)[0])


def single_point(run, name, atoms, calc, order, files, style, de=2e-5, dp=0.001) -> bool:
    """LAMMPS at step 0 against ASE: energy within ``de`` eV/atom, principal pressures
    within ``dp`` GPa."""
    folder = run(name, atoms, task="minimise", max_iterations=1, pair_style=style,
                 files=files, elements=tuple(order))  # fmt: skip
    first = thermo(folder)[0]
    ours = first["PotEng"] / len(atoms)
    probe = atoms.copy()
    probe.calc = calc
    ref = probe.get_potential_energy() / len(atoms)
    ok = check(f"{name}: energy at step 0", f"ASE {ref:.6f} eV/atom",
               f"{ours:.6f} eV/atom", abs(ours - ref) < de)  # fmt: skip
    p_lmp = np.sort(np.linalg.eigvalsh(pressure_tensor(first)))
    p_ase = np.sort(np.linalg.eigvalsh(ase_pressure(probe)))
    ok &= check(f"{name}: principal pressures", "ASE " + " ".join(f"{p:.4f}" for p in p_ase),
                " ".join(f"{p:.4f}" for p in p_lmp) + " GPa",
                np.max(np.abs(p_lmp - p_ase)) < dp)  # fmt: skip
    return ok


def data_and_types(run, pots) -> bool:
    from ase.build import bulk
    from ase.calculators.eam import EAM
    from ase.calculators.tersoff import Tersoff

    strain = np.eye(3) + np.array([[0.01, 0.02, 0], [0, -0.01, 0.015], [0, 0, 0.005]])
    cu = bulk("Cu", "fcc", a=3.62).repeat((3, 3, 3))
    cu.set_cell(cu.cell.array @ strain, scale_atoms=True)
    cu.rattle(0.05, seed=3)
    ok = single_point(run, "Cu triclinic", cu, EAM(potential=str(pots / "Cu_mishin1.eam.alloy")),
                      ["Cu"], "Cu_mishin1.eam.alloy", "eam/alloy")  # fmt: skip

    # The type order: Ni first though Cu comes first. ASE and LAMMPS interpolate this
    # file's tables differently (pure Ni already differs by 1e-4 eV/atom), so the
    # tolerance is wider; swapped types would be far outside it.
    rng = np.random.default_rng(7)
    alloy = bulk("Cu", "fcc", a=3.58).repeat((3, 3, 3))
    alloy.symbols[rng.choice(np.arange(1, len(alloy)), len(alloy) // 2, replace=False)] = "Ni"
    alloy.set_cell(alloy.cell.array @ strain, scale_atoms=True)
    alloy.rattle(0.05, seed=3)
    cuni = EAM(potential=str(pots / "CuNi.eam.alloy"))
    ok &= single_point(run, "CuNi, types Ni Cu", alloy, cuni, ["Ni", "Cu"], "CuNi.eam.alloy",
                       "eam/alloy", de=2e-4, dp=0.03)  # fmt: skip
    swapped = alloy.copy()
    swapped.symbols = ["Ni" if x == "Cu" else "Cu" for x in alloy.get_chemical_symbols()]
    gap = abs(_energy(swapped, cuni) - _energy(alloy, cuni))
    ok &= check("CuNi, types swapped (control)", "far from the energy above",
                f"{gap:.3f} eV/atom away", gap > 0.01)  # fmt: skip

    si = bulk("Si", "diamond", a=5.45).repeat((2, 2, 2))
    si.rattle(0.04, seed=5)
    tersoff = Tersoff.from_lammps(str(pots / "Si.tersoff"))
    ok &= single_point(run, "Si Tersoff", si, tersoff, ["Si"], "Si.tersoff", "tersoff")
    folder = run("Si relaxed", bulk("Si", "diamond", a=5.40), task="minimise",
                 relax_cell=True, pair_style="tersoff", files="Si.tersoff")  # fmt: skip
    e = printed(folder, "Energy per atom")
    a = (8 * printed(folder, "Volume per atom")) ** (1 / 3)
    ok &= check("Si Tersoff relaxed", "Tersoff 1988: -4.63 eV/atom, a = 5.432 A",
                f"{e:.4f} eV/atom, a = {a:.4f} A",
                abs(e + 4.63) < 0.005 and abs(a - 5.432) < 0.003)  # fmt: skip
    return ok


def _energy(atoms, calc) -> float:
    probe = atoms.copy()
    probe.calc = calc
    return probe.get_potential_energy() / len(atoms)


def ase_copper(pots):
    """a0 and C11, C12, C44 (GPa) of the Mishin Cu potential, from ASE."""
    from ase.build import bulk
    from ase.calculators.eam import EAM
    from ase.eos import EquationOfState

    calc = EAM(potential=str(pots / "Cu_mishin1.eam.alloy"))
    volumes, energies = [], []
    for a in np.linspace(3.58, 3.65, 9):
        c = bulk("Cu", "fcc", a=a, cubic=True)
        c.calc = calc
        volumes.append(c.get_volume())
        energies.append(c.get_potential_energy())
    v0, _e0, _b = EquationOfState(volumes, energies).fit()
    a0 = v0 ** (1 / 3)
    eps = 0.002

    def stress(strain):
        c = bulk("Cu", "fcc", a=a0, cubic=True)
        c.set_cell(c.cell.array @ (np.eye(3) + strain), scale_atoms=True)
        c.calc = calc
        return c.get_stress() * GPA  # Voigt; positive in tension

    up = stress(np.diag([eps, 0, 0]))
    down = stress(np.diag([-eps, 0, 0]))
    c11 = (up[0] - down[0]) / (2 * eps)
    c12 = (up[1] - down[1]) / (2 * eps)
    shear = np.zeros((3, 3))
    shear[1, 0] = eps  # x displaced in proportion to y: engineering strain eps
    c44 = (stress(shear)[5] - stress(-shear)[5]) / (2 * eps)
    return a0, c11, c12, c44


def copper(run, pots) -> bool:
    from ase.build import bulk, fcc100
    from ase.constraints import FixAtoms

    a0, c11, c12, c44 = ase_copper(pots)
    pot = {"files": "Cu_mishin1.eam.alloy", "pair_style": "eam/alloy"}
    ok = True
    for freedom, start in (("iso", bulk("Cu", "fcc", a=3.70, cubic=True).repeat(2)),
                           ("tri", bulk("Cu", "fcc", a=3.70))):  # fmt: skip
        folder = run(f"Cu relax {freedom}", start, task="minimise", relax_cell=True,
                     cell_freedom=freedom, **pot)  # fmt: skip
        a = (4 * printed(folder, "Volume per atom")) ** (1 / 3)
        ok &= check(f"Cu box/relax ({freedom})", f"ASE EOS a0 = {a0:.4f} A", f"{a:.4f} A",
                    abs(a - a0) < 0.002)  # fmt: skip

    slab = fcc100("Cu", (3, 3, 5), a=a0, vacuum=8.0)
    z = slab.positions[:, 2]
    held = np.flatnonzero(z < z.min() + 0.5)
    slab.set_constraint(FixAtoms(indices=held))
    free = np.setdiff1d(np.arange(len(slab)), held)
    for task in ("minimise", "nvt"):
        folder = run(f"Cu(100) slab {task}", slab, task=task, run_time=1.0, **pot)
        after = dump_positions(folder / "final.dump")
        step = after - slab.positions
        step[:, :2] -= np.round(step[:, :2] / np.diag(slab.cell)[:2]) * np.diag(slab.cell)[:2]
        moved_held = np.abs(step[held]).max()
        moved_free = np.linalg.norm(step[free], axis=1).max()
        rows_ = thermo(folder)
        height = after[:, 2].max() - after[:, 2].min()
        ok &= check(f"Cu(100) slab, held layer ({task})", "held: no motion; free: moves",
                    f"held {moved_held:.1e} A, free up to {moved_free:.3f} A, "
                    f"slab {height:.2f} A thick",
                    moved_held < 1e-6 and moved_free > 1e-3 and height < 10
                    and len(rows_) > 0)  # fmt: skip

    crystal = bulk("Cu", "fcc", a=a0, cubic=True).repeat(4)
    folder = run("Cu NVT", crystal, task="nvt", temperature=300, run_time=10.0,
                 dump_every=0, **pot)  # fmt: skip
    t = np.array([r["Temp"] for r in thermo(folder)])
    mean_t = t[len(t) // 2 :].mean()
    ok &= check("Cu NVT, 300 K", "mean T 300 K +- 5 %", f"{mean_t:.1f} K",
                abs(mean_t - 300) < 15)  # fmt: skip
    folder = run("Cu NVE", crystal, task="nve", temperature=300, run_time=5.0, dump_every=0,
                 **pot)  # fmt: skip
    e = np.array([r["TotEng"] for r in thermo(folder)]) / len(crystal)
    drift = np.abs(e - e[0]).max()
    ok &= check("Cu NVE", "energy kept to 1e-4 eV/atom", f"{drift:.1e} eV/atom", drift < 1e-4)

    folder = run("Cu NPT", crystal, task="npt", temperature=300, pressure=0.0,
                 run_time=20.0, dump_every=0, **pot)  # fmt: skip
    rs = thermo(folder)
    half = rs[len(rs) // 2 :]
    p = np.mean([r["Press"] for r in half]) / 1.0e4
    v = np.mean([r["Volume"] for r in half]) / len(crystal)
    expansion = v / (a0**3 / 4) - 1
    ok &= check("Cu NPT, 0 GPa, 300 K", "<P> = 0 +- 0.1 GPa; V up 0.5-2.5 %",
                f"<P> = {p:+.3f} GPa; V up {100 * expansion:.2f} %",
                abs(p) < 0.1 and 0.005 < expansion < 0.025)  # fmt: skip

    e100 = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12)
    test = {"temperature": 1.0, "equilibrate": 0.5, "strain_rate": 1e9, "max_strain": 0.008,
            "dump_every": 0, **pot}  # fmt: skip
    folder = run("Cu tensile", crystal, task="tensile", axis="x", **test)
    k = slope(folder, 0.0005, 0.007)
    ok &= check("Cu tensile [100], sides free", f"E100 = {e100:.1f} GPa (ASE)", f"{k:.1f} GPa",
                abs(k / e100 - 1) < 0.05)  # fmt: skip
    folder = run("Cu tensile held", crystal, task="tensile", axis="z", sides_free=False, **test)
    k = slope(folder, 0.0005, 0.007)
    ok &= check("Cu tensile [001], sides held", f"C11 = {c11:.1f} GPa (ASE)", f"{k:.1f} GPa",
                abs(k / c11 - 1) < 0.05)  # fmt: skip
    folder = run("Cu shear", crystal, task="shear", plane="xy", **test)
    k = slope(folder, 0.0005, 0.007)
    ok &= check("Cu shear xy", f"C44 = {c44:.1f} GPa (ASE)", f"{k:.1f} GPa",
                abs(k / c44 - 1) < 0.05)  # fmt: skip
    return ok


def main() -> int:
    lmp, pots = tools()
    needed = ("Cu_mishin1.eam.alloy", "CuNi.eam.alloy", "Si.tersoff")
    if not lmp or pots is None or not all((pots / f).is_file() for f in needed):
        print("Skipped: needs lmp (LUMACRYST_LMP or the PATH) and LAMMPS's potentials "
              f"folder (LUMACRYST_LAMMPS_POTENTIALS) with {', '.join(needed)}.")  # fmt: skip
        return 0
    with tempfile.TemporaryDirectory() as t:
        run = Runner(lmp, pots, Path(t))
        ok = data_and_types(run, pots) & copper(run, pots)
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<48}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
