"""Do the DeePMD files work in DeePMD-kit and LAMMPS? (R58)

Everything LumaCryst writes for a Deep Potential is run for real, on a small copper-nickel
set labelled with EMT, by a DeePMD-kit in an environment of its own:

* **train, freeze, test**: ``train_all.sh`` as written trains two small models; the errors
  LumaCryst reads from ``dp test``'s files equal the ones ``dp test`` prints;
* **the virial's sign**: the labels are −dE/dε, found by straining the cell in EMT, and the
  models' virial falls in line with them;
* **the calculator**: forces and stress of a frozen model are the derivatives of its energy;
  its energies on the test set are those ``dp test`` wrote;
* **LAMMPS**: ``pair_style deepmd`` with both models, from LAMMPS Inputs, starts at the energy
  the calculator gives, and the deviation in ``model_devi.out`` equals the one computed here
  from the two calculators, frame by frame.

Needs LUMACRYST_DEEPMD_PYTHON, the Python of an environment with ``deepmd-kit[torch,lmp]``;
without it this says so and stops. CI runs it in its own workflow (deepmd.yml).

Run: python validation/deepmd.py   (exit status 1 on failure)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read

from lumacryst.analysis import calculators as c
from lumacryst.analysis import deepmd_calculator as dp
from lumacryst.analysis import ml_errors
from lumacryst.analysis import new_structures as ns
from lumacryst.io import deepmd_files as df
from lumacryst.io import lammps_inputs as li

PASS: list[bool] = []


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<62} {got:>24}  (want {want})", flush=True)


def labelled(count: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        atoms = bulk("Cu", cubic=True) * (2, 2, 2)
        atoms.symbols[rng.choice(32, 8 * (k % 3), replace=False)] = "Ni"
        strain = np.eye(3) * rng.uniform(-0.03, 0.04) + rng.uniform(-0.01, 0.01, (3, 3))
        atoms.set_cell(atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True)
        atoms.rattle(0.06, seed=100 * seed + k)
        atoms = atoms[rng.permutation(32)]
        atoms.calc = EMT()
        info = {"config_type": f"Ni{8 * (k % 3)}", "REF_energy": atoms.get_potential_energy(),
                "REF_stress": atoms.get_stress(voigt=False).ravel()}  # fmt: skip
        forces = atoms.get_forces()
        atoms.calc = None
        atoms.info, atoms.arrays["REF_forces"] = info, forces
        out.append(atoms)
    return out


def strained(atoms, i: int, j: int, h: float, calc) -> float:
    e = np.eye(3)
    e[i, j] += h
    out = atoms.copy()
    out.set_cell(atoms.cell.array @ e, scale_atoms=True)
    out.calc = calc
    return float(out.get_potential_energy())


def run(python: Path, folder: Path) -> None:
    bins = str(python.parent)
    env = {**os.environ, "PATH": bins + os.pathsep + os.environ["PATH"], "CUDA_VISIBLE_DEVICES": ""}
    cuda = subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()"
                           "['purelib'])"], capture_output=True, text=True, check=True)  # fmt: skip
    library = Path(cuda.stdout.strip()) / "nvidia" / "cuda_runtime" / "lib"
    env["LD_LIBRARY_PATH"] = str(library)  # the LAMMPS wheel links it, GPU or none

    train, test = labelled(60, 1), labelled(9, 2)
    settings = df.DeepmdSettings(rcut=5.0, embedding=(8, 16, 32), axis_neuron=4,
                                 fitting=(48, 48), steps=4000, models=2)  # fmt: skip
    df.write_deepmd(train, test, folder / "set", settings)
    print("Training two small models with train_all.sh", flush=True)
    done = subprocess.run(["bash", "train_all.sh"], cwd=folder / "set", env=env, check=False,
                          capture_output=True, text=True)  # fmt: skip
    log = done.stdout + done.stderr
    models = [folder / "set" / f"model_{k}.pth" for k in (1, 2)]
    check("train_all.sh trains, freezes and tests both", f"exit {done.returncode}", "exit 0",
          done.returncode == 0 and all(m.is_file() for m in models))  # fmt: skip
    if done.returncode:
        print(log[-3000:])
        return
    parity = ml_errors.from_deepmd(folder / "set" / "model_2")
    said = {k: [float(x) for x in re.findall(rf"{k}\s*:\s*([\d.e+-]+)", log)]
            for k in ("Energy RMSE/Natoms", "Force  RMSE")}  # fmt: skip
    ours = (parity.energy.stats()["rmse"] / 1000, parity.forces.stats()["rmse"] / 1000)
    theirs = (said["Energy RMSE/Natoms"][-1], said["Force  RMSE"][-1])
    check("energy and force RMSE read back", f"{ours[0]:.5f}, {ours[1]:.5f}",
          f"{theirs[0]:.5f}, {theirs[1]:.5f}", np.allclose(ours, theirs, rtol=1e-4))  # fmt: skip
    check("errors by config type", ", ".join(sorted(set(parity.energy.kinds))), "Ni0, Ni16, Ni8",
          set(parity.energy.kinds) == {"Ni0", "Ni8", "Ni16"})  # fmt: skip

    atoms = train[1]
    label = -atoms.get_volume() * atoms.info["REF_stress"].reshape(3, 3)[0, 0]
    direct = -(strained(atoms, 0, 0, 1e-4, EMT()) - strained(atoms, 0, 0, -1e-4, EMT())) / 2e-4
    check("the virial of a label is −dE/dε", f"{label:.4f} eV", f"{direct:.4f}",
          abs(label - direct) < 1e-3)  # fmt: skip
    virial = parity.stress
    keep = np.arange(len(virial.reference)) % 6 < 3
    slope = float(np.corrcoef(virial.reference[keep], virial.predicted[keep])[0, 1])
    check("the model's virials follow the labels", f"r = {slope:.3f}", "above 0.8", slope > 0.8)

    dp.set_python(python)
    calcs = [c.make(c.model_key(m)) for m in models]
    atoms = train[2].copy()
    atoms.info = {}
    atoms.calc = calcs[0]
    forces, stress = atoms.get_forces(), atoms.get_stress(voigt=False)
    h, moved = 1e-3, atoms.copy()
    moved.calc = calcs[0]
    ends = []
    for sign in (1, -1):
        moved.positions[5, 1] = atoms.positions[5, 1] + sign * h
        ends.append(moved.get_potential_energy())
    check("force = −dE/dx", f"{forces[5, 1]:.6f} eV/Å", f"{-(ends[0] - ends[1]) / (2 * h):.6f}",
          abs(forces[5, 1] + (ends[0] - ends[1]) / (2 * h)) < 1e-4)  # fmt: skip
    slope = (strained(atoms, 2, 2, 1e-3, calcs[0]) - strained(atoms, 2, 2, -1e-3, calcs[0])) / 2e-3
    slope /= atoms.get_volume()
    check("stress = dE/dε / V", f"{stress[2, 2]:.7f} eV/Å³", f"{slope:.7f}",
          abs(stress[2, 2] - slope) < 1e-5)  # fmt: skip
    here = sorted(float(calcs[1].get_potential_energy(f)) / 32 * 1000 for f in test)
    there = sorted(parity.energy.predicted)
    off = float(np.abs(np.subtract(here, there)).max())
    check(
        "energies of the test set, here and in dp test", f"{off:.1e} meV/atom", "< 1e-3", off < 1e-3
    )

    cell = bulk("Cu", cubic=True) * (2, 2, 2)
    cell.symbols[[3, 9]] = "Ni"
    cell.rattle(0.03, seed=5)
    where = folder / "runs" / "300K"
    li.write(cell, where, li.LammpsSettings(
        task="nvt", pair_style="deepmd", potential=" ".join(map(str, models)), timestep_fs=0.5,
        run_time=0.2, dump_every=0.005, temperature=300.0, elements=("Ni", "Cu"),
        thermo_every=10))  # fmt: skip
    done = subprocess.run([str(python.parent / "lmp"), "-in", li.SCRIPT_NAME], cwd=where, env=env,
                          check=False, capture_output=True, text=True)  # fmt: skip
    check("LAMMPS runs the script with both models", f"exit {done.returncode}", "exit 0",
          done.returncode == 0)  # fmt: skip
    if done.returncode:
        print((done.stdout + done.stderr)[-3000:])
        return
    frames = read(where / li.DUMP_NAME, index=":")
    first = next(
        line.split() for line in done.stdout.splitlines() if line.split()[:2] == ["0", "0"]
    )
    own = float(calcs[0].get_potential_energy(frames[0]))
    check("energy of the first step", f"{float(first[3]):.5f} eV", f"{own:.5f}",
          abs(float(first[3]) - own) < 1e-3)  # fmt: skip
    told = ns.read_runs(folder / "runs")[0]
    off = float(np.abs(ns.deviation(frames, calcs) - told.largest).max())
    check(f"the deviation of {len(frames)} frames, here and in model_devi.out", f"{off:.1e} eV/Å",
          "< 1e-4", len(frames) == 41 and off < 1e-4)  # fmt: skip
    middle = float(np.median(told.largest))
    chosen = ns.choose([told], 5, 0.0, middle * 1.001, gap=3)
    check("structures chosen below the median deviation", str(len(chosen.frames)), "2 to 5",
          2 <= len(chosen.frames) <= 5 and chosen.candidates >= 20)  # fmt: skip


if __name__ == "__main__":
    python = os.environ.get(dp.ENV, "")
    if not python:
        print(f"Skipped: set {dp.ENV} to the Python of an environment with deepmd-kit[torch,lmp]")
        sys.exit(0)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["LUMACRYST_CONFIG_DIR"] = str(Path(tmp) / "config")
        try:
            run(Path(python), Path(tmp))
        finally:
            dp.shutdown()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if PASS and all(PASS) else 1)
