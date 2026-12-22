"""Validation for the machine-learned-potential tools (R01-R03).

R01 training set
1. **Strains are the strains asked for.** Volume cells have V/V0 = (1 + s)^3 for each
   s of the recipe; shear cells have a symmetric strain within the bound.
2. **Rattling has the spread asked for.** The displacements of each rattle family
   have a standard deviation within 5 % of sigma (2 %, 5 %, 10 % of the
   nearest-neighbour distance).
3. **One vacancy per symmetry-distinct site.** Copper has one kind of site and rock
   salt two (pymatgen's symmetrised structure agrees); each vacancy cell is one atom
   short.
4. **Surfaces** are at least the thickness asked for, with the vacuum asked for.

R02 training files
5. **Round trip.** The MACE train.xyz read back by ASE carries the reference energies,
   forces and stresses to 1e-8.
6. **GPUMD's sign.** For copper compressed by 4 % (EMT), the virial written in
   train.xyz is positive on the diagonal, as GPUMD's manual says a compressed cell's
   is, and equals -V sigma; the energy is the reference energy.
7. **LAMMPS types follow the model's element order** (Na type 1, Cl type 2 for a
   model trained on Na, Cl), with the masses.

R03 errors
8. Offsets built into predictions come back: +2 meV/atom in energy exactly, Gaussian
   force noise of 50 meV/Å within 3 %, a constant stress offset exactly.
9. GPUMD's files are read in the documented column order (prediction first).
10. A calculator evaluated against its own reference has no error.

Concentrated alloys, MD frames and fine-tuning (17 Dec 2026)
11. **Compositions stay in their box and reach its edges.** For Nb, Mo, Ta, W each at
    5-35 at% (30 cells of 54 atoms), every cell is inside the ranges to one atom, and
    each element reaches both ends of its range to within one atom.
12. **Vegard volumes.** The equiatomic NbMoTaW cell, scaled from ASE's reference
    W lattice, has a = 3.232 Å; the measured lattice constant is 3.213 Å (Senkov et
    al., Intermetallics 19, 698 (2011)): within 1 %, as Vegard's law usually is for
    these bcc refractory alloys.
13. **Vacancies in a disordered cell**: 2 per element, not one per atom.
14. **MD runs are kept whole when split**: no run has frames on both sides.
15. **Fine-tuning commands are MACE's own**: every generated command is parsed by
    mace-torch's argument parser into the foundation model, multihead setting and
    replay data intended (skipped where mace-torch is not installed).

Run here on 17 Dec 2026 with mace-torch 0.3.17 on two CPU cores (not part of this
script, which must run in minutes): a Cu set of 43 structures labelled with EMT went
through Training Files to a MACE model trained from scratch (25 epochs, 6.7 min;
test RMSE 359 meV/atom, 75 meV/Å) and to MACE-MP-0 small fine-tuned naively
(2 epochs, batch 1: validation RMSE 98 meV/atom, 83 meV/Å, from 2678 and 224 before
fine-tuning). The trained model then relaxed a rattled Cu cell (BFGS, 15 steps to
0.02 eV/Å) and ran NVT MD in the app, and its in-app test errors equalled
mace_eval_configs' to the digits printed.

Run: python validation/ml_potentials.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read, write

from lumacryst.analysis import ml_errors as me
from lumacryst.builders import training_set as ts
from lumacryst.io import ml_training as mt

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def _with_emt(atoms):
    x = atoms.copy()
    x.calc = EMT()
    results = {"energy": x.get_potential_energy(), "forces": x.get_forces(),
               "stress": x.get_stress(voigt=False)}  # fmt: skip
    out = x.copy()
    out.info = dict(atoms.info)
    out.info["REF_energy"] = float(results["energy"])
    out.arrays["REF_forces"] = results["forces"]
    out.info["REF_stress"] = results["stress"].ravel()
    return out


def training_set() -> bool:
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from lumacryst.core.data import Structure

    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    recipe = ts.Recipe(rattle_count=8)
    t = ts.generate(cu, recipe)
    cell = cu.repeat(t.supercell)
    v0 = cell.get_volume()
    ratios = sorted(f.get_volume() / v0 for f in t.frames if f.info["config_type"] == "volume")
    want = sorted((1 + s) ** 3 for s in recipe.volume_strains if s)
    ok = check("volume cells V/V0", "(1+s)^3", f"{len(ratios)} cells",
               np.allclose(ratios, want, atol=1e-12))  # fmt: skip
    worst = 0.0
    for f in t.frames:
        if f.info["config_type"] == "shear":
            strain = np.linalg.solve(cell.cell.array, f.cell.array) - np.eye(3)
            worst = max(worst, float(np.abs(strain - strain.T).max()), 0.0)
            ok &= bool(np.abs(strain).max() <= recipe.shear_max + 1e-12)
    ok &= check("shear strains symmetric, within ±2 %", "asymmetry 0", f"{worst:.1e}",
                worst < 1e-12)  # fmt: skip
    nn = 3.61 / np.sqrt(2)
    for fraction in recipe.rattle_fractions:
        moves = np.concatenate([f.positions - cell.positions for f in t.frames
                                if f.info["config_type"] == "rattle"
                                and f.info["sigma"] == round(fraction * nn, 4)])  # fmt: skip
        ok &= check(f"rattle spread, {fraction:.0%} of the nn distance",
                    f"{fraction * nn:.4f} Å", f"{moves.std():.4f}",
                    abs(moves.std() / (fraction * nn) - 1) < 0.05)  # fmt: skip
    for crystal, label in ((cu, "Cu"), (bulk("NaCl", "rocksalt", a=5.64, cubic=True), "NaCl")):
        made = ts.generate(crystal, ts.Recipe(families=("vacancy",), vacancy_rattles=0))
        sym = SpacegroupAnalyzer(Structure.from_ase(crystal.repeat(made.supercell)).to_pymatgen())
        distinct = len(sym.get_symmetrized_structure().equivalent_sites)
        n = len(crystal.repeat(made.supercell))
        ok &= check(f"vacancies, {label}", f"{distinct} sites, {n - 1} atoms each",
                    f"{len(made.frames)}, {sorted({len(f) for f in made.frames})}",
                    len(made.frames) == distinct
                    and all(len(f) == n - 1 for f in made.frames))  # fmt: skip
    slabs = [f for f in t.frames if f.info["config_type"] == "surface" and "sigma" not in f.info]
    gaps, thick = [], []
    for slab in slabs[::2]:
        normal = np.cross(slab.cell[0], slab.cell[1])
        normal /= np.linalg.norm(normal)
        h = slab.positions @ normal
        thick.append(np.ptp(h))
        gaps.append(slab.cell[2] @ normal - np.ptp(h))
    ok &= check("surfaces: thickness ≥ 8 Å, vacuum 12 Å",
                "≥ 8, 12", f"{min(thick):.2f}, {min(gaps):.2f}-{max(gaps):.2f}",
                min(thick) >= 8.0 - 1e-6 and np.allclose(gaps, 12.0, atol=1e-6))  # fmt: skip
    return ok


def training_files() -> bool:
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    frames = []
    for s in (-0.04, 0.0, 0.03):
        x = cu.copy()
        x.set_cell(cu.cell.array * (1 + s), scale_atoms=True)
        x.rattle(0.03, seed=int(100 * (s + 1)))
        x.info["config_type"] = "volume"
        frames.append(_with_emt(x))
    folder = Path(tempfile.mkdtemp())
    mt.write_mace(frames[:2], frames[2:], folder / "mace")
    back = read(folder / "mace" / "train.xyz", index=":")
    worst = max(max(abs(a.info["REF_energy"] - b.info["REF_energy"]),
                    float(np.abs(a.arrays["REF_forces"] - b.arrays["REF_forces"]).max()),
                    float(np.abs(np.asarray(a.info["REF_stress"]).ravel()
                                 - b.info["REF_stress"]).max()))
                for a, b in zip(back, frames[:2], strict=True))  # fmt: skip
    ok = check("MACE train.xyz read back", "same values", f"largest difference {worst:.1e}",
               worst < 1e-8)  # fmt: skip
    squeezed = frames[0]
    text = mt.nep_frame(squeezed).splitlines()[1]
    virial = np.array(text.split('virial="')[1].split('"')[0].split(), float).reshape(3, 3)
    expected = -squeezed.get_volume() * np.asarray(squeezed.info["REF_stress"]).reshape(3, 3)
    energy = float(text.split("energy=")[1].split()[0])
    ok &= check("NEP virial of compressed Cu", "positive diagonal, -V sigma",
                f"{np.diag(virial).round(3)}",
                bool(np.all(np.diag(virial) > 0)) and np.allclose(virial, expected, atol=1e-8)
                and abs(energy - squeezed.info["REF_energy"]) < 1e-9)  # fmt: skip
    nacl = bulk("NaCl", "rocksalt", a=5.64)
    _script, data = mt.lammps_run(nacl, "nep", "nep.txt", ["Na", "Cl"])
    block = data.split("Masses")[1].split("Atoms")[0].splitlines()
    masses = [ln.split("#")[0].split() for ln in block if ln.split("#")[0].strip()]
    ok &= check("LAMMPS types in the model's order", "1 Na (22.99), 2 Cl (35.45)",
                ", ".join(f"{t} {float(m):.2f}" for t, m in masses),
                masses[0][0] == "1" and abs(float(masses[0][1]) - 22.99) < 0.01
                and masses[1][0] == "2" and abs(float(masses[1][1]) - 35.45) < 0.01)  # fmt: skip
    return ok


def errors() -> bool:
    rng = np.random.default_rng(7)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(3)
    frames = []
    for k in range(8):
        x = cu.copy()
        x.rattle(0.05, seed=k)
        x.info["config_type"] = "rattle" if k % 2 else "bulk"
        x = _with_emt(x)
        x.info["P_energy"] = x.info["REF_energy"] + 0.002 * len(x)
        x.arrays["P_forces"] = x.arrays["REF_forces"] + rng.normal(0, 0.05, (len(x), 3))
        x.info["P_stress"] = np.asarray(x.info["REF_stress"]) + 0.0005
        frames.append(x)
    path = Path(tempfile.mkdtemp()) / "pred.xyz"
    write(path, frames, format="extxyz", write_results=False)
    p = me.from_extxyz(path, predicted="P_")
    ok = check("energy offset", "2.000 meV/atom", f"{p.energy.stats()['rmse']:.6f}",
               abs(p.energy.stats()["rmse"] - 2.0) < 1e-6)  # fmt: skip
    ok &= check("force noise", "50 meV/Å", f"{p.forces.stats()['rmse']:.2f}",
                abs(p.forces.stats()["rmse"] / 50 - 1) < 0.03)  # fmt: skip
    ok &= check("stress offset", f"{0.0005 * me.EV_A3_TO_GPA:.6f} GPa",
                f"{p.stress.stats()['mae']:.6f}",
                abs(p.stress.stats()["mae"] - 0.0005 * me.EV_A3_TO_GPA) < 1e-9)  # fmt: skip
    folder = Path(tempfile.mkdtemp())
    np.savetxt(folder / "energy_test.out", [[-3.0, -3.1]])
    np.savetxt(folder / "force_test.out", [[1.0, 2.0, 3.0, 1.5, 2.0, 3.0]])
    g = me.from_gpumd(folder)
    ok &= check("GPUMD columns: prediction first", "E 3000 vs 3100 (-), F 1000 vs 1500",
                f"E {-g.energy.predicted[0]:.0f} vs {-g.energy.reference[0]:.0f}, "
                f"F {g.forces.predicted[0]:.0f} vs {g.forces.reference[0]:.0f}",
                g.energy.predicted[0] == -3000 and g.forces.reference[0] == 1500)  # fmt: skip
    exact = me.evaluate(frames[:3], "emt")
    largest = exact.forces.stats()["max"]
    ok &= check("EMT against EMT", "0", f"{largest:.1e} meV/Å",
                exact.energy.stats()["max"] < 1e-6 and largest < 1e-3)  # fmt: skip
    return ok


def alloys() -> bool:
    ok = True
    w = bulk("W", "bcc", a=3.16, cubic=True)
    recipe = ts.Recipe(families=("random alloy",), alloy=ts.parse_alloy(
        "Nb 5-35 Mo 5-35 Ta 5-35 W 5-35"), alloy_cells=30)  # fmt: skip
    alloyed = [f for f in ts.generate(w, recipe).frames if f.info["config_type"] == "random alloy"]
    made = alloyed[::4]  # the as-made cell of each composition (the pure ends are apart)
    one = 100 / len(made[0])
    shares = np.array([[100 * np.mean(np.array(f.get_chemical_symbols()) == e)
                        for e in ("Nb", "Mo", "Ta", "W")] for f in made])  # fmt: skip
    inside = bool(((shares >= 5 - one) & (shares <= 35 + one)).all())
    ok &= check("alloy cells inside 5-35 at%", "all 30", f"{int(inside) * 30}/30", inside)
    reach = bool((shares.min(0) <= 5 + one).all() and (shares.max(0) >= 35 - one).all())
    ok &= check("each element reaches 5 and 35 at%", "within 1 atom",
                f"min {shares.min(0).round(1).tolist()}", reach)  # fmt: skip
    equi = bulk("W", "bcc", a=3.16, cubic=True).repeat((2, 2, 2))
    symbols = ["Nb", "Mo", "Ta", "W"] * 4
    scaled = ts._decorated(equi, symbols)
    a = (2 * scaled.get_volume() / len(scaled)) ** (1 / 3)
    ok &= check("Vegard a of NbMoTaW", "3.213 Å (measured)", f"{a:.3f} Å",
                abs(a - 3.2134) / 3.2134 < 0.01)  # fmt: skip
    cell = bulk("W", "bcc", a=3.22, cubic=True).repeat((3, 3, 3))
    mixed = np.array(["Nb", "Mo", "Ta", "W"] * 14)[: len(cell)]
    np.random.default_rng(0).shuffle(mixed)
    cell.set_chemical_symbols(list(mixed))
    got = ts.generate(cell, ts.Recipe(families=("vacancy",), vacancy_rattles=0))
    ok &= check("vacancies in a random 54-atom cell", "2 per element = 8",
                str(len(got.frames)), len(got.frames) == 8)  # fmt: skip
    frames = []
    for run in range(5):
        for step in range(10):
            f = Atoms("Cu", cell=np.eye(3) * 3, pbc=True)
            f.info = {"config_type": "melt", "run": f"run{run}", "frame": step}
            frames.append(f)
    train, test = ts.split(frames, 0.2, seed=1)
    mixed_runs = {f.info["run"] for f in train} & {f.info["run"] for f in test}
    ok &= check("MD runs split whole", "no run on both sides",
                f"{len(mixed_runs)} mixed, {len(test)} test frames", not mixed_runs)  # fmt: skip
    return ok & _finetune_parses()


def _finetune_parses() -> bool:
    import importlib.util

    if importlib.util.find_spec("mace") is None:
        print("(mace-torch is not installed: the fine-tuning commands are not parsed)")
        return True
    from mace.tools import build_default_arg_parser

    parser = build_default_arg_parser()
    ok = True
    expected = {
        "medium": (True, None),
        "medium-omat-0": (True, "omat"),
        "mace-matpes-pbe-0": (True, "matpes_pbe"),
        "medium-mpa-0": (False, None),
    }
    for name, (multihead, replay) in expected.items():
        command = mt.mace_command(mt.MaceSettings(foundation=name), True)
        args = parser.parse_args([c.replace("'", "") for c in command[1:]])
        good = (args.foundation_model == name and args.multiheads_finetuning == multihead
                and args.pt_train_file == replay)  # fmt: skip
        ok &= check(f"MACE parses fine-tuning {name}", f"multihead {multihead}, {replay}",
                    f"{args.multiheads_finetuning}, {args.pt_train_file}", good)  # fmt: skip
    return ok


def main() -> int:
    ok = training_set() & training_files() & errors() & alloys()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<30}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
