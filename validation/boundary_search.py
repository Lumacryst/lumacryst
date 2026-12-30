"""Does the grain-boundary search find the right structures and energies? (R49a)

* **The cell** holds the same boundary twice: every candidate's two boundaries are images of
  each other (checked by an inversion that maps the crystal onto itself).
* **The perfect crystal** has no boundary energy: two grains of equal orientation.
* **The coherent twin** with EMT, against a twin built layer by layer without this code.
* **EAM files**: energies, forces and stresses equal those of ASE's own EAM calculator.
* **Published energies**, with Mishin's copper potential (Cu_mishin1.eam.alloy), when a folder
  of LAMMPS potentials is given in LUMACRYST_LAMMPS_POTENTIALS: the normal kites of
  Σ5 (310)[001], 0.9047 J/m², and of Σ5 (210)[001], 0.951 J/m² (Frolov, Olmsted, Asta and
  Mishin, Nat. Commun. 4, 1899 (2013)), and the twin, 22.2 mJ/m² (Mishin et al., Phys. Rev. B
  63, 224106 (2001)).

Run: python validation/boundary_search.py   (exit status 1 on failure)
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from lumacryst.analysis import boundary_search as bs
from lumacryst.analysis.calculators import model_key
from lumacryst.builders.boundaries import grain_boundary
from lumacryst.core.data import Structure

PASS: list[bool] = []


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<58} {got:>22}  (want {want})", flush=True)


def opened(a, axis, sigma, plane, symbol="Cu"):
    crystal = Structure.from_ase(bulk(symbol, cubic=True, a=a))
    atoms, _report = grain_boundary(crystal, axis=axis, sigma=sigma, plane=plane)
    return atoms.to_ase() if hasattr(atoms, "to_ase") else atoms


def is_centred(atoms) -> bool:
    """Whether some inversion maps the crystal onto itself."""
    from scipy.spatial import cKDTree

    frac = atoms.get_scaled_positions() % 1.0 % 1.0
    tree = cKDTree(frac, boxsize=1.0)
    reach = 1e-4
    for other in frac:
        image = (frac[0] + other - frac) % 1.0 % 1.0
        if (tree.query(image)[0] < reach).all():
            return True
    return False


def twin_by_hand(a: float) -> float:
    """The coherent {111} twin of EMT copper from a stacking of 12 + 12 layers (J/m²), the
    distance along the normal relaxed."""
    from ase.filters import UnitCellFilter
    from ase.optimize import FIRE

    side, gap = a / np.sqrt(2), a / np.sqrt(3)
    cell = side * np.array([[1, 0, 0], [0.5, np.sqrt(3) / 2, 0]])
    letters = [k % 3 for k in range(12)] + [(-k) % 3 for k in range(12)]
    spots = [(k * (cell[0] + cell[1]) / 3)[:2] for k in range(3)]
    atoms = Atoms("Cu24", positions=[[*spots[s], k * gap] for k, s in enumerate(letters)],
                  cell=[[*cell[0]], [*cell[1]], [0, 0, 24 * gap]], pbc=True)  # fmt: skip
    atoms = atoms * (2, 2, 1)
    atoms.calc = EMT()
    FIRE(UnitCellFilter(atoms, mask=[0, 0, 1, 0, 0, 0]), logfile=None).run(fmax=0.002, steps=300)
    perfect = bulk("Cu", a=a) * (3, 3, 3)
    perfect.calc = EMT()
    excess = atoms.get_potential_energy() - len(atoms) * perfect.get_potential_energy() / 27
    return excess / (2 * 4 * np.linalg.norm(np.cross(cell[0], cell[1]))) * bs.EV_A2


def main() -> int:
    warnings.simplefilter("ignore")
    print("The cell")
    plan = bs.read_grains(opened(3.61, (0, 0, 1), 5, (2, 1, 0)))
    centred = all(
        is_centred(bs.candidate(plan, shift, h * plan.spacing, m * plan.nearest)[0])
        for shift, h, m in (((0, 0), 0, 0.7), ((0.3, 0.15), 0.5, 0.6), ((0.71, 0.4), 0, 0.88))
    )
    check("two copies of one boundary, whatever the shift", str(centred), "True", centred)
    same = bs.Plan(plan.symbol, (plan.lattices[0],) * 2, plan.sides, plan.normal, plan.nearest,
                   plan.spacing, plan.per_plane, plan.thickness, (1, 1))  # fmt: skip
    atoms, _n = bs.candidate(same, (0.0, 0.0), 0.0)
    atoms.calc = EMT()
    alone = bulk("Cu", a=3.61) * (3, 3, 3)
    alone.calc = EMT()
    gamma = (atoms.get_potential_energy() - len(atoms) * alone.get_potential_energy() / 27) / (
        2 * plan.area) * bs.EV_A2  # fmt: skip
    check("equal grains: no boundary (J/m²)", f"{gamma:.1e}", "0", abs(gamma) < 1e-6)

    print("EMT")
    twin = bs.search(bs.read_grains(opened(3.61, (1, 1, 1), 3, (1, 1, 1)), spacing=1.3), "emt",
                     keep=4)  # fmt: skip
    by_hand = twin_by_hand(3.61 * twin.scale)
    check("coherent twin against one built layer by layer (J/m²)",
          f"{twin.best.energy:.5f}", f"{by_hand:.5f}",
          abs(twin.best.energy - by_hand) < 3e-4)  # fmt: skip
    tilt = bs.search(bs.read_grains(opened(3.61, (0, 0, 1), 5, (2, 1, 0)), spacing=1.5), "emt",
                     keep=6)  # fmt: skip
    check("Σ5 (210): never worse than joined without a shift", f"{tilt.best.energy:.4f}",
          f"<= {tilt.first:.4f}", tilt.best.energy <= tilt.first + 1e-6)  # fmt: skip

    folder = os.environ.get("LUMACRYST_LAMMPS_POTENTIALS", "")
    file = Path(folder) / "Cu_mishin1.eam.alloy"
    if not folder or not file.is_file():
        print("Skipped the EAM checks: set LUMACRYST_LAMMPS_POTENTIALS to LAMMPS's potentials")
        print(f"{sum(PASS)}/{len(PASS)} checks passed")
        return 0 if all(PASS) else 1

    print("EAM files against ASE's calculator")
    from ase.calculators.eam import EAM

    from lumacryst.analysis.eam_calculator import EamCalculator

    for name, other in (("Cu_mishin1.eam.alloy", 0), ("CuNi.eam.alloy", 28),
                        ("CuZr_mm.eam.fs", 40), ("Cu_u3.eam", 0)):  # fmt: skip
        atoms = bulk("Cu", cubic=True, a=3.75) * (2, 3, 2)
        atoms.rattle(0.1, seed=2)
        if other:
            atoms.numbers[::3] = other
        ours, ases = atoms.copy(), atoms.copy()
        ours.calc, ases.calc = EamCalculator(file.parent / name), EAM(potential=str(
            file.parent / name))  # fmt: skip
        off = max(abs(ours.get_potential_energy() - ases.get_potential_energy()),
                  np.abs(ours.get_forces() - ases.get_forces()).max(),
                  np.abs(ours.get_stress() - ases.get_stress()).max())  # fmt: skip
        check(name, f"{off:.1e}", "< 1e-9", off < 1e-9)

    print("Published energies, Mishin's copper (J/m²)")
    key = model_key(file)
    for label, plane, axis, sigma, want in (
        ("Σ5 (310)[001], normal kites", (3, 1, 0), (0, 0, 1), 5, 0.9047),
        ("Σ3 (111), coherent twin", (1, 1, 1), (1, 1, 1), 3, 0.0222),
    ):
        got = bs.search(bs.read_grains(opened(3.615, axis, sigma, plane)), key, keep=6)
        check(label, f"{got.best.energy:.4f}", f"{want}", abs(got.best.energy - want) < 2e-3)
    got = bs.search(bs.read_grains(opened(3.615, (0, 0, 1), 5, (2, 1, 0))), key, keep=8)
    check("Σ5 (210)[001], normal kites: joined and relaxed", f"{got.first:.4f}", "0.951",
          abs(got.first - 0.951) < 2e-3)  # fmt: skip
    check("Σ5 (210)[001]: the best is no worse", f"{got.best.energy:.4f}", "<= 0.951",
          got.best.energy < 0.951)  # fmt: skip
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    return 0 if all(PASS) else 1


if __name__ == "__main__":
    sys.exit(main())
