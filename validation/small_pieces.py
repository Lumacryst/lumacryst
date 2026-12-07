"""Validation of the energy–strain elastic route (K01), CHILL+ (N04) and the
magnetic anisotropy bookkeeping (L04).

* Elastic constants from energies: EMT copper against the stress route and against
  the bulk modulus of an equation-of-state fit; hcp against the hexagonal relations.
* CHILL+: the bond correlations of the two ices against their exact values (−1 for a
  staggered bond, −1/9 for an eclipsed one), the two ices named with thermal
  disorder, and a slab of ice with an interface.
* Anisotropy: a uniaxial model returns its constant, in the units reported.

Run:  python validation/small_pieces.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def strained(atoms, strain):
    from lumacryst.analysis.elastic import deformation_from_strain

    cell = atoms.copy()
    cell.set_cell(cell.cell[:] @ deformation_from_strain(strain).T, scale_atoms=True)
    cell.calc = EMT()
    return cell


def elastic_checks() -> bool:
    from lumacryst.analysis import elastic as el
    from lumacryst.analysis.eos import EosPoint
    from lumacryst.analysis.eos import fit as eos_fit
    from lumacryst.core.data import Structure

    ok = True
    for name, atoms in (("fcc Cu", bulk("Cu", "fcc", a=3.5898, cubic=True)),
                        ("hcp Cu", bulk("Cu", "hcp", a=2.5371, c=4.1485))):  # fmt: skip
        if "hcp" in name:  # relax c/a roughly so the reference is near equilibrium
            from ase.filters import FrechetCellFilter
            from ase.optimize import BFGS

            atoms.calc = EMT()
            BFGS(FrechetCellFilter(atoms), logfile=None).run(fmax=1e-4, steps=200)
            atoms.calc = None
        zero = np.zeros((3, 3))
        strains, energies = [zero], [strained(atoms, zero).get_potential_energy()]
        for _name, strain in el.energy_deformations():
            cell = strained(atoms, strain)
            strains.append(el.green_lagrange(atoms.cell[:], cell.cell[:]))
            energies.append(cell.get_potential_energy())
        by_energy = el.fit_energy(strains, energies, atoms.get_volume(), Structure.from_ase(atoms))
        pairs = []
        for f in el.deformations():
            cell = atoms.copy()
            cell.set_cell(cell.cell[:] @ f.T, scale_atoms=True)
            cell.calc = EMT()
            pairs.append(el.StrainStress(el.green_lagrange(atoms.cell[:], cell.cell[:]),
                                         cell.get_stress(voigt=False) * el.EV_A3_GPA))  # fmt: skip
        by_stress = el.fit(pairs, Structure.from_ase(atoms))
        worst = float(np.abs(by_energy.c_sym - by_stress.c_sym).max())
        ok &= check(f"{name}: Cij from 85 energies against Cij from 24 stresses",
                    "within 1.5 GPa everywhere",
                    f"largest difference {worst:.2f} GPa (C11 {by_energy.c_sym[0, 0]:.1f} / "
                    f"{by_stress.c_sym[0, 0]:.1f})", worst < 1.5)  # fmt: skip
        if "fcc" in name:
            points = []
            for scale in np.linspace(0.97, 1.03, 9):
                cell = atoms.copy()
                cell.set_cell(cell.cell[:] * scale, scale_atoms=True)
                cell.calc = EMT()
                points.append(EosPoint(cell.get_volume(), cell.get_potential_energy(), len(cell)))
            b0 = eos_fit(points).b0
            k = (by_energy.c_sym[0, 0] + 2 * by_energy.c_sym[0, 1]) / 3
            ok &= check("... (C11 + 2 C12) / 3 against B0 of an E(V) fit", f"{b0:.2f} GPa ± 1 %",
                        f"{k:.2f} GPa", abs(k / b0 - 1) < 0.01)  # fmt: skip
        else:
            c = by_energy.c  # before symmetrising: the relations must come out of the fit
            hexagonal = max(abs(c[0, 0] - c[1, 1]), abs(c[3, 3] - c[4, 4]), abs(c[0, 2] - c[1, 2]),
                            abs(c[5, 5] - (c[0, 0] - c[0, 1]) / 2))  # fmt: skip
            ok &= check("... hexagonal relations before symmetrising (C66 = (C11 − C12)/2 …)",
                        "within 1 GPa", f"{hexagonal:.2f} GPa", hexagonal < 1.0)  # fmt: skip
    return ok


def chill_checks() -> bool:
    from lumacryst.analysis import chill

    ok = True
    rng = np.random.default_rng(0)
    cubic = bulk("O", "diamond", a=6.37, cubic=True) * (3, 3, 3)
    hexagonal = bulk("ZnS", "wurtzite", a=4.51, c=4.51 * np.sqrt(8 / 3)) * (4, 4, 3)
    hexagonal.set_chemical_symbols(["O"] * len(hexagonal))
    for name, atoms, label, last in (("cubic ice (diamond net of O)", cubic, "cubic ice", -1.0),
                                     ("hexagonal ice (lonsdaleite net)", hexagonal,
                                      "hexagonal ice", -1 / 9)):  # fmt: skip
        _m, _n, c = chill.bond_correlations(atoms)
        ordered = np.sort(c, axis=1)
        exact = max(np.abs(ordered[:, :3] + 1).max(), np.abs(ordered[:, 3] - last).max())
        ok &= check(f"{name}: bond correlations", f"three at −1, the fourth at {last:.4f}",
                    f"off by at most {exact:.1e}", exact < 1e-6)  # fmt: skip
        for sigma in (0.0, 0.1, 0.15):
            shaken = atoms.copy()
            shaken.positions += rng.normal(0.0, sigma, shaken.positions.shape)
            share = float((chill.chill_plus(shaken) == chill.LABELS.index(label)).mean())
            ok &= check(f"... named {label}, oxygens moved {sigma} Å", "≥ 95 %",
                        f"{100 * share:.1f} %", share >= 0.95)  # fmt: skip
    slab = hexagonal.copy()
    slab.center(vacuum=8.0, axis=2)
    codes = chill.chill_plus(slab)
    z = slab.positions[:, 2]
    surface = (z < z.min() + 1.5) | (z > z.max() - 1.5)
    ok &= check("a slab of hexagonal ice: surface molecules are not bulk ice",
                "none of them; all the inside",
                f"{int((codes[surface] == 1).sum())} of {int(surface.sum())}; "
                f"{100 * (codes[~surface] > 0).mean():.0f} % of the inside named ice",
                not (codes[surface] == 1).any() and (codes[~surface] > 0).mean() > 0.6)  # fmt: skip
    return ok


def anisotropy_checks() -> bool:
    from lumacryst.analysis import anisotropy

    k1 = 0.85e-3
    axes = [(0, 0, 1), (1, 0, 0), (0, 1, 0), (1, 1, 1), (1, 0, 2)]
    runs = [(a, -123.456 + k1 * (1 - (np.array(a) / np.linalg.norm(a))[2] ** 2)) for a in axes]
    r = anisotropy.analyse(runs, n_atoms=6, n_magnetic=2, area=7.5)
    per_area = k1 * 1.602176634e-19 / (7.5e-20) * 1e3
    ok = check(
        "uniaxial model E = E₀ + K₁ sin²θ: easy axis, K₁, hard − easy",
        "[0 0 1], 0.8500 meV, 0.8500 meV",
        f"{r.easy.label}, {1e3 * r.k1:.4f} meV, {1e3 * r.mae:.4f} meV",
        r.easy.axis == (0, 0, 1) and max(abs(r.k1 - k1), abs(r.mae - k1)) < 1e-12,
    )
    ok &= check("... per area of film, from eV/Å² to mJ/m²", f"{per_area:.4f} mJ/m²",
                next(line.strip().split(" mJ")[0] + " mJ/m²" for line in r.summary().splitlines()
                     if "mJ/m²" in line),
                f"{per_area:.4f} mJ/m²" in r.summary())  # fmt: skip
    return ok


def main() -> int:
    ok = elastic_checks()
    ok &= chill_checks()
    ok &= anisotropy_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<36}  {ours:<44}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
