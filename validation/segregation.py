"""Are segregation energies, embrittlement and coverage right? (R61)

Checked against routes that do not use the scan's own code, on a Σ5 (210) [001] boundary
of copper with silver and nickel (EMT; unrelaxed where the comparison is exact):

* **the distinct sites** against brute force: silver is put on every copper atom near the
  boundary in turn. Atoms the scan calls equal must have equal energies, and no energy may
  be missing from the scan's list (to 0.1 meV: the built cell is symmetric to 1e-5 Å);
* **a second site inside the grain** has a segregation energy of zero;
* **the potency and the work of separation**: Rice and Wang's potency over the area equals
  the change in the work of separation, computed by opening the boundary that already
  holds the solute (R24) and never touching the segregation formula;
* **the interaction of a pair** against the four energies it is defined by;
* **McLean's isotherm** against Monte Carlo: solute atoms on independent sites with these
  energies exchange with an ideal reservoir at the bulk concentration;
* **the saddle point** the module's text warns of: with the nudge the clean copper
  boundary relaxes lower than without it.

Still open: published values, which need DFT runs. A universal potential cannot stand in
(MACE-MPA-0 gives Ni (111) 2.6 J/m², against about 1.9 from DFT, before any solute). For
Ni Σ5 (210), DFT studies agree that S embrittles and that W, Re and Nb strengthen:
Všianská and Šob, Prog. Mater. Sci. 56, 817 (2011); Razumovskiy et al., Acta Mater. 82, 369
(2015); doi 10.1038/s41598-019-50361-3.

Run: python validation/segregation.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import FIRE

from lumacryst.analysis import segregation as an
from lumacryst.builders import segregation as sg
from lumacryst.builders.boundaries import grain_boundary
from lumacryst.builders.cleave import EV_A2_TO_J_M2, cleave
from lumacryst.core.data import Structure

PASS: list[bool] = []


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<62} {got:>24}  (want {want})")


def energy(atoms) -> float:
    atoms = atoms.copy()
    atoms.info = {}
    atoms.calc = EMT()
    return float(atoms.get_potential_energy())


def boundary():
    copper = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atoms, _ = grain_boundary(copper, axis=(0, 0, 1), sigma=5, plane=(2, 1, 0),
                                  expand_times=3)  # fmt: skip
    return atoms.repeat((2, 1, 1))


def swap(atoms, changes):
    out = atoms.copy()
    symbols = out.get_chemical_symbols()
    for k, element in changes.items():
        symbols[k] = element
    out.set_chemical_symbols(symbols)
    return out


def sites_and_energies() -> None:
    print("Ag at a Cu Σ5 (210) boundary, unrelaxed: sites, potency, work of separation")
    print("-" * 108)
    atoms = boundary()
    middle, every = sg.find_boundary(atoms)
    c = atoms.get_volume() / float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    check("the boundaries of the cell", ", ".join(f"{b / c:.2f} c" for b in every), "0 and 0.50 c",
          len(every) == 2 and abs(middle / c - 0.5) < 0.02
          and min(every[0], c - every[0]) < 0.02 * c)  # fmt: skip
    scan = sg.plan(atoms, "Ag", nudge=0.0)
    ends = an.compute(scan, "emt", relax=False)
    result = an.from_energies(scan.manifest(), ends)
    base = scan.runs[0].atoms
    across = np.cross(base.cell[0], base.cell[1])
    across /= np.linalg.norm(across) * np.sign(across @ base.cell[2])
    c = float(base.cell[2] @ across)
    z = (base.positions @ across) % c
    near = np.flatnonzero(np.abs(z - scan.boundary) <= 3.5)
    brute = {int(k): energy(swap(base, {int(k): "Ag"})) for k in near}
    ours = [ends[f"Ag_gb_{s.label}"] for s in scan.sites]
    lost = max(min(abs(e - o) for o in ours) for e in brute.values())
    check(f"every one of {len(near)} atoms tried has the energy of a listed site",
          f"{1000 * lost:.1e} meV", "< 0.1 meV", lost < 1e-4)  # fmt: skip
    counted = sum(s.multiplicity for s in scan.sites)
    check("the multiplicities add up to those atoms", str(counted), str(len(near)),
          counted == len(near))  # fmt: skip
    inside = np.min([np.abs(z - b - c * np.round((z - b) / c)) for b in every], axis=0)
    second = np.argsort(-inside)[3]
    bulk_run = next(r for r in scan.runs if r.role == "bulk")
    zero = energy(swap(base, {int(second): "Ag"})) - ends[bulk_run.name]
    check("another site inside the grain", f"{1000 * zero:+.3f} meV", "0 ± 1 meV", abs(zero) < 1e-3)

    area = float(np.linalg.norm(np.cross(base.cell[0], base.cell[1])))
    worst = 0.0
    for site in result.sites:
        atom = next(s.atom for s in scan.sites if s.label == site.site)
        held = swap(base, {atom: "Ag"})
        opened, _ = cleave(held, scan.cut, scan.gap)
        work = (energy(opened) - energy(held)) / area * EV_A2_TO_J_M2
        worst = max(worst, abs(work - result.work(site)))
    check("work of separation with Ag on each site, opened directly", f"{worst:.1e} J/m²",
          "< 1e-9", worst < 1e-9)  # fmt: skip
    print()


def pair() -> None:
    print("Ag and Ni on neighbouring sites")
    print("-" * 108)
    scan = sg.plan(boundary(), ["Ag", "Ni"], width=1.8, nudge=0.0)
    result = an.from_energies(scan.manifest(), an.compute(scan, "emt", relax=False))
    base = scan.runs[0].atoms
    e0 = energy(base)
    worst, n = 0.0, 0
    for site in result.of("Ag+Ni"):
        held = next(r for r in scan.runs if r.role == "gb" and r.site == site.site).atoms
        i = held.get_chemical_symbols().index("Ag")
        j = held.get_chemical_symbols().index("Ni")
        direct = (energy(held) + e0 - energy(swap(base, {i: "Ag"}))
                  - energy(swap(base, {j: "Ni"})))  # fmt: skip
        worst, n = max(worst, abs(direct - site.interaction)), n + 1
    check(f"interaction of {n} distinct pairs vs E(ij) + E0 − E(i) − E(j)", f"{worst:.1e} eV",
          "< 1e-5", n > 2 and worst < 1e-5)  # fmt: skip
    print()


def isotherm() -> None:
    print("McLean's isotherm against Monte Carlo")
    print("-" * 108)
    energies, weights = np.array([-0.35, -0.12, 0.05]), np.array([4, 8, 8])
    rng = np.random.default_rng(1)
    share, copies = 0.01, 200
    e = np.tile(np.repeat(energies, weights), copies)
    for t in (400.0, 900.0):
        full = np.zeros(len(e), bool)
        kt = an.KB * t
        mu = kt * np.log(share / (1 - share))
        seen = []
        for sweep in range(1500):
            # fill or empty each site at the ideal solution's exchange potential
            cost = np.where(full, -(e - mu), e - mu)
            full ^= rng.random(len(e)) < np.exp(-np.clip(cost, 0, None) / kt)
            if sweep >= 500:
                seen.append(full.mean())
        mc = float(np.mean(seen))
        ours = float(an.mclean(energies, share, [t], weights)[0])
        check(f"share of the sites at {t:g} K, 1 % in the grain", f"{ours:.4f} vs {mc:.4f}",
              "within 0.002", abs(ours - mc) < 0.002)  # fmt: skip
    high = float(an.mclean(energies, share, [1e9], weights)[0])
    check("with no driving force the boundary is like the grain", f"{high:.4f}", "0.0100",
          abs(high - share) < 1e-5)  # fmt: skip
    print()


def saddle() -> None:
    print("A symmetric boundary on a saddle point")
    print("-" * 108)

    def relaxed(atoms) -> float:
        atoms = atoms.copy()
        atoms.calc = EMT()
        FIRE(atoms, logfile=None).run(fmax=0.02, steps=500)
        return float(atoms.get_potential_energy())

    atoms = boundary()
    plain = relaxed(sg.plan(atoms, "Ag", nudge=0.0).runs[0].atoms)
    nudged = relaxed(sg.plan(atoms, "Ag").runs[0].atoms)
    check("the clean boundary, relaxed with the nudge and without", f"{nudged - plain:+.3f} eV",
          "below 0", nudged < plain - 0.1)  # fmt: skip
    print()


if __name__ == "__main__":
    sites_and_energies()
    pair()
    isotherm()
    saddle()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
