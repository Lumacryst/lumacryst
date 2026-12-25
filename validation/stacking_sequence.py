"""Are stacking faults put into a crystal the faults asked for? (R54)

Checked against things known without the builder:

* **the fault classifier (N02)** names each fcc fault: intrinsic, extrinsic, twin
  boundary (two in a periodic cell, one in a slab) and a multi-layer fault for planes
  of hcp stacking, each over exactly one {111} layer-pair of atoms per fault, and
  nothing else in the cell but fcc;
* **hcp faults** by counting fcc-like planes with template matching: one for I1, two
  for I2, three for E, and the rest hcp;
* **the energy of the intrinsic fault** against the R33 gamma line of the same
  crystal at its stable-fault minimum (EMT copper, unrelaxed), to 1e-9 J/m²: the two
  constructions differ (planes moved sideways here, a tilted cell there) and must
  give the same fault;
* **no atom moves closer** than the bulk nearest-neighbour distance;
* **the hcp fault energies** in EMT come out 1 : 2 : 3 for I1 : I2 : E (to 1e-5), as they must
  when the energy counts fcc-like planes (EMT's cutoff reaches the third shell only,
  the first one that tells fcc from hcp).

Run: python validation/stacking_sequence.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

from lumacryst.analysis import planar_faults as pf
from lumacryst.analysis.structure_id import identify
from lumacryst.builders import stacking_fault as sf
from lumacryst.builders.cleave import EV_A2_TO_J_M2
from lumacryst.builders.planar_fault import insert_fault

PASS: list[bool] = []


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<58} {got:>22}  (want {want})")


def energy(atoms) -> float:
    atoms = atoms.copy()
    atoms.calc = EMT()
    return float(atoms.get_potential_energy())


def nearest(atoms) -> float:
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def fcc() -> None:
    print("fcc copper: faults named by the planar-fault classifier (N02)")
    print("-" * 100)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True)
    nn = 3.61 / np.sqrt(2)
    per_layer = 9  # repeat (3, 3): nine atoms in each {111} plane of the cell
    cases = (
        ("intrinsic", {}, False, {pf.ISF: 2}),
        ("intrinsic", {}, True, {pf.ISF: 2}),
        ("extrinsic", {}, False, {pf.ESF: 2}),
        ("twin", {}, False, {pf.TWIN: 2}),
        ("twin", {}, True, {pf.TWIN: 1}),
        ("hcp", {"hcp_layers": 4}, False, {pf.MULTI: 4}),
    )
    for kind, extra, slab, want in cases:
        atoms, _report = insert_fault(cu, kind, layers=15, slab=slab, repeat=(3, 3), **extra)
        counts = identify(atoms, "fcc_faults").counts
        faults = {k: counts.get(k, 0) // per_layer for k in (pf.ISF, pf.ESF, pf.TWIN, pf.MULTI)}
        faults = {k: v for k, v in faults.items() if v}
        label = f"{kind}{' ' + str(extra) if extra else ''}, {'slab' if slab else 'periodic'}"
        got = ", ".join(f"{v} {k.split()[0]}" for k, v in faults.items())
        wanted = ", ".join(f"{v} {k.split()[0]}" for k, v in want.items())
        check(f"{label}: fault planes", got, wanted, faults == want)
        d = nearest(atoms)
        check(f"{label}: nearest neighbours", f"{d:.4f} Å", f"{nn:.4f} Å", abs(d - nn) < 1e-3)
    print()


def gamma_line() -> None:
    print("The intrinsic fault against the R33 gamma line (EMT copper, unrelaxed)")
    print("-" * 100)
    crystal = bulk("Cu", "fcc", a=3.61)
    cell = sf.fault_cell(crystal, (1, 1, 1), 12)
    a, b = cell.cell[0], cell.cell[1]
    area = float(np.linalg.norm(np.cross(a, b)))
    points = sf.line(a + b, cell.cell, 13)
    line = sf.gamma_surface(points, [energy(sf.faulted(cell, u, v)) for u, v in points], area)
    isf = line.intrinsic()
    atoms, report = insert_fault(crystal, "intrinsic", layers=12)
    e_bulk = energy(crystal) / len(crystal)
    gamma = (energy(atoms) - len(atoms) * e_bulk) / (report.faults * report.area) * EV_A2_TO_J_M2
    check("gamma_ISF inserted vs gamma line minimum", f"{gamma:.9f} J/m²", f"{isf:.9f}",
          abs(gamma - isf) < 1e-9)  # fmt: skip
    print()


def hcp() -> None:
    print("hcp: fcc-like planes by template matching, and EMT energies 1 : 2 : 3")
    print("-" * 100)
    a = 2.553
    crystal = bulk("Cu", "hcp", a=a, c=a * np.sqrt(8 / 3))
    e_bulk = energy(crystal) / len(crystal)
    gammas = {}
    for kind, planes in (("I1", 1), ("I2", 2), ("E", 3)):
        for slab in (False, True):
            atoms, report = insert_fault(crystal, kind, layers=14, slab=slab, repeat=(3, 3))
            counts = identify(atoms, "ptm").counts
            fcc_planes = counts.get("fcc", 0) / 9
            where = "slab" if slab else "periodic"
            rest = len(atoms) - counts.get("fcc", 0) - counts.get("hcp", 0)
            ok = fcc_planes == planes and (rest == 0 if not slab else True)
            check(f"{kind}, {where}: fcc-like planes", f"{fcc_planes:g}", str(planes), ok)
            if not slab:
                gammas[kind] = (energy(atoms) - len(atoms) * e_bulk) / report.area
                check(f"{kind}, {where}: nearest neighbours", f"{nearest(atoms):.4f} Å",
                      f"{a:.4f} Å", abs(nearest(atoms) - a) < 1e-3)  # fmt: skip
    ratios = gammas["I2"] / gammas["I1"], gammas["E"] / gammas["I1"]
    check("gamma I2 / I1 and E / I1", f"{ratios[0]:.6f}, {ratios[1]:.6f}", "2, 3 (to 1e-5)",
          abs(ratios[0] - 2) < 1e-5 and abs(ratios[1] - 3) < 1e-5)  # fmt: skip
    print()


if __name__ == "__main__":
    fcc()
    gamma_line()
    hcp()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
