"""Validation for near-surface alloys (R23), cleavage (R24), stacking faults (R33) and
step-edge paths (R25).

1. **A near-surface alloy fills the layers asked for and no others.** On Pt(111),
   a solute in layer 2 leaves layer 1 (the skin) pure, fills every site of layer 2,
   and half a layer on both faces puts the same number in each.
2. **Cleaving a crystal costs twice its surface energy.** The work of separation of
   a Cu(111) stack opened by 15 Å (beyond the EMT cutoff) equals 2 gamma(111) from a
   separate slab-and-bulk calculation with the same potential, to 1e-6.
3. **The binding-energy fit returns what made the curve**: W and l of a curve made
   from the universal binding-energy relation come back to 1e-6.
4. **Griffith's toughness** is sqrt(E' G) with E' = E / (1 - nu^2), checked by hand.
5. **The fault cell is a perfect crystal.** For fcc {111} (conventional and
   primitive input), bcc {110} and {112}, hcp (0001) and diamond {111}, the cell
   with c normal to the plane has the bulk energy per atom (EMT where it applies)
   or every atom with the crystal's neighbour distances.
6. **The gamma line of fcc {111} along <112> is right.** It is zero at both ends of
   the lattice translation, its stable fault sits where two {111} layers are in hcp
   stacking (polyhedral template matching), and the reading is the same whichever
   way along the line the displacement goes.
7. **Step-edge paths start from the right sites.** On Pt vicinals with {100} and
   {111} steps the edge site lies one (111) layer, a/sqrt(3), above the foot site
   along the terrace normal, and every adatom is a nearest-neighbour distance from
   the slab.
8. **On a wide terrace the hop is the flat-surface hop.** With EMT, the terrace hop
   of a Pt(15 13 13) slab (eight-row terraces) matches an fcc-to-hcp band on flat
   Pt(111) set up independently with ASE's own builders to 0.015 eV, and going down
   the step costs more than the hop (a positive Ehrlich-Schwoebel barrier).

Run: python validation/surface_tools.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk, fcc111
from ase.calculators.emt import EMT
from ase.neighborlist import neighbor_list

from lumacryst.analysis.ptm import classify
from lumacryst.builders import cleave as cl
from lumacryst.builders import near_surface as ns
from lumacryst.builders import stacking_fault as sf

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def energy(atoms) -> float:
    atoms = atoms.copy()
    atoms.calc = EMT()
    return float(atoms.get_potential_energy())


def near_surface() -> bool:
    slab = fcc111("Pt", (4, 4, 6), vacuum=8.0)
    top, _bottom = ns.substrate_layers(slab)
    out, _ = ns.near_surface_alloy(slab, "Cu", (2,))
    s = np.array(out.get_chemical_symbols())
    skin = s[top == 1]
    ok = check("skin of Pt(111) with Cu in layer 2", "16 Pt in layer 1",
               f"{int((skin == 'Pt').sum())} Pt", bool((skin == "Pt").all()))  # fmt: skip
    ok &= check("layer 2 filled", "16 Cu", f"{int((s[top == 2] == 'Cu').sum())} Cu",
                bool((s[top == 2] == "Cu").all()))  # fmt: skip
    ok &= check("no Cu outside layer 2", "0", f"{int((s[top != 2] == 'Cu').sum())}",
                bool((s[top != 2] != "Cu").all()))  # fmt: skip
    _out, report = ns.near_surface_alloy(slab, "Ni", (2,), 0.5, "both", seed=3)
    ok &= check("half a layer on both faces", "8 + 8", str(report.replaced),
                report.replaced == {"top 2": 8, "bottom 2": 8})  # fmt: skip
    return ok


def cleavage() -> bool:
    cell = sf.fault_cell(bulk("Cu", "fcc", 3.61), (1, 1, 1), 12)
    plane = cl.cleavage_planes(cell)[5]
    opened, report = cl.cleave(cell, plane, 15.0)
    w = cl.work_of_separation(energy(cell), energy(opened), report.area)
    slab = fcc111("Cu", (1, 1, 12), a=3.61, vacuum=10.0, periodic=True)
    e_bulk = energy(bulk("Cu", "fcc", 3.61))
    gamma = (energy(slab) - len(slab) * e_bulk) / (2 * report.area) * cl.EV_A2_TO_J_M2
    ok = check("W_sep of Cu(111) against 2 gamma (EMT)", f"{2 * gamma:.6f} J/m²",
               f"{w:.6f} J/m²", abs(w - 2 * gamma) < 1e-6)  # fmt: skip
    area, work, length = 6.5, 1.7, 0.62
    d = np.linspace(0, 6, 13)
    e = -12 - work / cl.EV_A2_TO_J_M2 * area * (1 + d / length) * np.exp(-d / length)
    fit = cl.binding_curve(d, e, area)
    ok &= check("binding-energy fit: W and l back", f"{work} J/m², {length} Å",
                f"{fit.work:.6f}, {fit.length:.6f}",
                abs(fit.work - work) < 1e-6 and abs(fit.length - length) < 1e-6)  # fmt: skip
    k = cl.toughness(2.0, 200.0, 0.3)
    hand = (200e9 / (1 - 0.3**2) * 2.0) ** 0.5 / 1e6
    ok &= check("Griffith K_Ic, E = 200 GPa, nu = 0.3, G = 2 J/m²", f"{hand:.4f} MPa√m",
                f"{k:.4f}", abs(k - hand) < 1e-9)  # fmt: skip
    return ok


def _distances(atoms) -> set:
    reach = 1.8 * float(neighbor_list("d", atoms, 6.0).min())
    i, d = neighbor_list("id", atoms, reach)
    return {tuple(np.round(np.sort(d[i == k]), 2)) for k in range(len(atoms))}


def cells() -> bool:
    ok = True
    for crystal, hkl, label in (
        (bulk("Cu", "fcc", 3.61), (1, 1, 1), "fcc {111}, primitive input"),
        (bulk("Cu", "fcc", 3.61, cubic=True), (1, 1, 1), "fcc {111}, cubic input"),
        (bulk("Fe", "bcc", 2.87, cubic=True), (1, 1, 0), "bcc {110}"),
        (bulk("Fe", "bcc", 2.87, cubic=True), (1, 1, 2), "bcc {112}"),
        (bulk("Mg", "hcp", 3.21, c=5.21), (0, 0, 1), "hcp (0001)"),
        (bulk("Si", "diamond", 5.43, cubic=True), (1, 1, 1), "diamond {111}"),
    ):
        cell = sf.fault_cell(crystal, hkl, 8)
        upright = np.allclose(cell.cell[2][:2], 0) and np.allclose(cell.cell[:2, 2], 0)
        same = _distances(cell) <= _distances(crystal)
        ok &= check(f"fault cell, {label}", "c normal, bulk neighbours",
                    f"{len(cell)} atoms, {'ok' if upright and same else 'wrong'}",
                    upright and same)  # fmt: skip
    cu = bulk("Cu", "fcc", 3.61)
    cell = sf.fault_cell(cu, (1, 1, 1), 12)
    per_atom = energy(cell) / len(cell) - energy(cu)
    ok &= check("fault cell energy per atom = bulk (EMT)", "0", f"{per_atom:.2e} eV",
                abs(per_atom) < 1e-9)  # fmt: skip
    return ok


def gamma_line() -> bool:
    cell = sf.fault_cell(bulk("Cu", "fcc", 3.61), (1, 1, 1), 12)
    a, b = cell.cell[0], cell.cell[1]
    area = float(np.linalg.norm(np.cross(a, b)))
    readings = []
    for direction in (a + b, -(a + b)):
        points = sf.line(direction, cell.cell, 13)
        line = sf.gamma_surface(points, [energy(sf.faulted(cell, u, v)) for u, v in points], area)
        readings.append((line.intrinsic(), line.unstable(), line, points))
    (isf, usf, line, points), (isf2, usf2, _l, _p) = readings
    ok = check("gamma at both ends of the translation", "0 and 0",
               f"{line.gamma[0]:.1e}, {line.gamma[-1]:.1e}",
               abs(line.gamma[0]) < 1e-9 and abs(line.gamma[-1]) < 1e-9)  # fmt: skip
    same = abs(isf - isf2) < 1e-9 and abs(usf - usf2) < 1e-9
    ok &= check("the same reading in both directions", f"{isf:.4f}, {usf:.4f}",
                f"{isf2:.4f}, {usf2:.4f}", same)  # fmt: skip
    k = int(np.argmin(np.abs(line.gamma - isf)))
    found = classify(sf.faulted(cell, *points[k]), orientations=False)
    labels = np.asarray(found.labels)[found.codes]
    ok &= check("stable fault: two layers in hcp stacking", "2 hcp, 10 fcc",
                f"{(labels == 'hcp').sum()} hcp, {(labels == 'fcc').sum()} fcc",
                (labels == "hcp").sum() == 2 and (labels == "fcc").sum() == 10)  # fmt: skip
    ok &= check("unstable fault below the on-top maximum", f"< {line.gamma.max():.3f}",
                f"{usf:.3f} J/m²", 0 < usf < line.gamma.max())  # fmt: skip
    return ok


def step_paths() -> bool:
    from ase.build import add_adsorbate
    from ase.constraints import FixAtoms
    from ase.mep import NEB
    from ase.optimize import FIRE

    from lumacryst.builders import step_paths as sp
    from lumacryst.builders.stepped import build_stepped, stepped_miller

    a, nn = 3.92, 3.92 / np.sqrt(2)
    ok = True
    for family in ("111x100", "111x111"):
        slab = build_stepped("Pt", stepped_miller(family, 4), thickness=8, repeat=(3, 1))
        pairs, found = sp.end_points(slab)
        ok &= check(f"step drop, {family} step", f"{a / np.sqrt(3):.3f} Å",
                    f"{found.step_height:.3f} Å",
                    abs(found.step_height - a / np.sqrt(3)) < 0.01)  # fmt: skip
        closest = [x.get_distances(len(x) - 1, range(len(slab)), mic=True).min()
                   for start, _end in pairs.values() for x in (start,)]  # fmt: skip
        ok &= check(f"adatom contacts, {family} step", f"{nn:.3f} Å",
                    f"{min(closest):.3f}-{max(closest):.3f} Å",
                    np.allclose(closest, nn, atol=0.01))  # fmt: skip

    # the flat reference, built with ASE alone
    flat = fcc111("Pt", (3, 3, 4), vacuum=8.0)
    fixed = flat.positions[:, 2] < flat.positions[:, 2].min() + 3.0
    ends = []
    for site in ("fcc", "hcp"):
        x = flat.copy()
        add_adsorbate(x, "Pt", 2.0, site)
        x.set_constraint(FixAtoms(mask=np.append(fixed, False)))
        x.calc = EMT()
        FIRE(x, logfile=None).run(fmax=0.02, steps=1000)
        ends.append(x)
    band = [ends[0]] + [ends[0].copy() for _ in range(5)] + [ends[1]]
    for x in band[1:-1]:
        x.set_constraint(FixAtoms(mask=np.append(fixed, False)))
        x.calc = EMT()
    neb = NEB(band, climb=True, method="improvedtangent")
    neb.interpolate("idpp")
    FIRE(neb, logfile=None).run(fmax=0.02, steps=1000)
    e = [x.get_potential_energy() for x in band]
    reference = max(e) - e[0]

    slab = build_stepped("Pt", stepped_miller("111x100", 8), thickness=8, repeat=(3, 1))
    result = sp.estimate(sp.build_paths(slab, images=5), "emt", fmax=0.02, steps=1000)
    hop = result.barriers["terrace_hop"]
    ok &= check("terrace hop, 8-row terrace vs flat Pt(111) (EMT)", f"{reference:.3f} eV",
                f"{hop:.3f} eV", abs(hop - reference) < 0.015)  # fmt: skip
    es = result.schwoebel
    ok &= check("Ehrlich-Schwoebel barrier, {100} step (EMT)", "> 0", f"{es:+.3f} eV",
                es is not None and es > 0 and not result.notes)  # fmt: skip
    return ok


def main() -> int:
    ok = near_surface() & cleavage() & cells() & gamma_line() & step_paths()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<28}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
