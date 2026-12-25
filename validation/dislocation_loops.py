"""Are the dislocation loops the loops asked for? (R53)

Each loop is checked by the analyses that know nothing of how it was built:

* **fcc Frank loops** (copper, r = 12 Å), vacancy and interstitial, before and after
  an EMT relaxation: the fcc planar-fault classifier (N02) finds the fault inside
  (intrinsic for a vacancy loop, extrinsic for an interstitial one) over at least
  half of πr² (atoms at the rim are not counted as fault), and dislocation analysis
  (N08) puts the lines on a ring at the built radius, to 2.5 Å. After relaxation the
  interstitial loop is one closed Frank partial loop, b = ⅓<111>, of length 2πr to
  12 %. Before relaxation the rim's core is rough and N08 splits it differently from
  case to case; the vacancy loop's rim it describes as Frank, Shockley and stair-rod
  segments side by side even when relaxed (a Frank vector is a Shockley plus a
  stair-rod, and EMT gives copper an almost zero stacking-fault energy, so the
  relaxed rim starts to split), so the lengths of those are not checked;
* **bcc prismatic loops** (iron, r = 9 Å), vacancy and interstitial, ½<111> on (111)
  and <100> on (100): N08 finds one closed perfect loop of that family, of length
  2πr to 12 %. ASE's EMT has no iron, so these are checked as built;
* **atom counts**: a vacancy loop takes out, and an interstitial loop puts in, the
  atoms of one {111} plane (fcc), three {111} planes (bcc ½<111>) or two {100}
  planes (bcc <100>) over πr², to within the atoms of the rim.

Run: python validation/dislocation_loops.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import FIRE

from lumacryst.analysis import planar_faults as pf
from lumacryst.analysis.dislocation_lines import find_dislocations
from lumacryst.analysis.structure_id import identify
from lumacryst.builders.dislocation_loop import build_loop

PASS: list[bool] = []


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<60} {got:>22}  (want {want})")


def relaxed(atoms):
    atoms = atoms.copy()
    atoms.calc = EMT()
    FIRE(atoms, logfile=None).run(fmax=0.05, steps=400)
    return atoms


def ring_radius(lines, atoms, normal) -> float:
    points = np.vstack([line.points for line in lines])
    centre = atoms.cell.array.sum(axis=0) / 2
    rel = points - centre
    rel -= np.outer(rel @ normal, normal)
    return float(np.median(np.linalg.norm(rel, axis=1)))


def plane_atoms(radius: float, area_per_atom: float, planes: int) -> float:
    return planes * np.pi * radius**2 / area_per_atom


def fcc() -> None:
    a, r = 3.61, 12.0
    crystal = bulk("Cu", "fcc", a=a, cubic=True).repeat((12, 12, 12))
    normal = np.ones(3) / np.sqrt(3)
    disc = np.pi * r**2
    per_atom = np.sqrt(3) / 4 * a**2  # area of one atom in a {111} plane
    for kind, fault in (("interstitial", pf.ESF), ("vacancy", pf.ISF)):
        print(f"fcc copper, {kind} Frank loop, r = {r:g} Å")
        print("-" * 104)
        built, report = build_loop(crystal, (1, 1, 1), r, kind)
        n = report.added or report.removed
        want = plane_atoms(r, per_atom, 1)
        check("atoms in one {111} plane over πr²", str(n), f"{want:.0f} ± 15 %",
              abs(n - want) < 0.15 * want)  # fmt: skip
        for stage, atoms in (("built", built), ("relaxed (EMT)", relaxed(built))):
            areas = identify(atoms, "fcc_faults").extras["areas"]
            faults = {k: areas.get(k, 0.0) for k in (pf.ISF, pf.ESF, pf.TWIN, pf.MULTI)}
            main = max(faults, key=faults.get)
            check(f"{stage}: the fault inside is", main.split()[0], fault.split()[0],
                  main == fault)  # fmt: skip
            share = sum(faults.values()) / disc
            check(f"{stage}: faulted area / πr²", f"{share:.2f}", "≥ 0.50", share >= 0.50)
            big = [line for line in find_dislocations(atoms).lines if line.length > 5]
            radius = ring_radius(big, atoms, normal) if big else 0.0
            check(f"{stage}: the lines lie on a ring of radius", f"{radius:.1f} Å",
                  f"{r:g} ± 2.5 Å", abs(radius - r) < 2.5)  # fmt: skip
            if kind == "interstitial" and stage != "built":
                loops = [line for line in big if line.kind == "loop" and line.family == "⅓<111>"]
                ok = len(loops) == 1 and len(big) == 1
                check(f"{stage}: one closed ⅓<111> Frank loop", f"{len(loops)} of {len(big)} lines",
                      "1 of 1", ok)  # fmt: skip
                length = loops[0].length if loops else 0.0
                check(f"{stage}: its length / 2πr", f"{length / (2 * np.pi * r):.3f}", "1 ± 0.12",
                      abs(length / (2 * np.pi * r) - 1) < 0.12)  # fmt: skip
        print()


def bcc() -> None:
    a, r = 2.855, 9.0
    crystal = bulk("Fe", "bcc", a=a, cubic=True).repeat((12, 12, 12))
    print(f"bcc iron, prismatic loops, r = {r:g} Å (as built: EMT has no iron)")
    print("-" * 104)
    for plane, family, planes, per_atom in (((1, 1, 1), "½<111>", 3, np.sqrt(3) * a**2),
                                            ((1, 0, 0), "<100>", 2, a**2)):  # fmt: skip
        for kind in ("vacancy", "interstitial"):
            atoms, report = build_loop(crystal, plane, r, kind)
            n = report.added or report.removed
            want = plane_atoms(r, per_atom, planes)
            label = f"{kind} {family} on {plane}"
            check(f"{label}: atoms in {planes} planes over πr²", str(n), f"{want:.0f} ± 15 %",
                  abs(n - want) < 0.15 * want)  # fmt: skip
            big = [line for line in find_dislocations(atoms).lines if line.length > 5]
            loops = [line for line in big if line.kind == "loop" and line.family == family]
            check(f"{label}: one closed perfect loop", f"{len(loops)} of {len(big)} lines",
                  "1 of 1", len(loops) == 1 and len(big) == 1)  # fmt: skip
            length = loops[0].length if loops else 0.0
            check(f"{label}: its length / 2πr", f"{length / (2 * np.pi * r):.3f}", "1 ± 0.12",
                  abs(length / (2 * np.pi * r) - 1) < 0.12)  # fmt: skip
    print()


if __name__ == "__main__":
    bcc()
    fcc()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
