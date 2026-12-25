"""Are multi-walled nanotubes the walls asked for? (R52)

Checked from the atoms that come out, against the single-walled builder (B08):

* **wall spacing**: each wall's radius is read from its atoms (the mean distance
  from the axis of the atoms in it); neighbouring walls chosen at 3.4 Å for carbon
  must be the nearest whole-n spacing to it, and the radii must equal those of the
  same (n, m) tubes from the single-walled builder;
* **the period along the axis**: walls of one family share it, so the cell's c is
  one unit cell of every wall (2.46 Å for armchair, 4.26 Å for zigzag carbon), with
  no strain; walls of two families get a common repeat, and the strain the report
  states is the one measured on the atoms;
* **atom counts**: the tube holds exactly the atoms of its walls as separate single
  walls of the same length;
* **bonds**: within each wall every atom has three neighbours, at exactly the bond
  lengths of the same single-walled tube stretched by the stated strain, and no
  atom of one wall is closer to another wall than the spacing less 0.2 Å.

Run: python validation/nanotube_walls.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np

from lumacryst.builders.lowdim import (
    choose_walls,
    multiwall_nanotube,
    nanotube,
    tube_period,
    tube_radius,
)
from lumacryst.core.neighbors import neighbor_list

PASS: list[bool] = []
BOND = 1.42


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<62} {got:>20}  (want {want})")


def wall_of(atoms, radii):
    """Which wall each atom is in, and each wall's radius, from the atoms."""
    centre = atoms.positions[:, :2].mean(axis=0)
    r = np.linalg.norm(atoms.positions[:, :2] - centre, axis=1)
    wall = np.argmin(np.abs(r[:, None] - np.asarray(radii)[None, :]), axis=1)
    return wall, [float(r[wall == k].mean()) for k in range(len(radii))]


def examine(walls, label, spacing=None):
    print(label)
    print("-" * 104)
    atoms, report = multiwall_nanotube(walls, length=2)
    wall, measured = wall_of(atoms, report.radii)
    single = [tube_radius(n, m, BOND) for n, m in walls]
    ase_radii = []
    for n, m in walls:
        t = nanotube(n, m, length=1, bond=BOND, vacuum=0.0)
        ase_radii.append(float(np.linalg.norm(t.positions[:, :2] - t.positions[:, :2].mean(0),
                                              axis=1).mean()))  # fmt: skip
    err = max(abs(a - b) for a, b in zip(measured, ase_radii, strict=True))
    check("wall radii against single-walled tubes", f"{err:.1e} Å", "< 1e-6",
          err < 1e-6)  # fmt: skip
    err = max(abs(a - b) for a, b in zip(single, ase_radii, strict=True))
    check("radius formula against the builder", f"{err:.1e} Å", "< 1e-6", err < 1e-6)
    gaps = np.diff(measured)
    if spacing is not None:
        step = tube_radius(1, 1 if walls[0][1] else 0, BOND)
        ok = all(abs(g - spacing) <= step / 2 + 1e-9 for g in gaps)
        got = f"{gaps.min():.3f}–{gaps.max():.3f} Å"
        check(f"spacing nearest {spacing} Å in whole n (step {step:.3f} Å)", got,
              f"{spacing} ± {step / 2:.3f}", ok)  # fmt: skip
    periods = [tube_period(n, m, BOND) for n, m in walls]
    counts = [len(nanotube(n, m, length=c * 2, bond=BOND, vacuum=0.0))
              for (n, m), c in zip(walls, report.repeats, strict=True)]  # fmt: skip
    check("atoms = the single walls' atoms", str(len(atoms)), str(sum(counts)),
          len(atoms) == sum(counts))  # fmt: skip
    strains = [atoms.cell[2, 2] / (2 * c * p) - 1
               for c, p in zip(report.repeats, periods, strict=True)]  # fmt: skip
    err = max(abs(a - b) for a, b in zip(strains, report.strains, strict=True))
    check("stated strain = measured strain", f"{err:.1e}", "< 1e-9", err < 1e-9)
    i, j, d = neighbor_list("ijd", atoms, 1.8)
    same = wall[i] == wall[j]
    per_atom = np.bincount(i[same], minlength=len(atoms))
    check("three neighbours in its own wall, every atom", f"{per_atom.min()}–{per_atom.max()}",
          "3–3", per_atom.min() == 3 and per_atom.max() == 3)  # fmt: skip
    worst_diff = 0.0
    for k, ((n, m), c) in enumerate(zip(walls, report.repeats, strict=True)):
        alone = nanotube(n, m, length=c * 2, bond=BOND, vacuum=0.0)
        alone.positions[:, 2] *= 1 + report.strains[k]
        alone.cell[2, 2] *= 1 + report.strains[k]
        mine = np.sort(d[same & (wall[i] == k)])
        theirs = np.sort(neighbor_list("d", alone, 1.8))
        worst_diff = max(worst_diff, float(np.abs(mine - theirs).max()))
    check("bonds = the single walls' bonds, stretched by the strain",
          f"{worst_diff:.1e} Å", "< 1e-9", worst_diff < 1e-9)  # fmt: skip
    gap = min(gaps) if len(gaps) else 0.0
    i, j, d = neighbor_list("ijd", atoms, gap + 0.5)
    across = wall[i] != wall[j]
    closest = float(d[across].min()) if across.any() else float("inf")
    check("closest atoms of two walls", f"{closest:.3f} Å", f"≥ {gap - 0.2:.3f} Å",
          closest >= gap - 0.2)  # fmt: skip
    return report


if __name__ == "__main__":
    report = examine(choose_walls(5, 5, 4, 3.4, BOND), "Armchair walls chosen at 3.4 Å", 3.4)
    armchair = np.sqrt(3) * BOND
    check("one armchair unit cell along the axis", f"{report.length / 2:.4f} Å",
          f"{armchair:.4f}", abs(report.length / 2 - armchair) < 1e-9)  # fmt: skip
    print()
    report = examine(choose_walls(9, 0, 3, 3.4, BOND), "Zigzag walls chosen at 3.4 Å", 3.4)
    check("one zigzag unit cell along the axis", f"{report.length / 2:.4f} Å",
          f"{3 * BOND:.4f}", abs(report.length / 2 - 3 * BOND) < 1e-9)  # fmt: skip
    print()
    examine([(6, 4), (12, 8)], "Chiral walls of one family: (6,4) @ (12,8)")
    print()
    report = examine([(10, 0), (10, 10)], "Two families: (10,0) @ (10,10), common repeat")
    check("strain stated and small", f"{100 * max(map(abs, report.strains)):.3f} %", "< 1 %",
          max(map(abs, report.strains)) < 0.01)  # fmt: skip
    print()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
