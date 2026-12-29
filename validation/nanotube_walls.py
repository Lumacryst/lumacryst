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

Walls of several materials (carbon in boron nitride in MoS2, or any hexagonal sheet):

* **the roller**: a sheet rolled by (n, m) here gives ASE's carbon tubes, armchair,
  zigzag and chiral, to 1e-6 Å in every interatomic distance;
* **the flat limit**: the bonds of a wide MoS2 tube are those of ASE's flat MoS2 sheet
  to within the bending strain h/R that rolling a sheet of half-thickness h at radius
  R must give;
* **chemistry**: every B of a BN wall has three N neighbours and no B or N neighbour of
  its own kind; every Mo has six S;
* **gaps and strain**: the gaps the report states are those measured on the atoms
  (outermost atom of one wall to innermost of the next), the axial strain it states
  is the one measured on each wall's period, and each wall chosen at a spacing is the
  whole n whose gap is nearest to it.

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


def mixed():
    """Walls of several materials (R52)."""
    from ase import Atoms
    from ase.build import mx2

    from lumacryst.builders.lowdim import (
        MOS2_A,
        MOS2_THICKNESS,
        choose_mixed_walls,
        honeycomb_sheet,
        mixed_walls,
        roll_radius,
        roll_sheet,
        wall_sheet,
    )

    print("Walls of several materials")
    print("-" * 104)
    worst = 0.0
    for n, m in ((5, 5), (9, 0), (6, 4), (10, 3)):
        positions, symbols, _r, period = roll_sheet(honeycomb_sheet("C"), n, m)
        ours = Atoms(symbols, positions=positions + np.array([30.0, 30.0, 0.0]),
                     cell=[60, 60, period], pbc=(False, False, True))  # fmt: skip
        theirs = nanotube(n, m)
        d1 = np.sort(neighbor_list("d", ours, 3.0))
        d2 = np.sort(neighbor_list("d", theirs, 3.0))
        worst = max(worst, float(np.abs(d1 - d2).max()) if len(d1) == len(d2) else np.inf)
    check("rolled C (5,5), (9,0), (6,4), (10,3) vs ASE's tubes", f"{worst:.1e} Å", "< 1e-6 Å",
          worst < 1e-6)  # fmt: skip

    flat = mx2("MoS2", "2H", a=MOS2_A, thickness=MOS2_THICKNESS, vacuum=5.0)
    flat.pbc = True
    d_flat = float(np.unique(np.round(neighbor_list("d", flat, 2.7), 6)).min())
    sheet = wall_sheet("MoS2")
    positions, symbols, radius, period = roll_sheet(sheet, 40, 40)
    tube = Atoms(symbols, positions=positions + np.array([60.0, 60.0, 0.0]),
                 cell=[120, 120, period], pbc=(False, False, True))  # fmt: skip
    sym = np.array(symbols)
    i, j, d = neighbor_list("ijd", tube, 2.8)
    mo_s = d[(sym[i] == "Mo") & (sym[j] == "S")]
    allowed = sheet.outer / radius  # the bending strain of the outer layer
    off = float(np.abs(mo_s / d_flat - 1).max())
    check("MoS2 (40,40): Mo-S bonds vs ASE's flat sheet", f"{100 * off:.2f} %",
          f"≤ h/R = {100 * allowed:.2f} %", off <= allowed)  # fmt: skip

    walls = choose_mixed_walls(5, 5, ["C", "BN", "MoS2"], 3.3)
    atoms, report = mixed_walls(walls, max_length=30.0)
    sym = np.array(atoms.get_chemical_symbols())
    i, j, d = neighbor_list("ijd", atoms, 2.8)
    near = d < 1.7
    b_n = np.bincount(i[near & (sym[i] == "B") & (sym[j] == "N")], minlength=len(sym))
    same = near & (sym[i] == sym[j]) & np.isin(sym[i], ["B", "N"])
    check("BN wall: three N round every B, no B-B or N-N", f"{set(b_n[sym == 'B'].tolist())}",
          "{3}, none alike", set(b_n[sym == "B"].tolist()) == {3} and not same.any())  # fmt: skip
    mo = np.bincount(i[(sym[i] == "Mo") & (sym[j] == "S")], minlength=len(sym))
    check("MoS2 wall: six S round every Mo", f"{set(mo[sym == 'Mo'].tolist())}", "{6}",
          set(mo[sym == "Mo"].tolist()) == {6})  # fmt: skip

    axis = np.array([atoms.cell[0, 0], atoms.cell[1, 1]]) / 2
    r = np.linalg.norm(atoms.positions[:, :2] - axis, axis=1)
    wall = np.where(sym == "C", 0, np.where(np.isin(sym, ["B", "N"]), 1, 2))
    measured = [r[wall == k + 1].min() - r[wall == k].max() for k in range(2)]
    off = max(abs(a - b) for a, b in zip(measured, report.gaps, strict=True))
    check("gaps stated vs measured on the atoms",
          " / ".join(f"{g:.3f}" for g in measured) + " Å", "as stated, to 1e-6 Å",
          off < 1e-6)  # fmt: skip
    strains = []
    for k, (name, n, m) in enumerate(walls):
        period = roll_sheet(wall_sheet(name), n, m)[3]
        strains.append(report.length / (report.repeats[k] * period) - 1)
    off = max(abs(a - b) for a, b in zip(strains, report.strains, strict=True))
    check(
        "axial strain stated vs each wall's period",
        " / ".join(f"{100 * e:+.2f}" for e in strains) + " %",
        "as stated",
        off < 1e-12,
    )

    best = True
    outside = roll_radius(wall_sheet("C"), 5, 5) + wall_sheet("C").outer
    for name, n, _m in walls[1:]:
        sh = wall_sheet(name)
        gaps = {k: roll_radius(sh, k, k) - sh.inner - outside for k in (n - 1, n, n + 1)}
        best &= all(abs(gaps[n] - 3.3) <= abs(g - 3.3) for g in gaps.values())
        outside = roll_radius(sh, n, n) + sh.outer
    check("each chosen wall: the whole n with the gap nearest 3.3 Å",
          " @ ".join(f"{a} ({n},{m})" for a, n, m in walls), "nearest", best)  # fmt: skip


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
    mixed()
    print()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
