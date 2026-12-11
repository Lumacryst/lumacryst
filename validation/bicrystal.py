"""Validation for the bicrystal builder (B26, ``builders.polycrystal.bicrystal``).

A bicrystal is geometry, so every claim is checked against something that can be
worked out without the builder:

1. **No angle, no boundary.** With an angle of zero and a box of whole unit cells the
   result is the perfect crystal: exactly the bulk number of atoms, each with its
   twelve neighbours at the bulk distance. This also proves the two grains' lattices
   are placed so that nothing is lost or doubled where they meet.
2. **Each grain fills its half.** Every atom of the first grain lies in the first
   half of the box along the boundary normal and every atom of the second in the
   other half, so the boundaries are the two planes asked for.
3. **The misorientation is the angle asked for, about the axis asked for.** The
   bonds of an atom deep in one grain, turned by the angle about the axis, must be
   the bonds of an atom deep in the other, to 1e-6 Å. Checked for tilt and twist,
   symmetric and not, and for each of x, y and z; nothing here uses our own
   structure identification.
4. **Fitted along the rotation axis, a tilt bicrystal has no seam there.** Every
   atom has a partner one crystal repeat further along the axis, through the box
   face.
5. **A coincidence angle gives a coincidence boundary.** fcc turned by
   2·atan(1/3) = 36.8699° about [001], symmetrically, with the boundary normal to x,
   is the Sigma 5 (310) symmetric tilt boundary, whose repeat along the boundary is
   a·sqrt(10). In a box that long in y the structure must repeat along y as well,
   which it would not if the angle or its sense were wrong by a hair.
6. **The density away from the boundaries is the bulk's**, and the density of the
   whole box is within a few per cent of it.

Run: python validation/bicrystal.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk
from ase.neighborlist import neighbor_list
from scipy.spatial import cKDTree

from lumacryst.builders.polycrystal import AXES, bicrystal, rotation_about
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []
A = 3.61  # copper
NN = A / np.sqrt(2.0)


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def copper():
    return Structure.from_ase(bulk("Cu", cubic=True, a=A))


def bonds_of(atoms, index):
    first, vectors = neighbor_list("iD", atoms, 1.15 * NN)
    return vectors[first == index]


def deep_atom(atoms, grain, normal):
    """An atom of the grain as far from both boundaries and the side faces as any."""
    sides = atoms.cell.lengths()
    centre = sides / 2.0
    centre[AXES[normal]] = sides[AXES[normal]] * (0.25 if grain == 0 else 0.75)
    mine = np.flatnonzero(atoms.get_array("grain") == grain)
    return int(mine[np.argmin(np.linalg.norm(atoms.positions[mine] - centre, axis=1))])


def repeats_along(atoms, vector, keep) -> float:
    """The share of the kept atoms that have a partner at +vector (periodic)."""
    sides = atoms.cell.lengths()
    tree = cKDTree(np.mod(atoms.positions, sides), boxsize=sides)
    moved = np.mod(atoms.positions[keep] + vector, sides)
    distance, _ = tree.query(moved, k=1)
    return float(np.mean(distance < 1e-4))


def perfect() -> bool:
    atoms, report = bicrystal(copper(), box=(10 * A, 6 * A, 4 * A), angle=0.0)
    expected = 4 * 10 * 6 * 4
    counts = np.bincount(neighbor_list("i", atoms, 1.15 * NN), minlength=len(atoms))
    distances = neighbor_list("d", atoms, 1.15 * NN)
    ok = check("zero angle: atoms", str(expected), str(len(atoms)), len(atoms) == expected)
    ok &= check("zero angle: neighbours of every atom", "12", f"{counts.min()} to {counts.max()}",
                counts.min() == 12 and counts.max() == 12)  # fmt: skip
    ok &= check("zero angle: bond length (Å)", f"{NN:.6f}",
                f"{distances.min():.6f} to {distances.max():.6f}",
                np.allclose(distances, NN, atol=1e-6))  # fmt: skip
    ok &= check("zero angle: no seam warning", "none", str(len(report.warnings)),
                not report.warnings)  # fmt: skip
    return ok


def halves() -> bool:
    ok = True
    for normal in "xyz":
        box = [40.0, 40.0, 40.0]
        box[AXES[normal]] = 70.0
        atoms, _ = bicrystal(copper(), box=box, normal=normal, axis="z", angle=17.0)
        side = atoms.cell.lengths()[AXES[normal]]
        along = atoms.positions[:, AXES[normal]]
        grain = atoms.get_array("grain")
        first = bool(np.all(along[grain == 0] < side / 2 + 1e-6))
        second = bool(np.all(along[grain == 1] > side / 2 - 1e-6))
        ok &= check(f"normal {normal}: each grain in its half", "yes",
                    "yes" if first and second else "no", first and second)  # fmt: skip
    return ok


def misorientation() -> bool:
    ok = True
    cases = [("z", "x", 20.0, True), ("z", "x", 20.0, False), ("y", "x", -33.0, True),
             ("x", "z", 12.5, True), ("x", "x", 30.0, True), ("z", "z", 45.0, False),
             ("y", "y", 7.0, True)]  # fmt: skip
    for axis, normal, angle, symmetric in cases:
        box = [44.0, 44.0, 44.0]
        box[AXES[normal]] = 80.0
        atoms, report = bicrystal(copper(), box=box, normal=normal, axis=axis, angle=angle,
                                  symmetric=symmetric)  # fmt: skip
        one = bonds_of(atoms, deep_atom(atoms, 0, normal))
        two = bonds_of(atoms, deep_atom(atoms, 1, normal))
        # grain 0 is the crystal turned by +angle/2 (or 0), grain 1 by -angle/2 (or
        # +angle): the second grain's bonds are the first's turned by this much
        turn = rotation_about(axis, -angle if symmetric else angle)
        turned = one @ turn.T
        gap = max(float(np.min(np.linalg.norm(two - v, axis=1))) for v in turned)
        kind = "twist" if axis == normal else "tilt"
        ok &= check(
            f"{kind} {angle:g}° about {axis}{'' if symmetric else ' (one grain turned)'}",
            "12 bonds each, mapped to < 1e-6 Å",
            f"{len(one)} and {len(two)}, {gap:.1e} Å",
            len(one) == 12 and len(two) == 12 and gap < 1e-6 and report.kind == kind,
        )
        if not symmetric:
            straight = bonds_of(bulk("Cu", cubic=True, a=A) * (3, 3, 3), 0)
            same = max(float(np.min(np.linalg.norm(one - v, axis=1))) for v in straight)
            ok &= check("  the first grain is the crystal as it was", "< 1e-6 Å",
                        f"{same:.1e} Å", same < 1e-6)  # fmt: skip
    return ok


def fitted() -> bool:
    atoms, report = bicrystal(copper(), box=(80.0, 40.0, 30.0), angle=23.0)
    sides = atoms.cell.lengths()
    whole = sides[2] / A
    ok = check("fit: box along the axis in unit cells", "a whole number", f"{whole:.6f}",
               abs(whole - round(whole)) < 1e-9)  # fmt: skip
    x = atoms.positions[:, 0]
    away = (np.abs(x - sides[0] / 2) > 3.0) & (x > 3.0) & (x < sides[0] - 3.0)
    share = repeats_along(atoms, np.array([0.0, 0.0, A]), away)
    ok &= check("fit: atoms with a partner one repeat along z", "100 %", f"{100 * share:.2f} %",
                share == 1.0)  # fmt: skip
    named = [
        name for name in "xyz" if f" {name}:" in " ".join(report.warnings).replace(" and", ":")
    ]
    ok &= check("fit: the seam named is along y only", "y", " ".join(named), named == ["y"])
    return ok


def sigma5() -> bool:
    angle = float(np.degrees(2.0 * np.arctan(1.0 / 3.0)))
    repeat = A * np.sqrt(10.0)
    atoms, _ = bicrystal(copper(), box=(90.0, 3 * repeat, 4 * A), angle=angle)
    sides = atoms.cell.lengths()
    x = atoms.positions[:, 0]
    away = (np.abs(x - sides[0] / 2) > 3.0) & (x > 3.0) & (x < sides[0] - 3.0)
    share = repeats_along(atoms, np.array([0.0, repeat, 0.0]), away)
    ok = check("Sigma 5 (310): angle (°)", "36.8699", f"{angle:.4f}", abs(angle - 36.8699) < 1e-4)
    ok &= check("Sigma 5 (310): repeats along the boundary by a·√10", "100 %",
                f"{100 * share:.2f} %", share == 1.0)  # fmt: skip
    wrong, _ = bicrystal(copper(), box=(90.0, 3 * repeat, 4 * A), angle=angle + 1.0)
    xw = wrong.positions[:, 0]
    keep = (np.abs(xw - sides[0] / 2) > 3.0) & (xw > 3.0) & (xw < sides[0] - 3.0)
    off = repeats_along(wrong, np.array([0.0, repeat, 0.0]), keep)
    ok &= check("  and one degree off does not", "< 100 %", f"{100 * off:.1f} %", off < 0.999)
    return ok


def density() -> bool:
    atoms, report = bicrystal(copper(), box=(100.0, 50.0, 40.0), angle=28.0)
    sides = atoms.cell.lengths()
    bulk_density = 4.0 / A**3
    p = atoms.positions
    ok = True
    for grain, (low, high) in enumerate(((8.0, 42.0), (58.0, 92.0))):
        inside = (p[:, 0] > low) & (p[:, 0] < high) & (p[:, 1] > 8.0) & (p[:, 1] < sides[1] - 8.0)
        volume = (high - low) * (sides[1] - 16.0) * sides[2]
        ratio = inside.sum() / volume / bulk_density
        ok &= check(f"density inside grain {grain + 1} / bulk", "1.00 ± 0.02", f"{ratio:.3f}",
                    abs(ratio - 1.0) < 0.02)  # fmt: skip
    whole = report.density_fraction
    ok &= check("density of the whole box / bulk", "0.95 to 1.01", f"{whole:.3f}",
                0.95 <= whole <= 1.01)  # fmt: skip
    ok &= check("closest pair (Å)", f"≥ {0.69 * NN:.2f}", f"{report.closest:.3f}",
                report.closest >= 0.69 * NN)  # fmt: skip
    return ok


def main() -> int:
    ok = perfect() & halves() & misorientation() & fitted() & sigma5() & density()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
