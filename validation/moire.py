"""Validation for twisted bilayers and moiré superlattices (B23).

The commensurate angles of a hexagonal lattice are known in closed form, so the
search can be checked exactly rather than by eye:

1. **The textbook series.** For a triangular lattice the commensurate twists are
   ``cos θ = (m² + 4mn + n²) / (2(m² + mn + n²))`` for coprime integers (m, n), with
   ``m² + mn + n²`` primitive cells per layer (Lopes dos Santos, Peres & Castro Neto,
   *Phys. Rev. Lett.* 99, 256802 (2007); Shallcross *et al.*, *Phys. Rev. B* 81,
   165105 (2010)). Our search finds exactly these angles and cell sizes, which for
   graphene gives the familiar 21.787° / 28 atoms, 13.174° / 76, 9.430° / 148,
   7.341° / 244 and 5.086° / 508 bilayer cells.
2. **The cell really is shared.** For every angle found, both layers' lattice vectors
   land on the moiré lattice to machine precision: the integer matrices reproduce the
   same Cartesian cell from the unrotated and the rotated lattice.
3. **The built structure is sound.** Bond lengths inside each layer are unchanged
   (1.420 Å for graphene), no two atoms sit on top of each other, the layer spacing is
   what was asked for, the composition is twice the layer's, and the moiré period
   follows ``a / (2 sin(θ/2))``.
4. **A square lattice** has its own series (the Pythagorean one, 36.87°, 22.62°, …
   from (3,4,5)-type triangles), which the same search finds — it is not hard-wired
   for hexagonal layers.
5. **Other layers.** hBN, MoS₂ and WSe₂ (two and three atom layers) twist into cells
   with the same angles and the right number of atoms.

Run: python validation/moire.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
from math import gcd

import numpy as np
from ase import Atoms

from lumacryst.builders.moire import (
    build_moire,
    commensurate_angles,
    graphene_layer,
    in_plane,
    rotation,
    standard_layer,
)

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def textbook_angles(max_index: int = 6) -> dict[float, int]:
    """{angle: primitive cells per layer} from the closed form, for a triangular lattice."""
    out: dict[float, int] = {}
    for m in range(1, max_index + 1):
        for n in range(m + 1, max_index + 2):
            if gcd(m, n) != 1:
                continue
            q = m * m + m * n + n * n
            cosine = (m * m + 4 * m * n + n * n) / (2 * q)
            angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
            key = round(angle, 6)
            if key not in out or q < out[key]:
                out[key] = q
    return out


def series() -> bool:
    ok = True
    layer = graphene_layer()
    found = {round(c.angle, 6): c for c in commensurate_angles(
        layer.cell.array, max_index=6, max_cells=200, max_angle=59.0, limit=200)}  # fmt: skip
    want = textbook_angles(5)
    missing = [a for a in want if a not in found and want[a] <= 200]
    ok &= check("every textbook angle is found", f"{len(want)} angles from (m, n)",
                f"{len(found)} found, {len(missing)} missing", not missing)  # fmt: skip
    for angle, cells in sorted(want.items())[:6]:
        if cells > 200:
            continue
        got = found.get(angle)
        good = got is not None and got.n_cells == cells
        ok &= check(f"θ = {angle:.4f}°: cells per layer", f"m²+mn+n² = {cells}",
                    "not found" if got is None else f"{got.n_cells}", good)  # fmt: skip

    for target, atoms in ((21.786789, 28), (13.173549, 76), (9.430007, 148),
                          (7.341000, 244), (5.085853, 508)):  # fmt: skip
        built, report = build_moire(layer, target, max_cells=400)
        period = 2.46 / (2 * np.sin(np.radians(report.angle / 2)))
        good = (
            len(built) == atoms
            and abs(report.angle - target) < 1e-3
            and abs(report.a - period) < 0.02
            and report.strain < 1e-9
        )
        ok &= check(f"graphene bilayer at {target:.3f}°", f"{atoms} atoms, period "
                    f"{period:.3f} Å", f"{len(built)} atoms, {report.a:.3f} Å, "
                    f"{report.angle:.4f}°", good)  # fmt: skip
    return ok


def shared_cell() -> bool:
    """Both layers must land on the same lattice, to machine precision."""
    ok = True
    for name, cell in (("graphene", graphene_layer().cell.array),
                       ("square", np.diag([3.0, 3.0, 20.0])),
                       ("rectangular", np.diag([3.0, 4.5, 20.0]))):  # fmt: skip
        plane = in_plane(cell)
        found = commensurate_angles(cell, max_index=6, max_cells=120, max_angle=89.0,
                                    limit=12)  # fmt: skip
        worst = 0.0
        for option in found:
            bottom = np.asarray(option.first, float) @ plane
            top = np.asarray(option.second, float) @ (rotation(option.angle) @ plane.T).T
            worst = max(worst, float(np.abs(bottom - top).max()))
        ok &= check(f"{name}: the two layers share the cell", "identical cells",
                    f"{len(found)} angles, largest difference {worst:.1e} Å",
                    bool(found) and worst < 1e-9)  # fmt: skip
    # the square lattice's own series: 36.87° from the (3, 4, 5) triangle
    square = commensurate_angles(np.diag([3.0, 3.0, 20.0]), max_index=6, max_cells=60,
                                 max_angle=89.0, limit=40)  # fmt: skip
    angles = [round(c.angle, 3) for c in square]
    ok &= check("square lattice: Pythagorean angles", "36.870° and 22.620° among them",
                f"{angles[:6]}", 36.87 in angles and 22.62 in angles)  # fmt: skip
    return ok


def structure() -> bool:
    ok = True
    layer = graphene_layer()
    atoms, _report = build_moire(layer, 13.1736, spacing=3.4, vacuum=18.0, max_cells=400)
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, 9e9)
    closest = float(distances.min())
    ok &= check("graphene bonds survive the twist", "1.420 Å (nearest neighbours)",
                f"{closest:.4f} Å", abs(closest - 1.4203) < 1e-3)  # fmt: skip
    z = atoms.positions[:, 2]
    gap = float(np.sort(np.unique(np.round(z, 6)))[-1] - np.sort(np.unique(np.round(z, 6)))[0])
    ok &= check("interlayer spacing", "3.400 Å", f"{gap:.4f} Å", abs(gap - 3.4) < 1e-6)
    ok &= check("vacuum above and below", "18 Å", f"{atoms.cell.array[2, 2] - gap:.2f} Å",
                abs(atoms.cell.array[2, 2] - gap - 18.0) < 1e-6)  # fmt: skip
    ok &= check("composition is twice the layer's", "C76",
                atoms.get_chemical_formula(), atoms.get_chemical_formula() == "C76")  # fmt: skip

    for name, per_layer in (("hBN", 2), ("MoS2", 3), ("WSe2", 3)):
        built, rep = build_moire(standard_layer(name), 21.7868, max_cells=100)
        want = 2 * per_layer * rep.n_cells
        ok &= check(f"{name} bilayer at 21.787°", f"{want} atoms",
                    f"{len(built)} atoms ({built.get_chemical_formula()})",
                    len(built) == want)  # fmt: skip

    # a layer whose c is not perpendicular is refused rather than silently sheared
    skew = Atoms("C", cell=[[2.46, 0, 0], [-1.23, 2.13, 0], [0.5, 0, 20]], pbc=True)
    refused = False
    try:
        build_moire(skew, 21.787)
    except Exception as e:  # BuildError
        refused = "perpendicular" in str(e)
    ok &= check("a sheared stacking axis is refused", "refused", "refused" if refused
                else "accepted", refused)  # fmt: skip
    return ok


def main() -> int:
    ok = series() & shared_cell() & structure()
    w = max(len(r[0]) for r in rows)
    v = max(len(r[1]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<{v}}  {ours:<44}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
