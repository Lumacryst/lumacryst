"""Validation for coincidence-site-lattice grain boundaries (B18).

A CSL boundary is decided by arithmetic, not by taste, so every claim here can be
checked against something independent of the code under test:

1. **The closed form.** For a cubic lattice the coincidence rotations about [uvw] are
   ``θ = 2 arctan(y√N / x)`` with ``Σ = (x² + N y²)`` divided down to an odd number,
   for coprime x, y and ``N = u² + v² + w²`` (S. Ranganathan, *Acta Cryst.* 21, 197
   (1966)). The formula is implemented here from the paper and compared with what the
   builder enumerates: they agree exactly for [001], [111] and [110] up to Σ30,
   reproducing the textbook table — Σ5 at 36.870°, Σ13 at 22.620°, Σ17 at 28.073°
   about [001]; Σ3 at 60°, Σ7 at 38.213°, Σ21 at 21.787° about [111]; Σ3 at 70.529°,
   Σ9 at 38.942°, Σ11 at 50.479° about [110].
2. **Σ means what it says.** An fcc lattice is generated, rotated by the angle, and
   the sites that land back on the lattice are counted. The density of coincident
   sites comes out as 1 in Σ for every case tried — which is the definition of Σ, and
   is measured here from the lattice itself without asking the builder anything.
3. **A rounded angle is not a coincidence angle.** Rotating by 70.5288° instead of
   70.52877936550931° about [110] collapses the coincident-site density from 1 in 3 to
   roughly 1 in 32: the CSL is gone. This is why the builder looks the angle up from Σ
   and the dialog offers no box to type degrees into.
4. **The coherent twin.** Σ3 60° about [111] on the (111) plane is the fcc annealing
   twin, and it is coherent: no bond is stretched or broken anywhere, including at the
   boundary. Built from copper, every atom has exactly 12 neighbours at exactly the
   bulk nearest-neighbour distance of 2.5562 Å. Nothing is relaxed or adjusted to make
   this come out — a wrong rotation, plane or stacking would show up immediately.
5. **Vacuum.** Opening a gap at the boundaries must change the cell and nothing else:
   the c axis grows by exactly twice the gap, no atom is added, lost or moved relative
   to its own grain, and the closest pair of atoms is the same as without vacuum.
   pymatgen's own ``vacuum_thickness`` fails this — it adds the gap along the outward
   normal of the a-b plane without checking the sense of the c axis, so for the
   ordinary Σ5 [001] (1 2 0) boundary of copper it *subtracts* 16 Å from a 32 Å cell
   and leaves atoms 0.08 Å apart — which is why the wrapper opens the gap itself.
6. **Boundaries of a hexagonal metal.** The basal twists of hcp magnesium and titanium
   come out at Σ7 21.787°/38.213° and Σ13 27.796°/32.204°, the same angles the
   triangular lattice gives in the moiré validation, as it must: a basal twist
   boundary and a twisted bilayer are the same coincidence problem.

Run: python validation/grain_boundaries.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
from math import atan, degrees, gcd, sqrt

import numpy as np
from ase.build import bulk
from ase.neighborlist import neighbor_list

from lumacryst.builders.boundaries import (
    angles_for,
    grain_boundary,
    lattice_type,
    planes_for,
    sigma_values,
)
from lumacryst.core.data import Structure

#: Copper: a = 3.615 Å, nearest neighbour a/√2.
A_CU = 3.615
NN_CU = A_CU / sqrt(2.0)

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def copper() -> Structure:
    return Structure.from_ase(bulk("Cu", "fcc", a=A_CU, cubic=True))


# ----------------------------------------------------------------- 1. closed form
def ranganathan(axis, max_sigma: int = 30, limit: int = 14) -> dict[int, list[float]]:
    """Σ and rotation angles from Ranganathan's formula, written from the paper."""
    u, v, w = axis
    n = u * u + v * v + w * w
    out: dict[int, set[float]] = {}
    for x in range(1, limit + 1):
        for y in range(1, limit + 1):
            if gcd(x, y) != 1:
                continue
            sigma = x * x + n * y * y
            while sigma % 2 == 0:
                sigma //= 2
            if sigma == 1 or sigma > max_sigma:
                continue
            angle = 2 * degrees(atan(y * sqrt(n) / x))
            if angle <= 180:
                out.setdefault(sigma, set()).add(angle)
    return {k: sorted(v) for k, v in sorted(out.items())}


def closed_form() -> bool:
    ok = True
    cu = copper()
    for axis in ((0, 0, 1), (1, 1, 1), (1, 1, 0)):
        theory = ranganathan(axis)
        ours = {e.sigma: list(e.angles) for e in sigma_values(cu, axis, cutoff=30)}
        missing = [s for s in theory if s not in ours]
        wrong = []
        for sigma, angles in theory.items():
            for angle in angles:
                if not any(abs(angle - a) < 1e-6 for a in ours.get(sigma, [])):
                    wrong.append((sigma, round(angle, 4)))
        label = "".join(str(v) for v in axis)
        ok &= check(
            f"Σ list about [{label}] matches Ranganathan",
            f"Σ {sorted(theory)}",
            f"Σ {sorted(ours)}" + (f" missing {missing} wrong {wrong}" if missing or wrong else ""),
            not missing and not wrong,
        )
    # the handful of angles every textbook prints
    for axis, sigma, angle in (((0, 0, 1), 5, 36.8699), ((0, 0, 1), 13, 22.6199),
                               ((0, 0, 1), 17, 28.0725), ((1, 1, 1), 3, 60.0),
                               ((1, 1, 1), 7, 38.2132), ((1, 1, 1), 21, 21.7868),
                               ((1, 1, 0), 3, 70.5288), ((1, 1, 0), 9, 38.9424),
                               ((1, 1, 0), 11, 50.4788)):  # fmt: skip
        got = angles_for(cu, axis, sigma)
        near = min(got, key=lambda a: abs(a - angle))
        label = "".join(str(v) for v in axis)
        ok &= check(f"Σ{sigma} about [{label}]", f"{angle:.4f}°", f"{near:.4f}°",
                    abs(near - angle) < 5e-4)  # fmt: skip
    return ok


# --------------------------------------------------------- 2-3. coincident sites
def coincident_fraction(axis, angle: float, reach: int = 16) -> float:
    """One coincident site in how many? Measured on the fcc lattice itself."""
    direction = np.asarray(axis, float)
    direction /= np.linalg.norm(direction)
    theta = np.radians(angle)
    cross = np.array([[0, -direction[2], direction[1]],
                      [direction[2], 0, -direction[0]],
                      [-direction[1], direction[0], 0]])  # fmt: skip
    rotation = np.eye(3) + np.sin(theta) * cross + (1 - np.cos(theta)) * (cross @ cross)
    grid = np.arange(-reach, reach + 1)
    cells = np.array(np.meshgrid(grid, grid, grid, indexing="ij")).reshape(3, -1).T.astype(float)
    basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    points = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3)
    radius = reach * 0.55
    points = points[np.linalg.norm(points, axis=1) <= radius]
    turned = points @ rotation.T
    inside = np.linalg.norm(turned, axis=1) <= radius
    doubled = np.round(turned * 2)
    on_lattice = np.abs(turned * 2 - doubled).max(axis=1) < 1e-8
    on_fcc = doubled.astype(int).sum(axis=1) % 2 == 0
    hits = int((on_lattice & on_fcc & inside).sum())
    return float(inside.sum()) / hits if hits else float("inf")


def coincidence() -> bool:
    ok = True
    cu = copper()
    for axis, sigma in (((0, 0, 1), 5), ((0, 0, 1), 13), ((1, 1, 1), 3),
                        ((1, 1, 1), 7), ((1, 1, 0), 3), ((1, 1, 0), 9),
                        ((1, 1, 0), 11)):  # fmt: skip
        angle = angles_for(cu, axis, sigma)[0]
        ratio = coincident_fraction(axis, angle)
        label = "".join(str(v) for v in axis)
        ok &= check(f"coincident sites for Σ{sigma} [{label}]", f"1 in {sigma}",
                    f"1 in {ratio:.3f}", abs(ratio - sigma) < 0.08 * sigma)  # fmt: skip
    # the same rotation, angle rounded to four decimals: the CSL disappears
    rounded = coincident_fraction((1, 1, 0), 70.5288)
    ok &= check("a rounded angle destroys the CSL", "far from 1 in 3",
                f"1 in {rounded:.1f}", rounded > 10)  # fmt: skip
    return ok


# ----------------------------------------------------------- 4. the coherent twin
def coherent_twin() -> bool:
    ok = True
    atoms, report = grain_boundary(copper(), (1, 1, 1), sigma=3, plane=(1, 1, 1), expand_times=3)
    distances = atoms.get_all_distances(mic=True) + np.eye(len(atoms)) * 99
    closest = float(distances.min())
    counts = np.bincount(neighbor_list("i", atoms, NN_CU * 1.05), minlength=len(atoms))
    ok &= check("Σ3 [111] (111) is the twin", "Σ3 at 60.000°",
                f"Σ{report.sigma} at {report.angle:.3f}°",
                report.sigma == 3 and abs(report.angle - 60.0) < 1e-6)  # fmt: skip
    ok &= check("no bond is shortened at a coherent twin", f"{NN_CU:.4f} Å",
                f"{closest:.4f} Å", abs(closest - NN_CU) < 1e-4)  # fmt: skip
    ok &= check("every atom keeps 12 neighbours", "12 everywhere",
                f"{counts.min()}–{counts.max()}", counts.min() == counts.max() == 12)  # fmt: skip
    kinds = {p.plane: p.kind for p in planes_for((1, 1, 1), report.angle)}
    ok &= check("(111) at Σ3 is classed a twist", "Twist", str(kinds.get((1, 1, 1))),
                kinds.get((1, 1, 1)) == "Twist")  # fmt: skip
    ok &= check("(1 -1 0) at Σ3 is a symmetric tilt", "Symmetric tilt",
                str(kinds.get((1, -1, 0))), kinds.get((1, -1, 0)) == "Symmetric tilt")  # fmt: skip
    return ok


# ------------------------------------------------------------------- 5. vacuum
def vacuum() -> bool:
    ok = True
    cu = copper()
    plain, _ = grain_boundary(cu, (0, 0, 1), sigma=5, plane=(1, 2, 0), expand_times=2)
    base_c = float(np.linalg.norm(np.asarray(plain.cell)[2]))
    base_min = float((plain.get_all_distances(mic=True) + np.eye(len(plain)) * 99).min())
    for gap in (5.0, 8.0, 15.0):
        atoms, report = grain_boundary(cu, (0, 0, 1), sigma=5, plane=(1, 2, 0),
                                       expand_times=2, vacuum=gap)  # fmt: skip
        length = float(np.linalg.norm(np.asarray(atoms.cell)[2]))
        closest = float((atoms.get_all_distances(mic=True) + np.eye(len(atoms)) * 99).min())
        direction = np.asarray(atoms.cell)[2] / length
        along = np.sort(atoms.get_positions() @ direction)
        widest = float(np.diff(along).max())
        ok &= check(f"c grows by twice {gap:g} Å of vacuum", f"{base_c + 2 * gap:.3f} Å",
                    f"{length:.3f} Å", abs(length - base_c - 2 * gap) < 1e-6)  # fmt: skip
        ok &= check(f"no atom is lost to {gap:g} Å of vacuum", f"{len(plain)} atoms",
                    f"{len(atoms)} atoms", len(atoms) == len(plain))  # fmt: skip
        ok &= check(f"the grains are untouched by {gap:g} Å of vacuum",
                    f"closest pair {base_min:.4f} Å", f"{closest:.4f} Å",
                    abs(closest - base_min) < 1e-9)  # fmt: skip
        ok &= check(f"the gap really is {gap:g} Å", f"{gap:.3f} Å", f"{widest:.3f} Å",
                    abs(widest - gap) < 1e-6)  # fmt: skip
        ok &= check(f"{gap:g} Å is reported", f"{gap:g} Å", f"{report.vacuum:g} Å",
                    report.vacuum == gap)  # fmt: skip
    return ok


# -------------------------------------------------------------- 6. a hcp metal
def hexagonal() -> bool:
    ok = True
    for name, a, c in (("Mg", 3.21, 5.21), ("Ti", 2.95, 4.68)):
        s = Structure.from_ase(bulk(name, crystalstructure="hcp", a=a, c=c))
        ok &= check(f"{name} is recognised as hexagonal", "hexagonal", lattice_type(s),
                    lattice_type(s) == "hexagonal")  # fmt: skip
        found = {e.sigma: e.angles for e in sigma_values(s, (0, 0, 1), cutoff=13)}
        want = {7: 21.7868, 13: 27.7958}
        for sigma, angle in want.items():
            got = found.get(sigma, ())
            near = min(got, key=lambda x: abs(x - angle)) if got else float("nan")
            ok &= check(f"{name} basal Σ{sigma}", f"{angle:.4f}°", f"{near:.4f}°",
                        bool(got) and abs(near - angle) < 5e-4)  # fmt: skip
    return ok


def main() -> int:
    ok = closed_form() & coincidence() & coherent_twin() & vacuum() & hexagonal()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
