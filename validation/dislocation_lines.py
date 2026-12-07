"""Validation of dislocation analysis (N08).

Against dislocations whose Burgers vector, line and length are known because they
were put there, none of them by the code under test:

* the nearest-lattice-vector rounding against lattice vectors with noise added;
* perfect crystals, cold and thermally rattled: no dislocation;
* the five straight dislocations of the builder (B19: fcc edge, screw and 60°; bcc
  screw and edge): one line through the cell, of the built Burgers vector, as long
  as the cell, of the built character; again with thermal noise, and with free ends;
* a glide loop made from the solid angle of a circle (Burgers' displacement
  formula): one closed loop, its Burgers vector, circumference and radius;
* a 3° tilt boundary, which is a wall of edge dislocations: their spacing against
  Frank's formula b / (2 sin θ/2);
* a 12° tilt boundary: two grains, and no dislocation inside either.

Run:  python validation/dislocation_lines.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111

rows: list[tuple[str, str, str, bool]] = []
A_CU, A_FE = 3.615, 2.866


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def close_vector(found, built, tol: float = 0.03) -> bool:
    """Equal up to the sign, which goes with the direction the line is followed in."""
    found, built = np.asarray(found, float), np.asarray(built, float)
    return bool(min(np.abs(found - built).max(), np.abs(found + built).max()) < tol)


def rounding_checks() -> bool:
    from lumacryst.analysis.dislocation_lines import family, nearest_lattice_vector

    ok = True
    rng = np.random.default_rng(0)
    for lattice, basis in (("fcc", [[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
                           ("bcc", [[-1, 1, 1], [1, -1, 1], [1, 1, -1]])):  # fmt: skip
        true = rng.integers(-4, 5, size=(20000, 3)) @ np.array(basis)  # units of a/2
        noise = rng.normal(size=true.shape)
        # half the shortest distance between lattice points is the most that can be undone
        reach = 0.5 * (np.sqrt(2.0) if lattice == "fcc" else np.sqrt(3.0))
        noise *= rng.uniform(0, 0.98 * reach, size=(len(true), 1)) / np.linalg.norm(
            noise, axis=1, keepdims=True
        )
        back = nearest_lattice_vector(true + noise, lattice)
        wrong = int((back != true).any(axis=1).sum())
        ok &= check(f"{lattice}: lattice vectors moved by up to {0.98 * reach:.2f} (a/2) recovered",
                    "20000 of 20000", f"{20000 - wrong} of 20000", wrong == 0)  # fmt: skip
    names = [family(v) for v in ((0.5, -0.5, 0), (0.5, 0.5, -0.5), (0, 1, 0), (-1, 1, 0),
                                 (0.5, 1.0, -0.5), (1, 1, 1))]  # fmt: skip
    wanted = ["½<110>", "½<111>", "<100>", "<110>", "½<211>", "<111>"]
    ok &= check("names of Burgers vector families", " ".join(wanted), " ".join(names),
                names == wanted)  # fmt: skip
    return ok


def perfect_checks() -> bool:
    from lumacryst.analysis.dislocation_lines import find_dislocations

    ok = True
    for name, crystal in (("fcc Cu", bulk("Cu", "fcc", a=A_CU, cubic=True).repeat(6)),
                          ("bcc Fe", bulk("Fe", "bcc", a=A_FE, cubic=True).repeat(7))):  # fmt: skip
        for sigma in (0.0, 0.1):
            atoms = crystal.copy()
            if sigma:
                atoms.rattle(sigma, seed=4)
            r = find_dislocations(atoms)
            label = f"{name}, perfect" + (f", atoms moved {sigma} Å at random" if sigma else "")
            a = A_CU if "Cu" in name else A_FE
            ok &= check(label, "no dislocation", f"{len(r.lines)} line(s), a = {r.a:.3f} Å",
                        not r.lines and abs(r.a - a) < 0.02)  # fmt: skip
    return ok


def straight_checks() -> bool:
    from lumacryst.analysis.dislocation_lines import find_dislocations
    from lumacryst.builders.dislocation import PRESETS, build_dislocation

    ok = True
    expected = {"edge": "edge", "screw": "screw", "60°": "mixed"}
    for name, (line, plane, burgers, lattice) in PRESETS.items():
        crystal = (bulk("Cu", "fcc", a=A_CU, cubic=True) if lattice == "fcc"
                   else bulk("Fe", "bcc", a=A_FE, cubic=True))  # fmt: skip
        atoms, report = build_dislocation(crystal, line, plane, burgers, radius=16.0, length=18.0)
        repeat = float(atoms.cell.cellpar()[2])
        character = next(v for k, v in expected.items() if k in name)
        r = find_dislocations(atoms)
        one = len(r.lines) == 1
        first = r.lines[0] if r.lines else None
        short = name.split("(")[0].strip()
        ok &= check(f"{short}: lines found", "1, through the cell",
                    f"{len(r.lines)}" + (f", {first.kind}" if first else ""),
                    one and first.kind == "periodic")  # fmt: skip
        if not one:
            continue
        built = report.burgers  # Å, in the axes of the built atoms
        family = "½<110>" if lattice == "fcc" else "½<111>"
        ok &= check("... Burgers vector, in the axes of the atoms",
                    "±[" + " ".join(f"{v:.3f}" for v in built) + f"] Å ± 0.03, {family}",
                    "[" + " ".join(f"{v:.3f}" for v in first.burgers_lab) + f"] Å, {first.family}",
                    close_vector(first.burgers_lab, built) and first.family == family)  # fmt: skip
        ok &= check("... length", f"{repeat:.2f} Å ± 1.5 %", f"{first.length:.2f} Å",
                    abs(first.length / repeat - 1) < 0.015)  # fmt: skip
        ok &= check("... character", character, f"{first.character} ({first.angle:.0f}°)",
                    first.character == character)  # fmt: skip
        rho = repeat / atoms.get_volume() * 1e20
        ok &= check("... density", f"{rho:.3e} m⁻² ± 1.5 %", f"{r.density:.3e} m⁻²",
                    abs(r.density / rho - 1) < 0.015)  # fmt: skip
        if "fcc edge" in name or "bcc screw" in name:
            hot = atoms.copy()
            hot.rattle(0.1, seed=3)
            r = find_dislocations(hot)
            good = (len(r.lines) == 1 and close_vector(r.lines[0].burgers_lab, built)
                    and abs(r.lines[0].length / repeat - 1) < 0.03)  # fmt: skip
            ok &= check("... atoms moved 0.1 Å at random", f"1 line, {repeat:.2f} Å ± 3 %",
                        f"{len(r.lines)} line(s)"
                        + (f", {r.lines[0].length:.2f} Å" if r.lines else ""), good)  # fmt: skip
            cut = atoms.copy()
            cut.pbc = False
            r = find_dislocations(cut)
            good = (len(r.lines) == 1 and r.lines[0].kind == "open"
                    and close_vector(r.lines[0].burgers_lab, built)
                    and 0.9 * repeat < r.lines[0].length <= 1.01 * repeat)  # fmt: skip
            ok &= check("... with free ends: a line from end to end",
                        f"1 open line, {0.9 * repeat:.1f}–{repeat:.1f} Å",
                        f"{len(r.lines)} line(s)"
                        + (f", {r.lines[0].kind}, {r.lines[0].length:.2f} Å" if r.lines else ""),
                        good)  # fmt: skip
    return ok


def solid_angle(points: np.ndarray, centre: np.ndarray, radius: float, n: int = 96) -> np.ndarray:
    """Solid angle of a circle in the xy plane seen from each point (van Oosterom &
    Strackee's formula, summed over a fan of triangles)."""
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = centre + radius * np.c_[np.cos(phi), np.sin(phi), 0 * phi]
    c = centre - points
    cn = np.linalg.norm(c, axis=1)
    total = np.zeros(len(points))
    for i in range(n):
        a, b = ring[i] - points, ring[(i + 1) % n] - points
        an, bn = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        num = np.einsum("ij,ij->i", c, np.cross(a, b))
        den = (cn * an * bn + np.einsum("ij,ij->i", c, a) * bn
               + np.einsum("ij,ij->i", c, b) * an + np.einsum("ij,ij->i", a, b) * cn)  # fmt: skip
        total += 2 * np.arctan2(num, den)
    return total


def loop_checks() -> bool:
    from lumacryst.analysis.dislocation_lines import find_dislocations

    ok = True
    radius = 14.0
    atoms = fcc111("Cu", size=(22, 24, 12), a=A_CU, orthogonal=True, periodic=True)
    z = np.unique(atoms.positions[:, 2].round(3))
    centre = np.array([atoms.cell[0, 0] / 2 + 0.3, atoms.cell[1, 1] / 2 + 0.2,
                       0.5 * (z[5] + z[6])])  # fmt: skip
    b = np.array([A_CU / np.sqrt(2), 0.0, 0.0])  # ½[1̄10], in the (111) plane of the loop
    atoms.positions += np.outer(solid_angle(atoms.positions, centre, radius) / (4 * np.pi), b)
    for sigma in (0.0, 0.08):
        shaken = atoms.copy()
        if sigma:
            shaken.rattle(sigma, seed=2)
        r = find_dislocations(shaken)
        one = len(r.lines) == 1
        label = "glide loop of radius 14 Å on (111)" + (f", atoms moved {sigma} Å" if sigma else "")
        ok &= check(label, "1 closed loop, ½<110>",
                    f"{len(r.lines)} line(s)"
                    + (f", {r.lines[0].kind}, {r.lines[0].family}" if r.lines else ""),
                    one and (r.lines[0].kind, r.lines[0].family) == ("loop", "½<110>"))  # fmt: skip
        if not one:
            continue
        loop = r.lines[0]
        ok &= check("... Burgers vector in the axes of the atoms",
                    f"±[{b[0]:.3f} 0 0] Å ± 0.05",
                    "[" + " ".join(f"{v:.3f}" for v in loop.burgers_lab) + "] Å",
                    close_vector(loop.burgers_lab, b, 0.05))  # fmt: skip
        around = 2 * np.pi * radius
        ok &= check("... circumference", f"{around:.1f} Å ± 3 %", f"{loop.length:.1f} Å",
                    abs(loop.length / around - 1) < 0.03)  # fmt: skip
        mid = loop.points[:-1].mean(axis=0)
        rho = np.linalg.norm((loop.points - mid)[:, :2], axis=1)
        ok &= check("... radius, and distance of its centre from the circle's",
                    "14.0 ± 1.25 Å, < 1 Å",
                    f"{rho.min():.2f}–{rho.max():.2f} Å, {np.linalg.norm(mid - centre):.2f} Å",
                    rho.min() > 12.75 and rho.max() < 15.25
                    and np.linalg.norm(mid - centre) < 1.0)  # fmt: skip
    return ok


def tilt_boundary(theta_deg: float, height: float, width: float = 36.0, layers: int = 3) -> Atoms:
    """Two fcc crystals turned ±θ/2 about [001], meeting on the plane x = 0 whose
    normal is [110] when θ = 0; free surfaces in x and y, periodic along [001]."""
    from scipy.spatial import cKDTree

    theta = np.radians(theta_deg)
    axes = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    n = int((height + width) / A_CU * 1.5) + 4
    grid = np.mgrid[-n : n + 1, -n : n + 1, 0:layers].reshape(3, -1).T
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    lattice = ((grid[:, None, :] + basis[None]).reshape(-1, 3) * A_CU) @ axes.T
    halves = []
    for sign in (1, -1):
        c, s = np.cos(sign * theta / 2), np.sin(sign * theta / 2)
        pts = lattice @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        side = (pts[:, 0] < 0) & (pts[:, 0] > -width) if sign > 0 else (
            (pts[:, 0] >= 0) & (pts[:, 0] < width))  # fmt: skip
        halves.append(pts[side & (pts[:, 1] >= 0) & (pts[:, 1] < height)])
    left, right = halves
    gap, _ = cKDTree(left).query(right)
    right = right[gap > 0.7 * A_CU / np.sqrt(2)]  # one of each pair that overlaps
    pts = np.vstack([left, right]) + np.array([width + 10, 10, 0])
    return Atoms("Cu" * len(pts), positions=pts, pbc=(False, False, True),
                 cell=[2 * width + 20, height + 20, layers * A_CU])  # fmt: skip


def boundary_checks() -> bool:
    from lumacryst.analysis.dislocation_lines import find_dislocations

    ok = True
    b = A_CU / np.sqrt(2)
    frank = b / (2 * np.sin(np.radians(3.0) / 2))
    atoms = tilt_boundary(3.0, 160.0)
    r = find_dislocations(atoms)
    ys = np.sort([line.points[:, 1].mean() for line in r.lines])
    ok &= check("3° [001] tilt boundary, 160 Å high: dislocations in the wall",
                f"{160 / frank:.1f} (3 or 4)", f"{len(r.lines)} in {r.n_grains} grain",
                len(r.lines) in (3, 4) and r.n_grains == 1)  # fmt: skip
    if len(ys) > 1:
        spacing = np.diff(ys)
        ok &= check("... their spacing against Frank's b / (2 sin θ/2)",
                    f"{frank:.1f} Å ± 3 %", f"{spacing.min():.1f}–{spacing.max():.1f} Å",
                    np.all(np.abs(spacing / frank - 1) < 0.03))  # fmt: skip
        b0 = r.lines[0].burgers_lab
        same = all(line.family == "½<110>" and line.character == "edge"
                   and close_vector(line.burgers_lab, b0) for line in r.lines)  # fmt: skip
        ok &= check("... all edge dislocations of one ½<110>", "yes", "yes" if same else "no", same)
        x = np.array([line.points[:, 0].mean() for line in r.lines])
        ok &= check("... and in the boundary plane", "x = 46.0 ± 2.5 Å",
                    f"{x.min():.1f}–{x.max():.1f} Å", np.all(np.abs(x - 46.0) < 2.5))  # fmt: skip
    wide = find_dislocations(tilt_boundary(12.0, 80.0, width=30.0))
    ok &= check("12° tilt boundary: a grain boundary, not dislocations", "2 grains, no line",
                f"{wide.n_grains} grains, {len(wide.lines)} line(s)",
                wide.n_grains == 2 and not wide.lines)  # fmt: skip
    return ok


def main() -> int:
    ok = rounding_checks()
    ok &= perfect_checks()
    ok &= straight_checks()
    ok &= loop_checks()
    ok &= boundary_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<34}  {ours:<40}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
