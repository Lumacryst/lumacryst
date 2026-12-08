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
* a 12° tilt boundary: two grains, and no dislocation inside either;
* partial dislocations: an edge and a screw dislocation of fcc copper built already
  split into their two Shockley partials (two Volterra fields a known distance
  apart, with the stacking fault between them): two lines of ⅙<112>, that distance
  apart, at 60° and 30° to their Burgers vectors, adding up to the perfect ½<110>;
  the number of atoms in the fault; the same with thermal noise; the builder's whole
  dislocation relaxed with EMT, which splits by itself; a fault right
  across the crystal, which has no edge and so no dislocation; and the vectors an
  edge at a fault may take.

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
    wanted = ["½<110>", "½<111>", "<100>", "<110>", "½<112>", "<111>"]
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


def split_dislocation(kind: str, width: float, noise: float = 0.0, order: int = 1):
    """fcc copper with a dislocation of Burgers vector ½[1-10] on (111), already split
    into Shockley partials ``width`` Å apart. ``kind``: "edge" (line along [-1-12]) or
    "screw" (line along [1-10]). ``order`` ±1 is which partial leads: one order leaves
    a stacking fault between them, the other an unphysical one (atoms on top of
    atoms), and the caller keeps the one that has the fault."""
    from ase.lattice.cubic import FaceCenteredCubic

    from lumacryst.builders.dislocation import displacement

    if kind == "edge":
        directions = [[1, -1, 0], [1, 1, 1], [-1, -1, 2]]
        first = np.array([1 / (2 * np.sqrt(2)), 0.0, order / (2 * np.sqrt(6))]) * A_CU
        size = (28, 14, 3)
    else:
        directions = [[1, 1, -2], [1, 1, 1], [1, -1, 0]]
        first = np.array([order / (2 * np.sqrt(6)), 0.0, 1 / (2 * np.sqrt(2))]) * A_CU
        size = (16, 14, 5)
    second = first * np.array([1.0, 1.0, -1.0]) if kind == "edge" else first * [-1.0, 1.0, 1.0]
    atoms = FaceCenteredCubic(directions=directions, size=size, symbol="Cu",
                              latticeconstant=A_CU, pbc=(False, False, True))  # fmt: skip
    pos = atoms.positions.copy()
    heights = np.unique(np.round(pos[:, 1], 3))
    y0 = heights[len(heights) // 2] + A_CU / np.sqrt(3) / 2  # between two (111) layers
    x0 = atoms.cell.lengths()[0] / 2 + 0.37

    def from_line(x):
        return np.c_[pos[:, 0] - x, pos[:, 1] - y0, pos[:, 2]]

    moved = displacement(from_line(x0 + width / 2), first, nu=0.34)
    moved += displacement(from_line(x0 - width / 2), second, nu=0.34)
    atoms.positions = pos + moved
    if noise:
        atoms.positions += np.random.default_rng(4).normal(0, noise, pos.shape)
    return atoms, first + second


def with_fault(kind: str, width: float, noise: float = 0.0):
    from lumacryst.analysis import ptm

    best = None
    for order in (1, -1):
        atoms, total = split_dislocation(kind, width, 0.0, order)
        hcp = int((ptm.classify(atoms, kinds=("fcc", "hcp")).names().astype(str) == "hcp").sum())
        if best is None or hcp > best[0]:
            best = (hcp, order)
    atoms, total = split_dislocation(kind, width, noise, best[1])
    return atoms, total, best[0]


def partial_checks() -> bool:
    from ase.lattice.cubic import FaceCenteredCubic

    from lumacryst.analysis.dislocation_lines import (
        admissible,
        find_dislocations,
        nearest_fault_vector,
    )

    ok = True
    width = 30.0
    for kind, angle in (("edge", 60.0), ("screw", 30.0)):
        atoms, total, hcp = with_fault(kind, width)
        r = find_dislocations(atoms)
        partials = [line for line in r.lines if line.family == "⅙<112>"]
        name = f"fcc {kind} ½<110> built as two Shockley partials {width:g} Å apart"
        ok &= check(
            name,
            "2 lines, ⅙<112>, Shockley",
            f"{len(r.lines)} line(s): " + ", ".join(f"{x.family} {x.name}" for x in r.lines),
            len(r.lines) == 2
            and len(partials) == 2
            and all(x.name == "Shockley partial" for x in partials),
        )
        if len(partials) != 2:
            continue
        one, two = partials
        gap = abs(one.points[:, 0].mean() - two.points[:, 0].mean())
        ok &= check(
            "... how far apart, and both in the glide plane",
            f"{width:g} Å ± 3; the same height ± 1.5 Å",
            f"{gap:.1f} Å; heights {one.points[:, 1].mean():.1f}, {two.points[:, 1].mean():.1f}",
            abs(gap - width) < 3.0 and abs(one.points[:, 1].mean() - two.points[:, 1].mean()) < 1.5,
        )
        # followed the same way along the line, the two add up to the perfect vector
        sense = np.sign(one.points[-1, 2] - one.points[0, 2]) * np.sign(
            two.points[-1, 2] - two.points[0, 2]
        )
        together = one.burgers_lab + sense * two.burgers_lab
        ok &= check(
            "... the two Burgers vectors add up to the perfect ½<110> that was built",
            "±[" + " ".join(f"{v:.3f}" for v in total) + "] Å ± 0.03",
            "[" + " ".join(f"{v:.3f}" for v in together) + "] Å",
            close_vector(together, total),
        )
        length = atoms.cell.lengths()[2]
        ok &= check(
            "... each as long as the cell, at the angle of that partial to its line",
            f"{length:.2f} Å ± 2 %, {angle:g}° ± 4",
            ", ".join(f"{x.length:.2f} Å {x.angle:.0f}°" for x in partials),
            all(abs(x.length / length - 1) < 0.02 and abs(x.angle - angle) < 4 for x in partials)
            and all(x.kind == "periodic" for x in partials),
        )
        per_atom = np.sqrt(3) / 4 * A_CU**2
        expected = 2 * width * length / per_atom
        ok &= check(
            "... atoms in the fault: two layers of the ribbon",
            f"{expected:.0f} ± 15 %",
            f"{hcp}",
            abs(hcp / expected - 1) < 0.15,
        )
        whole = find_dislocations(atoms, partials=False)
        ok &= check(
            "... with partials switched off: the one perfect dislocation, as before",
            "1 line, ½<110>",
            f"{len(whole.lines)} line(s), " + ", ".join(x.family for x in whole.lines),
            len(whole.lines) == 1 and whole.lines[0].family == "½<110>",
        )
        hot, _total, _hcp = with_fault(kind, width, noise=0.08)
        r = find_dislocations(hot)
        ok &= check(
            "... atoms moved 0.08 Å at random",
            "2 lines, ⅙<112>",
            f"{len(r.lines)} line(s): " + ", ".join(x.family for x in r.lines),
            len(r.lines) == 2 and all(x.family == "⅙<112>" for x in r.lines),
        )

    # not built split, but left to split by itself: the builder's undissociated edge
    # dislocation, relaxed with the EMT potential, in which copper's dislocations
    # dissociate as they do in the metal
    from ase.calculators.emt import EMT
    from ase.optimize import FIRE

    from lumacryst.builders.dislocation import build_dislocation

    built, _report = build_dislocation(bulk("Cu", a=A_CU, cubic=True), (1, 1, -2), (1, 1, 1),
                                       (-0.5, 0.5, 0.0), radius=28.0, nu=0.34,
                                       fixed_shell=5.0)  # fmt: skip
    before = find_dislocations(built)
    built.calc = EMT()
    FIRE(built, logfile=None).run(fmax=0.03, steps=250)
    built.calc = None
    r = find_dislocations(built)
    partials = [x for x in r.lines if x.family == "⅙<112>"]
    gap = abs(np.diff([x.points[:, 0].mean() for x in partials]))[0] if len(partials) == 2 else 0
    ok &= check(
        "the builder's edge dislocation, as built and after relaxing with EMT",
        "1 perfect ½<110>, then 2 Shockley partials at 60°, 8 to 30 Å apart",
        f"{len(before.lines)} {before.lines[0].family if before.lines else ''}, then "
        f"{len(r.lines)} line(s) "
        + ", ".join(f"{x.family} {x.angle:.0f}°" for x in r.lines)
        + f", {gap:.1f} Å apart",
        len(before.lines) == 1
        and before.lines[0].family == "½<110>"
        and len(r.lines) == 2
        and len(partials) == 2
        and all(abs(x.angle - 60) < 5 for x in partials)
        and 8 < gap < 30,
    )
    if len(partials) == 2:
        one, two = partials
        sense = np.sign(one.points[-1, 2] - one.points[0, 2]) * np.sign(
            two.points[-1, 2] - two.points[0, 2]
        )
        together = one.burgers_lab + sense * two.burgers_lab
        ok &= check(
            "... and the two still add up to the Burgers vector that was built",
            f"±[{A_CU / np.sqrt(2):.3f} 0 0] Å ± 0.03",
            "[" + " ".join(f"{v:.3f}" for v in together) + "] Å",
            close_vector(together, [A_CU / np.sqrt(2), 0, 0]),
        )

    # a fault right across a periodic crystal has no edge: nothing bounds it
    slab = FaceCenteredCubic(
        directions=[[1, -1, 0], [1, 1, -2], [1, 1, 1]],
        size=(8, 5, 6),
        symbol="Cu",
        latticeconstant=A_CU,
        pbc=(True, True, False),
    )
    top = slab.positions[:, 2] > slab.positions[:, 2].mean()
    for sign in (1.0, -1.0):
        faulted = slab.copy()
        faulted.positions[top] += sign * np.array([0.0, A_CU / np.sqrt(6), 0.0])
        r = find_dislocations(faulted)
        from lumacryst.analysis import ptm

        hcp = int((ptm.classify(faulted, kinds=("fcc", "hcp")).names().astype(str) == "hcp").sum())
        if hcp:
            break
    ok &= check(
        "a stacking fault right across the crystal",
        "two hcp layers (160 atoms), no dislocation",
        f"{hcp} hcp atoms, {len(r.lines)} line(s)",
        hcp == 160 and len(r.lines) == 0,
    )

    # the vectors an edge may take, in units of a/6
    rng = np.random.default_rng(2)
    lattice = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3)
                        for k in range(-2, 3) if (i + j + k) % 2 == 0])  # fmt: skip
    shifts = np.array([(s1, s2, -2 * s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)])
    truth = np.concatenate([3 * lattice] + [3 * lattice + s for s in shifts])
    truth = np.unique(truth, axis=0)
    noisy = truth / 3.0 + rng.uniform(-0.12, 0.12, truth.shape)  # in units of a/2
    found = nearest_fault_vector(noisy)
    ok &= check(
        "lattice vectors and lattice + fault shifts, moved by up to 0.12 (a/2), recovered",
        f"{len(truth)} of {len(truth)}",
        f"{int((found == truth).all(axis=1).sum())} of {len(truth)}",
        bool((found == truth).all()),
    )
    spacing = min(np.linalg.norm(a - b) for k, a in enumerate(truth[:400])
                  for b in truth[k + 1:400])  # fmt: skip
    ok &= check(
        "... the closest two such vectors are a stair-rod apart, ⅙<110>",
        f"{np.sqrt(2):.4f} (a/6)",
        f"{spacing:.4f} (a/6)",
        abs(spacing - np.sqrt(2)) < 1e-9,
    )
    plain = [(1, 1, -2), (2, 2, 2), (1, 1, 0)]
    ok &= check(
        "a fault shift is refused on an edge that touches no fault, a stair-rod always",
        "⅙[11-2] and ⅓[111] at a fault only; ⅙[110] never; ½[110] always",
        " ".join(f"{admissible(v, True)}/{admissible(v, False)}" for v in plain)
        + f" {admissible((3, 3, 0), False)}",
        admissible((1, 1, -2), True)
        and not admissible((1, 1, -2), False)
        and admissible((2, 2, 2), True)
        and not admissible((2, 2, 2), False)
        and not admissible((1, 1, 0), True)
        and admissible((3, 3, 0), False),
    )
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = rounding_checks()
    ok &= perfect_checks()
    ok &= straight_checks()
    ok &= loop_checks()
    ok &= boundary_checks()
    ok &= partial_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<34}  {ours:<40}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
