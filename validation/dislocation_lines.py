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
  edge at a fault may take;
* hcp magnesium (two atoms per lattice point, c/a measured): the a, c and c + a
  dislocations built with the Volterra field, a basal dislocation built whole and
  built split into its two Shockley partials;
* diamond-cubic silicon: a perfect ½<110> edge dislocation with the cut in the
  shuffle set and in the glide set, and one built split into Shockley partials with
  the stacking fault (hexagonal diamond) between them.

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


def volterra(atoms, parts, y0, noise: float = 0.0):
    """``atoms`` (line along z, glide plane normal y) with straight dislocations put in:
    ``parts`` is a list of (x position, Burgers vector)."""
    from lumacryst.builders.dislocation import displacement

    pos = atoms.positions.copy()
    moved = np.zeros_like(pos)
    for x0, burgers in parts:
        moved += displacement(np.c_[pos[:, 0] - x0, pos[:, 1] - y0, pos[:, 2]],
                              np.asarray(burgers, float), nu=0.3)  # fmt: skip
    out = atoms.copy()
    out.positions = pos + moved
    if noise:
        out.positions += np.random.default_rng(6).normal(0, noise, pos.shape)
    return out


def gap_between_layers(atoms, widest: bool = True) -> float:
    """A height midway between two layers near the middle of the block: across the
    widest gap there, or the narrowest (diamond has both)."""
    heights = np.unique(np.round(atoms.positions[:, 1], 3))
    gaps = np.diff(heights)
    middle = range(len(heights) // 2 - 3, len(heights) // 2 + 3)
    k = max(middle, key=lambda i: gaps[i]) if widest else min(middle, key=lambda i: gaps[i])
    return float((heights[k] + heights[k + 1]) / 2)


def describe(result) -> str:
    return f"{len(result.lines)} line(s): " + ", ".join(
        f"{x.family} {x.name}" for x in result.lines
    )


def hcp_checks() -> bool:
    from ase.build import bulk as ase_bulk
    from ase.lattice.hexagonal import HexagonalClosedPacked

    from lumacryst.analysis import ptm
    from lumacryst.analysis.dislocation_lines import family_hexagonal, find_dislocations

    a, c = 3.21, 5.21
    ok = True
    names = [
        family_hexagonal(v)
        for v in (
            (1, 0, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (2 / 3, 1 / 3, 0),
            (1 / 3, 2 / 3, 0.5),
            (0, 0, 0.5),
        )
    ]
    wanted = ["⅓<11-20>", "⅓<11-20>", "<0001>", "⅓<11-23>", "⅓<10-10>", "⅙<20-23>", "½<0001>"]
    ok &= check("hcp: Miller–Bravais names of Burgers vectors", " ".join(wanted),
                " ".join(names), names == wanted)  # fmt: skip
    crystal = ase_bulk("Mg", "hcp", a=a, c=c) * (6, 6, 4)
    report = ptm.classify(crystal, kinds=("fcc", "hcp", "bcc"), orientations=True)
    tags = np.array([k % 2 for k in range(len(crystal))])  # ASE lists the two sublattices in turn
    same = report.variant == tags
    ok &= check(
        "hcp: the template matching tells the two sublattices apart",
        f"{len(crystal) // 2} atoms on each, as built",
        f"{int(np.bincount(report.variant)[0])} and {int(np.bincount(report.variant)[1])}",
        bool(same.all() or (~same).all()),
    )
    r = find_dislocations(crystal)
    ok &= check(
        "hcp Mg, perfect: no dislocation; a and c/a measured",
        f"0 lines, a = {a:.3f} Å, c/a = {c / a:.3f}",
        f"{len(r.lines)} line(s), a = {r.a:.3f} Å, c/a = {r.c / r.a:.3f}",
        not r.lines
        and r.lattice == "hcp"
        and abs(r.a - a) < 0.01
        and abs(r.c / r.a - c / a) < 0.01,
    )

    prism = HexagonalClosedPacked(
        directions=[[2, -1, -1, 0], [0, 1, -1, 0], [0, 0, 0, 1]],
        size=(18, 10, 3),
        symbol="Mg",
        latticeconstant={"a": a, "c": c},
        pbc=(False, False, True),
    )
    x0 = prism.cell.lengths()[0] / 2 + 0.31
    y0 = gap_between_layers(prism)
    length = prism.cell.lengths()[2]
    for label, burgers, family, name, angle in (
        ("edge, b = a on the prism plane", (a, 0, 0), "⅓<11-20>", "perfect, a", 90.0),
        ("screw, b = c", (0, 0, c), "<0001>", "perfect, c", 0.0),
        ("mixed, b = c + a", (a, 0, c), "⅓<11-23>", "perfect, c + a", np.degrees(np.arctan2(a, c))),
    ):
        for noise in (0.0, 0.08):
            r = find_dislocations(volterra(prism, [(x0, burgers)], y0, noise))
            line = r.lines[0] if r.lines else None
            hot = f", atoms moved {noise} Å" if noise else ""
            ok &= check(
                f"hcp {label}{hot}",
                f"1 line, {family} ({name}), ["
                + " ".join(f"{v:.2f}" for v in burgers)
                + f"] Å, {length:.1f} Å long, {angle:.0f}°",
                "none"
                if line is None
                else f"{len(r.lines)} line(s), {line.family} ({line.name}), ["
                + " ".join(f"{v:.2f}" for v in line.burgers_lab)
                + f"] Å, {line.length:.1f} Å, {line.angle:.0f}°",
                line is not None
                and len(r.lines) == 1
                and line.family == family
                and line.name == name
                and close_vector(line.burgers_lab, burgers, 0.05)
                and abs(line.length / length - 1) < 0.03
                and abs(line.angle - angle) < 6,
            )

    basal = HexagonalClosedPacked(
        directions=[[2, -1, -1, 0], [0, 0, 0, 1], [0, -1, 1, 0]],
        size=(18, 8, 3),
        symbol="Mg",
        latticeconstant={"a": a, "c": c},
        pbc=(False, False, True),
    )
    x0 = basal.cell.lengths()[0] / 2 + 0.31
    y0 = gap_between_layers(basal)
    r = find_dislocations(volterra(basal, [(x0, (a, 0, 0))], y0))
    ok &= check(
        "hcp edge, b = a on the basal plane, built whole",
        "1 line: ⅓<11-20> perfect, a",
        describe(r),
        len(r.lines) == 1 and r.lines[0].family == "⅓<11-20>",
    )
    width, q = 28.0, a / (2 * np.sqrt(3))
    best = None
    for order in (1, -1):  # one order of the partials leaves a true fault between them
        split = volterra(basal, [(x0 + width / 2, (a / 2, 0, order * q)),
                                 (x0 - width / 2, (a / 2, 0, -order * q))], y0)  # fmt: skip
        fcc = int(
            (ptm.classify(split, kinds=("fcc", "hcp", "bcc")).names().astype(str) == "fcc").sum()
        )
        if best is None or fcc > best[0]:
            best = (fcc, order)
    for noise in (0.0, 0.08):
        split = volterra(
            basal,
            [(x0 + width / 2, (a / 2, 0, best[1] * q)), (x0 - width / 2, (a / 2, 0, -best[1] * q))],
            y0,
            noise,
        )
        r = find_dislocations(split)
        partials = [x for x in r.lines if x.family == "⅓<10-10>"]
        gap = (
            abs(np.diff([x.points[:, 0].mean() for x in partials]))[0] if len(partials) == 2 else 0
        )
        hot = f", atoms moved {noise} Å" if noise else ""
        ok &= check(
            f"... built as two Shockley partials {width:g} Å apart{hot}",
            f"2 lines of ⅓<10-10>, {width:g} Å ± 3 apart, 60° ± 5",
            describe(r) + f"; {gap:.1f} Å apart",
            len(r.lines) == 2
            and len(partials) == 2
            and abs(gap - width) < 3
            and all(abs(x.angle - 60) < 5 and x.name == "Shockley partial" for x in partials),
        )
        if len(partials) == 2 and not noise:
            one, two = partials
            sense = np.sign(one.points[-1, 2] - one.points[0, 2]) * np.sign(
                two.points[-1, 2] - two.points[0, 2]
            )
            together = one.burgers_lab + sense * two.burgers_lab
            per_atom = np.sqrt(3) / 2 * a**2
            expected = 2 * width * basal.cell.lengths()[2] / per_atom
            ok &= check(
                "... the two add up to a; atoms of the fault (fcc) between them",
                f"±[{a:.3f} 0 0] Å ± 0.03; {expected:.0f} ± 15 %",
                "[" + " ".join(f"{v:.3f}" for v in together) + f"] Å; {best[0]}",
                close_vector(together, [a, 0, 0]) and abs(best[0] / expected - 1) < 0.15,
            )
    return ok


def diamond_checks() -> bool:
    from ase.build import bulk as ase_bulk
    from ase.lattice.cubic import Diamond

    from lumacryst.analysis import ptm
    from lumacryst.analysis.dislocation_lines import find_dislocations

    a = 5.431
    ok = True
    crystal = ase_bulk("Si", "diamond", a=a, cubic=True) * (4, 4, 4)
    r = find_dislocations(crystal)
    ok &= check(
        "diamond Si, perfect: found to be diamond, no dislocation",
        f"diamond, 0 lines, a = {a:.3f} Å",
        f"{r.lattice}, {len(r.lines)} line(s), a = {r.a:.3f} Å",
        r.lattice == "diamond" and not r.lines and abs(r.a - a) < 0.02,
    )
    rattled = crystal.copy()
    rattled.positions += np.random.default_rng(8).normal(0, 0.08, rattled.positions.shape)
    r = find_dislocations(rattled)
    ok &= check("... atoms moved 0.08 Å at random", "no dislocation",
                f"{len(r.lines)} line(s)", not r.lines)  # fmt: skip

    block = Diamond(directions=[[1, -1, 0], [1, 1, 1], [-1, -1, 2]], size=(14, 7, 2),
                    symbol="Si", latticeconstant=a, pbc=(False, False, True))  # fmt: skip
    x0 = block.cell.lengths()[0] / 2 + 0.31
    length = block.cell.lengths()[2]
    b = a / np.sqrt(2)
    for label, widest in (("shuffle set (between the widely spaced layers)", True),
                          ("glide set (between the closely spaced layers)", False)):  # fmt: skip
        cut = gap_between_layers(block, widest)
        r = find_dislocations(volterra(block, [(x0, (b, 0, 0))], cut))
        line = r.lines[0] if r.lines else None
        ok &= check(
            f"diamond edge ½<110>, cut in the {label}",
            f"1 line, ½<110>, ±[{b:.3f} 0 0] Å ± 0.05, {length:.1f} Å ± 3 %",
            "none"
            if line is None
            else f"{len(r.lines)} line(s), {line.family}, ["
            + " ".join(f"{v:.3f}" for v in line.burgers_lab)
            + f"] Å, {line.length:.1f} Å",
            line is not None
            and len(r.lines) == 1
            and line.family == "½<110>"
            and close_vector(line.burgers_lab, [b, 0, 0], 0.05)
            and abs(line.length / length - 1) < 0.03,
        )
    width = 28.0
    p, q = a / (2 * np.sqrt(2)), a / (2 * np.sqrt(6))
    y0 = gap_between_layers(block, widest=False)
    best = None
    for order in (1, -1):
        split = volterra(block, [(x0 + width / 2, (p, 0, order * q)),
                                 (x0 - width / 2, (p, 0, -order * q))], y0)  # fmt: skip
        kinds = ptm.classify(split, kinds=("cubic diamond", "hex diamond")).names().astype(str)
        fault = int((kinds == "hex diamond").sum())
        if best is None or fault > best[0]:
            best = (fault, order)
    for noise in (0.0, 0.06):
        split = volterra(block, [(x0 + width / 2, (p, 0, best[1] * q)),
                                 (x0 - width / 2, (p, 0, -best[1] * q))], y0, noise)  # fmt: skip
        r = find_dislocations(split)
        partials = [x for x in r.lines if x.family == "⅙<112>"]
        gap = (
            abs(np.diff([x.points[:, 0].mean() for x in partials]))[0] if len(partials) == 2 else 0
        )
        hot = f", atoms moved {noise} Å" if noise else ""
        ok &= check(
            f"... built as two Shockley partials {width:g} Å apart in the glide set{hot}",
            f"2 lines of ⅙<112>, {width:g} Å ± 3 apart; a fault of hexagonal diamond",
            describe(r) + f"; {gap:.1f} Å apart; {best[0]} fault atoms",
            len(r.lines) == 2 and len(partials) == 2 and abs(gap - width) < 3 and best[0] > 40,
        )
        if len(partials) == 2 and not noise:
            one, two = partials
            sense = np.sign(one.points[-1, 2] - one.points[0, 2]) * np.sign(
                two.points[-1, 2] - two.points[0, 2]
            )
            together = one.burgers_lab + sense * two.burgers_lab
            ok &= check(
                "... and the two add up to the perfect ½<110>",
                f"±[{b:.3f} 0 0] Å ± 0.05",
                "[" + " ".join(f"{v:.3f}" for v in together) + "] Å",
                close_vector(together, [b, 0, 0], 0.05),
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
    ok &= hcp_checks()
    ok &= diamond_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<34}  {ours:<40}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
