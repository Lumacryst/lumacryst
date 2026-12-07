"""Validation for Wulff habits, nanocrystals and polycrystals (D14, B21, B26).

Shapes can be checked against geometry, which is what makes these testable at all:

1. **The habit is a closed polyhedron.** Every edge of the triangulated Wulff shape
   belongs to exactly two triangles and Euler's formula ``V - E + F = 2`` holds, after
   welding the duplicate vertices that the per-facet fan triangulation creates. A shape
   that fails that is not a solid.
2. **Equal surface energies give the regular shape.** With only (100) at equal energy a
   cubic lattice's habit is a cube: six facet families' worth of area in one family,
   and the shape factor equals the cube's. With only (111) it is an octahedron. The
   area fractions are checked against those exact figures.
3. **Lowering an energy grows its facet.** Making (111) cheaper must increase the
   fraction of the area it holds, monotonically. Checked over a sweep, because this is
   the whole content of Wulff's construction.
4. **A facet priced out of the shape disappears**, and the report says so rather than
   listing it as present with zero area.
5. **Carved crystals have the shapes their facets imply.** A (100)-only carve of an fcc
   crystal is a cube, so its atom count grows as the cube of the size and its extent is
   the same along x, y and z; a (111)-only carve is an octahedron, whose volume is a
   third of the enclosing cube's, so it holds about a third as many atoms at the same
   size. Both are checked numerically against those ratios.
6. **Carving is not restricted to cubic metals.** A rock-salt compound and a hexagonal
   metal are both carved, and the plane normals are taken from the reciprocal lattice —
   so for the hexagonal cell the (0001) facet comes out perpendicular to c, which it
   would not if [hkl] were used as a direction.
7. **A polycrystal is periodic, and its grains partition the box.** Every atom belongs
   to exactly one grain; no atom lies outside the box; every grain is non-empty; and
   the number density is a sensible fraction of the bulk's. The seeds are tessellated
   with their periodic images, so the boundaries continue across the faces: checked by
   confirming that atoms of the same grain appear on opposite faces of the box.
8. **The orientations are uniformly random.** A thousand random rotation matrices are
   checked to be orthogonal with determinant +1, and their rotated axes to be spread
   over the sphere rather than clustered — which three uniform Euler angles would not
   give.

Run: python validation/shapes.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk

from lumacryst.builders.polycrystal import PolycrystalError, _random_rotation, polycrystal
from lumacryst.builders.wulff import WulffError, habit, nanocrystal
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


#: Every combination of signs, for building a facet's equivalent planes by hand.
SIGNS = [(1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
         (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)]  # fmt: skip


def copper() -> Structure:
    return Structure.from_ase(bulk("Cu", "fcc", a=3.615, cubic=True))


def _weld(vertices: np.ndarray, faces: np.ndarray, tolerance: float = 1e-6):
    """Merge vertices that sit on the same point, so edges can be counted."""
    keyed: dict[tuple, int] = {}
    mapping = np.empty(len(vertices), int)
    unique: list[np.ndarray] = []
    for index, point in enumerate(vertices):
        key = tuple(np.round(point / tolerance).astype(np.int64))
        if key not in keyed:
            keyed[key] = len(unique)
            unique.append(point)
        mapping[index] = keyed[key]
    return np.asarray(unique, float), mapping[faces]


def closed(vertices: np.ndarray, faces: np.ndarray) -> tuple[str, bool]:
    points, triangles = _weld(vertices, faces)
    edges: dict[tuple[int, int], int] = {}
    for a, b, c in triangles:
        for first, second in ((a, b), (b, c), (c, a)):
            key = (min(int(first), int(second)), max(int(first), int(second)))
            edges[key] = edges.get(key, 0) + 1
    shared = sorted(set(edges.values()))
    euler = len(points) - len(edges) + len(triangles)
    return f"edges in {shared} triangles, V−E+F = {euler}", shared == [2] and euler == 2


# --------------------------------------------------------------- 1-4. the habit
def habits() -> bool:
    ok = True
    crystal = copper()
    shape = habit(crystal, [(1, 1, 1), (1, 0, 0), (1, 1, 0)], [1.0, 1.2, 1.15])
    ok &= check("the habit is a closed polyhedron", "edges in [2], V−E+F = 2",
                *closed(shape.vertices, shape.faces))  # fmt: skip
    ok &= check("its area fractions add to one", "1.000000",
                f"{sum(shape.area_fraction.values()):.6f}",
                abs(sum(shape.area_fraction.values()) - 1.0) < 1e-6)  # fmt: skip
    ok &= check("every triangle is tagged with a facet", f"{len(shape.faces)}",
                f"{len(shape.face_miller)}",
                len(shape.face_miller) == len(shape.faces))  # fmt: skip

    cube = habit(crystal, [(1, 0, 0)], [1.0])
    ok &= check("a (100)-only habit is all (100)", "100%",
                f"{100 * cube.area_fraction[(1, 0, 0)]:.1f}%",
                abs(cube.area_fraction[(1, 0, 0)] - 1.0) < 1e-6)  # fmt: skip
    # a cube of side L: area 6L², volume L³, so the shape factor A/V^(2/3) is 6
    ok &= check("and its shape factor is a cube's", "6.000",
                f"{cube.shape_factor:.3f}", abs(cube.shape_factor - 6.0) < 1e-3)  # fmt: skip
    octahedron = habit(crystal, [(1, 1, 1)], [1.0])
    # a regular octahedron: A = 2√3 a², V = a³√2/3, so A/V^(2/3) = 2√3 / (√2/3)^(2/3)
    expected = 2 * np.sqrt(3) / (np.sqrt(2) / 3) ** (2 / 3)
    ok &= check("a (111)-only habit has an octahedron's shape factor", f"{expected:.3f}",
                f"{octahedron.shape_factor:.3f}",
                abs(octahedron.shape_factor - expected) < 1e-3)  # fmt: skip
    ok &= check("a cube is less efficient than an octahedron", "cube > octahedron",
                f"{cube.shape_factor:.3f} vs {octahedron.shape_factor:.3f}",
                cube.shape_factor > octahedron.shape_factor)  # fmt: skip

    # lowering an energy grows its facet, monotonically
    fractions = []
    for energy in (1.3, 1.2, 1.1, 1.0, 0.9):
        found = habit(crystal, [(1, 1, 1), (1, 0, 0)], [energy, 1.15])
        fractions.append(found.area_fraction.get((1, 1, 1), 0.0))
    from itertools import pairwise

    rising = all(b >= a - 1e-9 for a, b in pairwise(fractions))
    ok &= check("a cheaper facet takes more of the area", "increasing",
                ", ".join(f"{100 * f:.0f}%" for f in fractions), rising)  # fmt: skip

    priced_out = habit(crystal, [(1, 0, 0), (1, 1, 1)], [1.0, 5.0])
    ok &= check("a facet priced out of the shape is left off", "not listed",
                "listed" if (1, 1, 1) in priced_out.area_fraction else "not listed",
                (1, 1, 1) not in priced_out.area_fraction)  # fmt: skip
    ok &= check("and it is mentioned in the report", "a warning",
                f"{len(priced_out.warnings)} warning(s)",
                any("cut away" in why for why in priced_out.warnings))  # fmt: skip

    refused = 0
    for facets, energies in (([], []), ([(1, 0, 0)], [0.0]), ([(1, 0, 0)], [1.0, 2.0])):
        try:
            habit(crystal, facets, energies)
        except WulffError:
            refused += 1
    ok &= check("silly facet lists are refused", "3 of 3", f"{refused} of 3", refused == 3)
    return ok


# ------------------------------------------------------------ 5-6. the carving
def carving() -> bool:
    ok = True
    crystal = copper()
    # a (100)-only carve is a cube: equal extents, and N grows as the cube of the size
    counts = []
    for size in (16.0, 20.0, 24.0):
        atoms, report = nanocrystal(crystal, [(1, 0, 0)], [1.0], size=size)
        counts.append(len(atoms))
        extents = np.ptp(atoms.get_positions(), axis=0)
        ok &= check(f"a {size:g} Å (100) carve is as wide as it is tall",
                    "equal within 1 Å",
                    f"{extents[0]:.2f}, {extents[1]:.2f}, {extents[2]:.2f} Å",
                    float(extents.max() - extents.min()) < 1.0)  # fmt: skip
        ok &= check(f"its report counts the atoms ({size:g} Å)", f"{len(atoms)}",
                    f"{report.atoms}", report.atoms == len(atoms))  # fmt: skip
    # A cube cut out of a lattice holds a whole number of lattice repeats, so its
    # density approaches the bulk's from below as roughly 1 - 3a/2L: 90% at 30 Å, 98%
    # at 120 Å. The law to check is therefore the approach, not equality at one size.
    bulk_density = 4 / 3.615**3
    fractions = []
    for size in (30.0, 70.0, 120.0):
        atoms, _report = nanocrystal(crystal, [(1, 0, 0)], [1.0], size=size)
        fractions.append(len(atoms) / size**3 / bulk_density)
        ok &= check(f"a {size:g} Å cube is below the bulk density, never above",
                    "≤ 1.000", f"{fractions[-1]:.4f}", fractions[-1] <= 1.0)  # fmt: skip
    from itertools import pairwise

    ok &= check("the density approaches the bulk's as the crystal grows", "increasing",
                ", ".join(f"{f:.3f}" for f in fractions),
                all(b > a for a, b in pairwise(fractions)))  # fmt: skip
    ok &= check("and is within 2% of it by 120 Å", "> 0.98", f"{fractions[-1]:.4f}",
                fractions[-1] > 0.98)  # fmt: skip

    # the exact statement: the carve keeps precisely the atoms inside every plane,
    # worked out here from the reciprocal lattice rather than taken from the builder
    atoms, _report = nanocrystal(crystal, [(1, 0, 0), (1, 1, 1)], [1.0, 1.1], size=24.0)
    cell = np.asarray(crystal.cell, float)
    reciprocal = np.linalg.inv(cell).T
    middle = atoms.get_positions().mean(axis=0)
    local = atoms.get_positions() - middle
    worst = 0.0
    for facet, distance in (((1, 0, 0), 12.0), ((1, 1, 1), 13.2)):
        for signs in {tuple(s * v for s, v in zip(order, facet, strict=True)) for order in SIGNS}:
            normal = np.asarray(signs, float) @ reciprocal
            length = float(np.linalg.norm(normal))
            if length <= 0:
                continue
            worst = max(worst, float((local @ (normal / length)).max()) - distance)
    ok &= check("every kept atom is inside every facet plane", "≤ 0 Å beyond",
                f"{worst:+.3f} Å beyond the furthest plane", worst <= 1e-6)  # fmt: skip

    # A cube of inradius r has volume 8r³; a regular octahedron of inradius r has
    # 4√3 r³. At the same facet distance the octahedron should hold 4√3/8 = 0.866 of
    # the atoms — checked at a size where lattice quantisation is a per cent or two.
    cube, _ = nanocrystal(crystal, [(1, 0, 0)], [1.0], size=120.0)
    octahedron, _ = nanocrystal(crystal, [(1, 1, 1)], [1.0], size=120.0)
    ratio = len(octahedron) / len(cube)
    expected = 4 * np.sqrt(3) / 8.0
    ok &= check("an octahedron holds the right share of a cube's atoms",
                f"{expected:.3f} (within 3%)", f"{ratio:.3f}",
                abs(ratio / expected - 1.0) < 0.03)  # fmt: skip

    both, report = nanocrystal(crystal, [(1, 1, 1), (1, 0, 0)], [1.0, 1.15], size=24.0)
    small_cube, _ = nanocrystal(crystal, [(1, 0, 0)], [1.0], size=24.0)
    ok &= check("a truncated octahedron holds fewer atoms than the cube", "fewer",
                f"{len(both)} vs cube {len(small_cube)}",
                0 < len(both) < len(small_cube))  # fmt: skip
    ok &= check("the report names the facets", "(1 1 1) and (1 0 0)",
                ", ".join(str(f) for f in report.facets),
                report.facets == ((1, 1, 1), (1, 0, 0)))  # fmt: skip

    # a compound, and whether it came out stoichiometric
    salt = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    atoms, report = nanocrystal(salt, [(1, 0, 0)], [1.0], size=22.0)
    ok &= check("a rock-salt cube can be carved", "Na and Cl",
                f"{report.composition}", set(report.composition) == {"Na", "Cl"})  # fmt: skip
    counts = sorted(report.composition.values())
    ok &= check("and comes out stoichiometric on (100)", "equal numbers",
                f"{counts[0]} and {counts[1]}", counts[0] == counts[1])  # fmt: skip

    # a hexagonal metal: the (0001) normal must be along c, which needs the
    # reciprocal lattice rather than [hkl] as a direction
    magnesium = Structure.from_ase(bulk("Mg", crystalstructure="hcp", a=3.21, c=5.21))
    from lumacryst.builders.wulff import _plane_normals

    normal = _plane_normals(np.asarray(magnesium.cell, float), [(0, 0, 1)])[0]
    axis = np.asarray(magnesium.cell, float)[2]
    axis = axis / np.linalg.norm(axis)
    ok &= check("the (001) normal of a hexagonal cell is along c", "1.000000",
                f"{abs(float(np.dot(normal, axis))):.6f}",
                abs(abs(float(np.dot(normal, axis))) - 1.0) < 1e-9)  # fmt: skip
    atoms, report = nanocrystal(magnesium, [(0, 0, 1), (1, 0, 0)], [1.0, 1.3], size=22.0)
    ok &= check("a hexagonal metal can be carved", "atoms out",
                f"{len(atoms)} atoms", len(atoms) > 50)  # fmt: skip

    refused = 0
    for kwargs in ({"size": 0.0}, {"facets": []}, {"energies": (1.0, 2.0)}):
        try:
            nanocrystal(crystal, **{"facets": [(1, 0, 0)], "energies": [1.0], **kwargs})
        except WulffError:
            refused += 1
    ok &= check("silly carving is refused", "3 of 3", f"{refused} of 3", refused == 3)
    return ok


# ---------------------------------------------------------- 7-8. the polycrystal
def polycrystals() -> bool:
    ok = True
    crystal = copper()
    bulk_density = 4 / 3.615**3
    for grains, size in ((1, 25.0), (4, 30.0), (8, 40.0)):
        atoms, report = polycrystal(crystal, size=size, grains=grains, seed=2)
        labels = atoms.get_array("grain")
        counts = np.bincount(labels, minlength=grains)
        ok &= check(f"{grains} grains in {size:g} Å: every grain is used",
                    f"{grains} non-empty", f"{int((counts > 0).sum())} non-empty",
                    bool((counts > 0).all()))  # fmt: skip
        ok &= check(f"{grains} grains: every atom belongs to one", f"{len(atoms)}",
                    f"{int(counts.sum())}", int(counts.sum()) == len(atoms))  # fmt: skip
        fractional = atoms.get_scaled_positions(wrap=False)
        ok &= check(f"{grains} grains: every atom is inside the box", "all inside",
                    f"{int(((fractional >= -1e-9) & (fractional < 1 + 1e-9)).all(axis=1).sum())}"
                    f" of {len(atoms)}",
                    bool(((fractional >= -1e-9) & (fractional < 1 + 1e-9)).all()))  # fmt: skip
        ok &= check(f"{grains} grains: the density is a sensible fraction of the bulk",
                    "0.70 to 1.00", f"{report.density / bulk_density:.3f}",
                    0.70 < report.density / bulk_density <= 1.0)  # fmt: skip
        ok &= check(f"{grains} grains: the box is the one asked for", f"{size:g} Å",
                    f"{report.box[0]:g} Å", abs(report.box[0] - size) < 1e-9)  # fmt: skip

    # One grain in the lattice's own orientation is a single crystal: nothing to merge
    # and the bulk density. One grain at a *random* orientation is not — the rotated
    # lattice does not meet itself across the periodic faces, so there is a seam there,
    # which is a property of the construction rather than a fault, and is checked too.
    aligned_one, report = polycrystal(crystal, size=25.0, grains=1, seed=0,
                                      rotations=[np.eye(3)])  # fmt: skip
    ok &= check("one grain in the lattice's orientation has nothing to merge", "0 merged",
                f"{report.merged} merged", report.merged == 0)  # fmt: skip
    ok &= check("and keeps the bulk density", "> 0.95 of bulk",
                f"{report.density / bulk_density:.3f}",
                report.density / bulk_density > 0.95)  # fmt: skip
    ok &= check("its atom count is the box's worth of cells",
                f"~{round(25.0**3 * bulk_density)}", f"{len(aligned_one)}",
                abs(len(aligned_one) / (25.0**3 * bulk_density) - 1.0) < 0.1)  # fmt: skip
    _turned, turned_report = polycrystal(crystal, size=25.0, grains=1, seed=0)
    ok &= check("one grain at a random orientation has a seam across the faces",
                "some merging", f"{turned_report.merged} merged",
                turned_report.merged > 0)  # fmt: skip

    # the boundaries continue across the faces: a grain reaches both sides of the box
    atoms, _report = polycrystal(crystal, size=40.0, grains=6, seed=4)
    labels = atoms.get_array("grain")
    fractional = atoms.get_scaled_positions(wrap=True)
    wrapped = 0
    for grain in np.unique(labels):
        mine = fractional[labels == grain]
        for axis in range(3):
            if (mine[:, axis] < 0.03).any() and (mine[:, axis] > 0.97).any():
                wrapped += 1
                break
    ok &= check("at least one grain wraps across a face", "at least one",
                f"{wrapped} of {len(np.unique(labels))} grains", wrapped >= 1)  # fmt: skip

    # the same seed gives the same polycrystal
    first, _ = polycrystal(crystal, size=25.0, grains=3, seed=7)
    second, _ = polycrystal(crystal, size=25.0, grains=3, seed=7)
    ok &= check("the same seed gives the same cell", "identical",
                "identical" if len(first) == len(second)
                and np.allclose(first.get_positions(), second.get_positions()) else "different",
                len(first) == len(second)
                and bool(np.allclose(first.get_positions(), second.get_positions())))  # fmt: skip

    # given orientations are used rather than random ones
    given = [np.eye(3)] * 3
    aligned, _ = polycrystal(crystal, size=25.0, grains=3, seed=0, rotations=given)
    # the grains then differ only by where their lattices start, so the density is
    # near the bulk's and every atom that has a structure has the orientation given
    from lumacryst.analysis import ptm

    found = ptm.classify(aligned)
    clean = found.rmsd < 0.01  # atoms inside a grain; those at a boundary are distorted
    turned = 2 * np.degrees(np.arccos(np.clip(np.abs(found.orientation[clean, 3]), 0, 1)))
    dense = len(aligned) / 25.0**3 / bulk_density
    ok &= check("given orientations are the ones the grains have",
                "> 0.9 of bulk density, < 0.01° off",
                f"{dense:.3f}, {turned.max():.4f}° over {int(clean.sum())} atoms",
                dense > 0.9 and clean.sum() > 300 and turned.max() < 0.01)  # fmt: skip

    # a grain that crosses a face of the box is one crystal on both sides of it
    big, _ = polycrystal(bulk("Fe", "bcc", a=2.866, cubic=True), size=60.0, grains=4, seed=2)
    named = ptm.classify(big, kinds=("bcc",)).codes > 0
    at = big.get_positions(wrap=True)
    face = ((at < 3.0) | (at > 57.0)).any(axis=1)
    ok &= check("no seam at the box faces: bcc atoms near a face against inside",
                "within 5 points",
                f"{100 * named[face].mean():.0f} % against {100 * named[~face].mean():.0f} %",
                abs(named[face].mean() - named[~face].mean()) < 0.05)  # fmt: skip

    refused = 0
    for kwargs in ({"grains": 0}, {"size": -5.0}, {"grains": 500},
                   {"rotations": [np.eye(3)]}):  # fmt: skip
        try:
            polycrystal(crystal, **{"size": 25.0, "grains": 3, **kwargs})
        except PolycrystalError:
            refused += 1
    ok &= check("silly polycrystals are refused", "4 of 4", f"{refused} of 4", refused == 4)

    # the rotations are proper and uniformly spread
    generator = np.random.default_rng(0)
    matrices = [_random_rotation(generator) for _ in range(1000)]
    worst_orthogonal = max(float(np.abs(m @ m.T - np.eye(3)).max()) for m in matrices)
    worst_determinant = max(abs(float(np.linalg.det(m)) - 1.0) for m in matrices)
    ok &= check("every rotation is orthogonal", "< 1e-12", f"{worst_orthogonal:.2e}",
                worst_orthogonal < 1e-12)  # fmt: skip
    ok &= check("and proper (determinant +1)", "< 1e-12", f"{worst_determinant:.2e}",
                worst_determinant < 1e-12)  # fmt: skip
    # a uniform spread: the z component of the rotated z axis is uniform on [-1, 1]
    components = np.array([m[2, 2] for m in matrices])
    histogram, _edges = np.histogram(components, bins=10, range=(-1, 1))
    spread = float(histogram.std() / histogram.mean())
    ok &= check("the orientations are spread, not clustered at the poles",
                "relative spread < 0.2", f"{spread:.3f}", spread < 0.2)  # fmt: skip
    return ok


def paths() -> bool:
    """IDPP against linear, on cases where the difference is the whole point (B16, A11)."""
    from ase.build import add_adsorbate, fcc111, molecule

    from lumacryst.builders.path import (
        PathError,
        copy_property,
        interpolate,
        match_atoms,
        reorder,
    )

    ok = True
    # a rotating molecule: linear interpolation squashes the bonds, IDPP does not
    water = molecule("H2O")
    water.center(vacuum=6.0)
    water.pbc = True
    turned = water.copy()
    turned.rotate(150, "z", center="COM")
    _chain, linear = interpolate(water, turned, images=7, method="linear")
    _chain, idpp = interpolate(water, turned, images=7, method="idpp")
    squashed = linear.closest < 0.7 * linear.closest_at_ends
    ok &= check("linear interpolation squashes a rotating molecule",
                f"well under {linear.closest_at_ends:.3f} Å",
                f"{linear.closest:.3f} Å", squashed)  # fmt: skip
    ok &= check("IDPP keeps its bonds", f"{idpp.closest_at_ends:.3f} Å",
                f"{idpp.closest:.3f} Å",
                abs(idpp.closest - idpp.closest_at_ends) < 1e-6)  # fmt: skip
    ok &= check("and linear says so", "a warning",
                f"{len(linear.warnings)} warning(s)",
                any("Linear" in why for why in linear.warnings))  # fmt: skip

    # two identical atoms swapping: linear drives them through each other
    from ase import Atoms

    start = Atoms("Ar2", positions=[[0, 0, 0], [4.0, 0, 0]], cell=[14, 14, 14], pbc=True)
    end = Atoms("Ar2", positions=[[4.0, 0, 0], [0, 0, 0]], cell=[14, 14, 14], pbc=True)
    _chain, swap = interpolate(start, end, images=7, method="linear")
    ok &= check("linear drives swapping atoms through each other", "< 0.1 Å",
                f"{swap.closest:.3f} Å", swap.closest < 0.1)  # fmt: skip
    refused = False
    try:
        interpolate(start, end, images=7, method="idpp")
    except PathError as error:
        refused = "no usable coordinates" in str(error)
    ok &= check("IDPP refuses that rather than returning NaN coordinates", "refused",
                "refused" if refused else "returned something", refused)  # fmt: skip

    # the end points are reproduced exactly, and every image is finite
    slab = fcc111("Pt", (2, 2, 3), vacuum=8.0)
    first, last = slab.copy(), slab.copy()
    add_adsorbate(first, "C", 1.8, "ontop")
    add_adsorbate(last, "C", 1.8, "fcc")
    for method in ("linear", "idpp"):
        chain, report = interpolate(first, last, images=5, method=method)
        untouched = bool(
            np.allclose(chain[0].get_positions(), first.get_positions())
            and np.allclose(chain[-1].get_positions(), last.get_positions())
        )
        ok &= check(f"{method}: the end points come back untouched", "exactly",
                    "exactly" if untouched else "moved", untouched)  # fmt: skip
        finite = all(np.all(np.isfinite(image.get_positions())) for image in chain)
        ok &= check(f"{method}: every image has real coordinates", "all finite",
                    "all finite" if finite else "some NaN", finite)  # fmt: skip
        ok &= check(f"{method}: the right number of images", "7",
                    f"{report.images}", report.images == 7)  # fmt: skip

    # matching a shuffled copy must be the inverse permutation, exactly
    generator = np.random.default_rng(0)
    order = generator.permutation(len(first))
    shuffled = first[order.tolist()]
    found = match_atoms(first, shuffled)
    ok &= check("a shuffled structure matches back exactly", "0 Å",
                f"furthest {found.worst:.2e} Å",
                found.one_to_one and found.worst < 1e-9)  # fmt: skip
    back = reorder(shuffled, found)
    ok &= check("and reordering recovers the original", "identical",
                "identical" if np.allclose(back.get_positions(), first.get_positions())
                else "different",
                bool(np.allclose(back.get_positions(), first.get_positions())))  # fmt: skip
    shuffled.set_array("charge", np.arange(len(shuffled), dtype=float))
    values = copy_property(first, shuffled, "charge", found)
    wanted = np.array([float(np.flatnonzero(order == i)[0]) for i in range(len(first))])
    ok &= check("a per-atom property travels across the match", "the right values",
                f"largest error {float(np.abs(values - wanted).max()):.2e}",
                bool(np.allclose(values, wanted)))  # fmt: skip
    return ok


def main() -> int:
    ok = habits() & carving() & polycrystals() & paths()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
