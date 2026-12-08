"""Validation of stepped surfaces and reconstructions (D22, D23, D24) and of pores
and voids (N14, N15, N16).

Each against something known without the code under test:

* stepped surfaces: the Miller indices of the surfaces every textbook names in step
  notation; the coordination of the atoms at a step, which is how such surfaces are
  told apart (7 at the edge; 10 at the foot of a (100) step, 11 at a (111) one; one
  edge row and n − 2 terrace rows per step); ASE's own (211) slab; the angle to the
  terrace; one kink atom per cell on (643) and no symmetry left on it;
* reconstructions: the missing-row Au(110), whose atoms are 7, 9 and 11 coordinated;
  Si(100) dimers at the bulk bond length with the slab's centre of mass unmoved;
* pores: lattices of hard spheres, where the largest cavity and the narrowest window
  are distances between lattice points (simple cubic, fcc, bcc); the same crystal in
  a skewed cell and in a supercell; sheets, tubes and cages, whose channels run in
  two, one and no directions; and the exposed area of two overlapping spheres.

Run:  python validation/steps_pores.py
"""

from __future__ import annotations

import sys

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


# ------------------------------------------------------------------ steps
def naming_checks() -> bool:
    from lumacryst.builders import stepped as st

    known = {
        ("111x100", 2): (3, 1, 1),
        ("111x100", 3): (2, 1, 1),
        ("111x100", 4): (5, 3, 3),
        ("111x111", 3): (3, 3, 1),
        ("111x111", 4): (2, 2, 1),
        ("100x111", 2): (3, 1, 1),
        ("100x111", 3): (5, 1, 1),
        ("100x110", 2): (2, 1, 0),
        ("100x110", 3): (3, 1, 0),
        ("110x111", 2): (3, 3, 1),
        ("110x111", 3): (5, 5, 1),
    }
    got = {key: st.stepped_miller(*key) for key in known}
    ok = check(
        "step notation → Miller indices for 11 named surfaces, e.g. 3(111)×(100) = (211)",
        "all as in the literature",
        f"{sum(got[k] == v for k, v in known.items())} of 11",
        got == known,
    )
    facets = [st.microfacets(h) for h in ((6, 4, 3), (5, 3, 1), (2, 1, 1), (1, 1, 1), (3, 1, 0))]
    ok &= check(
        "microfacets: (643) = 3(111) + 2(100) + 1(110); (531) = 1 + 2 + 2",
        "(3,2,1) (1,2,2) (1,1,0) (1,0,0) (0,2,1)",
        " ".join(str(f) for f in facets),
        facets == [(3, 2, 1), (1, 2, 2), (1, 1, 0), (1, 0, 0), (0, 2, 1)],
    )
    rng = np.random.default_rng(2)
    back = True
    for _ in range(300):
        h, k, m = sorted(rng.integers(0, 12, 3).tolist(), reverse=True)
        if h == 0:
            continue
        back &= st.kinked_miller(*st.microfacets((h, k, m))) == st._reduced((h, k, m))
    ok &= check(
        "... and 300 random surfaces are rebuilt from their microfacets",
        "all",
        "all" if back else "not all",
        back,
    )
    angles = [
        st.miscut(h, t)
        for h, t in (
            ((2, 1, 1), (1, 1, 1)),
            ((3, 1, 1), (1, 1, 1)),
            ((3, 3, 1), (1, 1, 1)),
            ((2, 2, 1), (1, 1, 1)),
            ((5, 1, 1), (1, 0, 0)),
            ((2, 1, 0), (1, 0, 0)),
        )
    ]
    ok &= check(
        "angle to the terrace of (211), (311), (331), (221), (511), (210)",
        "19.47 29.50 22.00 15.79 15.79 26.57°",
        " ".join(f"{a:.2f}" for a in angles),
        np.allclose(angles, [19.471, 29.496, 22.002, 15.793, 15.793, 26.565], atol=2e-3),
    )
    return ok


def census_checks() -> bool:
    from ase.build import fcc211
    from ase.neighborlist import neighbor_list

    from lumacryst.builders import stepped as st

    ok = True
    rules = {
        "111x100": lambda n: {7: 1, 9: n - 2, 10: 1},
        "111x111": lambda n: {7: 1, 9: n - 2, 11: 1},
        "100x111": lambda n: {7: 1, 8: n - 2, 10: 1},
    }
    for family, rule in rules.items():
        good, shown = True, []
        for n in range(st.FAMILIES[family][1], 9):
            hkl = st.stepped_miller(family, n)
            counts = st.surface_census(st.build_stepped("Pt", hkl, thickness=12.0))
            expected = {k: v for k, v in rule(n).items() if v}
            good &= counts == expected
            shown.append(sum(counts.values()))
        label = st.FAMILIES[family][0].split(":")[0]
        ok &= check(
            f"{label}, n up to 8: one edge row, n − 2 terrace rows, one foot row",
            f"coordination {sorted(rule(5))}; n atoms per cell",
            f"{'as expected' if good else 'different'}; atoms per cell {shown}",
            good,
        )
    ours = st.build_stepped("Pt", (2, 1, 1), thickness=10.0)
    theirs = fcc211("Pt", (3, 1, 8), vacuum=6.0)  # ASE's 3 rows across = one (211) period

    def signature(atoms):
        cell = np.sort(atoms.cell.lengths()[:2])
        first = neighbor_list("d", atoms, 5.0).min()
        return np.round(cell, 4), round(float(first), 4), st.surface_census(atoms)

    a, b = signature(ours), signature(theirs)
    ok &= check(
        "Pt(211): the same surface cell and step atoms as ASE's own fcc211",
        f"{b[0][0]} × {b[0][1]} Å, {b[2]}",
        f"{a[0][0]} × {a[0][1]} Å, {a[2]}",
        np.allclose(a[0], b[0], atol=1e-3) and a[1] == b[1] and a[2] == b[2],
    )
    heights = np.unique(np.round(ours.positions[:, 2], 4))
    spacing = np.diff(heights)
    lattice = neighbor_list("d", ours, 5.0).min() * np.sqrt(2)
    ok &= check(
        "... one atom per layer, layers a/(2√6) apart",
        f"{lattice / (2 * np.sqrt(6)):.4f} Å",
        f"{spacing.min():.4f}…{spacing.max():.4f} Å, {len(heights)} layers of {len(ours)} atoms",
        np.allclose(spacing, lattice / (2 * np.sqrt(6)), atol=1e-3) and len(heights) == len(ours),
    )
    return ok


def kink_checks() -> bool:
    import spglib

    from lumacryst.builders import stepped as st

    kinked = st.build_stepped("Cu", (6, 4, 3), thickness=10.0)
    counts = st.surface_census(kinked)
    ok = check(
        "Cu(643): one kink atom (coordination 6) in each surface cell",
        "1",
        f"{counts.get(6, 0)}; all: {counts}",
        counts.get(6) == 1,
    )

    def face_symmetry(atoms) -> tuple[int, int]:
        """(operations that keep the top face on top, how many of them are improper)."""
        cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
        rotations = spglib.get_symmetry(cell, symprec=1e-3)["rotations"]
        kept = [r for r in rotations if r[2, 2] == 1]
        return len(kept), int(sum(np.linalg.det(r) < 0 for r in kept))

    flat = st.build_stepped("Cu", (2, 1, 1), thickness=10.0)
    ok &= check(
        "... its top face has no symmetry, so it is chiral; (211) keeps a mirror",
        "(643): identity only; (211): a mirror",
        f"(643): {face_symmetry(kinked)[0]} operation, {face_symmetry(kinked)[1]} improper; "
        f"(211): {face_symmetry(flat)[1]} improper",
        face_symmetry(kinked) == (1, 0)
        and face_symmetry(flat)[1] >= 1
        and st.is_chiral((6, 4, 3))
        and not st.is_chiral((2, 1, 1)),
    )
    whole = spglib.get_symmetry(
        (kinked.cell.array, kinked.get_scaled_positions(), kinked.numbers), symprec=1e-3
    )["rotations"]
    ok &= check(
        "... and the slab as a whole has an inversion: its bottom face is the other hand",
        "identity and inversion",
        f"{len(whole)} operations",
        len(whole) == 2 and any(np.array_equal(r, -np.eye(3, dtype=int)) for r in whole),
    )
    other = st.build_stepped("Cu", (6, 4, 3), thickness=10.0, mirror=True)
    same_shape = np.allclose(
        np.sort(other.cell.lengths()), np.sort(kinked.cell.lengths()), atol=1e-6
    )
    # a mirror turns the handed triple a, b, c of the cut round: the two cells have
    # the same vectors and atoms, and cannot be laid on each other by a rotation
    volume = float(np.linalg.det(kinked.cell.array)), float(np.linalg.det(other.cell.array))
    ok &= check(
        "the mirror image: the same cell, the same step atoms, the other plane",
        "same sizes and census; (−6 4 3)",
        f"{'same' if same_shape else 'different'} sizes, "
        f"{'same' if st.surface_census(other) == counts else 'different'} census; "
        f"{other.info['miller']}",
        same_shape
        and st.surface_census(other) == counts
        and other.info["miller"] == (-6, 4, 3)
        and abs(abs(volume[0]) - abs(volume[1])) < 1e-6,
    )
    return ok


def reconstruction_checks() -> bool:
    from ase.build import diamond100, fcc110
    from ase.neighborlist import neighbor_list

    from lumacryst.builders import reconstruct as rc

    slab = fcc110("Au", (2, 2, 9), vacuum=8.0)
    made, removed = rc.reconstruct(slab, "missing_row")
    first = neighbor_list("d", made, 5.0).min()
    cn = np.bincount(neighbor_list("i", made, 1.2 * first), minlength=len(made))
    top = made.positions[:, 2] > made.positions[:, 2].mean()
    counts = dict(
        zip(*(x.tolist() for x in np.unique(cn[top & (cn < 12)], return_counts=True)), strict=True)
    )
    ok = check(
        "Au(110) missing row: half the top layer goes; ridge, side and trough atoms",
        "2 of 4 removed; coordination 7, 9, 11 as 1 : 2 : 1",
        f"{removed} of 4 removed; {counts}",
        removed == 2 and counts == {7: 2, 9: 4, 11: 2},
    )
    plain = np.bincount(neighbor_list("i", slab, 1.2 * first), minlength=len(slab))
    before = sorted(
        set(plain[(slab.positions[:, 2] > slab.positions[:, 2].mean()) & (plain < 12)].tolist())
    )
    ok &= check(
        "... where the unreconstructed (110) has only 7 and 11",
        "[7, 11]",
        f"{before}",
        before == [7, 11],
    )
    both, removed = rc.reconstruct(slab, "missing_row", both_faces=True)
    ok &= check(
        "... on both faces twice as many atoms go",
        "4",
        f"{removed}",
        removed == 4 and len(both) == len(slab) - 4,
    )

    silicon = diamond100("Si", (2, 2, 8), vacuum=8.0)
    bond = 5.43 * np.sqrt(3) / 4
    made, pairs = rc.reconstruct(silicon, "dimer_rows")
    i, j, d = neighbor_list("ijd", made, 1.1 * bond)
    cn = np.bincount(i, minlength=len(made))
    top = rc.top_layer(silicon)
    was = np.bincount(neighbor_list("i", silicon, 1.1 * bond), minlength=len(silicon))[top]
    between = d[np.isin(i, top) & np.isin(j, top)]
    shift = np.abs(made.positions.mean(axis=0) - silicon.positions.mean(axis=0)).max()
    ok &= check(
        "Si(100) dimers: each top atom gains one bond, at the bulk bond length",
        f"2 dimers; 2 → 3 bonds; {bond:.4f} Å; centre of mass unmoved",
        f"{pairs} dimers; {set(was.tolist())} → {set(cn[top].tolist())}; "
        f"{between.min():.4f} Å; moved {shift:.1e} Å",
        pairs == 2
        and set(was.tolist()) == {2}
        and set(cn[top].tolist()) == {3}
        and np.allclose(between, bond, atol=1e-6)
        and shift < 1e-12,
    )
    refused = False
    try:
        rc.reconstruct(fcc110("Au", (1, 1, 7), vacuum=8.0), "missing_row")
    except rc.ReconstructError as e:
        refused = "even number" in str(e)
    ok &= check(
        "a cell with one row is refused, with what to do",
        "refused",
        "refused" if refused else "accepted",
        refused,
    )
    return ok


# ------------------------------------------------------------------ pores
def lattice(kind: str, a: float = 6.0):
    from ase import Atoms

    basis = {
        "sc": [[0, 0, 0]],
        "bcc": [[0, 0, 0], [0.5, 0.5, 0.5]],
        "fcc": [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    }[kind]
    return Atoms(f"Ar{len(basis)}", cell=[a] * 3, scaled_positions=basis, pbc=True)


def sphere_checks() -> bool:
    from ase.build import make_supercell

    from lumacryst.analysis import pores

    a, ok = 6.0, True
    cases = (
        ("simple cubic", "sc", 1.5, a * np.sqrt(3) - 3.0, a * np.sqrt(2) - 3.0),
        ("fcc", "fcc", 1.2, a - 2.4, 2 * (a / np.sqrt(6) - 1.2)),
        ("bcc", "bcc", 1.5, 2 * (a * np.sqrt(5) / 4 - 1.5), 2 * (a * np.sqrt(18) / 8 - 1.5)),
    )
    for name, kind, radius, cavity, window in cases:
        r = pores.analyse(lattice(kind), probe=0.2, custom={"Ar": radius})
        ok &= check(
            f"{name} spheres: largest cavity and narrowest window, from the lattice",
            f"{cavity:.4f} and {window:.4f} Å",
            f"{r.largest_included:.4f} and {r.largest_free:.4f} Å; {r.dimensionality}D",
            abs(r.largest_included - cavity) < 2e-3
            and abs(r.largest_free - window) < 5e-3
            and r.dimensionality == 3,
        )
    r = pores.analyse(lattice("sc"), probe=0.5, custom={"Ar": 1.5})
    void = 1 - 4 / 3 * np.pi * 1.5**3 / a**3
    ok &= check(
        "simple cubic: empty space, and the surface a 0.5 Å probe touches",
        f"{100 * void:.2f} %; {4 * np.pi * 2.0**2:.3f} Å² (a whole sphere)",
        f"{100 * r.void_fraction:.2f} %; {r.surface_area:.3f} Å²",
        abs(r.void_fraction - void) < 3e-3 and abs(r.surface_area - 16 * np.pi) < 1e-6,
    )
    skew = make_supercell(lattice("sc"), [[1, 1, 0], [0, 1, 1], [0, 0, 1]])
    big = lattice("sc") * (2, 2, 2)
    rs = pores.analyse(skew, probe=0.5, custom={"Ar": 1.5})
    rb = pores.analyse(big, probe=0.5, custom={"Ar": 1.5})
    same = [
        abs(x.largest_included - r.largest_included) < 2e-3
        and abs(x.largest_free - r.largest_free) < 5e-3
        and abs(x.accessible_fraction - r.accessible_fraction) < 0.01
        and x.dimensionality == 3
        for x in (rs, rb)
    ]
    ok &= check(
        "... the same crystal in a skewed cell and in a 2×2×2 supercell",
        "the same sizes, share and channels",
        f"skewed {rs.largest_included:.3f}/{rs.largest_free:.3f}, supercell "
        f"{rb.largest_included:.3f}/{rb.largest_free:.3f}; area "
        f"×{rb.surface_area / r.surface_area:.3f}",
        all(same) and abs(rb.surface_area / r.surface_area - 8) < 1e-6,
    )
    return ok


def channel_checks() -> bool:
    from ase import Atoms

    from lumacryst.analysis import pores

    sheet = Atoms("Ar", cell=[2.0, 2.0, 9.0], pbc=True)
    r = pores.analyse(sheet, probe=0.8, custom={"Ar": 1.4})
    cavity = 2 * (np.sqrt(2.0 + 4.5**2) - 1.4)
    window = 2 * (np.sqrt(1.0 + 4.5**2) - 1.4)
    ok = check(
        "sheets 9 Å apart: channels in the two directions of the sheets",
        f"2: [1 0 0], [0 1 0]; cavity {cavity:.3f}, window {window:.3f} Å",
        f"{r.dimensionality}: {r.directions}; {r.largest_included:.3f}, {r.largest_free:.3f} Å",
        r.dimensionality == 2
        and r.directions == [(1, 0, 0), (0, 1, 0)]
        and abs(r.largest_included - cavity) < 2e-3
        and abs(r.largest_free - window) < 5e-3,
    )
    walls = (
        [[0, 0, 0]] + [[k / 5, 0, 0] for k in range(1, 5)] + [[0, k / 5, 0] for k in range(1, 5)]
    )
    tube = Atoms("Ar9", cell=[10.0, 10.0, 2.0], scaled_positions=walls, pbc=True)
    r = pores.analyse(tube, probe=1.0, custom={"Ar": 1.4})
    ok &= check(
        "walls on two families of planes: tubes along the third direction",
        "1: [0 0 1]",
        f"{r.dimensionality}: {r.directions}",
        r.dimensionality == 1 and r.directions == [(0, 0, 1)],
    )
    a, radius = 6.0, 4.6  # the windows (a√2 = 8.49 Å) are closed, the cavity is not
    r = pores.analyse(lattice("sc"), probe=0.3, custom={"Ar": radius})
    ok &= check(
        "simple cubic spheres wider than the windows: a closed cage",
        f"cavity {a * np.sqrt(3) - 2 * radius:.3f} Å, nothing passes, no channels, pockets",
        f"cavity {r.largest_included:.3f} Å, passes {r.largest_free:.3f}, "
        f"{r.dimensionality}D, pockets {100 * r.pocket_fraction:.2f} %",
        abs(r.largest_included - (a * np.sqrt(3) - 2 * radius)) < 2e-3
        and r.largest_free == 0
        and r.dimensionality == 0
        and r.pocket_fraction > 0
        and r.accessible_fraction == 0,
    )
    scan = pores.scan(lattice("sc"), custom={"Ar": 1.5}, steps=40)
    gone = scan.diameters[np.nonzero(scan.dimensionality == 0)[0][0]]
    ok &= check(
        "growing the probe: channels close when it reaches the window's size",
        f"between {a * np.sqrt(2) - 3.0 - 0.4:.2f} and {a * np.sqrt(2) - 3.0 + 0.4:.2f} Å",
        f"{gone:.2f} Å",
        abs(gone - (a * np.sqrt(2) - 3.0)) < 0.4,
    )
    labels, through = pores.percolation(np.ones((4, 4, 4), bool))
    spiral = np.zeros((6, 6, 6), bool)
    for k in range(6):  # one diagonal staircase: it comes back to itself after [1 1 0]
        spiral[k, k, 0] = True
        spiral[(k + 1) % 6, k, 0] = True
    _l, stairs = pores.percolation(spiral)
    vectors = sorted({v for vs in stairs.values() for v in vs})
    ok &= check(
        "a staircase along the cell diagonal is found to run along [1 1 0] only",
        "one direction, ±[1 1 0]",
        f"{pores._rank(vectors)}",
        pores._rank(vectors) == (1, [(1, 1, 0)]) and len(through) == 1,
    )
    del labels
    return ok


def surface_checks() -> bool:
    from ase import Atoms

    from lumacryst.analysis import pores

    radius, probe, apart = 1.6, 0.4, 2.2
    pair = Atoms("Ar2", positions=[[10, 10, 10], [10 + apart, 10, 10]], cell=[24.0] * 3, pbc=True)
    area, per_atom = pores.accessible_surface(pair, np.array([radius, radius]), probe, 4000)
    rho = radius + probe
    exact = 4 * np.pi * rho * (rho + apart / 2)
    ok = check(
        "two overlapping spheres: the area left exposed",
        f"{exact:.3f} Å² (two caps removed)",
        f"{area:.3f} Å², {per_atom[0]:.3f} each",
        abs(area / exact - 1) < 3e-3 and abs(per_atom[0] - per_atom[1]) < 0.05,
    )
    r = pores.analyse(pair, probe=probe, custom={"Ar": radius}, spacing=0.4)
    density = 2 * 39.948 / 6.02214076e23 / (24.0**3 * 1e-24)
    ok &= check(
        "... and the units: m² per gram and per cm³ from Å² per cell",
        f"{exact * 1e-20 * 6.02214076e23 / (2 * 39.948):.1f} m²/g, density {density:.5f}",
        f"{r.area_per_mass:.1f} m²/g, density {r.density:.5f}",
        abs(r.area_per_mass / (exact * 1e-20 * 6.02214076e23 / (2 * 39.948)) - 1) < 0.02
        and abs(r.density - density) < 1e-9
        and abs(r.area_per_volume - r.surface_area / 24.0**3 * 1e4) < 1e-9,
    )
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = naming_checks()
    ok &= census_checks()
    ok &= kink_checks()
    ok &= reconstruction_checks()
    ok &= sphere_checks()
    ok &= channel_checks()
    ok &= surface_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<44}  {ours:<48}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
