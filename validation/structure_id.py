"""Does structure identification agree with structures whose answer is known? (N01-N07)

The algorithms are pyscal3's, so this is not a test of common neighbour analysis.
It is a check that our wrapper hands it the right thing and reads the right array
back, against cases where the answer is known independently:

* perfect crystals, which must come back fully identified;
* a **stacking fault** in fcc, where CNA must report exactly the two atomic
  planes either side of the fault as hcp -- the classic result, and the one that
  makes CNA worth having;
* a free **surface**, where the centrosymmetry parameter must pick out exactly
  the atoms that lost neighbours;
* Voronoi cells, against the closed-form volume and face count of the fcc
  rhombic dodecahedron and the bcc truncated octahedron;
* a **thermal sweep**, which documents where CNA gives up. That is not a defect
  in CNA, it is the result the PTM paper was written about (Larsen, Schmidt &
  Schiotz 2016), so the numbers here are the baseline PTM has to beat.

Run: python validation/structure_id.py
"""

from __future__ import annotations

import numpy as np
from ase.build import bulk, fcc111

from lumacryst.analysis import structure_id as sid

PASS = []


def check(label: str, got, expected, tolerance=0.0, unit=""):
    ok = abs(got - expected) <= tolerance if tolerance else got == expected
    PASS.append(ok)
    mark = "ok " if ok else "FAIL"
    shown = f"{got:.4f}" if isinstance(got, float) else f"{got}"
    want = f"{expected:.4f}" if isinstance(expected, float) else f"{expected}"
    print(f"  [{mark}] {label:<44} {shown:>12} {unit:<5} (expected {want})")


def perfect_crystals() -> None:
    print("Perfect crystals are identified completely (N01, N04)")
    print("-" * 78)
    for name, atoms, method, expected in (
        ("fcc Cu", bulk("Cu", "fcc", a=3.61, cubic=True) * (4, 4, 4), "cna", "fcc"),
        ("bcc Fe", bulk("Fe", "bcc", a=2.87, cubic=True) * (4, 4, 4), "cna", "bcc"),
        ("hcp Mg", bulk("Mg", "hcp", a=3.21, c=5.21) * (4, 4, 4), "cna", "hcp"),
        ("fcc Cu, Ackland-Jones", bulk("Cu", "fcc", a=3.61, cubic=True) * (4, 4, 4),
         "ackland_jones", "fcc"),
        ("diamond Si", bulk("Si", "diamond", a=5.43, cubic=True) * (3, 3, 3),
         "diamond", "cubic diamond"),
    ):  # fmt: skip
        report = sid.identify(atoms, method)
        check(f"{name} -> all {expected}", report.counts[expected], len(atoms))
    print()


def stacking_fault() -> None:
    """An intrinsic stacking fault in fcc: CNA must find exactly two hcp planes.

    Built by sliding everything above a (111) plane by one Shockley partial,
    a/6<112>, which turns the ...ABCABC... stacking into ...ABC|BCA... . The
    two planes either side of the fault then have hcp surroundings while every
    other atom is still fcc. The count is known before the analysis runs: it is
    two planes' worth of atoms.
    """
    print("A stacking fault in fcc shows up as two hcp planes (N01)")
    print("-" * 78)
    layers = 12
    slab = fcc111("Cu", size=(4, 4, layers), a=3.61, periodic=True)
    per_plane = len(slab) // layers

    heights = np.sort(np.unique(np.round(slab.positions[:, 2], 4)))
    cut = heights[layers // 2] - 0.1
    # a/6<112> in the surface plane: the Shockley partial that makes the fault.
    burgers = (slab.cell[0] / 4 + slab.cell[1] / 4)[:2] / 1.0
    above = slab.positions[:, 2] > cut
    slab.positions[above, :2] += np.asarray(burgers) * (1 / 3)
    slab.wrap()

    report = sid.identify(slab, "cna")
    hcp = report.counts.get("hcp", 0)
    fcc_count = report.counts.get("fcc", 0)
    other = report.counts.get(sid.OTHER, 0)
    print(f"  {layers} planes of {per_plane} atoms; {report.n_atoms} atoms in all")
    print(f"  fcc {fcc_count}, hcp {hcp}, other {other}")
    check("hcp atoms = two planes", hcp, 2 * per_plane)
    check("the fault is a minority", hcp < fcc_count, True)
    # Worth saying, because a passing check sitting beside an unexplained count
    # is how a misunderstanding survives: sliding one half of a *fully periodic*
    # cell makes two interfaces, not one. The one at the cut is the intrinsic
    # fault and comes back hcp; the one where the cell wraps gets the opposite
    # shift, which is not a coherent stacking at all, and CNA rightly refuses to
    # name those two planes.
    check("the wrap-around interface is the other 2 planes", other, 2 * per_plane)
    print("  the 'other' atoms are the second interface, where the cell wraps:")
    print("  shifting half a periodic cell necessarily makes two faults, and only")
    print("  the one at the cut is a coherent stacking fault.")
    print()


def surfaces_and_vacancies() -> None:
    print("Centrosymmetry separates defects from bulk (N03)")
    print("-" * 78)
    perfect = bulk("Cu", "fcc", a=3.61, cubic=True) * (4, 4, 4)
    check("perfect crystal, largest CSP", float(sid.identify(perfect, "centrosymmetry")
          .values.max()), 0.0, tolerance=1e-8, unit="Å²")  # fmt: skip

    with_hole = perfect[[i for i in range(len(perfect)) if i != 20]]
    values = sid.identify(with_hole, "centrosymmetry").values
    check("one vacancy disturbs its 12 neighbours",
          int(np.count_nonzero(values > 1.0)), 12)  # fmt: skip

    # A free surface: the atoms in the outermost plane have lost neighbours.
    slab = fcc111("Cu", size=(4, 4, 8), a=3.61, vacuum=8.0, periodic=True)
    per_plane = len(slab) // 8
    values = sid.identify(slab, "centrosymmetry").values
    disturbed = int(np.count_nonzero(values > 1.0))
    check("a slab's two faces are disturbed", disturbed, 2 * per_plane)
    print()


def voronoi_closed_form() -> None:
    print("Voronoi cells against their closed forms (N06)")
    print("-" * 78)
    a = 3.61
    report = sid.identify(bulk("Cu", "fcc", a=a, cubic=True) * (3, 3, 3), "voronoi_volume")
    check("fcc cell volume = a³/4", float(np.mean(report.values)), a**3 / 4,
          tolerance=1e-6, unit="Å³")  # fmt: skip
    check("fcc faces (rhombic dodecahedron)", "12.00 faces" in report.text(), True)

    b = 2.87
    report = sid.identify(bulk("Fe", "bcc", a=b, cubic=True) * (3, 3, 3), "voronoi_volume")
    check("bcc cell volume = a³/2", float(np.mean(report.values)), b**3 / 2,
          tolerance=1e-6, unit="Å³")  # fmt: skip
    check("bcc faces (truncated octahedron)", "14.00 faces" in report.text(), True)
    print()


def defect_counting() -> None:
    print("Wigner-Seitz counts planted defects exactly (N07)")
    print("-" * 78)
    perfect = bulk("Cu", "fcc", a=3.61, cubic=True) * (4, 4, 4)
    for n_vac, n_int in ((1, 0), (2, 1), (5, 3)):
        damaged = perfect.copy()
        rng = np.random.default_rng(n_vac * 10 + n_int)
        removed = rng.choice(len(perfect), n_vac, replace=False)
        del damaged[sorted(removed, reverse=True)]
        for k in range(n_int):
            site = int(rng.integers(len(perfect)))
            while site in removed:
                site = int(rng.integers(len(perfect)))
            damaged.append(damaged[0])
            damaged.positions[-1] = perfect.positions[site] + 0.35 * (k + 1)
        report = sid.identify(damaged, "wigner_seitz", reference=perfect)
        check(f"{n_vac} vacancies found", int(np.count_nonzero(report.values == 0)), n_vac)
        check(f"{n_int} interstitials found", int(np.count_nonzero(report.values > 1)), n_int)
    print()


def thermal_sweep() -> None:
    """Where CNA gives up -- the baseline for PTM (N02).

    Nothing here passes or fails: it records how much thermal displacement CNA
    tolerates before it stops recognising a crystal it is still sitting in. The
    PTM paper's claim is that template matching holds on past this point, so
    these are the numbers to beat.
    """
    print("How far CNA survives thermal noise (the baseline for PTM, N02)")
    print("-" * 78)
    perfect = bulk("Cu", "fcc", a=3.61, cubic=True) * (5, 5, 5)
    nearest = 3.61 / np.sqrt(2)
    print(f"  {len(perfect)} atoms, nearest neighbour {nearest:.3f} Å")
    print(f"  {'noise sd (A)':>12} {'% of a_nn':>10} {'fcc %':>8} {'hcp %':>8} {'other %':>9}")
    for sigma in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        rng = np.random.default_rng(7)
        hot = perfect.copy()
        hot.positions += rng.normal(0.0, sigma, hot.positions.shape)
        f = sid.identify(hot, "cna").fractions()
        print(
            f"  {sigma:12.2f} {100 * sigma / nearest:9.1f}% "
            f"{100 * f.get('fcc', 0):7.1f}% {100 * f.get('hcp', 0):7.1f}% "
            f"{100 * f.get(sid.OTHER, 0):8.1f}%"
        )
    print("  (PTM should still identify the crystal at the noise levels where")
    print("   CNA has collapsed to 'other'; that is what it was published for.)")
    print()


def main() -> int:
    if not sid.available():
        print("pyscal3 is not installed; structure identification cannot be validated")
        return 1
    perfect_crystals()
    stacking_fault()
    surfaces_and_vacancies()
    voronoi_closed_form()
    defect_counting()
    thermal_sweep()
    good = all(PASS)
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    print("PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
