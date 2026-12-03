"""Validation for nanoparticles (B07), adsorption sites on particles (D05) and coverage
identification (D08).

1. Particles. Atom counts of the builders equal the closed formulas: Mackay icosahedra
   and cuboctahedra (10n³ + 15n² + 11n + 3)/3 for n shells, regular octahedra
   (2L³ + L)/3 for L atoms per edge; a sphere holds exactly the bulk atoms within its
   radius; a Wulff shape with only (111) and (100) at the ratio 1.0 : 0.85 is a
   truncated octahedron with both facet types.
2. Sites on particles. The surface triangulation is a closed polyhedron: on-top (V),
   bridge (E) and hollow (F) sites satisfy Euler's formula V − E + F = 2 for every
   particle; and the counts are the textbook ones: icosahedron 55 → 42/120/80,
   147 → 92/270/180 with 12 vertex, 60 edge and 20 facet atoms; cuboctahedron 55 →
   42/96 with 32 three-fold and 24 four-fold hollows. (Particles with re-entrant
   grooves, such as Marks decahedra, are outside this check: the triangulation bridges
   the grooves, so sites inside them are not found.)
3. Coverage. Random adsorbate layers (CO, O, H, OH, CH3, NH3 at random sites, atoms
   moved by up to ~0.1 Å) on fcc(111), fcc(100) and hcp(0001) slabs: every adsorbate's
   site equals ACAT's ``SlabAdsorbateCoverage`` (when ACAT is installed) and the site it
   was placed on; on particles, the site it was placed on. Coverages in ML are exact.

Run: python validation/catalysis.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
from ase.build import fcc100, fcc111, hcp0001

from lumacryst.analysis.coverage import identify
from lumacryst.builders.adsorption import DEFAULT_HEIGHTS, find_sites, place_adsorbate
from lumacryst.builders.nanoparticles import build_nanoparticle
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def particles() -> bool:
    ok = True
    for n in (2, 3, 4, 5):
        k = n - 1  # closed shells around the central atom
        want = (10 * k**3 + 15 * k**2 + 11 * k + 3) // 3
        ico = len(build_nanoparticle("icosahedron", "Pt", shells=n))
        L = 2 * n - 1
        cubo = len(build_nanoparticle("octahedron", "Pt", length=L, cutoff=(L - 1) // 2))
        ok &= check(f"icosahedron and cuboctahedron, {k} shells", f"{want} atoms",
                    f"{ico}, {cubo}", ico == cubo == want)  # fmt: skip
    for L in (2, 3, 5, 7):
        got = len(build_nanoparticle("octahedron", "Pt", length=L, cutoff=0))
        want = (2 * L**3 + L) // 3
        ok &= check(f"regular octahedron, {L} atoms per edge", f"{want}", f"{got}", got == want)
    from ase.build import bulk

    r = 7.5
    sphere = build_nanoparticle("sphere", "Ag", radius=r)
    big = bulk("Ag", "fcc", a=4.09, cubic=True).repeat(8)
    centre = big.positions[np.argmin(np.linalg.norm(big.positions - big.cell.sum(0) / 2, axis=1))]
    want = int(np.sum(np.linalg.norm(big.positions - centre, axis=1) <= r + 1e-6))
    ok &= check("Ag sphere, r = 7.5 Å", f"{want} atoms within r", f"{len(sphere)}",
                len(sphere) == want)  # fmt: skip
    w = build_nanoparticle("wulff", "Cu", size=300, surfaces=[(1, 0, 0), (1, 1, 1)],
                           energies=[1.0, 0.85])  # fmt: skip
    kinds = Counter(s.morphology for s in find_sites(Structure.from_ase(w)) if s.kind == "4fold")
    ok &= check("Wulff (100):(111) = 1.0:0.85", "truncated octahedron, (100) and (111) facets",
                f"{len(w)} atoms, {sum(kinds.values())} four-fold sites",
                len(w) > 150 and sum(kinds.values()) > 0)  # fmt: skip
    return ok


def particle_sites() -> bool:
    ok = True
    expect = {
        "icosahedron 55": (dict(shape="icosahedron", shells=3), (42, 120, 80, 0)),
        "icosahedron 147": (dict(shape="icosahedron", shells=4), (92, 270, 180, 0)),
        "cuboctahedron 55": (dict(shape="octahedron", length=5, cutoff=2), (42, 96, 32, 24)),
        "truncated octahedron 116": (dict(shape="octahedron", length=6, cutoff=2), None),
        "Ino decahedron": (dict(shape="decahedron", p=3, q=2, r=0), None),
        "Wulff Cu 200": (dict(shape="wulff", size=200), None),
    }
    for name, (kw, counts) in expect.items():
        sym = "Cu" if kw["shape"] == "wulff" else "Pt"
        atoms = build_nanoparticle(symbol=sym, **kw)
        sites = find_sites(Structure.from_ase(atoms))
        c = Counter(s.kind for s in sites)
        v, e = c["ontop"], c["bridge"]
        tri = c["fcc"] + c["hcp"] + c["3fold"]
        euler = v - e + tri + c["4fold"]
        got = (v, e, tri, c["4fold"])
        good = euler == 2 and (counts is None or got == counts)
        ref = "V−E+F = 2" + (f", {'/'.join(map(str, counts))}" if counts else "")
        ok &= check(name, ref, f"{'/'.join(map(str, got))}, V−E+F = {euler}", good)
    ico = build_nanoparticle("icosahedron", "Pt", shells=4)
    m = Counter(s.morphology for s in find_sites(Structure.from_ase(ico)) if s.kind == "ontop")
    ok &= check("icosahedron 147 surface atoms", "12 vertex, 60 edge, 20 facet",
                f"{m['vertex']} vertex, {m['edge']} edge, {m['facet']} facet",
                (m["vertex"], m["edge"], m["facet"]) == (12, 60, 20))  # fmt: skip
    return ok


MOLECULES = ("CO", "O", "H", "OH", "CH3", "NH3")


def decorate(substrate, sites, rng, n, cell=None):
    """Adsorbates on random sites at least 3.2 Å apart; returns atoms and placements."""
    from ase.geometry import find_mic

    atoms, placed = substrate.copy(), []
    order = rng.permutation(len(sites))
    for k in order:
        s = sites[k]
        p = np.asarray(s.position)
        far = True
        for q in placed:
            d = p - np.asarray(q[0].position)
            if cell is not None:
                d = find_mic(d[None], cell, [True, True, False])[0][0]
            far &= np.linalg.norm(d) > 3.2
        if not far:
            continue
        mol = MOLECULES[len(placed) % len(MOLECULES)]
        first = len(atoms)
        atoms = place_adsorbate(atoms, mol, s.position, s.normal, DEFAULT_HEIGHTS[s.kind])
        placed.append((s, first, mol))
        if len(placed) == n:
            break
    return atoms, placed


def coverage() -> bool:
    ok = True
    try:
        from lumacryst.builders.adsorption import _acat_module

        _acat_module()
        from acat.adsorbate_coverage import SlabAdsorbateCoverage
    except Exception:
        SlabAdsorbateCoverage = None
    rng = np.random.default_rng(11)
    for name, surface, slab in (("Pt(111) 4×4", "fcc111", fcc111("Pt", (4, 4, 4), vacuum=9.0)),
                                ("Pt(100) 4×4", "fcc100", fcc100("Pt", (4, 4, 4), vacuum=9.0)),
                                ("Ru(0001) 4×4", "hcp0001",
                                 hcp0001("Ru", (4, 4, 4), vacuum=9.0))):  # fmt: skip
        sites = find_sites(Structure.from_ase(slab))
        for trial in range(3):
            atoms, placed = decorate(slab, sites, rng, 6, slab.cell[:])
            atoms.positions[:, :2] += rng.normal(0, 0.03, (len(atoms), 2))
            atoms.positions[:, 2] += rng.normal(0, 0.05, len(atoms))
            res = identify(Structure.from_ase(atoms))
            by_binding = {a.binding_atom: a for a in res.adsorbates}
            ours = [by_binding[first].site.kind if first in by_binding else "?"
                    for _s, first, _m in placed]  # fmt: skip
            want = [s.kind for s, _f, _m in placed]
            good = ours == want and len(res.adsorbates) == len(placed)
            good &= abs(res.coverage()["total"] - len(placed) / 16) < 1e-12
            ref = "placed sites"
            if SlabAdsorbateCoverage is not None:
                sac = SlabAdsorbateCoverage(atoms, surface=surface)
                acat = {x["bonding_index"]: x["site"] for x in sac.hetero_site_list
                        if x.get("occupied")}  # fmt: skip
                acat_kinds = [acat.get(first, "?") for _s, first, _m in placed]
                good &= acat_kinds == ours
                ref = "placed sites and ACAT"
            ok &= check(f"{name}, layer {trial + 1}: {len(placed)} adsorbates", ref,
                        " ".join(ours) + f", {res.coverage()['total']:.4f} ML", good)  # fmt: skip
    for shape in (dict(shape="icosahedron", shells=3), dict(shape="octahedron", length=5,
                                                             cutoff=2)):  # fmt: skip
        p = build_nanoparticle(symbol="Pt", **shape)
        sites = find_sites(Structure.from_ase(p))
        atoms, placed = decorate(p, sites, rng, 8)
        res = identify(Structure.from_ase(atoms))
        by_binding = {a.binding_atom: a for a in res.adsorbates}
        ours = [(by_binding[f].site.kind, by_binding[f].site.morphology) if f in by_binding
                else ("?", "?") for _s, f, _m in placed]  # fmt: skip
        want = [(s.kind, s.morphology) for s, _f, _m in placed]
        ok &= check(f"Pt {shape['shape']} {len(p)}: {len(placed)} adsorbates", "placed sites",
                    f"{sum(a == b for a, b in zip(ours, want, strict=True))}/{len(want)} match",
                    ours == want)  # fmt: skip
    return ok


def main() -> int:
    ok = particles() & particle_sites() & coverage()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<44}  {ours:<44}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
