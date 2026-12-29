"""Validation for crystals from space groups (B02), point defects (B11) and structure
comparison (C09).

1. Space groups. Nine crystals built from a space group and Wyckoff positions (with
   ASE's space-group tables) are the same, atom for atom, as those built by
   pymatgen's ``Structure.from_spacegroup`` (its own tables), and have the
   textbook bond lengths: Na–Cl = a/2, Si–Si = a√3/4, rutile Ti–O = √2·x·a and
   √(2(½ − x)²a² + c²/4), wurtzite Zn–O = u·c, perovskite Ti–O = a/2, spinel
   tetrahedral a√3(u − ⅛) and octahedral a√(3u² − 2u + ⅜) (origin choice 2),
   corundum Al–O 1.86 and 1.97 Å, quartz Si–O 1.60–1.62 Å, hcp Mg 3.20 Å.
2. Defects. Interstitial sites of fcc, bcc, diamond, ideal hcp and rock salt have the
   textbook kinds, numbers per cell and distances (fcc: 4 octahedral at a/2 and 8
   tetrahedral at a√3/4; bcc: 12 tetrahedral at a√5/4 and 6 octahedral at a/2;
   diamond: 8 tetrahedral at a√3/4 and 16 hexagonal at a√11/8; hcp: 2 octahedral at
   a/√2 and 4 tetrahedral at a√6/4; rock salt: 8 cubic at a√3/4), also when searched
   in the primitive cell. Symmetry orbits of spinel, corundum and quartz have the
   International Tables multiplicities. Supercells are the smallest diagonal ones
   at least L wide. An interstitial put in a 3×3×3 supercell has the site's
   neighbours.
3. Comparison. Each crystal matches itself in a primitive cell, rotated and with the
   atoms shuffled; polymorphs (rutile/anatase, zinc blende/wurtzite, fcc/hcp, rock
   salt/CsCl) do not match; rock salt and MgO match as a framework (Na → Mg, Cl → O)
   when volumes may differ. Random displacements of every atom of spinel (minus
   their mean, a translation) are recovered atom by atom in a rotated cell, and as
   a set when the atoms are also shuffled (then a symmetric crystal allows several
   equally good pairings). Ten molecules, rotated and shuffled, match with RMSD
   < 1e-9 Å; with noise the RMSD equals the Kabsch RMSD (pymatgen's KabschMatcher)
   when the atom order is kept, and is within 0.001 Å of it when shuffled (for
   symmetric molecules such as C60 another, equivalent order may be found); a
   molecule does not match its mirror image; a 309-atom icosahedron matches itself
   shuffled.

Run: python validation/editing.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule
from ase.cluster import Icosahedron

from lumacryst.analysis.compare import compare, match_molecules
from lumacryst.analysis.symmetry import standard_cell
from lumacryst.builders.defects import (
    every_interstitial_site,
    interstitial_sites,
    site_orbits,
    supercell_for,
    widths,
)
from lumacryst.builders.spacegroup import (
    EXAMPLES,
    build_from_spacegroup,
    example,
    parse_coordinate,
    symbol,
)
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.steps import PointDefect, Supercell

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def S(atoms) -> Structure:
    return Structure.from_ase(atoms)


def _pairs(atoms, a: str, b: str, cutoff: float = 2.5) -> np.ndarray:
    """Distinct a–b distances below cutoff, rounded to 1e-4 Å."""
    from ase.neighborlist import neighbor_list

    i, j, d = neighbor_list("ijd", atoms, cutoff)
    sym = np.array(atoms.get_chemical_symbols())
    keep = (sym[i] == a) & (sym[j] == b)
    return np.unique(np.round(d[keep], 4))


# --------------------------------------------------------------------------- 1. B02
def space_groups() -> bool:
    from pymatgen.core import Lattice
    from pymatgen.core import Structure as PmgStructure
    from pymatgen.io.ase import AseAtomsAdaptor

    ok = True
    built = {}
    for ex in EXAMPLES:
        ours = build_from_spacegroup(**example(ex.name))
        built[ex.name] = ours
        sg = symbol(ex.spacegroup, ex.setting).replace(" ", "")
        if ex.spacegroup in (146, 148, 155, 160, 161, 166, 167):
            sg += ":H" if ex.setting == 1 else ":R"
        elif ex.spacegroup == 227:
            sg += f":{ex.setting}"
        ref = PmgStructure.from_spacegroup(
            sg, Lattice.from_parameters(*ex.cellpar), [s[0] for s in ex.sites],
            [[parse_coordinate(x) for x in s[1:]] for s in ex.sites])  # fmt: skip
        r = compare(S(ours), S(AseAtomsAdaptor.get_atoms(ref)))
        ok &= check(f"{ex.name}: = pymatgen from_spacegroup", f"same, {len(ref)} atoms",
                    f"{'same' if r.same else 'DIFFERENT'}, {len(ours)} atoms, "
                    f"max {r.max_displacement:.1e} Å",
                    r.same and len(ours) == len(ref) and r.max_displacement < 1e-6)  # fmt: skip

    def bond(name, label, a, b, expected, tol=1e-3, cutoff=2.5):
        got = _pairs(built[name], a, b, cutoff)
        exp = np.atleast_1d(expected)
        good = len(got) == len(exp) and np.allclose(got, np.sort(exp), atol=tol)
        return check(f"{name}: {label}", ", ".join(f"{x:.3f}" for x in np.sort(exp)) + " Å",
                     ", ".join(f"{x:.3f}" for x in got) + " Å", good)  # fmt: skip

    a, c, x = 4.594, 2.959, 0.3049
    u_sp, a_sp = 0.2624, 8.083
    ok &= bond("NaCl (rock salt)", "Na–Cl = a/2", "Na", "Cl", 5.64 / 2, cutoff=3.0)
    ok &= bond("Si (diamond)", "Si–Si = a√3/4", "Si", "Si", 5.431 * 3**0.5 / 4)
    ok &= bond("TiO2 (rutile)", "Ti–O apical and equatorial", "Ti", "O",
               [2**0.5 * x * a, np.sqrt(2 * ((0.5 - x) * a) ** 2 + (c / 2) ** 2)])  # fmt: skip
    ok &= bond("ZnO (wurtzite)", "Zn–O along c = u·c", "Zn", "O",
               [0.3819 * 5.207, np.sqrt(3.25**2 / 3 + ((0.5 - 0.3819) * 5.207) ** 2)])  # fmt: skip
    ok &= bond("SrTiO3 (cubic perovskite)", "Ti–O = a/2", "Ti", "O", 3.905 / 2)
    ok &= bond("MgAl2O4 (spinel)", "Mg–O = a√3(u − 1/8)", "Mg", "O",
               a_sp * 3**0.5 * (u_sp - 1 / 8))  # fmt: skip
    ok &= bond("MgAl2O4 (spinel)", "Al–O = a√(3u² − 2u + 3/8)", "Al", "O",
               a_sp * np.sqrt(3 * u_sp**2 - 2 * u_sp + 3 / 8))  # fmt: skip
    got = _pairs(built["Al2O3 (corundum)"], "Al", "O")
    ok &= check(
        "Al2O3 (corundum): Al–O",
        "1.86, 1.97 Å (literature)",
        ", ".join(f"{v:.3f}" for v in got) + " Å",
        len(got) == 2 and abs(got[0] - 1.855) < 0.01 and abs(got[1] - 1.972) < 0.01,
    )
    got = _pairs(built["SiO2 (alpha-quartz)"], "Si", "O", 2.0)
    ok &= check("SiO2 (alpha-quartz): Si–O", "1.60–1.62 Å (literature)",
                ", ".join(f"{v:.3f}" for v in got) + " Å",
                len(got) == 2 and all(1.60 <= v <= 1.62 for v in got))  # fmt: skip
    got = _pairs(built["Mg (hcp)"], "Mg", "Mg", 3.3)
    ok &= check(
        "Mg (hcp): Mg–Mg",
        "3.196, 3.209 Å",
        ", ".join(f"{v:.3f}" for v in got) + " Å",
        np.allclose(got, [np.sqrt(3.209**2 / 3 + 5.211**2 / 4), 3.209], atol=1e-3),
    )
    return ok


# --------------------------------------------------------------------------- 2. B11
INTERSTITIALS = [
    ("fcc Cu", bulk("Cu", "fcc", a=3.6, cubic=True), 4,
     [("octahedral", 4, 3.6 / 2), ("tetrahedral", 8, 3.6 * 3**0.5 / 4)]),
    ("bcc Fe", bulk("Fe", "bcc", a=2.87, cubic=True), 2,
     [("tetrahedral", 12, 2.87 * 5**0.5 / 4), ("octahedral (distorted)", 6, 2.87 / 2)]),
    ("diamond Si", bulk("Si", "diamond", a=5.43, cubic=True), 8,
     [("tetrahedral", 8, 5.43 * 3**0.5 / 4), ("hexagonal ring", 16, 5.43 * 11**0.5 / 8)]),
    ("ideal hcp Mg", bulk("Mg", "hcp", a=3.2, c=3.2 * (8 / 3) ** 0.5), 2,
     [("octahedral", 2, 3.2 / 2**0.5), ("tetrahedral", 4, 3.2 * 6**0.5 / 4)]),
    ("rock salt NaCl", bulk("NaCl", "rocksalt", a=5.64, cubic=True), 8,
     [("cubic", 8, 5.64 * 3**0.5 / 4)]),
]  # fmt: skip


def defects() -> bool:
    ok = True
    for name, atoms, n_conv, expected in INTERSTITIALS:
        sites = interstitial_sites(S(atoms))
        got = [(s.kind, s.multiplicity, s.distance) for s in sites]
        good = len(got) == len(expected) and all(
            k == ke and m == me and abs(d - de) < 1e-3
            for (k, m, d), (ke, me, de) in zip(got, expected, strict=False))  # fmt: skip
        fmt = lambda xs: "; ".join(f"{m} {k} {d:.3f} Å" for k, m, d in xs)  # noqa: E731
        ok &= check(f"interstitials: {name}", fmt(expected), fmt(got), good)
        # The site-by-site search (no symmetry) must list the same sites, each once,
        # also in a 3×3×3 supercell, which the symmetry search above would refuse.
        for repeat in (1, 3):
            every = every_interstitial_site(S(atoms.repeat(repeat)))
            found = sorted(
                (k, sum(1 for x in every if x.kind == k)) for k in {x.kind for x in every}
            )
            want = sorted((k, m * repeat**3) for k, m, _d in expected)
            near = all(abs(x.distance - d) < 1e-3 for x in every
                       for k, _m, d in expected if x.kind == k)  # fmt: skip
            title = f"  … every site, {repeat}×{repeat}×{repeat} ({len(atoms) * repeat**3} atoms)"
            listed = lambda rows: ", ".join(f"{m} {k}" for k, m in rows)  # noqa: E731
            ok &= check(title, listed(want), listed(found), found == want and near)
        prim = S(standard_cell(S(atoms), "primitive"))
        ratio = n_conv / len(prim)
        sp = interstitial_sites(prim)
        good = len(sp) == len(expected) and all(
            s.kind == e[0] and s.multiplicity * ratio == e[1] and abs(s.distance - e[2]) < 1e-3
            for s, e in zip(sp, expected, strict=False))  # fmt: skip
        ok &= check(f"  … in the primitive cell ({len(prim)} atoms)",
                    " + ".join(f"{e[1] / ratio:g}" for e in expected) + " sites",
                    " + ".join(str(s.multiplicity) for s in sp) + " sites", good)  # fmt: skip

    for name, expected in (
        ("MgAl2O4 (spinel)", [8, 16, 32]),
        ("Al2O3 (corundum)", [12, 18]),
        ("SiO2 (alpha-quartz)", [3, 6]),
        ("TiO2 (rutile)", [2, 4]),
    ):
        orbits = site_orbits(S(build_from_spacegroup(**example(name))))
        got = [len(o.atoms) for o in orbits]
        ok &= check(
            f"orbits: {name}",
            "+".join(map(str, expected)),
            "+".join(f"{o.label}:{len(o.atoms)}" for o in orbits),
            got == expected,
        )

    worst = 0
    for ex in EXAMPLES:
        s = S(build_from_spacegroup(**example(ex.name)))
        w = widths(s.cell)
        for L in (10.0, 15.0):
            reps = supercell_for(s, L)
            wide = all(n * wi >= L - 1e-9 for n, wi in zip(reps, w, strict=True))
            minimal = all(n == 1 or (n - 1) * wi < L for n, wi in zip(reps, w, strict=True))
            worst += not (wide and minimal)
    n = 2 * len(EXAMPLES)
    ok &= check(f"supercells for {len(EXAMPLES)} crystals at L = 10 and 15 Å", "≥ L wide, smallest",
                f"{n - worst}/{n} right", worst == 0)  # fmt: skip

    for kind, idx, d in (("octahedral", 0, 1.8), ("tetrahedral", 1, 3.6 * 3**0.5 / 4)):
        data = DataCollection(structure=S(bulk("Cu", "fcc", a=3.6, cubic=True)))
        site = interstitial_sites(data.structure)[idx]
        data = Supercell((3, 3, 3)).apply(data)
        out = PointDefect("interstitial", (), "H", (site.position,), kind).apply(data)
        at = out.structure.to_ase()
        dist = at.get_distances(len(at) - 1, range(len(at) - 1), mic=True)
        n = int(np.sum(np.abs(dist - d) < 1e-6))
        expect = 6 if kind == "octahedral" else 4
        ok &= check(f"H in Cu 3×3×3, {kind} site", f"{expect} Cu at {d:.3f} Å",
                    f"{n} Cu at {dist.min():.3f} Å, {len(at)} atoms",
                    n == expect and abs(dist.min() - d) < 1e-6 and len(at) == 109)  # fmt: skip
    data = DataCollection(structure=S(bulk("NaCl", "rocksalt", a=5.64, cubic=True)))
    data = Supercell((2, 2, 2)).apply(data)
    out = PointDefect("vacancy", (1,)).apply(data).structure
    ok &= check("Cl vacancy in NaCl 2×2×2", "Na32 Cl31",
                f"Na{out.symbols.count('Na')} Cl{out.symbols.count('Cl')}",
                out.symbols.count("Na") == 32 and out.symbols.count("Cl") == 31)  # fmt: skip
    return ok


# --------------------------------------------------------------------------- 3. C09
def comparison() -> bool:
    ok = True
    rng = np.random.default_rng(7)
    n_ok = 0
    for ex in EXAMPLES:
        conv = S(build_from_spacegroup(**example(ex.name)))
        prim = standard_cell(conv, "primitive").copy()
        prim.rotate(rng.uniform(0, 360), rng.normal(size=3), rotate_cell=True)
        prim.translate(rng.normal(size=3))
        prim = prim[rng.permutation(len(prim))]
        n_ok += compare(conv, S(prim)).same
    ok &= check(f"{len(EXAMPLES)} crystals vs. their primitive cell, rotated, shuffled",
                f"{len(EXAMPLES)} same", f"{n_ok} same", n_ok == len(EXAMPLES))  # fmt: skip

    anatase = build_from_spacegroup(141, [("Ti", 0, 0, 0), ("O", 0, 0, 0.2081)], 3.785,
                                    c=9.514, setting=1)  # fmt: skip
    rutile = build_from_spacegroup(**example("TiO2 (rutile)"))
    pairs = [
        ("rutile / anatase", rutile, anatase),
        ("zinc blende / wurtzite", bulk("ZnS", "zincblende", a=5.41),
         bulk("ZnS", "wurtzite", a=3.82, c=6.26)),
        ("fcc / hcp", bulk("Co", "fcc", a=3.54), bulk("Co", "hcp", a=2.507, c=4.069)),
        ("rock salt / CsCl", bulk("CsCl", "rocksalt", a=7.0), bulk("CsCl", "cesiumchloride",
                                                                  a=4.12)),
    ]  # fmt: skip
    for name, a, b in pairs:
        r = compare(S(a), S(b), scale=True)
        ok &= check(f"polymorphs {name}", "different", r.verdict, not r.same)
    r = compare(S(bulk("NaCl", "rocksalt", a=5.64)), S(bulk("MgO", "rocksalt", a=4.21)),
                scale=True)  # fmt: skip
    ok &= check("NaCl / MgO, volumes may differ", "framework, Na → Mg, Cl → O", r.verdict,
                r.same_framework and r.species_map == {"Na": "Mg", "Cl": "O"})  # fmt: skip

    sp = build_from_spacegroup(**example("MgAl2O4 (spinel)"))
    moved = sp.copy()
    delta = rng.normal(scale=0.03, size=moved.positions.shape)
    moved.positions += delta
    moved.rotate(25, (1, 1, 0), rotate_cell=True)
    expect = np.linalg.norm(delta - delta.mean(axis=0), axis=1)
    r = compare(S(sp), S(moved))
    err = np.max(np.abs(r.displacements - expect)) if r.displacements is not None else np.inf
    ok &= check("spinel, every atom moved (sd 0.03 Å), cell rotated",
                "same; each atom's displacement", f"{r.verdict}; max error {err:.1e} Å",
                r.same and err < 1e-9)  # fmt: skip
    perm = rng.permutation(len(moved))
    r = compare(S(sp), S(moved[perm]))
    err = (np.max(np.abs(np.sort(r.displacements) - np.sort(expect)))
           if r.displacements is not None else np.inf)  # fmt: skip
    ok &= check("  … and atoms shuffled (paired by symmetry)", "same; the same displacements",
                f"{r.verdict}; max error {err:.1e} Å", r.same and err < 1e-9)  # fmt: skip

    names = ("H2O", "NH3", "CH4", "C2H6", "CH3CH2OH", "CH3COOH", "C6H6", "C60", "CH3OCH3",
             "CH3CHO")  # fmt: skip
    worst, worst_noise, worst_order = 0.0, 0.0, 0.0
    from pymatgen.analysis.molecule_matcher import KabschMatcher
    from pymatgen.core import Molecule

    for name in names:
        m = molecule(name)
        m2 = m.copy()
        m2.rotate(rng.uniform(0, 360), rng.normal(size=3))
        m2.translate(rng.normal(size=3))
        perm = rng.permutation(len(m2))
        worst = max(worst, compare(S(m), S(m2[perm])).rms)
        m2.positions += rng.normal(scale=0.02, size=m2.positions.shape)
        ref = KabschMatcher(Molecule(m.get_chemical_symbols(), m.positions)).fit(
            Molecule(m2.get_chemical_symbols(), m2.positions))[1]  # fmt: skip
        _, _, rmsd = match_molecules(m.positions, m.get_chemical_symbols(), m2.positions,
                                     m2.get_chemical_symbols())  # fmt: skip
        worst_order = max(worst_order, abs(rmsd - ref))
        shuffled = m2[perm]
        _, _, rmsd = match_molecules(m.positions, m.get_chemical_symbols(), shuffled.positions,
                                     shuffled.get_chemical_symbols())  # fmt: skip
        worst_noise = max(worst_noise, rmsd - ref)
    ok &= check("10 molecules rotated and shuffled", "RMSD < 1e-9 Å", f"largest {worst:.1e} Å",
                worst < 1e-9)  # fmt: skip
    ok &= check("  … with noise (sd 0.02 Å), same order", "= Kabsch RMSD (pymatgen)",
                f"largest difference {worst_order:.1e} Å", worst_order < 1e-9)  # fmt: skip
    ok &= check("  … with noise, shuffled", "≤ Kabsch RMSD + 0.001 Å",
                f"largest excess {worst_noise:+.1e} Å", worst_noise < 1e-3)  # fmt: skip
    t = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    chiral = Atoms("CHFClBr", positions=np.vstack([[0, 0, 0], t * [[1.09], [1.35], [1.77],
                                                                   [1.94]]]))  # fmt: skip
    mirror = chiral.copy()
    mirror.positions[:, 0] *= -1
    r = compare(S(chiral), S(mirror))
    ok &= check("CHFClBr vs. its mirror image", "different", f"{r.verdict}, RMSD {r.rms:.2f} Å",
                not r.same)  # fmt: skip
    ico = Atoms(Icosahedron("Pt", 5))
    ico2 = ico.copy()
    ico2.rotate(33, (1, 2, 3))
    ico2 = ico2[rng.permutation(len(ico2))]
    r = compare(S(ico), S(ico2))
    ok &= check("Pt309 icosahedron rotated and shuffled", "same", f"{r.verdict}, RMSD "
                f"{r.rms:.1e} Å", r.same and r.rms < 1e-9)  # fmt: skip
    return ok


def filling() -> bool:
    """B37: the count for a density is the textbook number, and what is placed
    keeps the distance it was asked to keep, across the periodic boundary."""
    from ase import Atoms
    from ase.geometry import get_distances

    from lumacryst.builders.fill import count_for_density, fill_region

    ok = True
    cell = np.eye(3) * 31.07  # the box that holds 1000 water molecules at 0.997 g/cm³
    n = count_for_density("H2O", cell, (0, 0, 0), (1, 1, 1), 0.997)
    ok &= check("fill: waters in a 31.07 Å cube at 0.997 g/cm³", "1000", str(n), abs(n - 1000) <= 1)
    n = count_for_density("Ar", cell, (0, 0, 0), (1, 1, 0.5), 1.40)  # liquid argon, half the box
    expected = 1.40 * 31.07**3 / 2 * 0.602214076 / 39.948
    good = abs(n - expected) <= 1
    ok &= check("fill: argon atoms in half of it at 1.40 g/cm³", f"{expected:.0f}", str(n), good)
    box = Atoms(cell=[14.0, 14.0, 14.0], pbc=True)
    out, report = fill_region(box, "Ar", 40, min_distance=3.0, seed=2)
    _, d = get_distances(out.positions, cell=out.cell, pbc=True)
    closest = d[np.triu_indices(len(out), 1)].min()
    good = closest >= 3.0 and report.placed == 40
    ours = f"{closest:.3f} Å, {report.placed} placed"
    ok &= check("fill: closest pair of 40 Ar asked to stay 3 Å apart", ">= 3.000 Å", ours, good)
    return ok


def main() -> int:
    ok = space_groups() & defects() & comparison() & filling()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<40}  {ours:<56}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
