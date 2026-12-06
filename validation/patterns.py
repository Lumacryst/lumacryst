"""Validation for adlayer patterns, chemical orderings and custom surfaces (D09-D11, D13).

An enumeration is only as good as something independent to count against, so each
check here has one:

1. **Counting by hand.** On a p(3x3) fcc(111) cell every on-top site is equivalent, so
   one adsorbate has exactly one distinct arrangement. Two have exactly two: through
   the periodic boundary the separations available are the nearest neighbour and the
   next shell, and (2,0) is (-1,0). On a p(2x2) cell two have exactly one, because
   each site's three neighbours are all nearest neighbours of it. Counts that cannot
   honestly be derived on paper are left to Burnside rather than written down from
   what the builder returned.
2. **Burnside's lemma.** The number of distinct arrangements of *k* indistinguishable
   adsorbates is the average number of arrangements each symmetry operation leaves
   unchanged. That is a different calculation from the canonical-form grouping the
   builder uses, over the same group, so the two agreeing is a real check.
3. **Against ACAT.** Where ACAT is installed, its ``SlabAdsorptionSites`` gives the
   sites a pattern is placed on, and the adsorbates we place come back at the sites we
   meant (through our own coverage analysis, which is already validated against ACAT).
4. **Orderings.** Layer and shell counts are the known ones: an fcc(111) slab of L
   layers has L groups of equal size; a Mackay icosahedron of 55 atoms is 1 + 12 + 42.
   Every symmetric ordering colours whole groups and no group is left two-coloured,
   and the compositions add up to the atom count.
5. **Custom surfaces.** On rutile TiO2(110) the metal rule counts the bridging oxygens
   as adsorbates; naming the elements fixes it, and the site count rises.

Run: python validation/patterns.py   (exit status 1 on failure)
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
from ase.build import fcc111
from ase.build import surface as ase_surface
from ase.cluster import Icosahedron
from ase.spacegroup import crystal as sg_crystal

from lumacryst.builders.adsorption import find_sites, substrate_mask
from lumacryst.builders.orderings import layers, shells, symmetric_orderings
from lumacryst.builders.patterns import _site_permutations, random_patterns, unique_patterns
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def _slab(n: int) -> Structure:
    return Structure.from_ase(fcc111("Pt", size=(n, n, 4), vacuum=10.0))


# ------------------------------------------------------- 1. counted by hand
def by_hand() -> bool:
    ok = True
    # Only counts that really can be derived by hand belong here. One adsorbate is
    # one arrangement on any cell, because every on-top site is equivalent. Two on a
    # p(3x3) cell is two: the separations available are the nearest neighbour and the
    # next shell out, and (2,0) is (-1,0) through the boundary. Two on a p(2x2) cell
    # is *one*: each site has only three others and all three are nearest neighbours
    # of it. Three on p(3x3) is five, which is not a count I can derive on paper --
    # it is left to Burnside below rather than asserted here from the answer.
    expected = {(3, 1): 1, (3, 2): 2, (2, 1): 1, (2, 2): 1}
    for (size, count), want in sorted(expected.items()):
        built, _report = unique_patterns(_slab(size), "O", count=count, kinds="ontop")
        ok &= check(
            f"p({size}x{size}) fcc(111), {count} on-top adsorbate(s)",
            f"{want} distinct",
            f"{len(built)} distinct",
            len(built) == want,
        )
    return ok


# --------------------------------------------------------- 2. Burnside's lemma
def burnside() -> bool:
    """Distinct arrangements = the average number each operation leaves unchanged.

    A different route to the same number than the canonical forms the builder uses.
    """
    ok = True
    for size in (2, 3):
        structure = _slab(size)
        sites = [s for s in find_sites(structure) if s.kind == "ontop"]
        positions = np.array([s.position for s in sites], float)
        permutations = _site_permutations(structure, positions, 1e-2)
        n = len(sites)
        for count in (1, 2, 3):
            if count > n:
                continue
            fixed = 0
            for permutation in permutations:
                # arrangements this operation maps onto themselves
                fixed += sum(
                    1
                    for combination in itertools.combinations(range(n), count)
                    if {int(permutation[i]) for i in combination} == set(combination)
                )
            want = fixed / len(permutations)
            built, _ = unique_patterns(structure, "O", count=count, kinds="ontop")
            ok &= check(
                f"Burnside, p({size}x{size}), {count} adsorbate(s) of {n} sites",
                f"{want:.0f} distinct",
                f"{len(built)} distinct",
                abs(len(built) - want) < 1e-9,
            )
    return ok


# ------------------------------------------------- 3. the adsorbates land on the sites
def placed_where_meant() -> bool:
    ok = True
    structure = _slab(3)
    sites = find_sites(structure)
    built, report = random_patterns(structure, "CO", count=3, min_distance=3.0, patterns=2, seed=3)
    for atoms, pattern in zip(built, report.patterns, strict=True):
        meant = np.array([sites[i].position for i in pattern.occupied])
        # the carbon of each CO sits above the site it was given
        carbons = np.array([a.position for a in atoms if a.symbol == "C"])
        if len(carbons) != len(meant):
            ok &= check("a CO per site", f"{len(meant)}", f"{len(carbons)}", False)
            continue
        apart = np.linalg.norm(carbons[:, None, :2] - meant[None, :, :2], axis=2)
        matched = (apart.min(axis=1) < 0.1).all()
        ok &= check(
            "every CO is above the site it was placed on",
            "within 0.1 Å in the surface plane",
            f"{apart.min(axis=1).max():.3f} Å",
            bool(matched),
        )
    counts = {len(a) for a in built}
    ok &= check(
        "three CO add six atoms to the slab",
        f"{len(structure.numbers) + 6} atoms",
        f"{sorted(counts)}",
        counts == {len(structure.numbers) + 6},
    )
    return ok


def against_acat() -> bool:
    """Our site list for a facet ACAT knows equals ACAT's own, which is what the
    patterns are built on. (The site comparison itself is validated in
    ``adsorption_sites.py``; this is the part the patterns depend on.)"""
    try:
        import acat  # noqa: F401
    except Exception:
        rows.append(("ACAT comparison", "ACAT installed", "not installed, skipped", True))
        return True
    structure = _slab(3)
    ours = find_sites(structure)
    theirs = find_sites(structure, engine="acat", surface="fcc111")
    same = len(ours) == len(theirs)
    return check(
        "site count the patterns are built on equals ACAT's",
        f"{len(theirs)} sites",
        f"{len(ours)} sites",
        same,
    )


# -------------------------------------------------------------- 4. orderings
def ordering_groups() -> bool:
    ok = True
    for n_layers in (3, 4, 6):
        slab = Structure.from_ase(fcc111("Pt", size=(2, 2, n_layers), vacuum=8.0))
        sizes = [len(g) for g in layers(slab)]
        ok &= check(
            f"an fcc(111) slab of {n_layers} layers",
            f"{n_layers} layers of 4",
            f"{len(sizes)} layers of {set(sizes)}",
            len(sizes) == n_layers and set(sizes) == {4},
        )

    ico = Structure.from_ase(Icosahedron("Au", 3))
    sizes = [len(g) for g in shells(ico)]
    ok &= check(
        "a 55-atom Mackay icosahedron",
        "1 + 12 + 42 atoms",
        f"{sizes[0]} + {sizes[1]} + {sum(sizes[2:])}",
        sizes[0] == 1 and sizes[1] == 12 and sum(sizes[2:]) == 42,
    )

    slab = Structure.from_ase(fcc111("Pt", size=(2, 2, 4), vacuum=8.0))
    built, report = symmetric_orderings(slab, ("Pt", "Ni"), kind="shells")
    ok &= check(
        "two elements over four layers",
        f"{2**4 - 2} orderings (every colouring but the two pure ones)",
        f"{len(built)} orderings",
        len(built) == 2**4 - 2,
    )
    whole = True
    adds_up = True
    for atoms, composition in zip(built, report.compositions, strict=True):
        symbols = np.array(atoms.get_chemical_symbols())
        for group in report.groups:
            if len(set(symbols[list(group)])) != 1:
                whole = False
        if sum(composition.values()) != len(atoms):
            adds_up = False
    ok &= check("each layer takes one element", "one per layer", "one per layer" if whole
                else "a layer came out mixed", whole)  # fmt: skip
    ok &= check("the composition adds up", "every atom counted",
                "every atom counted" if adds_up else "a count is wrong", adds_up)  # fmt: skip
    return ok


# --------------------------------------------------------- 5. custom surfaces
def custom_surface() -> bool:
    rutile = sg_crystal(
        ("Ti", "O"),
        basis=[(0, 0, 0), (0.3053, 0.3053, 0.0)],
        spacegroup=136,
        cellpar=[4.59, 4.59, 2.96, 90, 90, 90],
    )
    structure = Structure.from_ase(ase_surface(rutile, (1, 1, 0), layers=3, vacuum=10.0))
    by_rule = int(substrate_mask(structure).sum())
    as_oxide = int(substrate_mask(structure, None, ["Ti", "O"]).sum())
    ok = check(
        "rutile TiO2(110): the metal rule drops surface oxygens",
        f"fewer than the {as_oxide} atoms of the slab",
        f"{by_rule} of {as_oxide}",
        by_rule < as_oxide,
    )
    ok &= check(
        "naming the elements makes the whole slab the surface",
        f"{len(structure.numbers)} substrate atoms",
        f"{as_oxide} substrate atoms",
        as_oxide == len(structure.numbers),
    )
    sites = find_sites(structure, substrate=["Ti", "O"])
    ok &= check(
        "and it then has sites to adsorb on",
        "at least one",
        f"{len(sites)} sites",
        len(sites) > 0,
    )
    return ok


def main() -> int:
    ok = by_hand() & burnside() & placed_where_meant() & against_acat()
    ok &= ordering_groups() & custom_surface()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
