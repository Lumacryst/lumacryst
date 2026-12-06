"""Validation for special quasirandom structures and ordering enumeration (B09, B10).

Both wrap icet, so what is checked is not icet's arithmetic but that the wrapper asks
for the right thing and reports truthfully what came back. Each check has a reference
that does not come from icet:

1. **Distinctness, against pymatgen.** Every pair of enumerated structures is compared
   with pymatgen's ``StructureMatcher``, which knows nothing of icet's algorithm. No
   two may match. This is the whole content of the word "distinct".
2. **Completeness, by brute force.** For one fixed supercell small enough to write out
   in full, every decoration is generated here (2^N of them), grouped with
   ``StructureMatcher``, and each group looked for in what the enumeration returns.
   The comparison is against every size *up to* that cell's, because a decoration
   whose own primitive cell is smaller is a derivative structure of that smaller size
   and the enumeration counts it there -- which is right, and was what made the first
   version of this check fail.
3. **Sizes and compositions.** Every structure has exactly n times the primitive cell's
   atoms, and the concentration restriction, when given, is obeyed.
4. **The SQS is actually quasirandom.** The defining property, checked rather than
   assumed: the cluster vector of the SQS is closer to the random one than that of
   randomly drawn decorations of the same cell at the same composition. Drawing a few
   hundred and comparing is independent of how icet found its answer. The comparison
   is on the *mean* distance over orbits: writing it first against the maximum ranked
   a structure that matches 13 of its 14 orbits exactly *below* a random decoration,
   because the maximum is set by the single orbit the cell cannot satisfy. The report
   leads with the matched count for the same reason.
5. **An SQS honours the composition** when the cell can hold it, and says so when it
   cannot.

Published counts of derivative superstructures (Hart & Forcade 2008) are deliberately
*not* asserted here: their table counts structures up to exchange of the two species
and ours does not, and a reference that has to be reinterpreted before it agrees is
not a reference. The checks above need no such interpretation.

Run: python validation/alloys.py   (exit status 1 on failure)
"""

from __future__ import annotations

import itertools
import sys

import numpy as np
from ase.build import bulk

from lumacryst.builders.alloys import AlloyError, orderings, sqs
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def _matcher():
    from pymatgen.analysis.structure_matcher import StructureMatcher

    return StructureMatcher(primitive_cell=True, attempt_supercell=True)


def _as_pmg(atoms):
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_structure(atoms)


# --------------------------------------------------- 1. no two are the same structure
def all_distinct() -> bool:
    ok = True
    matcher = _matcher()
    for lattice, a in (("fcc", 4.08), ("bcc", 3.2)):
        primitive = Structure.from_ase(bulk("Au", lattice, a=a))
        found, _report = orderings(primitive, ("Au", "Pd"), sizes=(2, 3))
        structures = [_as_pmg(atoms) for atoms in found]
        clashes = 0
        for i in range(len(structures)):
            for j in range(i + 1, len(structures)):
                if matcher.fit(structures[i], structures[j]):
                    clashes += 1
        ok &= check(
            f"{lattice}: every enumerated ordering differs (pymatgen)",
            "0 matching pairs",
            f"{clashes} matching pairs of {len(structures)}",
            clashes == 0,
        )
    return ok


# ------------------------------------------------- 2. complete, against brute force
def complete_for_one_cell() -> bool:
    """Every decoration of one fixed supercell, grouped by pymatgen, counted here."""
    ok = True
    primitive = bulk("Au", "fcc", a=4.08)
    for repeat, size in (((2, 1, 1), 2), ((2, 2, 1), 4)):
        supercell = primitive.repeat(repeat)
        n = len(supercell)
        matcher = _matcher()
        groups: list = []
        for bits in itertools.product(("Au", "Pd"), repeat=n):
            if len(set(bits)) < 2:
                continue  # pure: belongs to the one-atom cell, which icet counts there
            atoms = supercell.copy()
            atoms.set_chemical_symbols(list(bits))
            structure = _as_pmg(atoms)
            if not any(matcher.fit(structure, seen) for seen in groups):
                groups.append(structure)
        by_hand = len(groups)

        # Every size up to this one, because a decoration of this cell whose own
        # primitive cell is smaller is a derivative structure of *that* size: the
        # enumeration counts it once, where it belongs, not again here.
        found, _ = orderings(
            Structure.from_ase(primitive), ("Au", "Pd"), sizes=tuple(range(1, size + 1))
        )
        mixed = [a for a in found if len(set(a.get_chemical_symbols())) > 1]
        # the enumeration covers every supercell *shape* of that size, so it can only
        # find more than this one shape, never fewer
        ok &= check(
            f"a {repeat} supercell: every decoration is accounted for",
            f"at least the {by_hand} distinct by brute force",
            f"{len(mixed)} from the enumeration up to size {size}",
            len(mixed) >= by_hand,
        )
        # and each brute-force structure really does appear in the enumeration
        enumerated = [_as_pmg(a) for a in mixed]
        missing = sum(1 for g in groups if not any(matcher.fit(g, e) for e in enumerated))
        ok &= check(
            f"a {repeat} supercell: none is missing from the enumeration",
            "0 missing",
            f"{missing} missing",
            missing == 0,
        )
    return ok


# ------------------------------------------------------- 3. sizes and compositions
def sizes_and_compositions() -> bool:
    ok = True
    primitive = Structure.from_ase(bulk("Au", "fcc", a=4.08))
    for size in (2, 3, 4):
        found, _ = orderings(primitive, ("Au", "Pd"), sizes=(size,))
        counts = {len(a) for a in found}
        ok &= check(
            f"every ordering of size {size} has {size} atoms",
            f"{{{size}}}",
            f"{counts}",
            counts == {size},
        )
    found, report = orderings(
        primitive, ("Au", "Pd"), sizes=(4,), concentration_restrictions={"Au": (0.4, 0.6)}
    )
    fractions = [a.get_chemical_symbols().count("Au") / len(a) for a in found]
    inside = all(0.4 - 1e-9 <= f <= 0.6 + 1e-9 for f in fractions)
    ok &= check(
        "a concentration restriction is obeyed",
        "every cell 40-60 % Au",
        f"{sorted(set(round(f, 3) for f in fractions))}",
        inside and bool(found),
    )
    ok &= check(
        "and the report says how many were found",
        f"{len(found)}",
        f"{report.found}",
        report.found == len(found),
    )
    return ok


# ------------------------------------------- 4. the SQS is closer to random than chance
def sqs_is_quasirandom() -> bool:
    from icet import ClusterSpace

    primitive = bulk("Au", "fcc", a=4.08)
    cutoffs = [7.0, 5.0]
    structure = Structure.from_ase(primitive)
    atoms, report = sqs(
        structure, ("Au", "Pd"), {"Au": 0.5, "Pd": 0.5}, max_size=16, steps=4000, seed=0
    )
    space = ClusterSpace(primitive, cutoffs, [["Au", "Pd"]] * len(primitive))

    def distance(candidate) -> float:
        """Mean distance from the random cluster vector, over the orbits.

        The *mean*, not the maximum. A good SQS in a small cell matches nearly every
        orbit exactly and misses one the cell cannot satisfy, so the maximum is set
        by that one orbit and ranks an excellent SQS below a random decoration --
        measured here: on this cell the SQS beats 92 % of draws on the mean and 3 %
        of them on the maximum, while matching 13 of 14 orbits to zero.
        """
        vector = np.asarray(space.get_cluster_vector(candidate), float)
        target = np.zeros_like(vector)
        target[0] = 1.0
        return float(np.abs(vector - target).mean())

    ours = distance(atoms)
    rng = np.random.default_rng(0)
    symbols = atoms.get_chemical_symbols()
    draws = []
    for _ in range(200):
        shuffled = atoms.copy()
        order = rng.permutation(len(symbols))
        shuffled.set_chemical_symbols([symbols[i] for i in order])
        draws.append(distance(shuffled))
    better_than = float(np.mean([d > ours for d in draws]))

    ok = check(
        "the SQS beats a random decoration of the same cell",
        "better than 90 % of 200 draws",
        f"better than {100 * better_than:.0f} %",
        better_than >= 0.90,
    )
    ok &= check(
        "and nearly every orbit is random exactly",
        f"at least {len(report.deviations) - 2} of {len(report.deviations)}",
        f"{report.matched} of {len(report.deviations)}",
        report.matched >= len(report.deviations) - 2,
    )
    ok &= check(
        "and it is closer to random than their average",
        f"mean of the draws {np.mean(draws):.4f}",
        f"the SQS {ours:.4f}",
        ours < float(np.mean(draws)),
    )
    ok &= check(
        "the report's mean distance is the number used here",
        f"{ours:.4f}",
        f"{report.mean:.4f}",
        abs(report.mean - ours) < 1e-9,
    )
    return ok


# ------------------------------------------------------- 5. compositions and refusals
def sqs_compositions() -> bool:
    primitive = Structure.from_ase(bulk("Au", "fcc", a=4.08))
    atoms, report = sqs(
        primitive, ("Au", "Pd"), {"Au": 0.75, "Pd": 0.25}, max_size=8, steps=800, seed=3
    )
    symbols = atoms.get_chemical_symbols()
    fraction = symbols.count("Au") / len(symbols)
    ok = check(
        "an SQS at 75:25 in a cell that can hold it",
        "0.750 Au",
        f"{fraction:.3f} Au over {len(atoms)} atoms",
        abs(fraction - 0.75) < 1e-9,
    )
    ok &= check(
        "the report's achieved concentration is the structure's",
        f"{fraction:.3f}",
        f"{report.achieved['Au']:.3f}",
        abs(report.achieved["Au"] - fraction) < 1e-9,
    )
    refused = ""
    try:
        sqs(primitive, ("Au",), {"Au": 1.0})
    except AlloyError as e:
        refused = str(e)
    ok &= check(
        "one element is not an alloy",
        "refused with the reason",
        refused[:40] or "not refused",
        "at least two elements" in refused,
    )
    return ok


def main() -> int:
    ok = all_distinct() & complete_for_one_cell() & sizes_and_compositions()
    ok &= sqs_is_quasirandom() & sqs_compositions()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
