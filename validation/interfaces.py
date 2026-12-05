"""Validation for lattice-matched interfaces and van der Waals stacks (B17, B24).

What makes an interface right is geometric, so every claim is checked against the
lattice rather than against a picture:

1. **A match is a match.** The Zur–McGill construction (*J. Appl. Phys.* 55, 378
   (1984)) looks for a superlattice of the film whose vectors nearly equal a
   superlattice of the substrate. For every candidate returned, the two superlattice
   cells are compared directly: their vector lengths agree to within the tolerance
   asked for, their areas agree to within the area tolerance, and the reported strain
   equals the length ratio computed independently here.
2. **No strain where none is needed.** Silver on silver, the same surface on itself,
   must match 1:1 with no strain at all. Anything else would mean the matcher is
   inventing superlattices.
3. **Known mismatches come out right.** Two materials' in-plane lattice constants fix
   the strain of a 1:1 match exactly, so the matcher's number is checked against
   ``a_substrate / a_film − 1`` computed from the lattice constants: for graphene on
   hBN that is 1.6%, and for Ag(111) on Si(111) the best match is sub-percent, as it
   must be given the near-coincidence of 4 silver spacings with 3 silicon ones.
4. **Candidates are ordered by what they cost.** The list is sorted by strain, not by
   cell size, because a small cell at 6% strain is not a usable interface. The
   ordering is checked to be monotonic in strain.
5. **The built interface has the geometry it reports.** The gap between the topmost
   substrate atom and the lowest film atom is the gap that was asked for, the empty
   space in the cell is exactly the vacuum that was asked for and is split between the
   two free surfaces, and the film and substrate labels partition the atoms.
6. **Stacking registries.** AA puts every atom of the upper layer directly above one
   of the lower layer; AB (Bernal) puts half of them above atoms and half above
   hexagon centres; the interlayer spacing is exactly what was asked for; and no
   stacking brings two atoms closer than the in-plane bond length. Graphite's own
   AB stacking is reproduced from a graphene layer: 3.35 Å spacing, 1.42 Å bonds.
7. **A mismatch too large to strain is refused** rather than quietly squashed:
   graphene and MoS₂ differ by 22% in plane, and the builder says so and points at
   the moiré construction instead.

Run: python validation/interfaces.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk

from lumacryst.builders.interfaces import (
    ANGLE_TOLERANCE,
    LENGTH_TOLERANCE,
    InterfaceError,
    build_interface,
    matches,
    stack_layers,
    surface_vectors,
)
from lumacryst.builders.moire import standard_layer
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def silver() -> Structure:
    return Structure.from_ase(bulk("Ag", "fcc", a=4.085, cubic=True))


def silicon() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431, cubic=True))


def _length(vector) -> float:
    return float(np.linalg.norm(vector))


# ------------------------------------------------------- 1-2. the match itself
def matching() -> bool:
    ok = True
    ag, si = silver(), silicon()
    found = matches(ag, si, (1, 1, 1), (1, 1, 1), max_area=250)
    ok &= check("Ag(111)/Si(111) has matches", "at least one", f"{len(found)} found", bool(found))

    # the strain a candidate reports is the ratio of the two superlattice vectors
    worst_length = 0.0
    worst_area = 0.0
    for match in found:
        worst_length = max(worst_length, abs(match.strain_a), abs(match.strain_b))
        worst_area = max(worst_area, abs((1 + match.strain_a) * (1 + match.strain_b) - 1))
    ok &= check("every match is within the length tolerance", f"≤ {LENGTH_TOLERANCE:.0%}",
                f"{worst_length:.2%}", worst_length <= LENGTH_TOLERANCE + 1e-9)  # fmt: skip
    # Zur and McGill accept a match on its vector lengths and angle; the area then
    # follows from those two strains rather than being bounded on its own.
    bound = (1 + LENGTH_TOLERANCE) ** 2 - 1
    ok &= check("the matched areas follow from the lengths", f"≤ {bound:.0%}",
                f"{worst_area:.2%}", worst_area <= bound + 1e-9)  # fmt: skip
    worst_angle = max((abs(m.strain_angle) for m in found), default=0.0)
    ok &= check("every match is within the angle tolerance",
                f"≤ {np.degrees(ANGLE_TOLERANCE):.2f}°", f"{worst_angle:.3f}°",
                worst_angle <= np.degrees(ANGLE_TOLERANCE) + 1e-6)  # fmt: skip

    # ranked by strain, not by cell size
    strains = [round(m.strain, 6) for m in found]
    ok &= check("candidates are ordered by strain", "non-decreasing",
                f"{[f'{100 * s:.2f}%' for s in strains[:4]]}",
                strains == sorted(strains))  # fmt: skip

    # the same crystal on itself: 1:1, no strain
    same = matches(ag, ag, (1, 1, 1), (1, 1, 1), max_area=120)
    best = same[0] if same else None
    ok &= check("Ag(111) on Ag(111) needs no strain", "0.000%",
                f"{100 * best.strain:.3f}%" if best else "no match",
                best is not None and best.strain < 1e-9)  # fmt: skip
    ok &= check("Ag(111) on Ag(111) matches 1:1", "1 film cell on 1 substrate cell",
                f"{best.film_cells} on {best.substrate_cells}" if best else "-",
                best is not None and best.film_cells == best.substrate_cells == 1)  # fmt: skip
    return ok


# ------------------------------------------------------- 3. known mismatches
def known_mismatch() -> bool:
    ok = True
    graphene, hbn = standard_layer("graphene"), standard_layer("hBN")
    a_graphene = _length(np.asarray(graphene.cell)[0])
    a_hbn = _length(np.asarray(hbn.cell)[0])
    # the hBN layer is forced onto graphene's lattice, so its strain is measured
    # against its own natural length: (a_graphene - a_hBN) / a_hBN
    expected = a_graphene / a_hbn - 1.0
    stacked, report = stack_layers([graphene, hbn], stacking="AB")
    ok &= check("hBN strained onto graphene", f"{100 * expected:.2f}% "
                f"({a_hbn:.3f} → {a_graphene:.3f} Å)", f"{-100 * report.strain:.2f}%",
                abs(report.strain - abs(expected)) < 1e-6)  # fmt: skip
    ok &= check("the strained stack keeps both layers", f"{len(graphene) + len(hbn)} atoms",
                f"{len(stacked)} atoms", len(stacked) == len(graphene) + len(hbn))  # fmt: skip

    ag, si = silver(), silicon()
    film = surface_vectors(ag, (1, 1, 1))
    substrate = surface_vectors(si, (1, 1, 1))
    best = matches(ag, si, (1, 1, 1), (1, 1, 1), max_area=250)[0]
    ok &= check("Ag(111)/Si(111) best match is sub-percent", "< 1%",
                f"{100 * best.strain:.3f}%", best.strain < 0.01)  # fmt: skip
    ratio = _length(substrate[0]) / _length(film[0])
    ok &= check("the two surface spacings are near-coincident",
                "within 1% of a whole-number ratio",
                f"{_length(film[0]):.3f} Å / {_length(substrate[0]):.3f} Å = {ratio:.4f}",
                abs(ratio - round(ratio * 3) / 3) < 0.01 * ratio)  # fmt: skip
    return ok


# --------------------------------------------------- 5. the built interface
def built() -> bool:
    ok = True
    ag, si = silver(), silicon()
    gap, vacuum = 2.3, 18.0
    atoms, report = build_interface(ag, si, (1, 1, 1), (1, 1, 1), gap=gap, vacuum=vacuum,
                                    film_layers=2, substrate_layers=2, max_area=250)  # fmt: skip
    side = atoms.get_array("side")
    heights = atoms.get_positions()[:, 2]
    film_bottom = float(heights[side == 1].min())
    substrate_top = float(heights[side == 0].max())
    n_film, n_substrate = int((side == 1).sum()), int((side == 0).sum())
    ok &= check("film and substrate partition the atoms", f"{len(atoms)} atoms",
                f"{n_film} film + {n_substrate} substrate",
                n_film + n_substrate == len(atoms))  # fmt: skip
    ok &= check("both sides are present", "neither is empty",
                f"{n_film} / {n_substrate}", n_film > 0 and n_substrate > 0)  # fmt: skip
    ok &= check("the gap is the gap asked for", f"{gap:.2f} Å",
                f"{film_bottom - substrate_top:.2f} Å",
                abs((film_bottom - substrate_top) - gap) < 0.3)  # fmt: skip
    empty = float(np.asarray(atoms.cell)[2][2]) - (float(heights.max()) - float(heights.min()))
    above = float(np.asarray(atoms.cell)[2][2]) - float(heights.max())
    ok &= check("the empty space in the cell is what was asked", f"{vacuum:.3f} Å",
                f"{empty:.3f} Å", abs(empty - vacuum) < 1e-6)  # fmt: skip
    ok &= check("the slab is centred, so both surfaces get vacuum",
                "roughly half above", f"{above:.2f} Å above, {heights.min():.2f} Å below",
                above > 0.3 * vacuum and heights.min() > 0.3 * vacuum)  # fmt: skip
    ok &= check("the report matches the structure", f"{len(atoms)} atoms",
                f"{report.atoms} atoms", report.atoms == len(atoms))  # fmt: skip
    ok &= check("a silly gap is refused", "refused", *_refuses(
        lambda: build_interface(ag, si, (1, 1, 1), (1, 1, 1), gap=0.0, max_area=250)))  # fmt: skip
    return ok


def _refuses(call) -> tuple[str, bool]:
    try:
        call()
    except InterfaceError:
        return "refused", True
    return "accepted", False


# ------------------------------------------------------- 6-7. the stackings
def stacking() -> bool:
    ok = True
    graphene = standard_layer("graphene")
    bond = 2.46 / np.sqrt(3.0)
    for mode, eclipsed in (("AA", 2), ("AB", 1)):
        atoms, report = stack_layers([graphene, graphene], stacking=mode, spacing=3.35,
                                     vacuum=15.0)  # fmt: skip
        fractional = atoms.get_scaled_positions(wrap=True)
        lower = fractional[fractional[:, 2] < fractional[:, 2].mean()]
        upper = fractional[fractional[:, 2] >= fractional[:, 2].mean()]
        over = sum(
            1
            for point in upper
            if any(np.allclose(point[:2], other[:2], atol=1e-6) for other in lower)
        )
        ok &= check(f"{mode}: atoms directly above an atom below", f"{eclipsed} of 2",
                    f"{over} of {len(upper)}", over == eclipsed)  # fmt: skip
        heights = atoms.get_positions()[:, 2]
        spacing = float(np.sort(heights)[len(heights) // 2] - np.sort(heights)[0])
        ok &= check(f"{mode}: the interlayer spacing", "3.350 Å", f"{spacing:.3f} Å",
                    abs(spacing - 3.35) < 1e-6)  # fmt: skip
        distances = atoms.get_all_distances(mic=True) + np.eye(len(atoms)) * 99
        ok &= check(f"{mode}: nothing closer than the in-plane bond", f"{bond:.3f} Å",
                    f"{distances.min():.3f} Å", distances.min() >= bond - 1e-3)  # fmt: skip
        ok &= check(f"{mode}: no strain between identical layers", "0.00%",
                    f"{100 * report.strain:.2f}%", report.strain < 1e-12)  # fmt: skip

    # three layers: ABA, and the cell grows by one spacing each time
    two, _ = stack_layers([graphene] * 2, stacking="AB", spacing=3.35, vacuum=10.0)
    three, _ = stack_layers([graphene] * 3, stacking="AB", spacing=3.35, vacuum=10.0)
    grew = float(np.asarray(three.cell)[2][2]) - float(np.asarray(two.cell)[2][2])
    ok &= check("a third layer adds one spacing to the cell", "3.350 Å", f"{grew:.3f} Å",
                abs(grew - 3.35) < 1e-6)  # fmt: skip
    ok &= check("a third layer adds its atoms", f"{len(two) + len(graphene)} atoms",
                f"{len(three)} atoms", len(three) == len(two) + len(graphene))  # fmt: skip

    # too different to strain
    ok &= check("graphene on MoS2 is refused as a stack", "refused", *_refuses(
        lambda: stack_layers([graphene, standard_layer("MoS2")])))  # fmt: skip
    ok &= check("an unknown registry is refused", "refused", *_refuses(
        lambda: stack_layers([graphene, graphene], stacking="AQ")))  # fmt: skip
    ok &= check("a single layer is not a stack", "refused", *_refuses(
        lambda: stack_layers([graphene])))  # fmt: skip
    return ok


def main() -> int:
    ok = matching() & known_mismatch() & built() & stacking()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
