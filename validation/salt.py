"""Validation of the molten-salt interface analysis (M13, M14, B38).

Each number is checked against something known without the code under test: the
stoichiometry of the salt, the atoms that were put in, an ion moved by hand, and
the textbook coordination of BeF4 (2-).

Run:  python validation/salt.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import fcc111

from lumacryst.analysis.salt import coordination_series, dissolved, formal_charges, species_profile
from lumacryst.builders.fill import SALT_MIXTURES, fill_mixture, mixture_counts

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def main() -> int:
    ok = True
    slab = fcc111("Ni", (5, 5, 4), vacuum=15.0)
    slab.pbc = True
    top = float(slab.get_scaled_positions()[:, 2].max())
    lo, hi = (0, 0, top + 0.06), (1, 1, 0.97)
    parts, density = SALT_MIXTURES["FLiBe (2 LiF : 1 BeF2)"]
    counts = mixture_counts(parts, slab.cell.array, lo, hi, density)
    out, reports = fill_mixture(slab, [*counts.items(), ("CrF2", 2)], lo, hi, 1.6, seed=1)
    salt = range(len(slab), len(out))

    ratio = f"{counts['LiF']} : {counts['BeF2']}"
    exact = counts["LiF"] == 2 * counts["BeF2"]
    ok &= check("FLiBe placed as 2 LiF : 1 BeF2", "ratio 2.000", ratio, exact)
    placed = all(r.placed == r.asked for r in reports)
    ok &= check(
        "every formula unit asked for was placed", "all", "all" if placed else "some", placed
    )
    report = formal_charges(out, salt)
    ok &= check("formal charges of the salt sum to zero", "+0 e", f"{report.total:+g} e",
                report.neutral)  # fmt: skip
    alloy_charge = report.charges[: len(slab)]
    uncharged = not alloy_charge.any()
    ok &= check("the alloy is left uncharged", "0 e", f"{alloy_charge.sum():g} e", uncharged)

    profile = species_profile([out], bin_width=0.4)
    slice_volume = out.get_volume() / len(profile.centres)
    n_f = profile.density["F"].sum() * slice_volume
    want_f = counts["LiF"] + 2 * counts["BeF2"] + 4
    ok &= check("profile integrates to the fluorine put in", str(want_f), f"{n_f:.3f}",
                abs(n_f - want_f) < 1e-6)  # fmt: skip
    edge = profile.interface("Ni")
    surface = float(slab.positions[:, 2].max())
    ok &= check("alloy surface read off the Ni profile", f"{surface:.2f} Å", f"{edge:.2f} Å",
                abs(edge - surface) <= 0.4)  # fmt: skip

    frames = [out.copy() for _ in range(5)]
    leaver = int(np.argmax(slab.positions[:, 2]))
    for k, frame in enumerate(frames):
        frame.positions[leaver, 2] += 4.0 * k  # 16 Å in all: through the top of the cell
        frame.wrap()
    result = dissolved(frames, range(len(slab)), margin=2.5)
    found = ", atom found" if result.atoms == [leaver] else ""
    ours = " ".join(map(str, result.counts)) + found
    good = list(result.counts) == [0, 1, 1, 1, 1] and result.atoms == [leaver]
    ok &= check("one atom moved out by hand, across the boundary", "0 1 1 1 1, atom found",
                ours, good)  # fmt: skip

    d = 1.55 / np.sqrt(3)
    corners = d * np.array([(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)])
    ion = Atoms("BeF4", positions=np.vstack([[0, 0, 0], corners]) + 6.0, cell=[12] * 3, pbc=True)
    series = coordination_series([ion], "Be", "F", cutoff=2.0)
    ok &= check("tetrahedral BeF4: F round Be within 2 Å", "4", f"{series.mean[0]:g}",
                series.mean[0] == 4)  # fmt: skip
    edge_ion = ion.copy()
    edge_ion.positions -= 6.0  # the ion straddles the corner of the cell
    series = coordination_series([edge_ion], "Be", "F", cutoff=2.0)
    ok &= check("the same ion across the periodic boundary", "4", f"{series.mean[0]:g}",
                series.mean[0] == 4)  # fmt: skip

    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<26}  {ours:<26}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
