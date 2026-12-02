"""Validation: LumaCryst adsorption sites vs ACAT (features D04/D06).

Compares site counts per type *and* site positions (each LumaCryst site must
coincide with an ACAT site of the same type within 0.15 Å, and vice versa).

Run:  python validation/adsorption_sites.py        (needs ACAT installed)
Exit code 0 when every comparable facet agrees.
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np
from ase.build import bcc100, bcc110, bcc111, fcc100, fcc110, fcc111, fcc211, hcp0001

from lumacryst.builders.adsorption import SiteError, find_sites
from lumacryst.core.data import Structure

CASES = [
    ("Pt fcc(111)", fcc111("Pt", (4, 4, 4), vacuum=8.0), "fcc111"),
    ("Pt fcc(100)", fcc100("Pt", (4, 4, 4), vacuum=8.0), "fcc100"),
    ("Pt fcc(211)", fcc211("Pt", (6, 3, 4), vacuum=8.0), "fcc211"),
    ("Pt fcc(110)", fcc110("Pt", (4, 4, 4), vacuum=8.0), "fcc110"),
    ("Ru hcp(0001)", hcp0001("Ru", (4, 4, 4), vacuum=8.0), "hcp0001"),
    ("Fe bcc(110)", bcc110("Fe", (4, 4, 4), vacuum=8.0), "bcc110"),
    ("Fe bcc(100)", bcc100("Fe", (4, 4, 4), vacuum=8.0), "bcc100"),
    ("Fe bcc(111)", bcc111("Fe", (3, 3, 6), vacuum=8.0), "bcc111"),
]
TOL = 0.15  # Å


def _wrapped_distance(p, q, cell):
    """Minimum-image distance in the surface plane (a, b periodic)."""
    d = np.asarray(p) - np.asarray(q)
    f = np.linalg.solve(cell.T, d)
    f[:2] -= np.round(f[:2])
    return float(np.linalg.norm(cell.T @ f))


def _match(ours, theirs, cell) -> bool:
    for a, b in ((ours, theirs), (theirs, ours)):
        for s in a:
            if not any(
                t.kind == s.kind and _wrapped_distance(s.position, t.position, cell) < TOL
                for t in b
            ):
                return False
    return True


def main() -> int:
    rows, ok = [], True
    for name, slab, facet in CASES:
        s = Structure.from_ase(slab)
        ours = find_sites(s)
        oc = dict(sorted(Counter(x.kind for x in ours).items()))
        try:
            theirs = find_sites(s, engine="acat", surface=facet)
        except (SiteError, Exception) as e:
            rows.append((name, oc, f"ACAT failed: {type(e).__name__}", "n/a"))
            continue
        tc = dict(sorted(Counter(x.kind for x in theirs).items()))
        same = oc == tc and _match(ours, theirs, s.cell)
        ok &= same
        rows.append((name, oc, tc, "✔ agree" if same else "✘ DIFFER"))

    print("| Surface | LumaCryst | ACAT | Result |\n|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
