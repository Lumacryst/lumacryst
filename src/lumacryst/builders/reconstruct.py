"""Surface reconstructions made from the slab that is open (D24).

Two that are a rule applied to the top layer, so they work on any slab:

* **Missing row.** Every other row of the top layer is removed, which doubles the
  period across the rows: the (1×2) of Au, Pt and Ir(110). What is left is ridges
  and troughs whose sides are close-packed (111) facets, which is why it forms.
* **Dimer rows.** The atoms of the top layer are paired and each pair drawn together
  to a bond length: the (2×1) of Si and Ge(100), where each surface atom has two
  dangling bonds and a dimer removes one from each.

Both need an even number of rows across the direction chosen: make the surface cell
twice as long first if it is not. Both give a starting geometry: the missing row is
exact as a cut, the dimers are symmetric and unrelaxed (real Si dimers buckle).
"""

from __future__ import annotations

import itertools

import numpy as np

KINDS = ("missing_row", "dimer_rows")


class ReconstructError(ValueError):
    pass


def top_layer(atoms, tolerance: float = 0.35, side: int = 1) -> np.ndarray:
    """Indices of the outermost layer on one face: within ``tolerance`` Å of the
    highest (or lowest) atom along the surface normal."""
    if len(atoms) == 0:
        raise ReconstructError("there are no atoms")
    normal = np.cross(atoms.cell[0], atoms.cell[1])
    if not np.linalg.norm(normal) > 0:
        raise ReconstructError("the structure has no surface cell")
    height = atoms.positions @ (normal / np.linalg.norm(normal)) * side
    return np.nonzero(height > height.max() - tolerance)[0]


def rows_of(atoms, indices, across: int) -> list[np.ndarray]:
    """The atoms grouped into rows by their fractional coordinate along in-plane axis
    ``across`` (0 or 1), in order."""
    if across not in (0, 1):
        raise ReconstructError("rows are counted across a or b")
    frac = atoms.get_scaled_positions()[indices, across] % 1.0
    order = np.argsort(frac)
    length = float(np.linalg.norm(atoms.cell[across]))
    rows, current = [], [order[0]]
    for a, b in itertools.pairwise(order):
        if (frac[b] - frac[a]) * length > 0.5:
            rows.append(np.asarray(indices)[current])
            current = []
        current.append(b)
    # the first and last groups are one row when they meet across the boundary
    if len(rows) and (frac[order[0]] + 1.0 - frac[order[-1]]) * length <= 0.5:
        rows[0] = np.concatenate([np.asarray(indices)[current], rows[0]])
    else:
        rows.append(np.asarray(indices)[current])
    return rows


def missing_row(atoms, across: int = 1, both_faces: bool = False, offset: int = 0):
    """``atoms`` without every other row of its top layer. Returns (atoms, removed)."""
    out = atoms.copy()
    removed = []
    for side in (1, -1) if both_faces else (1,):
        rows = rows_of(out, top_layer(out, side=side), across)
        if len(rows) % 2:
            raise ReconstructError(
                f"the top layer has {len(rows)} row(s) across {'ab'[across]}: a missing-row "
                "surface needs an even number. Make the cell twice as long that way first "
                "(Build → Supercell)."
            )
        gone = np.concatenate(rows[offset % 2 :: 2])
        removed.append(len(gone))
        del out[[int(k) for k in gone]]
    return out, sum(removed)


def dimer_rows(atoms, across: int = 0, bond: float | None = None, both_faces: bool = False):
    """``atoms`` with the rows of its top layer paired and drawn together to ``bond`` Å
    (twice the covalent radius by default; :func:`reconstruct` uses the structure's
    shortest bond). Returns (atoms, pairs made)."""
    from ase.data import covalent_radii
    from ase.geometry import find_mic

    out = atoms.copy()
    pairs = 0
    for side in (1, -1) if both_faces else (1,):
        rows = rows_of(out, top_layer(out, side=side), across)
        if len(rows) % 2:
            raise ReconstructError(
                f"the top layer has {len(rows)} row(s) across {'ab'[across]}: dimers need an "
                "even number. Make the cell twice as long that way first (Build → Supercell)."
            )
        for first, second in zip(rows[0::2], rows[1::2], strict=True):
            if len(first) != len(second):
                raise ReconstructError(
                    "the rows of the top layer do not hold the same "
                    "number of atoms, so they cannot be paired"
                )
            along = 1 - across
            order = [
                r[np.argsort(out.get_scaled_positions()[r, along] % 1.0)] for r in (first, second)
            ]
            for i, j in zip(*order, strict=True):
                gap, distance = find_mic(out.positions[j] - out.positions[i], out.cell, out.pbc)
                want = bond or 2 * float(covalent_radii[out.numbers[i]])
                if not 0 < want < distance:
                    raise ReconstructError(
                        f"the atoms to pair are {distance:.2f} Å apart: the dimer bond must "
                        "be shorter than that"
                    )
                move = 0.5 * (distance - want) * gap / distance
                out.positions[i] += move
                out.positions[j] -= move
                pairs += 1
    return out, pairs


def shortest_bond(atoms) -> float:
    from lumacryst.core.neighbors import neighbor_list

    d = neighbor_list("d", atoms, 6.0)
    if len(d) == 0:
        raise ReconstructError("no two atoms are within 6 Å of each other")
    return float(d.min())


def _closest(atoms) -> float:
    return shortest_bond(atoms)


def choose_direction(atoms, kind: str, bond: float | None = None) -> int:
    """Which in-plane axis to count rows across when the user leaves it to us.

    Missing row: the rows that are removed whole are the close-packed ones, so the
    atoms within a row are the nearest together. Dimers: the pairing that brings no
    atom closer to a third one than the dimer bond itself."""
    scores = {}
    for across in (0, 1):
        try:
            if kind == "missing_row":
                rows = rows_of(atoms, top_layer(atoms), across)
                if len(rows) % 2:
                    continue
                per_row = np.mean([len(r) for r in rows])
                scores[across] = -float(np.linalg.norm(atoms.cell[1 - across])) / per_row
            else:
                made, _n = dimer_rows(atoms, across, bond)
                scores[across] = _closest(made)
        except ReconstructError:
            continue
    if not scores:
        rows = [len(rows_of(atoms, top_layer(atoms), k)) for k in (0, 1)]
        raise ReconstructError(
            f"the top layer has {rows[0]} row(s) across a and {rows[1]} across b: this needs "
            "an even number one way. Make the surface cell twice as long first "
            "(Build → Supercell)."
        )
    return max(scores, key=scores.get)


def reconstruct(atoms, kind: str, across: int = -1, bond: float = 0.0, both_faces: bool = False):
    """``across`` −1 lets :func:`choose_direction` decide. Returns (atoms, count)."""
    if kind not in KINDS:
        raise ReconstructError(f"unknown reconstruction {kind!r}; choose from {KINDS}")
    if kind == "dimer_rows" and not bond:
        bond = shortest_bond(atoms)
    if across < 0:
        across = choose_direction(atoms, kind, bond or None)
    if kind == "missing_row":
        return missing_row(atoms, across, both_faces)
    return dimer_rows(atoms, across, bond or None, both_faces)
