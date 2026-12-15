"""Set a distance, an angle or a dihedral to a typed value (R29).

The geometry itself is ASE's (``set_distance``, ``set_angle``, ``set_dihedral``).
What is added here is the choice of what moves with the last atom (the atom alone,
or everything bonded to it on its side of the bond that is being changed) and the
handling of periodic cells, where the atoms picked may lie across a boundary.
"""

from __future__ import annotations

import numpy as np

KINDS = {2: "distance", 3: "angle", 4: "dihedral"}
UNITS = {"distance": "Å", "angle": "°", "dihedral": "°"}
MOVES = ("atom", "fragment")


class GeometryError(ValueError):
    """The value cannot be set as asked."""


def _chain(atoms, indices) -> tuple[int, ...]:
    chain = tuple(int(i) for i in indices)
    if len(chain) not in KINDS:
        raise GeometryError("pick two atoms for a distance, three for an angle, four for "
                            "a dihedral")  # fmt: skip
    if len(set(chain)) != len(chain):
        raise GeometryError("the atoms picked must all be different")
    if min(chain) < 0 or max(chain) >= len(atoms):
        raise GeometryError("an atom picked is not in the structure")
    return chain


def measure(atoms, indices) -> tuple[str, float]:
    """(kind, value) of the distance (Å), angle or dihedral (°) of the picked atoms,
    by the nearest periodic images."""
    chain = _chain(atoms, indices)
    kind = KINDS[len(chain)]
    if kind == "distance":
        return kind, float(atoms.get_distance(*chain, mic=True))
    if kind == "angle":
        return kind, float(atoms.get_angle(*chain, mic=True))
    return kind, float(atoms.get_dihedral(*chain, mic=True))


def moving_group(n_atoms: int, pairs, chain, move: str = "fragment") -> np.ndarray:
    """The atoms that move: the last one picked, or with ``"fragment"`` everything
    still bonded to it once the bond being changed is cut (for a dihedral, the bond
    between the two middle atoms)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if move not in MOVES:
        raise GeometryError(f"move must be one of {MOVES}")
    chain = tuple(int(i) for i in chain)
    last = chain[-1]
    if move == "atom":
        return np.array([last], int)
    cut = (chain[1], chain[2]) if len(chain) == 4 else (chain[-2], chain[-1])
    pairs = np.asarray(pairs if pairs is not None else [], int).reshape(-1, 2)
    keep = ~(((pairs[:, 0] == cut[0]) & (pairs[:, 1] == cut[1]))
             | ((pairs[:, 0] == cut[1]) & (pairs[:, 1] == cut[0])))  # fmt: skip
    kept = pairs[keep]
    graph = coo_matrix((np.ones(len(kept)), (kept[:, 0], kept[:, 1])), shape=(n_atoms, n_atoms))
    _count, label = connected_components(graph, directed=False)
    start = chain[2] if len(chain) == 4 else last
    group = np.flatnonzero(label == label[start])
    fixed = set(chain[:2]) if len(chain) == 4 else set(chain[:-1])
    held = sorted(fixed & set(group.tolist()))
    if held:
        raise GeometryError(
            "the atoms are joined in a ring, or through the cell: nothing can move "
            "without the others moving too. Move the last atom alone instead."
        )
    return group


def set_geometry(atoms, indices, value: float, move: str = "fragment", pairs=None):
    """A copy of ``atoms`` with the distance, angle or dihedral of the picked atoms
    set to ``value``. The first atoms picked stay; the last one moves, alone or with
    its fragment (see :func:`moving_group`; ``pairs`` are the bonds, (M, 2))."""
    from ase.geometry import find_mic

    chain = _chain(atoms, indices)
    kind = KINDS[len(chain)]
    value = float(value)
    if kind == "distance" and value <= 0:
        raise GeometryError("a distance must be positive")
    if kind == "angle" and not 0.0 < value <= 180.0:
        raise GeometryError("an angle lies between 0° and 180°")
    group = moving_group(len(atoms), pairs, chain, move)
    out = atoms.copy()
    if out.pbc.any():
        # bring the picked atoms and what moves to the images nearest the atom that
        # stays, so that ASE's setters, which do not look across the cell, see them
        # as they are bonded
        anchor = chain[0]
        positions = out.get_positions()
        near = np.unique(np.concatenate([np.array(chain, int), group]))
        steps, _ = find_mic(positions[near] - positions[anchor], out.cell, out.pbc)
        positions[near] = positions[anchor] + steps
        out.set_positions(positions)
    if kind == "distance":
        out.set_distance(chain[0], chain[1], value, fix=0, indices=group.tolist())
    elif kind == "angle":
        out.set_angle(*chain, value, indices=group.tolist())
    else:
        out.set_dihedral(*chain, value, indices=group.tolist())
    return out
