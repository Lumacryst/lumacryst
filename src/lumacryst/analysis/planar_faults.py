"""Planar faults in fcc crystals: stacking faults and twin boundaries (N02, N08).

In an fcc crystal every {111} plane sits in a site A, B or C, stacked ABCABC. A
plane whose two neighbours sit in the *same* site (…ABA…) has hcp surroundings, so
after template matching a planar fault shows as hcp-like {111} layers, and the
number of adjacent hcp-like layers names the fault:

- coherent twin boundary: one hcp-like layer (…ABCA B ACBA…);
- intrinsic stacking fault: two adjacent hcp-like layers (one plane missing, …ABCA BC ABC…
  read as …ABCACABC…);
- extrinsic stacking fault: two hcp-like layers with one fcc layer between (one plane
  inserted, …ABCACBCABC…);
- multi-layer fault: three or more adjacent hcp-like layers (a thin hcp lamella, or
  faults on neighbouring planes).

Each hcp-like atom is placed in its layer from its own twelve neighbours: in hcp
six of them lie in the atom's basal plane and come in opposite pairs, the other six
(three above, three below) do not. The pairs give the plane and its normal; whether
the atoms above and below are themselves hcp-like gives the number of adjacent
layers. An atom whose neighbours do not show this pattern, or that has fewer than
two hcp-like neighbours in its own plane, is an isolated hcp atom (at a dislocation
core, say) and is not counted as a fault.

Written from the stacking rules above and the categories of OVITO's *Identify fcc
planar faults* modifier as its documentation describes them (non-hcp, isolated hcp,
intrinsic stacking fault, coherent twin boundary, multi-layer stacking fault); the
extrinsic stacking fault, which OVITO reports as two twin boundaries, is named here.
Areas follow the same convention: an intrinsic or extrinsic fault has two hcp-like
atoms per basal site, a twin boundary one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

OTHER = "other"
FCC = "fcc"
HCP = "hcp"
ISF = "intrinsic stacking fault"
ESF = "extrinsic stacking fault"
TWIN = "twin boundary"
MULTI = "multi-layer fault"

#: Code order: the method's labels in structure_id.METHODS["fcc_faults"].
LABELS: tuple[str, ...] = (OTHER, FCC, HCP, ISF, ESF, TWIN, MULTI)
_CODE = {name: k for k, name in enumerate(LABELS)}
#: hcp-like atoms per basal site of each fault, for its area.
LAYERS = {ISF: 2, ESF: 2, TWIN: 1}


@dataclass
class FaultReport:
    codes: np.ndarray
    counts: dict[str, int]
    #: Area of each fault kind in Å², summed over the structure.
    areas: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def classify(atoms, structure: np.ndarray) -> FaultReport:
    """Name the planar fault of every hcp-like atom.

    ``structure`` gives each atom's template-matching result as a name ("fcc",
    "hcp", "other", ...). Atoms that are neither fcc nor hcp stay "other".
    """
    names = np.asarray(structure, dtype=object)
    n = len(atoms)
    codes = np.zeros(n, dtype=int)
    codes[names == FCC] = _CODE[FCC]
    is_hcp = names == HCP
    hcp = np.flatnonzero(is_hcp)
    if not len(hcp):
        return _finish(
            codes, dict.fromkeys(LAYERS, 0.0), ["no hcp-like atoms: there is no planar fault"]
        )

    neighbours, vectors, spacing = _neighbours(atoms, is_fcc_or_hcp=(names == FCC) | is_hcp)
    codes[hcp] = _CODE[HCP]

    normal = np.zeros((n, 3))
    above = np.zeros(n, dtype=bool)  # hcp-like atoms on that side of the atom's plane
    below = np.zeros(n, dtype=bool)
    layer_ok = np.zeros(n, dtype=bool)
    sides: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    basal = np.zeros(n)
    tol = 0.25 * spacing
    for i in hcp:
        nb, vec = neighbours[i], vectors[i]
        if len(nb) != 12:
            continue
        # the six neighbours of the basal plane are those whose opposite is also one
        gap = np.linalg.norm(vec[:, None, :] + vec[None, :, :], axis=2)
        paired = (gap < tol).any(axis=1)
        if paired.sum() != 6:
            continue
        flat = vec[paired]
        # the plane's normal: the direction the six basal vectors have least of
        _, _, vt = np.linalg.svd(flat - flat.mean(axis=0))
        nrm = vt[-1] / np.linalg.norm(vt[-1])
        out = ~paired
        height = vec[out] @ nrm
        up, down = nb[out][height > 0], nb[out][height < 0]
        if len(up) != 3 or len(down) != 3:
            continue
        normal[i] = nrm
        sides[i] = (up, down)
        above[i] = is_hcp[up].sum() >= 2
        below[i] = is_hcp[down].sum() >= 2
        layer_ok[i] = is_hcp[nb[paired]].sum() >= 2
        basal[i] = (np.sqrt(3.0) / 2.0) * float(np.mean(np.linalg.norm(flat, axis=1))) ** 2

    both = above & below
    for i in sides:
        if not layer_ok[i]:
            continue
        if both[i]:
            codes[i] = _CODE[MULTI]
        elif above[i] or below[i]:
            # the partner layer: if it has hcp on its far side too, this is the outer
            # layer of three or more, not one half of an intrinsic fault
            up, down = sides[i]
            partners = up if above[i] else down
            codes[i] = _CODE[MULTI] if both[partners].sum() >= 2 else _CODE[ISF]
        else:
            codes[i] = _CODE[TWIN]

    # An extrinsic fault is two single hcp-like layers with one fcc layer between:
    # look one layer beyond each fcc neighbour above and below.
    twin = np.flatnonzero(codes == _CODE[TWIN])
    twin_set = set(twin.tolist())
    for i in twin:
        up, down = sides[i]
        for side, sign in ((up, 1.0), (down, -1.0)):
            beyond: list[int] = []
            for j in side:
                if names[j] != FCC:
                    continue
                far = vectors[j] @ (sign * normal[i]) > 0.5 * spacing * np.sqrt(2.0 / 3.0)
                beyond.extend(neighbours[j][far].tolist())
            if beyond and sum(k in twin_set for k in beyond) >= len(beyond) / 2:
                codes[i] = _CODE[ESF]
                break

    areas = {kind: float(basal[codes == _CODE[kind]].sum()) / LAYERS[kind] for kind in LAYERS}
    notes = []
    isolated = int((codes == _CODE[HCP]).sum())
    if isolated:
        notes.append(f"{isolated} hcp-like atom(s) form no planar fault (dislocation cores, "
                     "boundaries or surfaces)")  # fmt: skip
    if (codes == _CODE[MULTI]).any():
        notes.append(
            "a multi-layer fault is three or more adjacent hcp-like layers: a thin hcp "
            "lamella, or faults on neighbouring planes that cannot be told apart"
        )
    return _finish(codes, areas, notes)


def _finish(codes, areas, notes) -> FaultReport:
    counts = {name: int((codes == k).sum()) for k, name in enumerate(LABELS)}
    return FaultReport(codes=codes, counts=counts, areas=areas, notes=notes)


def _neighbours(atoms, is_fcc_or_hcp):
    """The twelve nearest neighbours of every close-packed atom, as indices and
    vectors (minimum image through the periodic cell), and the nearest-neighbour
    distance."""
    from lumacryst.core.neighbors import neighbor_list

    n = len(atoms)
    volume = abs(atoms.cell.volume) if atoms.cell.rank == 3 and atoms.pbc.all() else 0.0
    if volume:
        spacing = (4.0 * volume / n) ** (1.0 / 3.0) / np.sqrt(2.0)  # fcc: d = a/√2
    else:
        i, _j, d = neighbor_list("ijd", atoms, 3.5)
        spacing = float(np.median(np.bincount(i, d, n) / np.maximum(np.bincount(i, None, n), 1)))
    # between the first shell (d) and the second (√2 d) of fcc and hcp
    i, j, D = neighbor_list("ijD", atoms, 1.2 * spacing)
    order = np.argsort(i, kind="stable")
    i, j, D = i[order], j[order], D[order]
    starts = np.searchsorted(i, np.arange(n + 1))
    neighbours, vectors = [], []
    for a in range(n):
        lo, hi = starts[a], starts[a + 1]
        nb, vec = j[lo:hi], D[lo:hi]
        if is_fcc_or_hcp[a] and len(nb) > 12:
            keep = np.argsort(np.einsum("ij,ij->i", vec, vec))[:12]
            nb, vec = nb[keep], vec[keep]
        neighbours.append(nb)
        vectors.append(vec)
    if not is_fcc_or_hcp.any():
        return neighbours, vectors, spacing
    first = [np.linalg.norm(vectors[a], axis=1).mean() for a in np.flatnonzero(is_fcc_or_hcp)[:2000]
             if len(vectors[a])]  # fmt: skip
    return neighbours, vectors, float(np.median(first)) if first else spacing
