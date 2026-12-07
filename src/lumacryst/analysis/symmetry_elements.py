"""Symmetry elements of a crystal, as geometry to draw (C04).

spglib gives the space group as operations x → Wx + w. Each operation has a
*geometric element* — the axis, plane or point it leaves in place — and an
*intrinsic translation* along it (the screw or glide part). Both follow from the
operation alone (International Tables for Crystallography, Vol. A, §1.2.2):

    w_g = (1/k) Σ_{j<k} W^j w          (k = the order of W)
    (I − W) x = w − w_g                 (x: a point on the element)

The kind comes from det W and tr W: rotations 2, 3, 4, 6 (det +1, trace −1, 0, 1,
2), and with det −1 the inversion (trace −3), mirror (1) and rotoinversions −3, −4,
−6 (0, −1, −2). A rotation with w_g ≠ 0 is a screw axis n_p, a mirror with w_g ≠ 0
a glide plane.

One operation describes every element related to it by a lattice translation, so
each is repeated through the neighbouring cells and kept where it meets the
displayed cell; elements that coincide are drawn once. Pure translations (the
identity and centring vectors) have no element and are left out.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

#: Kinds that can be shown, in the order a legend lists them.
KINDS: dict[str, str] = {
    "2": "2-fold axes",
    "3": "3-fold axes",
    "4": "4-fold axes",
    "6": "6-fold axes",
    "screw": "Screw axes",
    "rotoinversion": "Rotoinversion axes (−3, −4, −6)",
    "mirror": "Mirror planes",
    "glide": "Glide planes",
    "inversion": "Inversion centres",
}
#: Above this many operations × translations × copies, elements are not copied into
#: the neighbouring cells (a big supercell has plenty in its own).
MAX_WORK = 200_000


class SymmetryElementError(ValueError):
    """The elements cannot be found."""


@dataclass(frozen=True)
class SymmetryElement:
    kind: str  # "rotation", "screw", "rotoinversion", "inversion", "mirror", "glide"
    order: int  # n of the axis; 2 for planes and inversion
    symbol: str  # "2", "2_1", "-4", "m", "g", "-1", ...
    direction: np.ndarray  # unit axis, or unit plane normal; zero for a point
    point: np.ndarray  # a point on the element (Cartesian, Å)
    glide: np.ndarray  # intrinsic translation (Cartesian, Å)

    @property
    def group(self) -> str:
        """Which entry of :data:`KINDS` this belongs to."""
        if self.kind == "rotation":
            return str(self.order)
        return self.kind


def _cell_arrays(structure):
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    if not atoms.pbc.all() or abs(atoms.cell.volume) < 1e-9:
        raise SymmetryElementError("symmetry elements need a crystal (a cell periodic in "
                                   "all three directions)")  # fmt: skip
    return atoms


def operations(structure, symprec: float = 1e-3):
    """(rotations, translations) in fractional coordinates of the cell as given."""
    import spglib

    atoms = _cell_arrays(structure)
    cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
    sym = spglib.get_symmetry(cell, symprec=symprec)
    if sym is None:
        raise SymmetryElementError("spglib found no symmetry; try a looser tolerance")
    return atoms, np.asarray(sym["rotations"], int), np.asarray(sym["translations"], float)


def _classify(det: int, trace: int) -> tuple[str, int, str] | None:
    if det == 1:
        return {3: None, -1: ("rotation", 2, "2"), 0: ("rotation", 3, "3"),
                1: ("rotation", 4, "4"), 2: ("rotation", 6, "6")}.get(trace)  # fmt: skip
    return {-3: ("inversion", 2, "-1"), 1: ("mirror", 2, "m"), 0: ("rotoinversion", 6, "-3"),
            -1: ("rotoinversion", 4, "-4"), -2: ("rotoinversion", 6, "-6")}.get(trace)  # fmt: skip


def _axis(r: np.ndarray, eigenvalue: float) -> np.ndarray:
    vals, vecs = np.linalg.eig(r)
    k = int(np.argmin(np.abs(vals - eigenvalue)))
    v = np.real(vecs[:, k])
    v /= np.linalg.norm(v)
    # a canonical sign, so +v and −v are the same element
    for c in v:
        if abs(c) > 1e-8:
            return v if c > 0 else -v
    return v


def _lattice_period(a_mat: np.ndarray, direction: np.ndarray) -> float:
    """Length of the shortest lattice vector along ``direction`` (∞ if none is short)."""
    frac = np.linalg.solve(a_mat, direction)
    best = np.inf
    for scale in range(1, 13):
        trial = frac / np.max(np.abs(frac)) * scale
        if np.allclose(trial, np.round(trial), atol=1e-4):
            best = min(best, float(np.linalg.norm(a_mat @ np.round(trial))))
    return best


def elements(structure, symprec: float = 1e-3, tol: float = 1e-3) -> list[SymmetryElement]:
    """Every symmetry element that meets the cell, each once."""
    atoms, rotations, translations = operations(structure, symprec)
    a_mat = atoms.cell.array.T  # columns are the lattice vectors: x = A s
    a_inv = np.linalg.inv(a_mat)
    shifts = list(itertools.product((0, 1), repeat=3))
    copies = [np.asarray(c, float) for c in itertools.product((-1, 0, 1), repeat=3)]
    if len(rotations) * len(shifts) * len(copies) > MAX_WORK:
        copies = [np.zeros(3)]  # a large supercell: its own cell is crowded enough
    found: list[SymmetryElement] = []
    keys: set[tuple] = set()
    period_cache: dict[tuple, float] = {}
    for w_frac, t_frac in zip(rotations, translations, strict=True):
        r = a_mat @ w_frac @ a_inv
        det, trace = round(np.linalg.det(r)), round(np.trace(r))
        kind = _classify(det, trace)
        if kind is None:
            continue  # the identity or a pure (centring) translation
        name, order, symbol = kind
        powers = [np.eye(3)]
        for _ in range(order - 1):
            powers.append(r @ powers[-1])
        direction = np.zeros(3)
        if name in ("rotation", "rotoinversion"):
            direction = _axis(r, 1.0 if det == 1 else -1.0)
        elif name == "mirror":
            direction = _axis(r, -1.0)  # the plane's normal
        for shift in shifts:
            t = a_mat @ (t_frac + np.asarray(shift, float))
            w_g = sum(p @ t for p in powers) / order if name in ("rotation", "mirror") \
                else np.zeros(3)  # fmt: skip
            point, *_ = np.linalg.lstsq(np.eye(3) - r, t - w_g, rcond=None)
            final_kind, final_symbol = name, symbol
            if name == "rotation" and np.linalg.norm(w_g) > tol:
                key_dir = tuple(np.round(direction, 6))
                if key_dir not in period_cache:
                    period_cache[key_dir] = _lattice_period(a_mat, direction)
                period = period_cache[key_dir]
                along = float(w_g @ direction)
                p = round(order * along / period) % order if np.isfinite(period) else 0
                if p == 0:
                    continue  # a translation by a whole period: the same plain axis
                final_kind, final_symbol = "screw", f"{order}_{p}"
            elif name == "mirror" and np.linalg.norm(w_g) > tol:
                g = a_inv @ w_g
                if np.allclose(g, np.round(g), atol=tol):
                    continue  # glide by a whole lattice vector: the plain mirror again
                final_kind, final_symbol = "glide", "g"
            for copy in copies:  # the same element in the neighbouring cells
                moved = point + a_mat @ copy
                element = SymmetryElement(final_kind, order, final_symbol, direction, moved, w_g)
                key = _key(element, a_inv, tol)
                if key in keys:
                    continue
                keys.add(key)
                found.append(element)
    return found


def _key(e: SymmetryElement, a_inv: np.ndarray, tol: float) -> tuple:
    """Identity of an element as geometry, for removing duplicates."""
    digits = max(2, int(-np.log10(tol)))
    d = tuple(np.round(e.direction, digits))
    if e.kind == "inversion":
        place = tuple(np.round(e.point, digits))
    elif e.kind in ("mirror", "glide"):
        place = (round(float(e.direction @ e.point), digits),)
    else:  # the foot of the axis nearest the origin
        foot = e.point - (e.point @ e.direction) * e.direction
        place = tuple(np.round(foot, digits))
    glide = ()
    if e.kind == "glide":  # the glide vector is defined up to a lattice translation
        g = a_inv @ e.glide
        glide = tuple(np.round(np.mod(np.round(g, digits), 1.0), digits) % 1.0)
    return (e.kind, e.symbol, d, place, glide)


# --------------------------------------------------------------------- geometry
def axis_segment(cell: np.ndarray, element: SymmetryElement, eps: float = 1e-6):
    """The part of an axis inside the cell [0, 1]³ (Cartesian end points), or None."""
    a_mat = np.asarray(cell, float).T
    s0 = np.linalg.solve(a_mat, element.point)
    ds = np.linalg.solve(a_mat, element.direction)
    lo, hi = -np.inf, np.inf
    for k in range(3):
        if abs(ds[k]) < 1e-12:
            if not (-eps <= s0[k] <= 1 + eps):
                return None
            continue
        t1, t2 = (0 - s0[k]) / ds[k], (1 - s0[k]) / ds[k]
        lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
    if hi - lo < 1e-6:
        return None
    return a_mat @ (s0 + lo * ds), a_mat @ (s0 + hi * ds)


def plane_patch(cell: np.ndarray, element: SymmetryElement) -> np.ndarray:
    """Corners of a mirror or glide plane inside the cell (Cartesian, in order)."""
    from lumacryst.visual.decorations import LatticePlane, plane_polygon

    cell = np.asarray(cell, float)
    h = cell @ element.direction  # n·x = c becomes h·s = c in fractions
    c = float(element.direction @ element.point)
    return plane_polygon(cell, LatticePlane(tuple(h), c))


def inside_cell(cell: np.ndarray, point: np.ndarray, eps: float = 1e-6) -> bool:
    s = np.linalg.solve(np.asarray(cell, float).T, point)
    return bool(np.all(s > -eps) and np.all(s < 1 + eps))


def counts(found: list[SymmetryElement], cell) -> dict[str, int]:
    """How many of each kind meet the cell (what a legend says)."""
    out = dict.fromkeys(KINDS, 0)
    for e in found:
        if e.kind == "inversion":
            hit = inside_cell(cell, e.point)
        elif e.kind in ("mirror", "glide"):
            hit = len(plane_patch(cell, e)) >= 3
        else:
            hit = axis_segment(cell, e) is not None
        if hit:
            out[e.group] += 1
    return out
