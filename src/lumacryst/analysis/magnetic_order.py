"""Collinear antiferromagnetic orders (I04).

An order is described the way neutron crystallographers do: a propagation vector q
and a sign per magnetic atom of the cell. The moment of atom j in the cell at lattice
translation n is ``m_j * s_j * cos(2 pi q.n)``. With q in {0, 1/2}^3 (in the reciprocal
basis of the given cell) every moment is up or down and the magnetic cell is the given
cell (q = 0) or one of the seven cells of twice its volume.

All such orders are listed up to the crystal's symmetry: two orders count as the same
when a symmetry operation of the non-magnetic crystal (or a global spin flip) maps one
onto the other. The test is exact: an operation (R, t) maps q to R^-T q and the signs
to permuted signs (see :func:`_transform`), so no structure comparison is needed.
Only compensated orders are listed (every magnetic element has as many moments up as
down), so ferrimagnets are not included.

Orders with a simple cubic, bcc or fcc arrangement of the magnetic atoms get their
classic names (Wollan and Koehler's A, C and G types; types I and II of fcc lattices
such as NiO), recognised from how many neighbours in the first two shells are
antiparallel.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np

from lumacryst.core.data import Structure

#: Elements that usually carry a moment (3d from V to Ni, 4f, 5f); "auto" spin
#: polarisation and the order search use them.
_NAMES = "V Cr Mn Fe Co Ni Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb U Np Pu"
MAGNETIC = frozenset(_NAMES.split())
VACUUM_GAP = 5.0  # Å: no doubling along directions with more vacuum than this
MOMENTS = "initial_magmoms"  # ASE's per-atom array of initial moments


@dataclass(frozen=True)
class Shell:
    """A shell of magnetic neighbours, averaged over the magnetic atoms."""

    distance: float  # Å
    neighbours: float
    antiparallel: float


@dataclass(frozen=True)
class MagneticOrder:
    """A collinear order of the given cell (see the module docstring)."""

    q: tuple[float, float, float]  # 0 or 1/2 each, reciprocal basis of the given cell
    signs: tuple[int, ...]  # per atom of the given cell: +1, -1, 0 (non-magnetic)
    matrix: tuple[tuple[int, int, int], ...]  # magnetic cell vectors in given-cell units
    n_atoms: int
    shells: tuple[Shell, ...]
    name: str
    description: str

    @property
    def label(self) -> str:
        return f"{self.name} - {self.description}"

    def apply(self, structure: Structure, magnitudes: dict[str, float] | None = None,
              default: float = 1.0) -> Structure:  # fmt: skip
        """The magnetic cell with an ``initial_magmoms`` array (magnitude per element
        from ``magnitudes``, else ``default``; non-magnetic atoms get 0)."""
        if len(self.signs) != len(structure):
            raise ValueError("this order was made for a different structure")
        mags = [
            s * float((magnitudes or {}).get(el, default))
            for s, el in zip(self.signs, structure.symbols, strict=True)
        ]
        return _magnetic_cell(structure, np.asarray(self.q) * 2, mags, np.asarray(self.matrix))


def moments(structure: Structure) -> np.ndarray | None:
    """The structure's initial moments, or None when there are none (all zero)."""
    m = structure.get_property(MOMENTS)
    if m is None or not np.any(np.abs(m) > 1e-8):
        return None
    return np.asarray(m, float).reshape(len(structure), -1)[:, -1]  # collinear: z part


#: Antiferromagnetic orders are looked for in cells of up to this many atoms.
ORDER_LIMIT = 500
#: What the input windows say instead of them on a larger cell.
LARGE_CELL = "Antiferromagnetic orders are looked for in cells of up to 500 atoms."


def magnetic_atoms(structure: Structure, elements=None) -> list[int]:
    chosen = MAGNETIC if elements is None else set(elements)
    return [i for i, el in enumerate(structure.symbols) if el in chosen]


# --------------------------------------------------------------------------- enumeration
def enumerate_orders(
    structure: Structure,
    elements=None,
    max_sites: int = 8,
    max_orders: int = 24,
    symprec: float = 1e-3,
) -> list[MagneticOrder]:
    """Distinct compensated collinear orders of ``structure`` with q in {0, 1/2}^3.

    ``elements``: which elements carry a moment (default: :data:`MAGNETIC`).
    With more than ``max_sites`` magnetic atoms in the cell only orders in which the
    cell's atoms share one sign (q != 0) are tried; reduce the cell to its primitive
    cell first for more. Sorted by magnetic-cell size, then by how many nearest
    neighbours are antiparallel (most first). None for more than :data:`ORDER_LIMIT`
    atoms: the search takes seconds there, and no such cell is a unit cell."""
    if len(structure) > ORDER_LIMIT or not structure.has_cell:
        return []
    mag = magnetic_atoms(structure, elements)
    if not mag:
        return []
    symbols = structure.symbols
    frac = structure.to_ase().get_scaled_positions(wrap=True)
    ops = _operations(structure, frac, symprec)
    perms = [_permutation(frac, structure.numbers, r, t, mag) for r, t in ops]
    rots = [np.rint(np.linalg.inv(r).T).astype(int) for r, _t in ops]

    periodic = _periodic_axes(structure)
    vs = [v for v in product((0, 1), repeat=3) if all(periodic[i] or not v[i] for i in range(3))]
    by_element: dict[str, list[int]] = {}
    for k, i in enumerate(mag):
        by_element.setdefault(symbols[i], []).append(k)
    if len(mag) <= max_sites:
        patterns = [(1, *rest) for rest in product((1, -1), repeat=len(mag) - 1)]
    else:
        patterns = [(1,) * len(mag)]

    seen: set = set()
    found: list[tuple[tuple, tuple]] = []
    for v in vs:
        for s in patterns:
            key = (v, s)
            if key in seen:
                continue
            if not any(v) and not all(sum(s[k] for k in ks) == 0 for ks in by_element.values()):
                continue  # q = 0 must be compensated within the cell (and is never FM)
            orbit = {_canonical(*_transform(v, s, rot, perm)) for rot, perm in
                     zip(rots, perms, strict=True)}  # fmt: skip
            orbit.add(_canonical(v, s))
            seen |= orbit
            found.append(min(orbit))

    orders = []
    for v, s in found:
        signs = [0] * len(structure)
        for k, i in enumerate(mag):
            signs[i] = s[k]
        matrix = _supercell_matrix(np.asarray(v), structure, periodic)
        cell = _magnetic_cell(structure, np.asarray(v), signs, matrix)
        name, description, shells = _describe(v, structure, mag, cell)
        orders.append(MagneticOrder(tuple(0.5 * float(x) for x in v), tuple(signs),
                                    tuple(tuple(int(x) for x in row) for row in matrix),
                                    len(cell), shells, name, description))  # fmt: skip
    first = lambda o: -o.shells[0].antiparallel if o.shells else 0.0  # noqa: E731
    orders.sort(key=lambda o: (o.n_atoms, first(o), o.q))
    numbered = []
    for k, o in enumerate(orders[:max_orders], 1):
        if o.name.startswith("AFM "):
            o = MagneticOrder(o.q, o.signs, o.matrix, o.n_atoms, o.shells, f"AFM {k}",
                              o.description)  # fmt: skip
        numbered.append(o)
    return numbered


def _operations(structure: Structure, frac: np.ndarray, symprec: float):
    import spglib

    cell = (structure.cell, frac, list(structure.numbers))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        sym = spglib.get_symmetry(cell, symprec=symprec)
    if sym is None:
        return [(np.eye(3, dtype=int), np.zeros(3))]
    return list(zip(sym["rotations"], sym["translations"], strict=True))


def _permutation(frac, numbers, rot, trans, mag):
    """For an operation (R, t): for each magnetic atom j, the index k' (into ``mag``) of
    the atom R f_j + t lands on, and the lattice vector L_j it lands in."""
    targets = frac[mag]
    out_k, out_l = [], []
    for j in mag:
        image = rot @ frac[j] + trans
        d = image[None, :] - targets
        lattice = np.rint(d)
        dist = np.abs(d - lattice).max(axis=1)
        k = int(np.argmin(dist))
        if dist[k] > 1e-2 or numbers[mag[k]] != numbers[j]:
            raise ValueError("symmetry operation does not map the magnetic atoms onto each other")
        out_k.append(k)
        out_l.append(lattice[k].astype(int))
    return np.asarray(out_k), np.asarray(out_l)


def _transform(v, s, rot_inv_t, perm):
    """Image of the order (q = v/2, signs s) under an operation; see the module notes."""
    k_new, lattice = perm
    v2 = tuple(int(x) % 2 for x in rot_inv_t @ np.asarray(v))
    s2 = [0] * len(s)
    for j, (k, L) in enumerate(zip(k_new, lattice, strict=True)):
        s2[k] = s[j] * (-1 if int(np.dot(v2, L)) % 2 else 1)
    return v2, tuple(s2)


def _canonical(v, s):
    return (tuple(v), tuple(s) if s[0] > 0 else tuple(-x for x in s))


def _periodic_axes(structure: Structure) -> list[bool]:
    from lumacryst.analysis.dimensionality import vacuum_gaps

    gaps = vacuum_gaps(structure)
    return [bool(structure.pbc[i]) and gaps[i] <= VACUUM_GAP for i in range(3)]


def _supercell_matrix(v: np.ndarray, structure: Structure, periodic) -> np.ndarray:
    """Rows: lattice vectors of the cell of translations n with v.n even (q = v/2);
    the identity for q = 0. The doubled cell is Minkowski-reduced in the periodic
    directions so it comes out as compact as possible."""
    if not v.any():
        return np.eye(3, dtype=int)
    i = int(np.flatnonzero(v)[-1])
    rows = np.eye(3, dtype=int)
    for k in range(3):
        rows[k] = (
            2 * np.eye(3, dtype=int)[i] if k == i else rows[k] + v[k] * np.eye(3, dtype=int)[i]
        )
    from ase.geometry import minkowski_reduce

    _rcell, op = minkowski_reduce(rows @ structure.cell, pbc=periodic)
    reduced = np.asarray(op, int) @ rows
    if np.linalg.det(reduced) < 0:
        reduced = -reduced
    # Keep each new vector roughly along its old axis (a stays a, ...): reorder rows.
    order = _closest_axes(reduced @ structure.cell, structure.cell)
    reduced = reduced[order]
    new = reduced @ structure.cell
    dots = np.einsum("ij,ij->i", new, structure.cell)
    reduced[dots < 0] *= -1  # point the same way as the old axes
    if np.linalg.det(reduced) < 0:  # keep it right-handed: flip the least aligned one
        cos = np.abs(dots) / (np.linalg.norm(new, axis=1) * np.linalg.norm(structure.cell, axis=1))
        reduced[int(np.argmin(cos))] *= -1
    return reduced


def _closest_axes(new: np.ndarray, old: np.ndarray) -> list[int]:
    from itertools import permutations

    def cosines(a, b):
        return abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

    best = max(permutations(range(3)),
               key=lambda p: sum(cosines(new[p[k]], old[k]) for k in range(3)))  # fmt: skip
    return list(best)


def _magnetic_cell(structure: Structure, v: np.ndarray, moments_per_atom, matrix) -> Structure:
    from ase.build import make_supercell

    atoms = structure.to_ase()
    atoms.wrap()
    big = make_supercell(atoms, np.asarray(matrix), wrap=True) if np.any(
        np.asarray(matrix) != np.eye(3, dtype=int)) else atoms.copy()  # fmt: skip
    frac0 = atoms.get_scaled_positions(wrap=True)
    inv = np.linalg.inv(atoms.cell[:])
    out = np.zeros(len(big))
    parent = np.zeros(len(big), int)
    for a, pos in enumerate(big.positions):
        f = pos @ inv
        d = f[None, :] - frac0
        lattice = np.rint(d)
        dist = np.abs(d - lattice).max(axis=1)
        dist[big.numbers[a] != atoms.numbers] = np.inf
        j = int(np.argmin(dist))
        parent[a] = j
        n = lattice[j].astype(int)
        out[a] = moments_per_atom[j] * (-1 if int(v @ n) % 2 else 1)
    big.set_initial_magnetic_moments(out)
    fixed = structure.fixed
    if fixed.any():  # make_supercell drops constraints: copy FixAtoms from the parents
        from ase.constraints import FixAtoms

        big.set_constraint(FixAtoms(mask=fixed[parent]))
    return Structure.from_ase(big)


# --------------------------------------------------------------------------- description
def neighbour_shells(cell: Structure, n_shells: int = 2, tol: float = 0.03) -> tuple[Shell, ...]:
    """The first shells of magnetic neighbours of the magnetic atoms (by distance,
    shells merged within ``tol`` relative), with how many are antiparallel."""
    m = moments(cell)
    if m is None:
        return ()
    mag = np.flatnonzero(np.abs(m) > 1e-8)
    from ase import Atoms

    from lumacryst.core.neighbors import neighbor_list

    atoms = cell.to_ase()
    sub = Atoms(numbers=atoms.numbers[mag], positions=atoms.positions[mag],
                cell=atoms.cell, pbc=atoms.pbc)  # fmt: skip
    signs = np.sign(m[mag])
    cutoff = 4.0
    while True:
        i, j, d = neighbor_list("ijd", sub, cutoff)
        if len(d) and np.unique(np.round(d / d.min() / tol)).size >= n_shells + 1:
            break
        if cutoff > 30:
            break
        cutoff *= 1.5
    if not len(d):
        return ()
    shells = []
    remaining = np.ones(len(d), bool)
    for _ in range(n_shells):
        if not remaining.any():
            break
        r = d[remaining].min()
        inside = remaining & (d < r * (1 + tol))
        remaining &= ~inside
        anti = signs[i[inside]] != signs[j[inside]]
        shells.append(Shell(float(r), inside.sum() / len(mag), anti.sum() / len(mag)))
    return tuple(shells)


def _describe(v, structure, mag, cell):
    symbols = structure.symbols
    els = sorted({symbols[i] for i in mag})
    who = "/".join(els)
    q = "(" + ", ".join("½" if x else "0" for x in v) + ")"
    parts = [f"q = {q}"]
    planes = alternating_planes(cell, structure)
    if planes is not None:
        parts.append("ferromagnetic ({}) sheets alternate".format(" ".join(str(h) for h in planes)))
    else:
        parts.append("not a simple up-down alternation of sheets")
    shells = neighbour_shells(cell)
    if shells:
        sh = shells[0]
        parts.append(f"{sh.antiparallel:g} of {sh.neighbours:g} nearest {who} "
                     f"neighbours antiparallel")  # fmt: skip
    parts.append(f"{len(cell)}-atom cell")
    name = _classic_name(shells) if planes is not None else None
    return name or "AFM ", ", ".join(parts), shells


def alternating_planes(cell: Structure, parent: Structure, max_index: int = 2):
    """Miller indices (h k l) of the given ``parent`` cell such that the moments of
    ``cell`` are up on one sheet of the family and down on the next (a single
    propagation vector), or None. Indices are not reduced: (0 0 2) means two sheets
    per cell. The family with the shortest reciprocal vector is chosen."""
    m = moments(cell)
    if m is None:
        return None
    # Test on 2x2x2 copies of the magnetic cell: a family that does not repeat with
    # the magnetic cell then fails (two moments alone fit almost any family).
    on = np.abs(m) > 1e-8
    shifts = np.array(list(product((0, 1), repeat=3))) * np.asarray(cell.pbc, int)
    shifts = np.unique(shifts, axis=0) @ cell.cell
    pos = (cell.positions[on][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    f = pos @ np.linalg.inv(parent.cell)
    f = f - f[0]  # sheets counted from the first magnetic atom
    sign = np.tile(np.sign(m[on]), len(shifts))
    best = None
    recip = np.linalg.inv(parent.cell).T
    for h in product(range(-max_index, max_index + 1), repeat=3):
        h = np.asarray(h)
        if not h.any() or h[np.flatnonzero(h)[0]] < 0:
            continue
        p = f @ h
        layer = np.rint(p)
        if np.abs(p - layer).max() > 1e-3:
            continue
        pattern = np.where(layer.astype(int) % 2 == 0, 1, -1)
        if np.all(pattern == sign) or np.all(pattern == -sign):
            key = (round(float(np.linalg.norm(h @ recip)), 6), int((h < 0).sum()))
            if best is None or key < best[0]:
                best = (key, h)
    return None if best is None else tuple(int(x) for x in best[1])


def _classic_name(shells) -> str | None:
    if len(shells) < 2:
        return None
    n1, a1 = round(shells[0].neighbours, 3), round(shells[0].antiparallel, 3)
    n2, a2 = round(shells[1].neighbours, 3), round(shells[1].antiparallel, 3)
    ratio = shells[1].distance / shells[0].distance
    if n1 == 6 and abs(ratio - 2**0.5) < 0.05:  # simple cubic arrangement
        return {2: "A-type", 4: "C-type", 6: "G-type"}.get(a1)
    if n1 == 8 and n2 == 6 and abs(ratio - 2 / 3**0.5) < 0.05:  # bcc
        return {(8, 0): "B2-type (bcc, G)"}.get((a1, a2))
    if n1 == 12 and n2 == 6 and abs(ratio - 2**0.5) < 0.05:  # fcc
        return {(8, 0): "Type I (fcc)", (6, 6): "Type II (fcc)",
                (4, 6): "Type III (fcc)"}.get((a1, a2))  # fmt: skip
    return None
