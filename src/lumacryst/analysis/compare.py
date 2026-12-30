"""Are two structures the same? (C09)

Crystals and slabs are compared with pymatgen's ``StructureMatcher``, which finds
a common lattice, origin and atom mapping whatever cell, setting, orientation or
atom order each file uses. Molecules and clusters (no periodic cell) are
compared by iterating Hungarian assignment and Kabsch rotation from several
starting orientations (best atom order, rotation and translation; mirror images
are not matched).

On top of the yes/no answer this reports what a user checking, say, a relaxation
wants to know: the per-atom displacements in Å after the best match, the RMS
and largest of them, the change of volume and cell, and whether the two are the
same framework with different elements (an "anonymous" match).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.data import Structure


class CompareError(ValueError):
    pass


@dataclass(frozen=True)
class Summary:
    formula: str
    n_atoms: int
    periodic: bool
    spacegroup: str = ""
    volume_per_atom: float | None = None  # Å³
    cellpar: tuple[float, ...] | None = None  # a, b, c (Å) and the three angles (°)


@dataclass(frozen=True)
class Comparison:
    same: bool  # same structure, same elements
    same_framework: bool  # same structure if elements may be swapped
    a: Summary
    b: Summary
    species_map: dict[str, str] | None = None  # A → B, for a framework match
    mapping: tuple[int, ...] | None = None  # atom of B matched to each atom of A
    displacements: np.ndarray | None = None  # Å, per atom of A (same cell size only)
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def rms(self) -> float | None:
        d = self.displacements
        return None if d is None or not len(d) else float(np.sqrt(np.mean(d**2)))

    @property
    def max_displacement(self) -> float | None:
        d = self.displacements
        return None if d is None or not len(d) else float(d.max())

    @property
    def volume_change(self) -> float | None:
        """(V_B − V_A) / V_A per atom, as a fraction."""
        va, vb = self.a.volume_per_atom, self.b.volume_per_atom
        return None if not va or not vb else (vb - va) / va

    @property
    def verdict(self) -> str:
        if self.same:
            return "The same structure"
        if self.same_framework and self.species_map:
            swap = ", ".join(f"{k} → {v}" for k, v in self.species_map.items() if k != v)
            return f"The same framework with different elements ({swap})"
        if self.a.formula != self.b.formula and self.a.periodic == self.b.periodic:
            return "Different structures (different compositions)"
        return "Different structures"


def _periodic(s: Structure) -> bool:
    return s.has_cell and all(s.pbc)


def summarize(s: Structure) -> Summary:
    from pymatgen.core import Composition

    formula = Composition("".join(s.symbols)).reduced_formula if len(s) else ""
    if not _periodic(s):
        return Summary(formula, len(s), False)
    from lumacryst.analysis.symmetry import analyze

    try:
        sg = analyze(s).label
    except ValueError:
        sg = ""
    atoms = s.to_ase()
    return Summary(formula, len(s), True, sg, float(atoms.cell.volume / max(len(s), 1)),
                   tuple(float(x) for x in atoms.cell.cellpar()))  # fmt: skip


def compare(a: Structure, b: Structure, *, ltol: float = 0.2, stol: float = 0.3,
            angle_tol: float = 5.0, scale: bool = False, rmsd_tol: float = 0.1,
            ) -> Comparison:  # fmt: skip
    """Compare ``a`` with ``b``.

    Crystals: ``ltol`` (fractional lattice-length tolerance), ``stol`` (site
    tolerance, a fraction of (V/N)^⅓) and ``angle_tol`` (degrees) are
    StructureMatcher's; ``scale`` lets cells of different volume match (as
    for the same structure computed with two functionals). Molecules: the same
    when the RMSD after the best match is below ``rmsd_tol`` Å.
    """
    if not len(a) or not len(b):
        raise CompareError("both structures need atoms")
    sa, sb = summarize(a), summarize(b)
    if _periodic(a) != _periodic(b):
        return Comparison(False, False, sa, sb,
                          notes=("One is periodic and the other is not.",))  # fmt: skip
    if _periodic(a):
        return _compare_crystals(a, b, sa, sb, ltol, stol, angle_tol, scale)
    return _compare_molecules(a, b, sa, sb, rmsd_tol)


def _compare_crystals(a, b, sa, sb, ltol, stol, angle_tol, scale) -> Comparison:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    pa = AseAtomsAdaptor.get_structure(a.to_ase())
    pb = AseAtomsAdaptor.get_structure(b.to_ase())
    pb.add_site_property("original_index", list(range(len(pb))))
    kw = dict(ltol=ltol, stol=stol, angle_tol=angle_tol, primitive_cell=True, scale=scale,
              attempt_supercell=True)  # fmt: skip
    m = StructureMatcher(**kw)
    same = bool(m.fit(pa, pb))
    species_map = None
    framework = same
    if not same:
        try:
            maps = m.get_best_electronegativity_anonymous_mapping(pa, pb)
        except (ValueError, IndexError):
            maps = None
        if maps:
            framework = True
            species_map = {str(k): str(v) for k, v in maps.items()}
    notes = []
    mapping = disp = None
    if same and len(a) == len(b) and (disp := _same_order(a, b, ltol, angle_tol)) is not None:
        mapping = tuple(range(len(a)))
    elif same and len(a) == len(b):
        notes.append(
            "The atoms are in a different order (or cell), so they were paired by "
            "the best match; in a symmetric crystal several pairings fit equally "
            "well and a displacement may be listed under an equivalent atom."
        )
        try:
            mapping, disp = _displacements(
                StructureMatcher(**{**kw, "primitive_cell": False}), pa, pb
            )
        except (ValueError, TypeError, AttributeError):
            notes.append("The atoms could not be paired one to one in A's cell.")
    elif same:
        notes.append(f"A has {len(a)} and B {len(b)} atoms: the same crystal in different "
                     "cells, so no per-atom displacements.")  # fmt: skip
    if not scale and not same and len(a) and _volume_differs(sa, sb):
        notes.append("The volumes differ; allow different volumes to compare the arrangement "
                     "only.")  # fmt: skip
    return Comparison(same, framework, sa, sb, species_map, mapping, disp, tuple(notes))


def _same_order(a: Structure, b: Structure, ltol: float, angle_tol: float) -> np.ndarray | None:
    """Displacements of atom i of A to atom i of B (same order, similar cell), or None
    when that pairing is not the obvious one: every atom must be closer to its own
    partner than half the distance to the nearest other atom of its element."""
    if list(a.symbols) != list(b.symbols) or len(a) > 2000:
        return None
    ta, tb = a.to_ase(), b.to_ase()
    ca, cb = ta.cell.cellpar(), tb.cell.cellpar()
    if np.any(np.abs(cb[:3] / ca[:3] - 1) > ltol) or np.any(np.abs(cb[3:] - ca[3:]) > angle_tol):
        return None
    df = tb.get_scaled_positions(wrap=False) - ta.get_scaled_positions(wrap=False)
    df -= np.round(df)
    vec = df @ ta.cell[:]
    vec -= vec.mean(axis=0)
    d = np.linalg.norm(vec, axis=1)
    sym = np.array(ta.get_chemical_symbols())
    if len(ta) > 500:  # a table of all pairs would take gigabytes
        from lumacryst.core.neighbors import closest_distance

        apart = [closest_distance(ta[sym == el], 12.0) for el in set(sym)]
        nearest = min((x for x in apart if x > 0), default=np.inf)
        return d if d.max() < 0.5 * nearest else None
    dist = ta.get_all_distances(mic=True)
    dist[sym[:, None] != sym[None, :]] = np.inf  # only atoms of the same element
    np.fill_diagonal(dist, np.inf)
    nearest = float(dist.min()) if len(ta) > 1 else np.inf
    return d if d.max() < 0.5 * nearest else None


def _volume_differs(sa: Summary, sb: Summary) -> bool:
    va, vb = sa.volume_per_atom, sb.volume_per_atom
    return bool(va and vb and abs(vb - va) / va > 0.05)


def _displacements(m, pa, pb) -> tuple[tuple[int, ...], np.ndarray]:
    """Pair each atom of A with one of B (in A's cell) and measure how far apart they are."""
    b_like = m.get_s2_like_s1(pa, pb)
    if b_like is None or len(b_like) != len(pa):
        raise ValueError("no one-to-one mapping")
    # get_s2_like_s1 orders B's sites like A's; find which original atom each one is
    fb = np.array([s.frac_coords for s in b_like])
    fa = np.array([s.frac_coords for s in pa])
    df = fb - fa
    df -= np.round(df)  # minimum image, in A's cell
    vec = df @ pa.lattice.matrix
    vec -= vec.mean(axis=0)  # the best common translation (least squares)
    d = np.linalg.norm(vec, axis=1)
    mapping = _original_indices(pb, b_like)
    return mapping, d


def _original_indices(pb, b_like) -> tuple[int, ...]:
    """Index in B of each site of the rearranged B (carried as a site property)."""
    idx = b_like.site_properties.get("original_index")
    if idx is None:
        raise ValueError("the atom order of B was lost")
    return tuple(int(i) for i in idx)


def kabsch(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Proper rotation R minimising |p R − q| for centred point sets (Kabsch 1976)."""
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _assign(p: np.ndarray, q: np.ndarray, symbols: np.ndarray) -> np.ndarray:
    """Order of p's atoms closest to q's, element by element (Hungarian algorithm)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    order = np.empty(len(q), dtype=int)
    for el in np.unique(symbols):
        ix = np.flatnonzero(symbols == el)
        r, c = linear_sum_assignment(cdist(q[ix], p[ix]))
        order[ix[r]] = ix[c]
    return order


def match_molecules(a: np.ndarray, sym_a, b: np.ndarray, sym_b, starts: int = 24,
                    seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:  # fmt: skip
    """Best atom order, rigid motion and RMSD of molecule b onto molecule a.

    Atoms given in the same order are kept in that order when, after the best
    rotation, each is closest to its own partner. Otherwise this iterates Hungarian
    assignment and Kabsch rotation from the four proper
    alignments of the principal axes, then from random orientations (for
    symmetric tops, whose axes are not unique). Mirror images are not matched.
    Returns (order, b moved onto a with that order, rmsd).
    """
    sa, sb = np.asarray(sym_a), np.asarray(sym_b)
    pa = np.asarray(a, float) - np.mean(a, axis=0)
    pb0 = np.asarray(b, float) - np.mean(b, axis=0)
    if np.array_equal(sa, sb):  # same order: keep it if it is a self-consistent match
        rot = kabsch(pb0, pa)
        ident = np.arange(len(pa))
        if np.array_equal(_assign(pb0 @ rot, pa, sa), ident):
            rmsd = float(np.sqrt(np.mean(np.sum((pb0 @ rot - pa) ** 2, axis=1))))
            return ident, pb0 @ rot + np.mean(a, axis=0), rmsd
    # b's atoms are relabelled so the same element list lines up with a's
    sort_a, sort_b = np.argsort(sa, kind="stable"), np.argsort(sb, kind="stable")
    sym = sa[sort_a]
    qa, qb = pa[sort_a], pb0[sort_b]

    def axes(x):
        _, v = np.linalg.eigh(x.T @ x)
        return v

    va, vb = axes(qa), axes(qb)
    rots = []
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        f = np.diag([sx, sy, sx * sy * np.sign(np.linalg.det(va) * np.linalg.det(vb))])
        rots.append(vb @ f @ va.T)
    rng = np.random.default_rng(seed)
    for _ in range(starts if len(qa) <= 500 else 4):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        rots.append(q if np.linalg.det(q) > 0 else -q)
    best = (np.inf, None, None)
    for rot in rots:
        order = _assign(qb @ rot, qa, sym)
        for _ in range(20):
            rot = kabsch(qb[order], qa)
            new = _assign(qb @ rot, qa, sym)
            if np.array_equal(new, order):
                break
            order = new
        rmsd = float(np.sqrt(np.mean(np.sum((qb[order] @ rot - qa) ** 2, axis=1))))
        if rmsd < best[0] - 1e-9:
            best = (rmsd, order, rot)
        if rmsd < 1e-10:
            break
    rmsd, order, rot = best
    # back to the original numbering: atom sort_a[k] of a <-> atom sort_b[order[k]] of b
    full = np.empty(len(pa), dtype=int)
    full[sort_a] = sort_b[order]
    moved = (pb0[full] @ rot) + np.mean(a, axis=0)
    return full, moved, rmsd


def _compare_molecules(a, b, sa, sb, rmsd_tol) -> Comparison:
    if sorted(a.symbols) != sorted(b.symbols):
        return Comparison(False, False, sa, sb, notes=("The compositions differ.",))
    order, moved, rmsd = match_molecules(a.positions, a.symbols, b.positions, b.symbols)
    disp = np.linalg.norm(moved - np.asarray(a.positions), axis=1)
    same = bool(rmsd < rmsd_tol)
    notes = ("Mirror images (enantiomers) are not matched to each other.",)
    return Comparison(same, same, sa, sb, None, tuple(int(i) for i in order), disp, notes)
