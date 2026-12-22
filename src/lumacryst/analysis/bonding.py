"""Bond detection (E04): covalent radii, per-pair ranges and hydrogen bonds.

Bonds are found once per structure and carried in the data, so the viewport, the
polyhedra (E05) and the coordination numbers (H07) all agree. A bond exists when

* an explicit rule for that element pair gives a distance range it falls in, or
* otherwise ``d < factor × (r_cov_i + r_cov_j)``.

Hydrogen bonds (D–H···A, with D and A among N, O, F) are found separately and
marked, so the viewport can draw them dashed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from ase.data import atomic_numbers, covalent_radii

from lumacryst.core.data import Bonds, Structure

#: Non-metals and metalloids. Bonds between two atoms outside this set are
#: treated as metal–metal bonds, which are hidden by default (they clutter slabs
#: and nanoparticles).
NON_METALS = frozenset(
    {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86}
)
#: Elements that donate or accept a hydrogen bond.
HYDROGEN_PARTNERS = (7, 8, 9)  # N, O, F

COVALENT = 0
HYDROGEN = 1


@dataclass(frozen=True)
class PairRule:
    """An explicit distance range for one element pair, in Å."""

    a: str
    b: str
    min_distance: float = 0.0
    max_distance: float = 2.0

    def matches(self, sym_i: np.ndarray, sym_j: np.ndarray) -> np.ndarray:
        return ((sym_i == self.a) & (sym_j == self.b)) | ((sym_i == self.b) & (sym_j == self.a))


@dataclass(frozen=True)
class BondRule:
    """How bonds are found. ``pairs`` override the covalent-radius rule."""

    factor: float = 1.15
    min_distance: float = 0.4
    #: Three states, not two. ``None`` decides per structure (see
    #: :func:`_metal_metal`); ``True`` always bonds metal to metal; ``False``
    #: never does, which a user who wants VESTA's look on an alloy still needs.
    #: A project saved before this was tri-state carries an explicit ``False``
    #: and so keeps the appearance it was saved with.
    include_metal_metal: bool | None = None
    pairs: tuple[PairRule, ...] = ()
    hydrogen_bonds: bool = False
    hydrogen_max: float = 2.5  # H···acceptor distance, Å
    hydrogen_angle: float = 120.0  # smallest D–H···A angle, degrees

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pairs"] = [[p.a, p.b, p.min_distance, p.max_distance] for p in self.pairs]
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> BondRule:
        """Tolerant of missing or odd entries, so old projects still open."""
        if not d:
            return cls()
        rule = cls()
        known = {f: d[f] for f in ("factor", "min_distance", "include_metal_metal",
                                   "hydrogen_bonds", "hydrogen_max", "hydrogen_angle")
                 if f in d}  # fmt: skip
        pairs = []
        for p in d.get("pairs", ()) or ():
            try:
                a, b, lo, hi = p[0], p[1], float(p[2]), float(p[3])
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            if a in atomic_numbers and b in atomic_numbers:
                pairs.append(PairRule(str(a), str(b), lo, hi))
        try:
            return replace(rule, pairs=tuple(pairs), **known)
        except (TypeError, ValueError):
            return cls(pairs=tuple(pairs))

    @property
    def is_default(self) -> bool:
        return self == BondRule()


def rule_of(data) -> BondRule:
    """The rule stored with a data collection (BondRules step), else the default."""
    meta = getattr(data, "metadata", None) or {}
    return BondRule.from_dict(meta.get("bond_rule"))


#: Bonds are not worked out automatically above this many atoms. Finding neighbours
#: costs a few seconds per 100k atoms, and that time is spent before the window can
#: repaint, which makes the application look hung on a large file. Bond Rules can
#: still ask for them (``max_atoms=None``), and the limit is a setting.
AUTO_BOND_LIMIT = 50_000
BOND_LIMIT_SETTING = "bond_limit"


def bond_limit() -> int:
    """How many atoms bonds are detected for automatically (0 = no limit)."""
    from lumacryst.core import settings

    try:
        value = int(settings.get(BOND_LIMIT_SETTING, AUTO_BOND_LIMIT))
    except (TypeError, ValueError):
        return AUTO_BOND_LIMIT
    return max(0, value)


def too_many_for_bonds(structure: Structure, max_atoms: int | None = -1) -> bool:
    """True when a structure is too large for bonds to be found automatically."""
    limit = bond_limit() if max_atoms == -1 else max_atoms
    return bool(limit and structure is not None and len(structure) > limit)


def detect_bonds(structure: Structure, rule: BondRule | None = None,
                 max_atoms: int | None = -1) -> Bonds:  # fmt: skip
    """Bonds of a structure (E04).

    ``max_atoms`` caps the size this is done for: -1 uses the user's limit (see
    :func:`bond_limit`), None means no limit (the user asked for bonds explicitly),
    and a number sets one for this call. Above the cap no bonds are returned, which
    keeps a million-atom frame opening in a moment instead of freezing the window.
    """
    rule = rule or BondRule()
    n = len(structure)
    if n < 2:
        return Bonds.empty()
    if too_many_for_bonds(structure, max_atoms):
        return Bonds.empty()

    atoms = structure.to_ase()
    if not structure.has_cell:
        # neighbor_list needs a cell; a free-standing molecule gets a dummy one.
        atoms.pbc = False
    numbers = atoms.numbers
    symbols = np.array(atoms.get_chemical_symbols())
    radii = covalent_radii[numbers] * rule.factor
    cuts = _cutoffs(radii, symbols, numbers, rule)
    found = _box_pairs(atoms, cuts)
    if found is not None:
        i, j, d, S = found
        keep = np.ones(len(i), dtype=bool)
    else:
        # imported here: ase.neighborlist brings scipy.sparse with it, a quarter of a
        # second of every start for something only needed once a structure is open (R43)
        from lumacryst.core.neighbors import neighbor_list

        i, j, d, S = neighbor_list("ijdS", atoms, cuts, self_interaction=False)
        # Each bond appears twice (i→j and j→i); keep one copy.
        keep = (i < j) | ((i == j) & _lexpos(S))
    keep &= d > rule.min_distance
    if "shell" in atoms.arrays:  # the shells of a shell model are not atoms to bond
        shell = np.asarray(atoms.arrays["shell"]).astype(bool)
        keep &= ~(shell[i] | shell[j])
    i, j, d, S = i[keep], j[keep], d[keep], S[keep]

    covalent = d < radii[i] + radii[j]
    if not _metal_metal(rule, numbers):
        nm = np.isin(numbers, list(NON_METALS))
        covalent &= nm[i] | nm[j]
    for p in rule.pairs:
        m = p.matches(symbols[i], symbols[j])
        covalent = np.where(m, m & (d >= p.min_distance) & (d <= p.max_distance), covalent)

    pairs = np.stack([i[covalent], j[covalent]], axis=1).astype(np.int64)
    offsets = S[covalent].astype(np.int64)
    kinds = np.full(len(pairs), COVALENT, np.int8)
    if rule.hydrogen_bonds:
        hb, hb_off = _hydrogen_bonds(structure, numbers, pairs, offsets, i, j, d, S, covalent,
                                     rule)  # fmt: skip
        if len(hb):
            pairs = np.concatenate([pairs, hb])
            offsets = np.concatenate([offsets, hb_off])
            kinds = np.concatenate([kinds, np.full(len(hb), HYDROGEN, np.int8)])
    order = np.lexsort((pairs[:, 1], pairs[:, 0])) if len(pairs) else np.zeros(0, int)
    return Bonds(pairs[order], offsets[order], kinds[order])


#: From this many atoms a box-shaped periodic cell is searched with a k-d tree rather
#: than ASE's neighbour list: the same pairs, about ten times sooner (a polycrystal of
#: 41,600 atoms: 0.1 s against 1.1 s).
TREE_FROM_ATOMS = 2000


def _box_pairs(atoms, cuts):
    """Every pair closer than the sum of its two cutoffs, once each (i < j), as ASE's
    ``neighbor_list("ijdS")`` gives them, for an orthogonal periodic box at least four
    cutoffs wide (so each pair has one image within reach). None when that does not
    hold, or the structure is small enough for ASE to be quick."""
    n = len(atoms)
    if n < TREE_FROM_ATOMS or not atoms.pbc.all():
        return None
    cell = np.asarray(atoms.cell, float)
    if not np.allclose(cell, np.diag(np.diag(cell))):
        return None
    sides = np.diag(cell)
    cuts = np.asarray(cuts, float)
    reach = 2.0 * float(cuts.max())
    if np.any(sides <= 2.0 * reach):
        return None
    from scipy.spatial import cKDTree

    positions = atoms.get_positions()
    wrapped = np.mod(positions, sides)
    wrapped[wrapped >= sides] = 0.0
    pairs = cKDTree(wrapped, boxsize=sides).query_pairs(reach, output_type="ndarray")
    if not len(pairs):
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, np.zeros(0), np.zeros((0, 3), dtype=np.int64)
    i, j = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    swap = i > j
    i[swap], j[swap] = j[swap], i[swap]
    # the image of j nearest i, in the positions as given (not wrapped)
    diff = positions[j] - positions[i]
    shift = -np.round(diff / sides).astype(np.int64)
    vectors = diff + shift * sides
    d = np.linalg.norm(vectors, axis=1)
    near = d < cuts[i] + cuts[j]
    return i[near], j[near], d[near], shift[near]


def _metal_metal(rule: BondRule, numbers) -> bool:
    """Whether to bond two metals to each other.

    Off by default, which is VESTA's convention and right for an oxide: drawing
    Fe-Fe bonds through a framework hides the polyhedra. But in a structure that
    is *nothing but* metal there is no other bond to draw, and the consequence
    was worse than an empty picture: the coordination window reported "mean CN
    0.00" for bcc iron, and for a CoCrFeNi alloy, as though it had measured it.
    A reported zero is a wrong answer, not a missing one.

    So an all-metal structure turns the rule on by itself. Any non-metal present
    and the VESTA behaviour stands, because then there is something to draw. A
    A rule the user set explicitly always wins, either way: ``True`` bonds metal
    to metal whatever the structure, ``False`` never does. Only ``None`` -- the
    default, meaning nobody has said -- is decided here.
    """
    if rule.include_metal_metal is not None:
        return bool(rule.include_metal_metal)
    return not np.isin(numbers, list(NON_METALS)).any()


def _cutoffs(radii: np.ndarray, symbols: np.ndarray, numbers: np.ndarray,
             rule: BondRule) -> np.ndarray:  # fmt: skip
    """Per-atom search radii: ASE pairs atoms when ``d < cut_i + cut_j``."""
    cuts = radii.copy()
    for p in rule.pairs:
        half = p.max_distance / 2
        cuts = np.where((symbols == p.a) | (symbols == p.b), np.maximum(cuts, half), cuts)
    if rule.hydrogen_bonds:
        half = rule.hydrogen_max / 2
        touched = (numbers == 1) | np.isin(numbers, HYDROGEN_PARTNERS)
        cuts = np.where(touched, np.maximum(cuts, half), cuts)
    return cuts


def _hydrogen_bonds(structure, numbers, pairs, offsets, i, j, d, S, covalent, rule):
    """D–H···A contacts: H covalently bound to N/O/F, an acceptor within
    ``hydrogen_max``, and a D–H···A angle of at least ``hydrogen_angle``."""
    cell = np.asarray(structure.cell, float)
    pos = np.asarray(structure.positions, float)
    donor = _donor_vectors(numbers, pairs, offsets, pos, cell)
    is_h = numbers == 1
    acceptor = np.isin(numbers, HYDROGEN_PARTNERS)
    cand = ~covalent & (d <= rule.hydrogen_max)
    cand &= (is_h[i] & acceptor[j]) | (is_h[j] & acceptor[i])
    if not cand.any():
        return np.zeros((0, 2), np.int64), np.zeros((0, 3), np.int64)
    ci, cj, cs = i[cand], j[cand], S[cand]
    flip = is_h[cj]
    h = np.where(flip, cj, ci)
    a = np.where(flip, ci, cj)
    shift = np.where(flip[:, None], -cs, cs)  # acceptor image, seen from the hydrogen
    ok = ~np.isnan(donor[h]).any(axis=1)
    if not ok.any():
        return np.zeros((0, 2), np.int64), np.zeros((0, 3), np.int64)
    to_a = pos[a] + shift @ cell - pos[h]
    with np.errstate(invalid="ignore"):
        cos = np.einsum("ij,ij->i", donor[h], to_a) / (
            np.linalg.norm(donor[h], axis=1) * np.linalg.norm(to_a, axis=1)
        )
    ok &= np.degrees(np.arccos(np.clip(cos, -1, 1))) >= rule.hydrogen_angle
    hb = np.stack([h[ok], a[ok]], axis=1).astype(np.int64)
    hb_off = shift[ok].astype(np.int64)
    swap = hb[:, 0] > hb[:, 1]
    hb[swap] = hb[swap][:, ::-1]
    hb_off[swap] = -hb_off[swap]
    return hb, hb_off


def _donor_vectors(numbers, pairs, offsets, pos, cell) -> np.ndarray:
    """For every hydrogen, the vector to the N, O or F it is bonded to (NaN if none)."""
    out = np.full((len(numbers), 3), np.nan)
    if not len(pairs):
        return out
    is_h = numbers == 1
    partner_ok = np.isin(numbers, HYDROGEN_PARTNERS)
    a, b = pairs[:, 0], pairs[:, 1]
    for h_side, other, sign in ((a, b, 1.0), (b, a, -1.0)):
        m = is_h[h_side] & partner_ok[other]
        if not m.any():
            continue
        vec = pos[other[m]] + sign * offsets[m] @ cell - pos[h_side[m]]
        out[h_side[m]] = vec
    return out


def _lexpos(S: np.ndarray) -> np.ndarray:
    """True where the integer vector is lexicographically positive."""
    first = np.argmax(S != 0, axis=1)
    val = S[np.arange(len(S)), first]
    return val > 0
