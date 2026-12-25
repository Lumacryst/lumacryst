"""Dislocation analysis (N08): the dislocation lines in a crystal and their Burgers vectors.

The method is the Burgers circuit, done on every triangle of a triangulation of the
atoms (Stukowski & Albe, *Modelling Simul. Mater. Sci. Eng.* **18**, 085001 (2010);
Stukowski, Bulatov & Arsenlis, **20**, 085007 (2012)). It was written from those
papers, not from OVITO's implementation, and is simpler than it:

1. Polyhedral template matching gives each atom its structure and the orientation
   of the lattice round it; grains are regions of one orientation.
2. The atoms are joined by a Delaunay triangulation. Each edge, turned into the
   crystal axes of its two atoms, is close to a vector of the perfect lattice, and
   is replaced by that vector. Atoms in a dislocation core have no orientation of
   their own and take that of the crystal next to them.
3. Round a triangle the three lattice vectors add up to zero, unless a dislocation
   passes through it: then they add up to its Burgers vector. Because every edge
   has one vector, what enters a tetrahedron leaves it, so the pierced triangles
   string together into lines that close on themselves, meet at junctions, or end
   where the crystal does (a surface, a grain boundary).
4. The lines are followed from tetrahedron to tetrahedron and smoothed.

**Partial dislocations (fcc).** Across a stacking fault the crystal is shifted by a
vector that is not a lattice vector: one of the Shockley vectors ⅙<112> lying in the
fault's {111} plane (three of them differ by lattice vectors, so each plane has one
shift and its opposite). An edge that touches an atom of the fault (one the template
matching calls hcp) may therefore take a lattice vector *plus one of those eight
shifts*, whichever is nearest; every other edge still takes a lattice vector. A
circuit through perfect crystal, or one that crosses the same fault twice, still adds
up to nothing; a circuit round the edge of a fault adds up to the Burgers vector of
the partial that bounds it: ⅙<112> for a Shockley partial, ⅓<111> for a Frank
partial (the same shift, seen with a different lattice vector), ⅙<110> for a
stair-rod where two faults meet. A dissociated dislocation is then two lines with
the fault between them, not one.

**Lattices with two atoms per lattice point.** hcp and diamond are not Bravais
lattices: half the bonds join the two sublattices and are a lattice vector plus or
minus the offset between them. So an edge there takes the nearest of the lattice
vectors *and* the lattice vectors shifted by that offset; a circuit still closes on
a lattice vector, since it crosses between the sublattices an even number of times.

* **diamond** (silicon, germanium, diamond): the fcc lattice plus ¼<111>. Perfect
  dislocations are ½<110>; a stacking fault is a slab the template matching calls
  hexagonal diamond, and carries the same ⅙<112> shifts as in fcc, so the partials
  are found the same way.
* **hcp** (Mg, Ti, Zr, Zn …): vectors are kept in the hexagonal axes a1, a2, c, and
  the c/a ratio is measured from the crystal. Perfect dislocations are ⅓<11-20>
  (a), <0001> (c) and ⅓<11-23> (c + a). A basal stacking fault is a slab the
  template matching calls fcc; at it an edge may take any vector between two sites
  of close-packed layers, so the partials that bound a fault (⅓<10-10> Shockley,
  ⅙<20-23>, ½<0001>) come out as lines of their own.

bcc has no partials to find: it has no stable stacking fault, so its dislocations do
not split into partials with a fault between them. A twin boundary, in any lattice,
is a grain boundary here, not a fault.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np

LATTICES = ("fcc", "bcc", "hcp", "diamond")

#: The template-matching structure of each lattice, and of its stacking faults.
_KIND = {"fcc": "fcc", "bcc": "bcc", "hcp": "hcp", "diamond": "cubic diamond"}
_FAULT = {"fcc": "hcp", "hcp": "fcc", "diamond": "hex diamond"}

#: Edge and Burgers vectors are whole numbers in units of a / _SCALE: sixths for fcc,
#: so that lattice vectors (multiples of ½) and Shockley shifts (⅙<112>) both fit.
_SCALE = {"fcc": 6, "bcc": 2, "hcp": 6, "diamond": 12}

#: The eight stacking-fault shifts of fcc in units of a/6: (s1, s2, −2·s3) lies in the
#: plane (s1 s2 s3), and the three ⅙<112> of a plane differ by lattice vectors.
_SHIFTS = np.array([(s1, s2, -2 * s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)])

#: What a Burgers vector of each family is called.
NAMES = {
    "fcc": {"½<110>": "perfect", "⅙<112>": "Shockley partial", "⅓<111>": "Frank partial",
            "⅙<110>": "stair-rod", "⅓<100>": "Hirth"},
    "bcc": {"½<111>": "perfect", "<100>": "perfect"},
    "hcp": {"⅓<11-20>": "perfect, a", "<0001>": "perfect, c", "⅓<11-23>": "perfect, c + a",
            "⅓<10-10>": "Shockley partial", "⅙<20-23>": "Frank–Shockley partial",
            "½<0001>": "Frank partial"},
}  # fmt: skip
NAMES["diamond"] = NAMES["fcc"]

#: Nearest-neighbour distance in units of the cubic lattice constant.
_NEAREST = {"fcc": 1.0 / np.sqrt(2.0), "bcc": np.sqrt(3.0) / 2.0, "hcp": 1.0,
            "diamond": np.sqrt(3.0) / 4.0}  # fmt: skip
#: Second-neighbour distance over the nearest-neighbour distance.
_SECOND = {"fcc": np.sqrt(2.0), "bcc": 2.0 / np.sqrt(3.0), "hcp": np.sqrt(2.0),
           "diamond": np.sqrt(8.0 / 3.0)}  # fmt: skip


class DislocationError(ValueError):
    """The dislocations cannot be found."""


@dataclass
class DislocationLine:
    points: np.ndarray  # (M, 3) Å, not wrapped into the cell
    #: In crystal axes, in units of the lattice constant (hcp: along a1, a2 and c, in
    #: units of each). Which of the equivalent axes is called x is the template
    #: matching's choice, so this says which family the vector is of; its direction in
    #: space is ``burgers_lab``.
    burgers: np.ndarray
    burgers_lab: np.ndarray  # Å, in the axes of the atoms
    kind: str  # "open" (ends at junctions or where the crystal ends), "loop", "periodic"
    grain: int
    n_faces: int
    lattice: str = ""

    @property
    def name(self) -> str:
        """What this kind of dislocation is called (perfect, Shockley partial …)."""
        return NAMES.get(self.lattice, {}).get(self.family, "other")

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())

    @property
    def family(self) -> str:
        return family_hexagonal(self.burgers) if self.lattice == "hcp" else family(self.burgers)

    @property
    def angle(self) -> float:
        """Angle in degrees between the Burgers vector and the line, 0 (screw) to 90
        (edge), weighted by length."""
        steps = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(steps, axis=1)
        b = np.linalg.norm(self.burgers_lab)
        if lengths.sum() < 1e-9 or b < 1e-9:
            return 0.0
        cos = np.abs(steps @ self.burgers_lab) / b
        return float(np.degrees(np.arccos(np.clip(cos.sum() / lengths.sum(), 0.0, 1.0))))

    @property
    def character(self) -> str:
        angle = self.angle
        return "screw" if angle < 15.0 else "edge" if angle > 75.0 else "mixed"


@dataclass
class DislocationResult:
    lines: list[DislocationLine]
    lattice: str
    a: float  # lattice constant used, Å
    volume: float  # Å^3 of the cell (0 without one)
    n_atoms: int
    n_grains: int
    n_dropped: int = 0  # small loops and stubs removed as noise
    #: Per atom: it has the structure of the lattice. The rest are cores, surfaces,
    #: boundaries and faults, which is what is worth looking at beside the lines.
    crystalline: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    notes: list[str] = field(default_factory=list)
    c: float = 0.0  # hcp: the c lattice constant found, Å

    @property
    def total_length(self) -> float:
        return float(sum(line.length for line in self.lines))

    @property
    def density(self) -> float:
        """Line length per volume in m⁻² (0 without a cell volume)."""
        return self.total_length / self.volume * 1e20 if self.volume > 0 else 0.0

    def _constants(self) -> str:
        if self.c > 0:
            return f"a = {self.a:.3f} Å, c/a = {self.c / self.a:.3f}"
        return f"a = {self.a:.3f} Å"

    def by_family(self) -> dict[str, tuple[int, float]]:
        """Burgers vector family → (number of lines, total length in Å)."""
        out: dict[str, tuple[int, float]] = {}
        for line in self.lines:
            count, length = out.get(line.family, (0, 0.0))
            out[line.family] = (count + 1, length + line.length)
        return dict(sorted(out.items(), key=lambda kv: -kv[1][1]))

    def summary(self) -> str:
        if not self.lines:
            head = f"No dislocations in {self.n_atoms} atoms ({self.lattice}, {self._constants()})"
            return "\n".join([head, *self.notes])
        lines = [f"{len(self.lines)} dislocation line(s), {self.total_length:.1f} Å in all "
                 f"({self.lattice}, {self._constants()}, {self.n_grains} grain(s))"]  # fmt: skip
        if self.volume > 0:
            lines.append(f"dislocation density {self.density:.3e} m⁻²")
        called = NAMES.get(self.lattice, {})
        for name, (count, length) in self.by_family().items():
            what = f" ({called[name]})" if name in called else ""
            lines.append(f"  {name}{what}: {count} line(s), {length:.1f} Å")
        return "\n".join(lines + self.notes)


def family(burgers) -> str:
    """Name of a Burgers vector's family, e.g. ``½<110>`` for (0.5, −0.5, 0) and
    ``⅙<112>`` for (1/6, −1/3, 1/6). ``burgers`` is in units of the lattice constant."""
    from fractions import Fraction

    sixths = np.rint(6.0 * np.abs(np.asarray(burgers, float))).astype(int)
    if not sixths.any():
        return "0"
    # as families are written: the digits rising, zeros last (<112>, <110>, <100>)
    sixths = np.array(sorted(sixths, key=lambda x: (x == 0, x)))
    common = gcd(*(int(x) for x in sixths))
    digits = "".join(str(int(x // common)) for x in sixths)
    size = Fraction(common, 6)
    glyphs = {Fraction(1, 6): "⅙", Fraction(1, 3): "⅓", Fraction(1, 2): "½",
              Fraction(2, 3): "⅔", Fraction(1): ""}  # fmt: skip
    head = glyphs.get(size, str(size))
    return f"{head}<{digits}>"


def _is_lattice(sixths: np.ndarray) -> np.ndarray:
    """Rows of fcc vectors in units of a/6 that are lattice vectors."""
    v = np.asarray(sixths, np.int64)
    return (v % 3 == 0).all(axis=-1) & ((v.sum(axis=-1) // 3) % 2 == 0)


def admissible(sixths, fault: bool) -> bool:
    """May an fcc edge have this vector (units of a/6)? A lattice vector always; a
    lattice vector plus a stacking-fault shift when the edge touches a fault."""
    v = np.asarray(sixths, np.int64)
    if bool(_is_lattice(v)):
        return True
    return bool(fault and _is_lattice(v[None, :] - _SHIFTS).any())


def nearest_fault_vector(doubled: np.ndarray) -> np.ndarray:
    """For fcc edges at a stacking fault: the nearest of the lattice vectors and the
    lattice vectors plus a fault shift. ``doubled`` is in units of a/2 (as for
    :func:`nearest_lattice_vector`); the answer is in units of a/6."""
    v = np.asarray(doubled, float)
    best = 3 * nearest_lattice_vector(v, "fcc")
    error = ((3.0 * v - best) ** 2).sum(axis=1)
    for shift in _SHIFTS:
        trial = 3 * nearest_lattice_vector(v - shift / 3.0, "fcc") + shift
        e = ((3.0 * v - trial) ** 2).sum(axis=1)
        better = e < error - 1e-9
        best[better], error[better] = trial[better], e[better]
    return best


# ---------------------------------------------------------------------------
# Lattice vectors
# ---------------------------------------------------------------------------
def nearest_lattice_vector(doubled: np.ndarray, lattice: str) -> np.ndarray:
    """The lattice vector nearest each row of ``doubled``, both in units of a/2.

    In those units an fcc lattice is the integer points whose coordinates add up
    to an even number, and a bcc lattice those that are all even or all odd.
    """
    v = np.asarray(doubled, float)
    if lattice == "fcc":
        r = np.rint(v)
        odd = (r.sum(axis=1).astype(np.int64) % 2) != 0
        if odd.any():
            # the nearest point of the other parity: move the worst-rounded
            # coordinate to its other neighbour
            err = v[odd] - r[odd]
            worst = np.argmax(np.abs(err), axis=1)
            step = np.where(err[np.arange(len(err)), worst] >= 0, 1.0, -1.0)
            fixed = r[odd]
            fixed[np.arange(len(err)), worst] += step
            r[odd] = fixed
        return r.astype(np.int64)
    if lattice == "bcc":
        even = 2.0 * np.rint(v / 2.0)
        odd = 2.0 * np.rint((v - 1.0) / 2.0) + 1.0
        take_odd = ((v - odd) ** 2).sum(axis=1) < ((v - even) ** 2).sum(axis=1)
        return np.where(take_odd[:, None], odd, even).astype(np.int64)
    raise DislocationError(f"no lattice vectors for {lattice!r}; there is {', '.join(LATTICES)}")


# ---------------------------------------------------------------------------
# Diamond: the fcc lattice with two atoms per point. Units of a/12.
# ---------------------------------------------------------------------------
_SHIFTS_12 = 2 * _SHIFTS  # the fault shifts ⅙<112> in units of a/12


def _nearest_odd(quarters: np.ndarray, remainder=None) -> np.ndarray:
    """Nearest all-odd vector (units of a/4); with ``remainder`` (1 or 3), the nearest
    whose coordinates add up to that modulo 4, which is one way round a bond."""
    v = np.asarray(quarters, float)
    r = 2.0 * np.rint((v - 1.0) / 2.0) + 1.0
    if remainder is not None:
        wrong = (r.sum(axis=1).astype(np.int64) % 4) != remainder
        if wrong.any():
            err = v[wrong] - r[wrong]
            worst = np.argmax(np.abs(err), axis=1)
            step = np.where(err[np.arange(len(err)), worst] >= 0, 2.0, -2.0)
            fixed = r[wrong]
            fixed[np.arange(len(err)), worst] += step
            r[wrong] = fixed
    return r


def _nearest_diamond(quarters: np.ndarray, how=None, first: int = 3) -> np.ndarray:
    """Nearest vector between two atoms of perfect diamond, in units of a/12.
    ``quarters`` is in units of a/4, where such a vector is an fcc lattice vector (all
    even, adding up to a multiple of four: the same sublattice at both ends) or all
    odd (a bond across the two sublattices; the sum is 3 modulo 4 one way round and 1
    the other). ``how`` says per row which it must be (0 same, 1 and 2 across, 3 not
    known); ``first`` is the remainder that goes with 1."""
    v = np.asarray(quarters, float)
    lattice = 2.0 * nearest_lattice_vector(v / 2.0, "fcc")
    if how is None:
        odd = _nearest_odd(v)
        take_odd = ((v - odd) ** 2).sum(axis=1) < ((v - lattice) ** 2).sum(axis=1)
        return (3 * np.where(take_odd[:, None], odd, lattice)).astype(np.int64)
    how = np.asarray(how)
    out = lattice.copy()
    for value, remainder in ((1, first), (2, 4 - first), (3, None)):
        rows = how == value
        if not rows.any():
            continue
        odd = _nearest_odd(v[rows], remainder)
        if value == 3:
            keep = ((v[rows] - lattice[rows]) ** 2).sum(axis=1) <= ((v[rows] - odd) ** 2).sum(
                axis=1
            )
            odd[keep] = lattice[rows][keep]
        out[rows] = odd
    return (3 * out).astype(np.int64)


def nearest_diamond_vector(quarters: np.ndarray, fault: np.ndarray, how=None,
                           first: int = 3) -> np.ndarray:  # fmt: skip
    """As :func:`_nearest_diamond`; rows where ``fault`` is set may also take one of
    the stacking-fault shifts on top."""
    v = np.asarray(quarters, float)
    best = _nearest_diamond(v, how, first)
    fault = np.asarray(fault, bool)
    if fault.any():
        part = v[fault]
        rule = None if how is None else np.asarray(how)[fault]
        found = best[fault]
        error = ((3.0 * part - found) ** 2).sum(axis=1)
        for shift in _SHIFTS_12:
            trial = _nearest_diamond(part - shift / 3.0, rule, first) + shift
            e = ((3.0 * part - trial) ** 2).sum(axis=1)
            better = e < error - 1e-9
            found[better], error[better] = trial[better], e[better]
        best[fault] = found
    return best


def _plain_diamond(twelfths: np.ndarray, how: int = 3, first: int = 3) -> np.ndarray:
    v = np.asarray(twelfths, np.int64)
    thirds = (v % 3 == 0).all(axis=-1)
    q = v // 3
    lattice = (q % 2 == 0).all(axis=-1) & ((q.sum(axis=-1) // 2) % 2 == 0)
    odd = (q % 2 != 0).all(axis=-1)
    if how == 0:
        return thirds & lattice
    if how in (1, 2):
        wanted = first if how == 1 else 4 - first
        return thirds & odd & (q.sum(axis=-1) % 4 == wanted)
    return thirds & (lattice | odd)


# ---------------------------------------------------------------------------
# hcp: hexagonal axes a1, a2, c; coordinates in sixths of each.
# ---------------------------------------------------------------------------
def _hexagonal_cell(a: float, c: float) -> np.ndarray:
    """Rows a1, a2, c in the crystal's Cartesian axes, as the hcp template has them."""
    return np.array([[a, 0.0, 0.0], [-a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, c]])


def nearest_hexagonal_vector(cartesian: np.ndarray, a: float, c: float, fault: np.ndarray,
                             how=None, first: int = 1) -> np.ndarray:  # fmt: skip
    """Nearest vector between two atoms of an hcp crystal, as whole sixths of a1, a2, c.

    Sites of close-packed layers are of three kinds in the plane, A, B and C: A at
    lattice points, B at (⅓, ⅔), C at (⅔, ⅓), and the layers are c/2 apart. In perfect
    hcp a vector between atoms of the same sublattice is a lattice vector (a whole
    number of c, kind A), and one between the two sublattices has a half number of c
    and kind B or C. Rows where ``fault`` is set (an edge at a basal stacking fault)
    may take any kind at any half number of c. ``how`` says per row what is known of
    its two ends (0 the same sublattice, 1 and 2 across one way and the other, 3 not
    known); ``first`` is the kind, B (1) or C (2), that goes with 1."""
    v = np.asarray(cartesian, float)
    cell = _hexagonal_cell(a, c)
    frac = v @ np.linalg.inv(cell)
    fault = np.asarray(fault, bool)
    best = np.zeros((len(v), 3), np.int64)
    error = np.full(len(v), np.inf)
    steps = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    half = np.floor(2.0 * frac[:, 2])
    for dw in (0, 1):
        w2 = (half + dw).astype(np.int64)  # in halves of c
        whole = w2 % 2 == 0
        for kind in (0, 1, 2):
            allowed = whole if kind == 0 else ~whole
            if how is not None and kind:
                rule = np.asarray(how)
                wanted = np.where(rule == 1, first, np.where(rule == 2, 3 - first, kind))
                allowed = allowed & (rule != 0) & (wanted == kind)
            elif how is not None:
                allowed = allowed & np.isin(np.asarray(how), (0, 3))
            allowed = fault | allowed
            if not allowed.any():
                continue
            offset = np.array([kind / 3.0, 2.0 * kind / 3.0])
            base = np.rint(frac[:, :2] - offset)
            for step in steps:
                uv = base + step + offset
                trial = np.column_stack([uv, w2 / 2.0])
                e = (((trial - frac) @ cell) ** 2).sum(axis=1)
                better = allowed & (e < error - 1e-12)
                best[better] = np.rint(6.0 * trial[better]).astype(np.int64)
                error[better] = e[better]
    return best


def _hexagonal_kind(sixths: np.ndarray):
    """(is a site-to-site vector, in-plane kind 0/1/2, c is a whole number)."""
    v = np.asarray(sixths, np.int64)
    u, w = v[..., 0], v[..., 1]
    kind = (u % 6) // 2
    valid = (u % 2 == 0) & (w % 6 == (4 * kind) % 6) & (v[..., 2] % 3 == 0)
    return valid, kind, v[..., 2] % 6 == 0


def family_hexagonal(burgers) -> str:
    """Miller–Bravais name of a Burgers vector given along a1, a2, c: ``⅓<11-20>`` for
    (1, 0, 0), ``<0001>`` for (0, 0, 1), ``⅓<10-10>`` for (⅔, ⅓, 0)."""
    from fractions import Fraction

    big, v, w = (float(x) for x in burgers)
    # [U V W] in three indices is [(2U − V)/3, (2V − U)/3, −(U + V)/3, W] in four
    four = np.array([(2 * big - v) / 3.0, (2 * v - big) / 3.0, -(big + v) / 3.0])
    sixths = np.rint(6.0 * np.append(four, w)).astype(int)
    if not sixths.any():
        return "0"
    basal = sixths[:3]
    # written with the two indices of one sign first, the larger leading, and the
    # third, of the other sign, barred: 11-20, 10-10
    if (basal > 0).sum() < (basal < 0).sum():
        basal = -basal
    lone = int(np.argmin(basal))
    pair = sorted((int(x) for k, x in enumerate(basal) if k != lone), reverse=True)
    digits = [pair[0], pair[1], int(basal[lone]), abs(int(sixths[3]))]
    common = gcd(*(abs(x) for x in digits))
    digits = [x // common for x in digits]
    size = Fraction(common, 6)
    glyphs = {Fraction(1, 6): "⅙", Fraction(1, 3): "⅓", Fraction(1, 2): "½",
              Fraction(2, 3): "⅔", Fraction(1): ""}  # fmt: skip
    text = "".join(str(x) for x in digits)
    return f"{glyphs.get(size, str(size))}<{text}>"


def _allowed(vector, fault: bool, lattice: str, how: int = 3, first: int = 1) -> bool:
    """May an edge of this lattice have this vector (in the lattice's own units)?
    ``how`` and ``first`` as in the functions that find the nearest vector."""
    v = np.asarray(vector, np.int64)
    if lattice == "fcc":
        return admissible(v, fault)
    if lattice == "diamond":
        if bool(_plain_diamond(v, how, first)):
            return True
        return bool(fault and _plain_diamond(v[None, :] - _SHIFTS_12, how, first).any())
    if lattice == "hcp":
        valid, kind, whole = _hexagonal_kind(v)
        if not valid:
            return False
        if fault:
            return True
        if how == 0:
            return bool(whole and kind == 0)
        if how in (1, 2):
            return bool(not whole and kind == (first if how == 1 else 3 - first))
        return bool(whole == (kind == 0))
    return True


def _vote(value: np.ndarray, how: np.ndarray, fault: np.ndarray) -> int:
    """Which value (a kind, a remainder) the bonds that go across one way round have:
    the commonest among those found with nothing assumed, away from any fault."""
    rows = (how == 1) & ~fault
    other = (how == 2) & ~fault
    values, counts = np.unique(value[rows], return_counts=True) if rows.any() else ([], [])
    tally = {int(v): int(k) for v, k in zip(values, counts, strict=True)}
    if other.any():  # the other way round votes for the opposite value
        values, counts = np.unique(value[other], return_counts=True)
        for v, k in zip(values, counts, strict=True):
            tally[int(v)] = tally.get(int(v), 0) - int(k)
    return max(tally, key=tally.get) if tally else 1


def _spread_sides(side_of, ends, in_crystal, lattice: str, d_nn: float, skip=None,
                  rounds: int = 4) -> None:  # fmt: skip
    """Give atoms the template matching could not place (cores, and in diamond the
    atoms of a fault) the sublattice most of their bonds say they are on. In diamond every
    bond joins the two sublattices. In hcp a bond within a layer joins atoms of one
    sublattice and a bond to the next layer joins the two; atoms of a stacking fault
    (``skip``) are on neither."""
    length = np.linalg.norm(in_crystal, axis=1)
    bond = length < 1.25 * d_nn
    if lattice == "hcp":
        flips = np.abs(in_crystal[:, 2]) > 0.5 * d_nn
    else:
        flips = np.ones(len(length), bool)
    u = np.concatenate([ends[bond, 0], ends[bond, 1]])
    v = np.concatenate([ends[bond, 1], ends[bond, 0]])
    flip = np.concatenate([flips[bond], flips[bond]])
    for _ in range(rounds):
        take = (side_of[u] < 0) & (side_of[v] >= 0)
        if skip is not None:
            take &= ~skip[u]
        if not take.any():
            return
        said = np.where(flip[take], 1 - side_of[v[take]], side_of[v[take]])
        score = np.zeros(len(side_of))
        count = np.zeros(len(side_of))
        np.add.at(score, u[take], np.where(said == 1, 1.0, -1.0))
        np.add.at(count, u[take], 1.0)
        new = count > 0
        side_of[new] = (score[new] > 0).astype(np.int64)
    # a bond that contradicts what was found (the same sublattice at both ends of a
    # bond that should join the two, or the reverse) means one end is wrong: in a core
    # that happens, and an atom on the wrong sublattice forces wrong vectors on all
    # its edges. Both ends are left unknown; their edges take the nearest vector of
    # either kind.
    a0, a1 = ends[bond, 0], ends[bond, 1]
    known = (side_of[a0] >= 0) & (side_of[a1] >= 0)
    differ = side_of[a0] != side_of[a1]
    wrong = known & (differ != flips[bond])
    side_of[a0[wrong]] = -1
    side_of[a1[wrong]] = -1


# ---------------------------------------------------------------------------
# Smoothing
# ---------------------------------------------------------------------------
def smooth_line(points: np.ndarray, kind: str, passes: int = 12) -> np.ndarray:
    """Smooth a polyline by moving each point halfway to the middle of its two
    neighbours, ``passes`` times: this removes the zig-zag from tetrahedron to
    tetrahedron, which would otherwise be counted as length. Open lines keep their
    ends; ``periodic`` lines end one cell translation from where they start and stay
    that way. (A loop shrinks a little: about 1 % for one of a hundred points.)"""
    p = np.asarray(points, float).copy()
    n = len(p)
    if passes <= 0 or n < 3:
        return p
    wrap = kind in ("loop", "periodic")
    if not wrap:
        for _ in range(passes):
            p[1:-1] += 0.5 * (0.5 * (p[:-2] + p[2:]) - p[1:-1])
        return p
    shift = p[-1] - p[0]
    body = p[:-1]  # the last point of a wrapped line repeats the first
    if len(body) < 3:
        return p
    for _ in range(passes):
        before = np.roll(body, 1, axis=0)
        after = np.roll(body, -1, axis=0)
        before[0] -= shift
        after[-1] += shift
        body = body + 0.5 * (0.5 * (before + after) - body)
    return np.vstack([body, body[:1] + shift])


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------
def find_dislocations(
    atoms, *, lattice: str | None = None, a: float | None = None, threshold: float = 4.0,
    min_grain: int = 50, min_faces: int = 12, smooth: int = 12, max_atoms: int = 300_000,
    partials: bool = True, progress=None, cancelled=None,
) -> DislocationResult:  # fmt: skip
    """Find the dislocation lines in ``atoms`` (an ASE Atoms or LumaCryst Structure).

    ``lattice`` is "fcc", "bcc", "hcp" or "diamond" (default: whichever most atoms
    have); ``a`` its lattice constant in Å (default: from the nearest-neighbour
    distance; the c of an hcp crystal is always measured).
    ``threshold`` (degrees) and ``min_grain`` (atoms) define the grains, as in grain
    segmentation. Loops and stubs of fewer than ``min_faces`` triangles are noise
    from the cores and are dropped. ``smooth`` is the number of smoothing passes.
    ``partials`` (fcc): let edges at a stacking fault carry the fault's shift, so that
    partial dislocations are found as lines of their own; without it a dissociated
    dislocation is reported as the one perfect dislocation it adds up to.
    """
    from lumacryst.analysis import grains, ptm
    from lumacryst.analysis.surface_mesh import (
        SurfaceMeshError,
        home_tetrahedra,
        periodic_delaunay,
    )  # fmt: skip

    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    n = len(atoms)
    if n < 20:
        raise DislocationError("too few atoms to look for dislocations in")
    if n > max_atoms:
        raise DislocationError(f"{n} atoms is past the {max_atoms} this analyses in reasonable "
                               "time; cut out the region of interest first")  # fmt: skip
    if lattice is not None and lattice not in LATTICES:
        raise DislocationError(f"lattice {lattice!r} is not known; there is {', '.join(LATTICES)}")
    notes: list[str] = []

    # 1. structure, orientation, grains
    def structures(kinds):
        try:
            return ptm.classify(atoms, kinds=kinds, orientations=True,
                                progress=progress, cancelled=cancelled)  # fmt: skip
        except ptm.PtmError as e:
            raise DislocationError(str(e)) from e

    if lattice == "diamond":
        report = structures(("cubic diamond", "hex diamond"))
    else:
        report = structures(("fcc", "hcp", "bcc"))
    names = report.names().astype(str)
    if lattice is None:
        counts = {kind: int((names == _KIND[kind]).sum()) for kind in ("fcc", "bcc", "hcp")}
        lattice = max(counts, key=counts.get)
        if counts[lattice] < max(20, n // 10):
            # nothing close-packed or bcc: a diamond lattice has four neighbours and
            # is matched with templates of its own
            other = structures(("cubic diamond", "hex diamond"))
            found = int((other.names().astype(str) == "cubic diamond").sum())
            if found > counts[lattice]:
                report, names, lattice = other, other.names().astype(str), "diamond"
            elif counts[lattice] == 0:
                raise DislocationError("no fcc, bcc, hcp or diamond crystal was found")
    good = names == _KIND[lattice]
    if good.sum() < 20:
        raise DislocationError(f"hardly any atom has the {lattice} structure")
    fault_kind = _FAULT.get(lattice)
    faulted = (names == fault_kind) if fault_kind else np.zeros(n, bool)
    n_fault = int(faulted.sum())
    if fault_kind and n_fault > max(10, n // 200):
        notes.append(
            f"{n_fault} atoms are {fault_kind} (stacking faults or twins)."
            + (
                ""
                if partials
                else " A dislocation split into partials is reported as "
                "the one perfect dislocation it adds up to."
            )
        )
    seeds = good
    if fault_kind and partials and n_fault:
        # A plane with faulted planes on both sides (the middle plane of an extrinsic
        # fault, inside an interstitial Frank loop) is fcc in the twinned orientation:
        # left as a grain of its own, the edge of the fault would read as a grain
        # boundary and its partial would go unseen. Such atoms take the orientation of
        # the crystal round them, as core atoms do.
        from lumacryst.core.neighbors import neighbor_list

        d_first = _nearest_distance(atoms, good, lattice)
        i, j = neighbor_list("ij", atoms, d_first * (1 + _SECOND.get(lattice, 1.2)) / 2)
        faulted_neighbours = np.bincount(i[faulted[j]], minlength=n)
        sandwiched = good & (faulted_neighbours >= 6)
        if sandwiched.any():
            seeds = good & ~sandwiched
    hexagonal = lattice == "hcp"
    sym = grains._hexagonal_quaternions() if hexagonal else grains._cubic_quaternions()
    try:
        seg = grains.segment(atoms, report.orientation, seeds, threshold=threshold,
                             min_size=min_grain, adopt=False, symmetry=sym)  # fmt: skip
    except grains.GrainError as e:
        raise DislocationError(str(e)) from e
    if not seg.grains:
        raise DislocationError("no grain is large enough to analyse")
    grain = seg.labels.copy()
    n_grains = len(seg.grains)

    # every atom's orientation as the symmetry equivalent nearest its grain's mean,
    # so that all atoms of a grain describe vectors in the same crystal axes
    quats = np.asarray(report.orientation, float)
    means = np.array([g.orientation for g in seg.grains])
    frames = np.zeros((n, 3, 3))
    inside = grain >= 0
    if inside.any():
        cand = grains._quat_multiply(sym[None, :, :], quats[inside][:, None, :])
        dots = np.abs(np.einsum("msk,mk->ms", cand, means[grain[inside]]))
        chosen = np.argmax(dots, axis=1)
        best = cand[np.arange(len(cand)), chosen]
        frames[inside] = _matrices(best)
    grain_frames = _matrices(means)
    # which of the two sublattices each atom is on (hcp, diamond), in its grain's axes:
    # what the template matching found, turned by the rotation just applied
    side_of = np.full(n, -1, np.int64)
    if lattice in ("hcp", "diamond") and inside.any() and len(report.variant) == n:
        turned = ~ptm.own_symmetry(_KIND[lattice])[chosen]
        side_of[inside] = report.variant[inside].astype(bool) ^ turned

    # 2. triangulation, as a complex that repeats with the cell: its edges, faces and
    # tetrahedra are counted once, and a vertex is an atom plus a cell translation
    pos = np.asarray(atoms.get_positions(wrap=True), float)
    a = float(a) if a else _nearest_distance(atoms, good, lattice) / _NEAREST[lattice]
    if a <= 0:
        raise DislocationError("the lattice constant must be positive")
    d_nn = a * _NEAREST[lattice]
    try:
        points, owner, tri, inv = periodic_delaunay(atoms, 4.0 * d_nn)
    except SurfaceMeshError as e:
        raise DislocationError(str(e)) from e
    if cancelled and cancelled():
        raise DislocationError("cancelled")
    pbc = np.asarray(atoms.pbc, bool)
    cell = np.asarray(atoms.cell.array, float)
    all_tets = tri.simplices.astype(np.int64)
    tets = all_tets[home_tetrahedra(points, all_tets, inv, pbc)]
    n_tets = len(tets)
    own = owner[tets]  # (T, 4)
    if inv is not None:
        image = np.rint((points - pos[owner]) @ inv).astype(np.int64)[tets]  # (T, 4, 3)
    else:
        image = np.zeros((n_tets, 4, 3), np.int64)
    corners = points[tets]

    # edges: (atom i, atom j, translation of j) with i < j, or a positive translation
    slots = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    ei, ej = own[:, slots[:, 0]], own[:, slots[:, 1]]  # (T, 6)
    es = image[:, slots[:, 1]] - image[:, slots[:, 0]]  # (T, 6, 3)
    first = np.sign(es[..., 0] * 9 + es[..., 1] * 3 + es[..., 2])  # sign of the first nonzero
    flip = (ei > ej) | ((ei == ej) & (first < 0))
    rows = np.concatenate([
        np.where(flip, ej, ei)[..., None], np.where(flip, ei, ej)[..., None],
        np.where(flip[..., None], -es, es),
    ], axis=-1).reshape(-1, 5)  # fmt: skip
    edges, edge_of = np.unique(rows, axis=0, return_inverse=True)
    edge_of = edge_of.reshape(n_tets, 6)
    edge_sign = np.where(flip, -1, 1)
    span = pos[edges[:, 1]] + edges[:, 2:] @ cell - pos[edges[:, 0]]
    # edges long enough to be the triangulation's own, not across a hole. Diamond is
    # an open structure: its tetrahedra reach the third neighbours (1.9 bond lengths)
    # even when perfect, and further in a core
    short = np.linalg.norm(span, axis=1) < (2.5 if lattice == "diamond" else 2.0) * d_nn

    # 3. atoms without a grain take the grain and orientation of their neighbours
    _adopt(grain, frames, edges[short, 0], edges[short, 1], n_grains)

    g0, g1 = grain[edges[:, 0]], grain[edges[:, 1]]
    valid = short & (g0 >= 0) & (g0 == g1)
    vectors = np.zeros((len(edges), 3), np.int64)
    # edges that touch a stacking fault, which may carry its shift. The fault runs on
    # to the partial that bounds it through atoms too distorted to be given any
    # structure, so those next to fault atoms count as part of it (a core with no
    # fault beside it does not, and stays one perfect dislocation).
    at_fault_atom = faulted.copy()
    if partials and faulted.any():
        unnamed = ~good & ~faulted
        u, v = edges[short, 0], edges[short, 1]
        for _ in range(3):
            grow = np.zeros(n, bool)
            grow[u[at_fault_atom[v]]] = True
            grow[v[at_fault_atom[u]]] = True
            grow &= unnamed & ~at_fault_atom
            if not grow.any():
                break
            at_fault_atom |= grow
    fine = valid & (at_fault_atom[edges[:, 0]] | at_fault_atom[edges[:, 1]]) & bool(partials)
    c = 0.0
    #: per edge, for lattices with two sublattices: 0 the same one at both ends, 1 and
    #: 2 across (one way and the other), 3 not known
    across = np.full(len(edges), 3, np.int64)
    first_kind = 1
    if valid.any():
        mean_frame = 0.5 * (frames[edges[valid, 0]] + frames[edges[valid, 1]])
        in_crystal = np.einsum("eij,ej->ei", mean_frame, span[valid])
        at_fault = fine[valid]
        if lattice in ("hcp", "diamond"):
            if lattice == "hcp":
                a, c = _hexagonal_constants(in_crystal[~at_fault], a)
            _spread_sides(side_of, edges[valid], in_crystal, lattice, a * _NEAREST[lattice],
                          faulted if lattice == "hcp" else None)  # fmt: skip
            s0, s1 = side_of[edges[valid, 0]], side_of[edges[valid, 1]]
            known = (s0 >= 0) & (s1 >= 0)
            how = np.where(~known, 3, np.where(s0 == s1, 0, np.where(s0 < s1, 1, 2)))
            across[valid] = how
            if lattice == "hcp":
                free = nearest_hexagonal_vector(in_crystal, a, c, at_fault)
                first_kind = _vote(_hexagonal_kind(free)[1], how, at_fault)
                vectors[valid] = nearest_hexagonal_vector(in_crystal, a, c, at_fault, how,
                                                          first_kind)  # fmt: skip
            else:
                quarters = 4.0 * in_crystal / a
                free = _nearest_diamond(quarters)
                first_kind = _vote((free // 3).sum(axis=1) % 4, how, at_fault)
                vectors[valid] = nearest_diamond_vector(quarters, at_fault, how, first_kind)
        else:
            scale = _SCALE[lattice]
            found = (scale // 2) * nearest_lattice_vector(2.0 * in_crystal / a, lattice)
            if at_fault.any():
                found[at_fault] = nearest_fault_vector(2.0 * in_crystal[at_fault] / a)
            vectors[valid] = found
    crystal_axes = _hexagonal_cell(1.0, c / a) if lattice == "hcp" else np.eye(3)

    def may_have(e: int, vector) -> bool:
        return _allowed(vector, bool(fine[e]), lattice, int(across[e]), first_kind)

    # 4. faces. Going anticlockwise round a face, seen from outside its tetrahedron,
    # the lattice vectors add up to minus the Burgers vector of the line leaving
    # through it. The sign goes with the direction: the same line followed the
    # other way has the opposite vector.
    slot_of = {(int(x), int(y)): k for k, (x, y) in enumerate(slots)}
    others = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    face_edges = np.zeros((n_tets, 4, 3), np.int64)
    face_coef = np.zeros((n_tets, 4, 3), np.int64)
    face_centre = np.zeros((n_tets, 4, 3))
    for k, (ia, ib, ic) in enumerate(others):
        pa, pb, pc = corners[:, ia], corners[:, ib], corners[:, ic]
        normal = np.cross(pb - pa, pc - pa)
        outward = np.where(np.einsum("ti,ti->t", normal, pa - corners[:, k]) > 0, 1, -1)
        for m, (x, y) in enumerate(((ia, ib), (ib, ic), (ic, ia))):
            slot = slot_of[(min(x, y), max(x, y))]
            direction = 1 if x < y else -1
            face_edges[:, k, m] = edge_of[:, slot]
            face_coef[:, k, m] = -outward * direction * edge_sign[:, slot]
        face_centre[:, k] = (pa + pb + pc) / 3.0
    flat_edges = face_edges.reshape(-1, 3)
    order = np.argsort(flat_edges, axis=1)
    _, where, face_of, uses = np.unique(np.take_along_axis(flat_edges, order, axis=1), axis=0,
                                        return_index=True, return_inverse=True,
                                        return_counts=True)  # fmt: skip
    face_of = face_of.reshape(-1)
    n_faces = len(where)
    f_edges = flat_edges[where]  # (F, 3) edges of each face, as its first tetrahedron has them
    f_coef = face_coef.reshape(-1, 3)[where]
    # a face is seen from its first tetrahedron; from the second the sign is opposite
    is_first = np.zeros(n_tets * 4, bool)
    is_first[where] = True
    side = np.where(is_first, 1, -1).reshape(n_tets, 4)
    face_of = face_of.reshape(n_tets, 4)
    f_valid = valid[f_edges].all(axis=1) & (uses <= 2)
    burgers = np.einsum("fm,fmi->fi", f_coef, vectors[f_edges])
    burgers[~f_valid] = 0
    # the tetrahedron on the other side of each face
    occ = np.full((n_faces, 2), -1, np.int64)
    flat_face = face_of.reshape(-1)
    occ[flat_face[where], 0] = where
    second = np.nonzero(~is_first)[0]
    occ[flat_face[second], 1] = second

    # 5. an edge whose vector was rounded the wrong way (thermal noise, a core) puts
    # a small loop round itself. Changing one edge's vector by a lattice vector
    # changes no Burgers circuit that does not pass next to it, so each edge takes
    # the vector that leaves the fewest of its faces pierced.
    _settle(vectors, burgers, f_edges, f_coef, f_valid, valid,
            may_have if lattice != "bcc" else None)  # fmt: skip
    if cancelled and cancelled():
        raise DislocationError("cancelled")

    # 6. follow the lines
    pierced = burgers[face_of].any(axis=2)  # (T, 4)
    degree = pierced.sum(axis=1)
    seen = np.zeros(pierced.shape, bool)
    centroid = corners.mean(axis=1)
    raw: list[tuple[np.ndarray, np.ndarray, str, int, int, int]] = []

    def follow(t: int, k: int, from_node: bool):
        b = side[t, k] * burgers[face_of[t, k]]
        offset = np.zeros(3)
        path = [centroid[t]] if from_node else []
        start, origin = (t, k), t
        faces, kind, last = 0, "open", -1
        while True:
            seen[t, k] = True
            faces += 1
            here = face_centre[t, k] + offset
            path.append(here)
            pair = occ[face_of[t, k]]
            other = int(pair[1] if pair[0] == t * 4 + k else pair[0])
            if other < 0:
                break
            t2, k2 = divmod(other, 4)
            seen[t2, k2] = True
            offset = here - face_centre[t2, k2]
            last = t2
            if degree[t2] != 2:
                path.append(centroid[t2] + offset)
                break
            k3 = [j for j in np.nonzero(pierced[t2])[0] if j != k2]
            t, k = t2, int(k3[0])
            if (t, k) == start:
                kind = "loop" if np.linalg.norm(offset) < 1e-6 else "periodic"
                path.append(face_centre[t, k] + offset)
                break
        return np.array(path), b, kind, faces, origin, last

    members = np.nonzero(degree > 0)[0]
    for wanted in (False, True):  # lines from junctions and ends first, then closed ones
        for t in members[(degree[members] == 2) == wanted]:
            for k in np.nonzero(pierced[t])[0]:
                if not seen[t, k]:
                    raw.append(follow(int(t), int(k), not wanted))
                    if wanted:
                        seen[t] |= pierced[t]

    # 7. drop the noise, smooth, and name what is left. Lines that meet at a junction
    # are kept or dropped together, so that a real line is not cut where a stub joins.
    parent = list(range(len(raw)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    at_node: dict[int, int] = {}
    for i, (_, _, kind, _, origin, last) in enumerate(raw):
        if kind != "open":
            continue
        for node in (origin, last):
            if node >= 0 and degree[node] > 2:
                parent[root(i)] = root(at_node.setdefault(node, i))
    size: dict[int, int] = {}
    keep_all: set[int] = set()
    for i, (_, _, kind, faces, _, _) in enumerate(raw):
        size[root(i)] = size.get(root(i), 0) + faces
        if kind == "periodic":
            keep_all.add(root(i))
    lines: list[DislocationLine] = []
    dropped = 0
    for i, (path, b, kind, faces, origin, _) in enumerate(raw):
        if size[root(i)] < min_faces and root(i) not in keep_all:
            dropped += 1
            continue
        g = int(grain[own[origin, 0]])
        vector = b / float(_SCALE[lattice])
        # (hcp: along a1, a2, c; turned into the crystal's Cartesian axes for space)
        lab = a * (grain_frames[g].T @ (vector @ crystal_axes)) if g >= 0 else np.zeros(3)
        lines.append(DislocationLine(smooth_line(path, kind, smooth), vector, lab, kind, g,
                                     faces, lattice))  # fmt: skip
    lines.sort(key=lambda line: -line.length)
    volume = float(abs(np.linalg.det(cell))) if inv is not None else 0.0
    if volume and not pbc.all():
        notes.append("The density divides by the volume of the whole cell, vacuum included.")
    return DislocationResult(lines, lattice, a, volume, n, n_grains, dropped, good, notes, c)


def _settle(vectors, burgers, f_edges, f_coef, f_valid, e_valid, may_have=None) -> int:
    """Change edge vectors, one at a time, wherever that leaves fewer faces pierced.
    Updates ``vectors`` and ``burgers`` in place; returns the number of changes.
    ``may_have(edge, vector)``: a change is made only if the edge may have the new
    vector (see :func:`_allowed`)."""
    faces = np.nonzero(f_valid)[0]
    entry_edge = f_edges[faces].reshape(-1)
    entry_face = np.repeat(faces, 3)
    entry_coef = f_coef[faces].reshape(-1)
    order = np.argsort(entry_edge, kind="stable")
    entry_edge, entry_face, entry_coef = entry_edge[order], entry_face[order], entry_coef[order]
    starts = np.searchsorted(entry_edge, np.arange(len(vectors) + 1))
    queue = list(np.unique(f_edges[faces[burgers[faces].any(axis=1)]]))
    queued = set(queue)
    changes = 0
    while queue:
        e = int(queue.pop())
        queued.discard(e)
        if not e_valid[e]:
            continue
        lo, hi = starts[e], starts[e + 1]
        fs, cs = entry_face[lo:hi], entry_coef[lo:hi]
        seen_here = cs[:, None] * burgers[fs]
        nonzero = seen_here.any(axis=1)
        idle = int((~nonzero).sum())
        if int(nonzero.sum()) <= idle:
            continue
        values, counts = np.unique(seen_here[nonzero], axis=0, return_counts=True)
        best = int(np.argmax(counts))
        if counts[best] <= idle:
            continue
        delta = -values[best]
        if may_have is not None and not may_have(e, vectors[e] + delta):
            continue
        vectors[e] += delta
        burgers[fs] += cs[:, None] * delta
        changes += 1
        for other in np.unique(f_edges[fs]):
            if other not in queued:
                queued.add(int(other))
                queue.append(int(other))
    return changes


def _matrices(quaternions: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.asarray(quaternions, float).reshape(-1, 4)).as_matrix()


#: Neighbours averaged over to get the nearest-neighbour distance, and that average
#: in units of the distance. bcc takes both its shells (8 at 1 and 6 at 2/√3), which
#: thermal motion mixes; fcc its first.
_SHELL = {"fcc": (12, 1.0), "bcc": (14, (8 + 6 * 2 / np.sqrt(3.0)) / 14), "hcp": (12, 1.0),
          "diamond": (4, 1.0)}  # fmt: skip


def _hexagonal_constants(in_crystal: np.ndarray, guess: float) -> tuple[float, float]:
    """a and c of an hcp crystal from its bonds, given in the crystal's axes (c along
    z). The six neighbours in the layer are a apart; the six in the layers above and
    below are c/2 up or down. ``guess`` is the mean first-neighbour distance."""
    length = np.linalg.norm(in_crystal, axis=1)
    near = length < 1.25 * guess
    height = np.abs(in_crystal[:, 2])
    flat = near & (height < 0.25 * guess)
    steep = near & (height > 0.5 * guess)
    if flat.sum() < 6 or steep.sum() < 6:
        return float(guess), float(guess) * np.sqrt(8.0 / 3.0)
    return float(np.median(length[flat])), float(2.0 * np.median(height[steep]))


def _nearest_distance(atoms, good: np.ndarray, lattice: str) -> float:
    """Nearest-neighbour distance of the crystal, from the mean distance to each
    atom's first neighbours. (The distance to the *nearest* one would do for a cold
    crystal, but thermal motion always brings one of twelve closer: at 0.1 Å that
    reads 7 % short.)"""
    from scipy.spatial import cKDTree

    count, ratio = _SHELL[lattice]
    pos = np.asarray(atoms.get_positions(wrap=True), float)
    cell = np.asarray(atoms.cell.array, float)
    pbc = np.asarray(atoms.pbc, bool)
    points = [pos]
    if pbc.any() and abs(np.linalg.det(cell)) > 1e-9:
        for s in np.ndindex(3, 3, 3):
            s = np.array(s) - 1
            if s.any() and not np.any((s != 0) & ~pbc):
                points.append(pos + s @ cell)
    points = np.vstack(points)
    picked = np.nonzero(good)[0]
    if len(picked) > 20000:
        picked = picked[:: len(picked) // 20000 + 1]
    k = min(count + 1, len(points))
    d, _ = cKDTree(points).query(pos[picked], k=k)
    full = np.isfinite(d).all(axis=1)
    if k < count + 1 or not full.any():
        raise DislocationError("too few atoms to find the lattice constant from")
    # the median over atoms leaves out those at a surface or a core
    return float(np.median(d[full, 1:].mean(axis=1)) / ratio)


def _adopt(grain, frames, u, v, n_grains: int, rounds: int = 4) -> None:
    """Give atoms that are in no grain the grain most of their neighbours are in, and
    the mean orientation of those neighbours. ``u``, ``v`` are the ends of the bonds.
    Works outwards from the grains, ``rounds`` layers deep."""
    a = np.concatenate([u, v])
    b = np.concatenate([v, u])
    for _ in range(rounds):
        take = (grain[a] < 0) & (grain[b] >= 0)
        if not take.any():
            return
        who, source = a[take], b[take]
        votes, counts = np.unique(who * n_grains + grain[source], return_counts=True)
        order = np.argsort(counts, kind="stable")  # the last vote for an atom is its largest
        chosen = np.full(len(grain), -1, np.int64)
        chosen[votes[order] // n_grains] = votes[order] % n_grains
        agree = grain[source] == chosen[who]
        total = np.zeros_like(frames)
        number = np.zeros(len(grain))
        np.add.at(total, who[agree], frames[source[agree]])
        np.add.at(number, who[agree], 1.0)
        new = number > 0
        frames[new] = total[new] / number[new, None, None]
        grain[new] = chosen[new]
