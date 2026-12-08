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

It knows fcc and bcc lattices. Partials in bcc and hcp crystals are not looked for,
and a twin boundary is a grain boundary here, not a fault.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np

LATTICES = ("fcc", "bcc")

#: Edge and Burgers vectors are whole numbers in units of a / _SCALE: sixths for fcc,
#: so that lattice vectors (multiples of ½) and Shockley shifts (⅙<112>) both fit.
_SCALE = {"fcc": 6, "bcc": 2}

#: The eight stacking-fault shifts of fcc in units of a/6: (s1, s2, −2·s3) lies in the
#: plane (s1 s2 s3), and the three ⅙<112> of a plane differ by lattice vectors.
_SHIFTS = np.array([(s1, s2, -2 * s3) for s1 in (1, -1) for s2 in (1, -1) for s3 in (1, -1)])

#: What a Burgers vector of each family is called.
NAMES = {
    "fcc": {"½<110>": "perfect", "⅙<112>": "Shockley partial", "⅓<111>": "Frank partial",
            "⅙<110>": "stair-rod", "⅓<100>": "Hirth"},
    "bcc": {"½<111>": "perfect", "<100>": "perfect"},
}  # fmt: skip

#: Nearest-neighbour distance in units of the cubic lattice constant.
_NEAREST = {"fcc": 1.0 / np.sqrt(2.0), "bcc": np.sqrt(3.0) / 2.0}


class DislocationError(ValueError):
    """The dislocations cannot be found."""


@dataclass
class DislocationLine:
    points: np.ndarray  # (M, 3) Å, not wrapped into the cell
    #: In crystal axes, in units of the lattice constant. Which of the equivalent cube
    #: axes is called x is the template matching's choice, so this says which family
    #: the vector is of; its direction in space is ``burgers_lab``.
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
        return family(self.burgers)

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

    @property
    def total_length(self) -> float:
        return float(sum(line.length for line in self.lines))

    @property
    def density(self) -> float:
        """Line length per volume in m⁻² (0 without a cell volume)."""
        return self.total_length / self.volume * 1e20 if self.volume > 0 else 0.0

    def by_family(self) -> dict[str, tuple[int, float]]:
        """Burgers vector family → (number of lines, total length in Å)."""
        out: dict[str, tuple[int, float]] = {}
        for line in self.lines:
            count, length = out.get(line.family, (0, 0.0))
            out[line.family] = (count + 1, length + line.length)
        return dict(sorted(out.items(), key=lambda kv: -kv[1][1]))

    def summary(self) -> str:
        if not self.lines:
            head = f"No dislocations in {self.n_atoms} atoms ({self.lattice}, a = {self.a:.3f} Å)"
            return "\n".join([head, *self.notes])
        lines = [f"{len(self.lines)} dislocation line(s), {self.total_length:.1f} Å in all "
                 f"({self.lattice}, a = {self.a:.3f} Å, {self.n_grains} grain(s))"]  # fmt: skip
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

    ``lattice`` is "fcc" or "bcc" (default: whichever most atoms have); ``a`` its
    lattice constant in Å (default: from the nearest-neighbour distance).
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
    try:
        report = ptm.classify(atoms, kinds=("fcc", "hcp", "bcc"), orientations=True,
                              progress=progress, cancelled=cancelled)  # fmt: skip
    except ptm.PtmError as e:
        raise DislocationError(str(e)) from e
    names = report.names().astype(str)
    if lattice is None:
        counts = {kind: int((names == kind).sum()) for kind in LATTICES}
        lattice = max(counts, key=counts.get)
        if counts[lattice] == 0:
            hcp = int((names == "hcp").sum())
            raise DislocationError(
                "no fcc or bcc crystal was found"
                + (" (the atoms are hcp, which this does not analyse yet)" if hcp > n // 2 else "")
            )
    good = names == lattice
    if good.sum() < 20:
        raise DislocationError(f"hardly any atom has the {lattice} structure")
    faulted = (names == "hcp") if lattice == "fcc" else np.zeros(n, bool)
    n_hcp = int(faulted.sum())
    if lattice == "fcc" and n_hcp > max(10, n // 200):
        notes.append(
            f"{n_hcp} atoms are hcp (stacking faults or twins)."
            + (
                ""
                if partials
                else " A dislocation split into partials is reported as "
                "the one perfect dislocation it adds up to."
            )
        )
    try:
        seg = grains.segment(atoms, report.orientation, good, threshold=threshold,
                             min_size=min_grain, adopt=False)  # fmt: skip
    except grains.GrainError as e:
        raise DislocationError(str(e)) from e
    if not seg.grains:
        raise DislocationError("no grain is large enough to analyse")
    grain = seg.labels.copy()
    n_grains = len(seg.grains)

    # every atom's orientation as the symmetry equivalent nearest its grain's mean,
    # so that all atoms of a grain describe vectors in the same crystal axes
    sym = grains._cubic_quaternions()
    quats = np.asarray(report.orientation, float)
    means = np.array([g.orientation for g in seg.grains])
    frames = np.zeros((n, 3, 3))
    inside = grain >= 0
    if inside.any():
        cand = grains._quat_multiply(sym[None, :, :], quats[inside][:, None, :])
        dots = np.abs(np.einsum("msk,mk->ms", cand, means[grain[inside]]))
        best = cand[np.arange(len(cand)), np.argmax(dots, axis=1)]
        frames[inside] = _matrices(best)
    grain_frames = _matrices(means)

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
    short = np.linalg.norm(span, axis=1) < 2.0 * d_nn

    # 3. atoms without a grain take the grain and orientation of their neighbours
    _adopt(grain, frames, edges[short, 0], edges[short, 1], n_grains)

    g0, g1 = grain[edges[:, 0]], grain[edges[:, 1]]
    valid = short & (g0 >= 0) & (g0 == g1)
    vectors = np.zeros((len(edges), 3), np.int64)
    # edges that touch a stacking fault, which may carry its shift
    fine = valid & (faulted[edges[:, 0]] | faulted[edges[:, 1]]) & bool(partials)
    if valid.any():
        mean_frame = 0.5 * (frames[edges[valid, 0]] + frames[edges[valid, 1]])
        in_crystal = np.einsum("eij,ej->ei", mean_frame, span[valid])
        scale = _SCALE[lattice]
        vectors[valid] = (scale // 2) * nearest_lattice_vector(2.0 * in_crystal / a, lattice)
        if fine.any():
            at_fault = fine[valid]
            found = vectors[valid]
            found[at_fault] = nearest_fault_vector(2.0 * in_crystal[at_fault] / a)
            vectors[valid] = found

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
    _settle(vectors, burgers, f_edges, f_coef, f_valid, valid, fine if lattice == "fcc" else None)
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
        lab = a * (grain_frames[g].T @ vector) if g >= 0 else np.zeros(3)
        lines.append(DislocationLine(smooth_line(path, kind, smooth), vector, lab, kind, g,
                                     faces, lattice))  # fmt: skip
    lines.sort(key=lambda line: -line.length)
    volume = float(abs(np.linalg.det(cell))) if inv is not None else 0.0
    if volume and not pbc.all():
        notes.append("The density divides by the volume of the whole cell, vacuum included.")
    return DislocationResult(lines, lattice, a, volume, n, n_grains, dropped, good, notes)


def _settle(vectors, burgers, f_edges, f_coef, f_valid, e_valid, fine=None) -> int:
    """Change edge vectors, one at a time, wherever that leaves fewer faces pierced.
    Updates ``vectors`` and ``burgers`` in place; returns the number of changes.
    ``fine`` (fcc, vectors in sixths): which edges touch a stacking fault; a change is
    made only if the edge may have the new vector (see :func:`admissible`)."""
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
        if fine is not None and not admissible(vectors[e] + delta, bool(fine[e])):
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
_SHELL = {"fcc": (12, 1.0), "bcc": (14, (8 + 6 * 2 / np.sqrt(3.0)) / 14)}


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
