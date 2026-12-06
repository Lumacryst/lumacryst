"""Polyhedral template matching (N02).

Classifies each atom by matching the shape of its neighbour polyhedron against
templates of the known structures, after Larsen, Schmidt & Schiøtz,
*Modelling Simul. Mater. Sci. Eng.* **24**, 055007 (2016), arXiv:1603.05143.

Why it exists next to common neighbour analysis, which is already wrapped in
:mod:`lumacryst.analysis.structure_id`: CNA decides from a cutoff and a count of
shared neighbours, so thermal displacement eventually breaks it — measurably, in
``validation/structure_id.py``, it falls from 100 % to 4.6 % between 0.10 Å and
0.25 Å of displacement in copper. PTM instead asks which template the
neighbourhood is *closest* to after the best rotation and scale, so it degrades
gracefully, and it falls out of the same calculation that it also gives you:

* the **local lattice orientation**, as a quaternion, which is what makes grain
  segmentation and misorientation maps possible;
* the **local elastic strain**, from the deformation gradient that carries the
  template onto the real neighbourhood.

**Clean-room, and one deliberate departure from the paper.** This is written from
the paper, never from OVITO, which is GPL. The paper's own contribution is partly
a graph canonical form (a Weinberg vector of the planar neighbour graph) used to
find the correspondence between neighbours and template points in one step. Here
the correspondence comes instead from a rotation-invariant descriptor per
neighbour, matched by the Hungarian algorithm and refined by alternating with
Kabsch rotation — the same machinery C09 already uses to compare molecules. The
classification, the RMSD criterion, the orientations and the strains are the
paper's; the correspondence search is not, so this is slower than OVITO's and is
not expected to be bit-identical at the margin. Where it differs from the paper's
description, the paper is right and this is a bug.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cache
from typing import ClassVar

import numpy as np

from lumacryst.analysis.compare import kabsch

log = logging.getLogger(__name__)

OTHER = "other"

#: The structures PTM knows, with how many neighbours each template uses.
#:
#: The counts are the paper's: the close-packed structures are decided by 12
#: neighbours, bcc needs its second shell too (8 + 6) because the first shell
#: alone is ambiguous, simple cubic by 6, and the diamond and graphene lattices
#: by their first and second shells together (4 + 12 and 3 + 6), since four
#: neighbours alone cannot tell cubic from hexagonal diamond.
KINDS: dict[str, int] = {
    "fcc": 12,
    "hcp": 12,
    "bcc": 14,
    "ico": 12,
    "sc": 6,
    "cubic diamond": 16,
    "hex diamond": 16,
    "graphene": 9,
}

#: Default RMSD above which no template is accepted, as a fraction of the
#: nearest-neighbour distance. The paper notes results are not sensitive to it;
#: 0.1 is the value usually used and what OVITO offers by default.
RMSD_MAX = 0.1

#: Structures whose orientation is reduced using the 24 proper rotations of the
#: cube, so two atoms in one grain report the same orientation.
_CUBIC = ("fcc", "bcc", "sc", "cubic diamond")


class PtmError(Exception):
    """PTM cannot run, with the reason the user needs."""


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
@cache
def template(kind: str) -> np.ndarray:
    """The ``KINDS[kind]`` neighbour directions of a perfect lattice, unit RMS.

    Built from a crystal ASE builds rather than from a table of coordinates
    typed in by hand: a typo in such a table is a silently wrong classification,
    whereas this is checked against the lattice itself, and the symmetry of each
    template is asserted in the tests.

    Scaled so the neighbours have unit root-mean-square length, which is what
    makes the match independent of the lattice constant — the same template
    serves copper and gold.
    """
    if kind not in KINDS:
        raise PtmError(f"no template for {kind!r}; there is {', '.join(KINDS)}")
    atoms = _perfect(kind)
    wanted = KINDS[kind]

    # Neighbours of atom 0 across the periodic boundaries, nearest first.
    centre = atoms.positions[0]
    big = atoms.repeat((5, 5, 5))
    offsets = big.positions - (centre + atoms.cell.cartesian_positions([2, 2, 2]))
    distance = np.linalg.norm(offsets, axis=1)
    order = np.argsort(distance)
    order = order[distance[order] > 1e-6][:wanted]  # drop the atom itself
    neighbours = offsets[order]

    if len(neighbours) < wanted:  # pragma: no cover - the cells above are big enough
        raise PtmError(f"could not find {wanted} neighbours for the {kind} template")
    return _unit_rms(neighbours)


@cache
def template_radius(kind: str) -> float:
    """The RMS neighbour distance of this template in a lattice of constant 1.

    Needed because :func:`template` is normalised to unit RMS, which divides out
    the *size* of the neighbourhood along with the lattice constant. Multiplying
    the unit template by ``a * template_radius(kind)`` puts it back, and that is
    what makes a volumetric strain measurable rather than silently removed.
    """
    atoms = _perfect(kind)
    centre = atoms.positions[0]
    big = atoms.repeat((5, 5, 5))
    offsets = big.positions - (centre + atoms.cell.cartesian_positions([2, 2, 2]))
    distance = np.linalg.norm(offsets, axis=1)
    order = np.argsort(distance)
    order = order[distance[order] > 1e-6][: KINDS[kind]]
    return float(np.sqrt((distance[order] ** 2).mean()))


def _perfect(kind: str):
    """A perfect crystal of each kind, from ASE."""
    from ase import Atoms
    from ase.build import bulk

    a = 1.0
    if kind == "fcc":
        return bulk("Cu", "fcc", a=a, cubic=True)
    if kind == "bcc":
        return bulk("Fe", "bcc", a=a, cubic=True)
    if kind == "hcp":
        # Ideal hcp, c/a = sqrt(8/3): anything else is a distorted template.
        return bulk("Mg", "hcp", a=a, c=a * np.sqrt(8 / 3))
    if kind == "sc":
        return bulk("Po", "sc", a=a)
    if kind == "cubic diamond":
        return bulk("Si", "diamond", a=a, cubic=True)
    if kind == "hex diamond":
        # Lonsdaleite: the wurtzite lattice with one element on both sites. ASE
        # wants two species for wurtzite, so it is built as SiC and relabelled;
        # the ideal c/a keeps all four first neighbours at the same distance.
        wz = bulk("SiC", "wurtzite", a=a, c=a * np.sqrt(8 / 3))
        wz.set_chemical_symbols(["Si"] * len(wz))
        return wz
    if kind == "graphene":
        from ase.build import graphene

        sheet = graphene(a=a, vacuum=5.0)
        return sheet
    if kind == "ico":
        # An icosahedron is not a lattice, so its template is its own vertices:
        # the 12 cyclic permutations of (0, +-1, +-phi).
        phi = (1 + np.sqrt(5)) / 2
        points = []
        for sign_a in (1, -1):
            for sign_b in (1, -1):
                points += [
                    (0.0, sign_a * 1.0, sign_b * phi),
                    (sign_a * 1.0, sign_b * phi, 0.0),
                    (sign_a * phi, 0.0, sign_b * 1.0),
                ]
        return Atoms("H13", positions=[(0.0, 0.0, 0.0), *points], cell=np.eye(3) * 50, pbc=False)
    raise PtmError(f"no lattice for {kind!r}")  # pragma: no cover


def _unit_rms(vectors: np.ndarray) -> np.ndarray:
    v = np.asarray(vectors, dtype=float)
    scale = np.sqrt((v**2).sum(axis=1).mean())
    return v / scale if scale else v


@cache
def _template_pairs(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Template point pairs (j, k) and the angle between them.

    The correspondence search below needs candidate starts, and a pair of
    template points whose angle matches a pair of real neighbours is one. This
    precomputes the angles once per template.
    """
    ref = template(kind)
    unit = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    cosines = np.clip(unit @ unit.T, -1.0, 1.0)
    j, k = np.triu_indices(len(ref), k=1)
    return np.stack([j, k], axis=1), np.arccos(cosines[j, k])


def _frame(first: np.ndarray, second: np.ndarray) -> np.ndarray | None:
    """An orthonormal frame whose rows are built from two non-parallel vectors."""
    e1 = first / (np.linalg.norm(first) or 1.0)
    rest = second - (second @ e1) * e1
    length = np.linalg.norm(rest)
    if length < 1e-9:  # the two are parallel and fix no frame
        return None
    e2 = rest / length
    return np.stack([e1, e2, np.cross(e1, e2)])


@cache
def _template_spectrum(kind: str) -> np.ndarray:
    """The sorted neighbour distances of a template, unit RMS."""
    return np.sort(np.linalg.norm(template(kind), axis=1))


def _rank_templates(neighbours: np.ndarray, kinds: tuple[str, ...]) -> list[str]:
    """Order the templates by how closely their shell distances match these.

    The same quantity that is useless inside a polyhedron is useful between
    polyhedra: every vertex of an fcc neighbourhood has the same distance
    spectrum as every other, so the spectrum cannot order the vertices, but the
    spectrum of an fcc neighbourhood is quite unlike that of a diamond one, so
    it can order the templates. Ranking by it and matching only the most
    promising few is what makes this affordable; `thorough=True` turns the
    shortcut off, and a test asserts the two agree on known structures.
    """
    scored = []
    for kind in kinds:
        need = KINDS[kind]
        if len(neighbours) < need:
            continue
        spectrum = np.sort(np.linalg.norm(_unit_rms(neighbours[:need]), axis=1))
        scored.append((float(np.abs(spectrum - _template_spectrum(kind)).mean()), kind))
    return [kind for _, kind in sorted(scored)]


# ---------------------------------------------------------------------------
# Matching one neighbourhood
# ---------------------------------------------------------------------------
def _match(neighbours: np.ndarray, kind: str, passes: int = 6, angle_tol: float = 0.35):
    """Best (rmsd, rotation, deformation) carrying ``kind``'s template onto these.

    The RMSD comes back as a fraction of the RMS neighbour distance, so it is
    comparable between structures and independent of the lattice constant.

    **Why this is a multi-start search.** The obvious shortcut -- match each
    neighbour to a template point by some rotation-invariant fingerprint, then
    refine -- fails on exactly the structures that matter, because in a perfect
    polyhedron every vertex has the *same* fingerprint: all twelve neighbours of
    an fcc atom have identical distance spectra, so the fingerprint says nothing
    and the refinement starts from an arbitrary correspondence and settles into
    a local minimum. (Measured, before this was fixed: 44 % of a perfect fcc
    crystal came back unidentified.) This is the problem the paper solves with a
    graph canonical form.

    Instead: two real neighbours and two template points at the same angle fix a
    rotation completely, so every such pair is tried as a starting point, and
    each start is refined by alternating Hungarian assignment with Kabsch
    rotation. The angle filter keeps the number of starts small -- a handful per
    template rather than every pair -- and the best RMSD over all of them is
    kept, so a local minimum in one start cannot win.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    target = _unit_rms(neighbours)
    ref = template(kind)
    if len(target) != len(ref):
        return np.inf, np.eye(3), np.arange(0)

    # The two real neighbours that fix the starting rotation: the nearest, and
    # the nearest one that is not nearly parallel to it.
    first = target[0]
    unit_first = first / (np.linalg.norm(first) or 1.0)
    cosines = np.abs(target @ unit_first) / np.maximum(np.linalg.norm(target, axis=1), 1e-12)
    others = np.flatnonzero(cosines < 0.95)
    if not len(others):  # pragma: no cover - a degenerate neighbourhood
        return np.inf, np.eye(3), np.arange(0)
    second = target[others[0]]
    real_angle = np.arccos(np.clip(unit_first @ (second / np.linalg.norm(second)), -1.0, 1.0))

    pairs, angles = _template_pairs(kind)
    close = np.flatnonzero(np.abs(angles - real_angle) < angle_tol)
    if not len(close):  # no template pair sits at that angle: wrong structure
        close = np.array([int(np.argmin(np.abs(angles - real_angle)))])

    target_frame = _frame(first, second)
    if target_frame is None:  # pragma: no cover - guarded above
        return np.inf, np.eye(3), np.arange(0)

    best_rmsd, best_rotation, best_order = np.inf, np.eye(3), np.arange(len(ref))
    for index in close:
        j, k = pairs[index]
        # Both ways round, since which real neighbour is "first" is arbitrary.
        for a, b in ((ref[j], ref[k]), (ref[k], ref[j])):
            start = _frame(a, b)
            if start is None:
                continue
            rotation = start.T @ target_frame
            order = None
            for _ in range(passes):
                rotated = ref @ rotation
                rows, cols = linear_sum_assignment(cdist(rotated, target))
                new_order = np.empty(len(ref), dtype=int)
                new_order[rows] = cols
                if order is not None and np.array_equal(new_order, order):
                    break
                order = new_order
                rotation = kabsch(ref, target[order])
                rmsd = _residual(ref @ rotation, target[order])
                if rmsd < best_rmsd:
                    best_rmsd, best_rotation, best_order = rmsd, rotation, order

    return best_rmsd, best_rotation, best_order


def _residual(rotated: np.ndarray, target: np.ndarray) -> float:
    """RMSD of a rotated template against a neighbourhood, at the best scale.

    The scale is *optimised*, not assumed. Both sets arrive normalised to unit
    RMS, but holding the scale at 1 charges a match for the neighbourhood being
    slightly larger or smaller than the template, which is not a difference in
    structure -- it is what a lattice constant or a hydrostatic strain does. The
    paper matches over rotation, scale and correspondence together.
    """
    denominator = float((rotated**2).sum())
    scale = float((target * rotated).sum() / denominator) if denominator else 1.0
    return float(np.sqrt(((scale * rotated - target) ** 2).sum(axis=1).mean()))


def _reduce_orientation(rotation: np.ndarray, kind: str) -> np.ndarray:
    """One representative of the orientation among its symmetry equivalents.

    Without this, two atoms in the same grain can report rotations that differ
    by a symmetry operation of the lattice and look like different grains, which
    would make the orientation useless for the thing it is for.
    """
    from scipy.spatial.transform import Rotation

    group = _cubic_rotations() if kind in _CUBIC else _hexagonal_rotations()
    candidates = np.einsum("nij,jk->nik", group, rotation)
    quaternions = Rotation.from_matrix(candidates).as_quat()
    # A quaternion and its negative are the same rotation; take the half with
    # w >= 0, then the one closest to the identity, which is a stable choice.
    quaternions[quaternions[:, 3] < 0] *= -1
    return quaternions[np.argmax(quaternions[:, 3])]


@cache
def _cubic_rotations() -> np.ndarray:
    """The 24 proper rotations of the cube."""
    mats = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in np.ndindex(2, 2, 2):
            m = np.zeros((3, 3))
            for row, col in enumerate(perm):
                m[row, col] = -1.0 if signs[row] else 1.0
            if np.isclose(np.linalg.det(m), 1.0):
                mats.append(m)
    return np.array(mats)


@cache
def _hexagonal_rotations() -> np.ndarray:
    """The 12 proper rotations of the hexagonal point group (D6)."""
    from scipy.spatial.transform import Rotation

    mats = []
    for k in range(6):
        about_c = Rotation.from_rotvec([0, 0, 2 * np.pi * k / 6]).as_matrix()
        mats.append(about_c)
        two_fold = Rotation.from_rotvec([np.pi, 0, 0]).as_matrix()
        mats.append(about_c @ two_fold)
    return np.array(mats)


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
@dataclass
class PtmReport:
    """What PTM found, per atom and in total."""

    labels: tuple[str, ...]
    codes: np.ndarray
    rmsd: np.ndarray
    orientation: np.ndarray  # (N, 4) quaternions, x y z w
    strain: np.ndarray  # (N, 6) Voigt, or empty when not asked for
    rmsd_max: float = RMSD_MAX
    notes: list[str] = field(default_factory=list)

    MAX_LISTED: ClassVar[int] = 10

    @property
    def n_atoms(self) -> int:
        return len(self.codes)

    @property
    def counts(self) -> dict[str, int]:
        """Atoms per label. A property, not a method, so a PtmReport and a
        StructureReport can be read the same way."""
        out = {name: 0 for name in self.labels}
        values, counts = np.unique(self.codes, return_counts=True)
        for value, count in zip(values, counts, strict=True):
            out[self.labels[int(value)]] = int(count)
        return out

    def fractions(self) -> dict[str, float]:
        total = self.n_atoms or 1
        return {k: v / total for k, v in self.counts.items()}

    def names(self) -> np.ndarray:
        return np.asarray(self.labels, dtype=object)[self.codes]

    def text(self) -> str:
        lines = [f"Polyhedral template matching over {self.n_atoms} atoms"]
        found = {k: v for k, v in self.counts.items() if v}
        for name, count in sorted(found.items(), key=lambda kv: -kv[1])[: self.MAX_LISTED]:
            lines.append(f"  {name:<18} {count:>8}  {100 * count / (self.n_atoms or 1):5.1f} %")
        identified = self.codes > 0
        if identified.any():
            lines.append(f"  mean RMSD of the identified atoms  {self.rmsd[identified].mean():.4f}")
        lines.append(f"  RMSD cutoff  {self.rmsd_max}")
        suggestion = self.suggested_cutoff()
        if suggestion is not None:
            rejected = int(np.count_nonzero(~identified))
            lines.append(
                f"  {rejected} atoms were rejected but matched a template at an RMSD "
                f"of {suggestion:.2f} or less."
            )
            lines.append(
                f"  A warmer structure has a larger RMSD throughout; try a cutoff near "
                f"{suggestion:.2f} if those atoms should count."
            )
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)

    def suggested_cutoff(self, share: float = 0.1) -> float | None:
        """A cutoff that would accept the atoms clustered just above this one.

        PTM's RMSD rises with temperature for every atom at once, so a cutoff
        that is right for a relaxed structure rejects a whole warm crystal --
        and the result is a picture of nothing but "other", which reads like a
        broken analysis rather than a threshold that wants moving. When a
        sizeable share of the atoms were rejected yet still matched a template
        reasonably well, this reports the RMSD that would take most of them in,
        so the report can say so instead of leaving the user to guess.

        Returns None when there is nothing worth suggesting.
        """
        rejected = self.rmsd[(self.codes == 0) & np.isfinite(self.rmsd)]
        if len(rejected) < max(1, share * self.n_atoms):
            return None
        near = rejected[rejected < 5 * self.rmsd_max]
        if len(near) < max(1, share * self.n_atoms):
            return None
        return float(np.ceil(np.percentile(near, 90) * 20) / 20)  # to the nearest 0.05


def classify(
    atoms,
    *,
    rmsd_max: float = RMSD_MAX,
    kinds: tuple[str, ...] | None = None,
    strain: bool = False,
    orientations: bool = True,
    thorough: bool = False,
    lattice_constants: dict[str, float] | None = None,
) -> PtmReport:
    """Match every atom's neighbourhood against the templates (N02).

    ``kinds`` limits which templates are tried, which is worth doing: trying
    only the structures that could be present is faster and removes the chance
    of a spurious match to one that could not.
    """
    if not len(atoms):
        raise PtmError("there are no atoms to classify")
    wanted = tuple(kinds) if kinds else tuple(KINDS)
    for kind in wanted:
        if kind not in KINDS:
            raise PtmError(f"no template for {kind!r}; there is {', '.join(KINDS)}")
    #: How many of the best-ranked templates to match in full. Four is well
    #: clear of the one or two that are ever plausible for a neighbourhood.
    try_best = len(wanted) if thorough else min(4, len(wanted))

    labels = (OTHER, *wanted)
    n = len(atoms)
    codes = np.zeros(n, dtype=int)
    rmsd = np.full(n, np.nan)
    quats = np.zeros((n, 4))
    quats[:, 3] = 1.0
    strains = np.zeros((n, 6)) if strain else np.zeros((0, 6))

    neighbour_lists = _neighbourhoods(atoms, max(KINDS[k] for k in wanted))
    orders: dict[int, np.ndarray] = {}
    notes: list[str] = []
    short = 0

    for i in range(n):
        offsets = neighbour_lists[i]
        best = (np.inf, 0, np.eye(3), np.arange(0))
        ranked = _rank_templates(offsets, wanted)
        short += len(wanted) - len(ranked)
        for kind in ranked[:try_best]:
            value, rotation, order = _match(offsets[: KINDS[kind]], kind)
            if value < best[0]:
                best = (value, wanted.index(kind) + 1, rotation, order)
        value, index, rotation, order = best
        if np.isfinite(value):
            rmsd[i] = value  # kept whether or not it passes, for the histogram
        if index and value <= rmsd_max:
            codes[i] = index
            orders[i] = order
            if orientations:
                quats[i] = _reduce_orientation(rotation, labels[index])

    if strain:
        strains, strain_notes = _strains(labels, codes, orders, neighbour_lists, lattice_constants)
        notes.extend(strain_notes)

    if short:
        notes.append(
            f"{short} atom-template pairs were skipped for want of neighbours "
            "(atoms at a surface have fewer)"
        )
    return PtmReport(labels, codes, rmsd, quats, strains, rmsd_max, notes)


def _neighbourhoods(atoms, most: int) -> list[np.ndarray]:
    """Each atom's nearest neighbour offsets, nearest first, across the boundaries."""
    from ase.neighborlist import NeighborList

    # A generous cutoff: enough to hold the second shell of the widest template.
    cutoff = 1.6 * _typical_spacing(atoms)
    lists = NeighborList([cutoff / 2] * len(atoms), self_interaction=False, bothways=True, skin=0.0)
    lists.update(atoms)
    cell = atoms.get_cell()
    out = []
    for i in range(len(atoms)):
        indices, offsets = lists.get_neighbors(i)
        if not len(indices):
            out.append(np.zeros((0, 3)))
            continue
        vectors = atoms.positions[indices] + offsets @ cell - atoms.positions[i]
        order = np.argsort(np.linalg.norm(vectors, axis=1))
        out.append(vectors[order][:most])
    return out


def _typical_spacing(atoms) -> float:
    """A nearest-neighbour distance for the structure, to scale the cutoff by."""
    from ase.neighborlist import neighbor_list

    guess = (atoms.get_volume() / max(len(atoms), 1)) ** (1 / 3) if atoms.cell.rank == 3 else 3.0
    try:
        distances = neighbor_list("d", atoms, cutoff=2.5 * guess)
    except Exception:
        return float(guess)
    return float(np.median(distances[distances > 1e-6])) if len(distances) else float(guess)


def _strains(labels, codes, orders, neighbour_lists, given):
    """Local elastic strain per atom, against a reference lattice constant.

    **A local strain is meaningless without a reference length**, and this is
    where the first version of this module was wrong: the templates are
    normalised to unit RMS, so a deformation gradient taken against them has its
    volumetric part divided out. Applying 2 % uniaxial tension and measuring the
    result gave 1.33 %, with -0.66 % along the two transverse axes -- the
    deviatoric part exactly, and the hydrostatic part gone. OVITO's PTM asks for
    a lattice constant per structure for the same reason.

    So: ``given`` supplies one per structure when it is known. When it is not,
    the reference is estimated as the *median* neighbourhood size among the
    atoms of that structure, which measures strain relative to the structure's
    own bulk -- what you want around a dislocation or a boundary, and what the
    note says has been done.
    """
    n = len(codes)
    strains = np.zeros((n, 6))
    notes: list[str] = []
    given = {k.lower(): float(v) for k, v in (given or {}).items()}

    for index, kind in enumerate(labels):
        if index == 0:
            continue
        members = np.flatnonzero(codes == index)
        if not len(members):
            continue
        radius = template_radius(kind)
        sizes = np.array(
            [
                np.sqrt((np.asarray(neighbour_lists[i][: KINDS[kind]]) ** 2).sum(axis=1).mean())
                for i in members
            ]
        )
        if kind.lower() in given:
            reference = given[kind.lower()] * radius
        else:
            reference = float(np.median(sizes))
            notes.append(
                f"{kind}: strain is measured against this structure's own median "
                f"spacing (a = {reference / radius:.4f} Å), since no lattice "
                "constant was given"
            )
        unit = template(kind)
        for i in members:
            actual = np.asarray(neighbour_lists[i][: KINDS[kind]], dtype=float)
            order = orders.get(i)
            if order is None or len(order) != len(unit):
                continue
            deformation, *_ = np.linalg.lstsq(unit * reference, actual[order], rcond=None)
            strains[i] = _voigt_strain(deformation)
    return strains, notes


def _voigt_strain(deformation: np.ndarray) -> np.ndarray:
    """Green–Lagrange strain of the deformation gradient, in Voigt order.

    The same convention the elastic-constants work uses (K01), so a strain
    reported here means what it means there.
    """
    f = np.asarray(deformation, dtype=float)
    e = 0.5 * (f.T @ f - np.eye(3))
    return np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[1, 2], 2 * e[0, 2], 2 * e[0, 1]])
