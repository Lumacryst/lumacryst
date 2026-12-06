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

**Speed.** About 1.4 ms an atom with the four default templates, so a few
thousand atoms is seconds and a 100,000-atom polycrystal is a couple of minutes;
:func:`classify` takes a ``progress`` callback so a window need not freeze while
it runs. That is 17 times faster than the first version here, which took 23 ms an
atom and half an hour on a polycrystal, but it is still far off OVITO's C++
implementation. The next step, if it matters, is to spread the chunks over
processes, which the work is already shaped for.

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

#: The templates tried when none are named. The close-packed structures, the
#: two body-centred ones and icosahedral — what a metal or an alloy can be, and
#: the same set OVITO enables by default. Diamond and graphene are left out
#: deliberately: each template costs time, and offering cubic diamond for a
#: steel sample is a chance of a spurious match for no benefit. Ask for them by
#: name when the structure could hold them.
DEFAULT_KINDS = ("fcc", "hcp", "bcc", "ico")

#: Default RMSD above which no template is accepted, as a fraction of the
#: nearest-neighbour distance. The paper notes results are not sensitive to it;
#: 0.1 is the value usually used and what OVITO offers by default.
RMSD_MAX = 0.1

#: Structures whose orientation is reduced using the 24 proper rotations of the
#: cube, so two atoms in one grain report the same orientation.
_CUBIC = ("fcc", "bcc", "sc", "cubic diamond")


class PtmError(Exception):
    """PTM cannot run, with the reason the user needs."""


class PtmCancelled(PtmError):
    """The user stopped it. Raised from the progress check, not an error to report."""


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
    progress=None,
    cancelled=None,
) -> PtmReport:
    """Match every atom's neighbourhood against the templates (N02).

    ``kinds`` limits which templates are tried, which is worth doing: trying
    only the structures that could be present is faster and removes the chance
    of a spurious match to one that could not.
    """
    if not len(atoms):
        raise PtmError("there are no atoms to classify")
    wanted = tuple(kinds) if kinds else DEFAULT_KINDS
    for kind in wanted:
        if kind not in KINDS:
            raise PtmError(f"no template for {kind!r}; there is {', '.join(KINDS)}")
    # `thorough` no longer selects between a shortcut and an exhaustive search:
    # every template is matched for every atom either way, since batching made
    # that cheaper than the per-atom ranking it replaced. It is kept so existing
    # calls and saved steps still work, and now only turns off the batched path,
    # which is useful for checking the two against each other.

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

    best_rmsd = np.full(n, np.inf)
    best_index = np.zeros(n, dtype=int)
    best_rotation = np.tile(np.eye(3), (n, 1, 1))
    min_needed = min(KINDS[k] for k in wanted)

    # Every template, batched over the atoms. The old per-atom ranking shortcut
    # is gone: with the matching batched, trying each template outright is both
    # faster than it was and free of the shortcut's approximation.
    for index, kind in enumerate(wanted, start=1):
        need = KINDS[kind]
        enough = np.array([len(o) >= need for o in neighbour_lists])
        short += int((~enough).sum())
        which = np.flatnonzero(enough)
        if not len(which):
            continue
        for start in range(0, len(which), CHUNK):
            if cancelled is not None and cancelled():
                raise PtmCancelled("structure identification was stopped")
            rows = which[start : start + CHUNK]
            targets = np.stack([_unit_rms(neighbour_lists[i][:need]) for i in rows])
            if thorough:
                exact = [_match(neighbour_lists[i][:need], kind) for i in rows]
                values = np.array([e[0] for e in exact])
                rotations = np.stack([e[1] for e in exact])
                found = np.stack([e[2] if len(e[2]) == need else np.arange(need) for e in exact])
            else:
                values, rotations, found = _match_batch(targets, kind)
                # A second wave, every start, for the atoms the cheap starts
                # could not match. The few starts are enough for almost every
                # atom, but not always: in hcp the two sublattices order their
                # equidistant neighbours differently, so a fixed start set
                # reached one and missed the other and half a perfect crystal
                # came back unidentified. Retrying only the failures keeps an
                # ordered structure fast and a boundary correct.
                # Only where no start produced a one-to-one correspondence at
                # all. An RMSD that is merely large means the template does not
                # fit this neighbourhood, which is the normal case -- on a bcc
                # crystal every atom "fails" fcc, hcp and ico -- and retrying
                # those made the whole run eight times slower for nothing.
                retry = np.flatnonzero(~np.isfinite(values))
                if len(retry):
                    more = _match_batch(targets[retry], kind, every=True)
                    better = more[0] < values[retry]
                    hit = retry[better]
                    values[hit] = more[0][better]
                    rotations[hit] = more[1][better]
                    found[hit] = more[2][better]
            improved = values < best_rmsd[rows]
            hit = rows[improved]
            best_rmsd[hit] = values[improved]
            best_index[hit] = index
            best_rotation[hit] = rotations[improved]
            for i, order in zip(rows, found, strict=True):
                if np.isfinite(best_rmsd[i]) and best_index[i] == index:
                    orders[i] = order
            if progress is not None:
                progress(min(start + CHUNK, len(which)), len(which), kind)

    # Only now, with every template tried, is an infinite RMSD meaningful: it
    # means no template could be put in correspondence with this neighbourhood.
    # Collecting these inside the loop above was a 60x slowdown, because an atom
    # that fcc cannot match was sent to the slow exact path even though bcc
    # matched it cleanly on the next pass.
    exact_needed = [
        int(i)
        for i in range(n)
        if not np.isfinite(best_rmsd[i]) and len(neighbour_lists[i]) >= min_needed
    ]
    for i in exact_needed:
        if cancelled is not None and cancelled():
            raise PtmCancelled("structure identification was stopped")
        offsets = neighbour_lists[i]
        for index, kind in enumerate(wanted, start=1):
            if len(offsets) < KINDS[kind]:
                continue
            value, rotation, order = _match(offsets[: KINDS[kind]], kind)
            if value < best_rmsd[i]:
                best_rmsd[i], best_index[i], best_rotation[i] = value, index, rotation
                orders[i] = order
    if exact_needed:
        notes.append(
            f"{len(exact_needed)} atoms needed the exact match (the batched "
            "correspondence was not one-to-one for them)"
        )

    finite = np.isfinite(best_rmsd)
    rmsd[finite] = best_rmsd[finite]  # kept whether or not it passes, for the histogram
    taken = finite & (best_index > 0) & (best_rmsd <= rmsd_max)
    codes[taken] = best_index[taken]
    if orientations:
        for i in np.flatnonzero(taken):
            quats[i] = _reduce_orientation(best_rotation[i], labels[best_index[i]])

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


# ---------------------------------------------------------------------------
# The fast path: the same matching, batched over atoms
#
# The exact path above spends its time in Python, not in arithmetic. Profiling
# 128 atoms: 162 calls to _match became 13,050 calls to _frame and 14,674 to
# kabsch, every one of them on a 3x3 matrix, where NumPy's per-call overhead is
# larger than the work. That is 23 ms an atom -- 32 minutes for an 85,000-atom
# polycrystal, with the window blocked, which is what a user reported as a hang.
#
# So the arithmetic is the same and the loop is inverted: instead of one atom
# through many tiny operations, all the atoms of a chunk through a few large
# ones. The starts are made atom-independent so they can be batched (each
# template point, paired with its own closest companion, against the atom's
# nearest neighbour and its closest companion), and the Hungarian assignment is
# replaced by an argmin that is checked for being a permutation. Where the
# argmin is not a permutation, or no start gives one, that atom falls back to
# the exact path, and the report says how many did.
# ---------------------------------------------------------------------------
#: Atoms per batch. Chosen for memory: the distance tensor is
#: chunk x starts x M x M floats, so 2048 x 14 x 14 x 14 x 8 B is about 36 MB.
CHUNK = 2048


#: Starting rotations tried per template, and refinement passes over each.
#:
#: Three and two, which are enough because the templates are symmetric: a start
#: that is a symmetry operation away from another start converges to the same
#: answer, and the symmetry groups here have 12 to 48 elements against 6 to 16
#: template points. Measured rather than assumed — on perfect and on noisy
#: (0.15 Å displaced) bcc, two starts and two passes give the same RMSD as
#: fourteen starts and three passes to within 1e-16 for every atom. The starts
#: are chosen as far apart on the template as possible so they are not each
#: other's symmetry twins, and the third is margin.
STARTS = 3
PASSES = 2
#: Template partners tried per start, to survive the ties a crystal is full of.
PARTNERS = 3


@cache
def _start_frames(kind: str, every: bool = False) -> np.ndarray:
    """A few spread-out starting frames: a template point, plus its closest companion.

    Atom-independent on purpose — that is what lets every atom in a chunk use the
    same starts and go through in one batch. The companion is the nearest other
    template point, which matches what ``_target_frames`` does to the real
    neighbourhood, so a start really does align the two.
    """
    ref = template(kind)
    unit = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    cosines = unit @ unit.T

    # One start per symmetry orbit of the template, then farthest-point for any
    # spare. Orbits matter and spread alone does not: in hcp the twelve nearest
    # neighbours are two kinds, six in the basal plane and three above and three
    # below, so a start on one kind cannot converge to a correspondence that
    # needs the other. Picking by distance alone missed that and hcp stopped
    # matching its own template — which is what the perfect-crystal test caught.
    # Points of one orbit have the same distances to all the others, so a rounded
    # distance spectrum separates the orbits without doing any group theory.
    spectrum = np.sort(np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=-1).round(4), axis=1)
    _, orbit_first = np.unique(spectrum, axis=0, return_index=True)
    if every:
        picked = list(range(len(ref)))
        companions = cosines.copy()
        np.fill_diagonal(companions, -np.inf)
        out = []
        for j in picked:
            frame = _frame(ref[j], ref[int(np.argmax(companions[j]))])
            out.append(np.eye(3) if frame is None else frame)
        return np.asarray(out)
    picked = sorted(int(i) for i in orbit_first)
    while len(picked) < min(max(STARTS, len(picked)), len(ref)):
        angles = np.arccos(np.clip(cosines[:, picked], -1.0, 1.0))
        nxt = int(np.argmax(angles.min(axis=1)))
        if nxt in picked:
            break
        picked.append(nxt)

    companions = cosines.copy()
    np.fill_diagonal(companions, -np.inf)  # a point is not its own companion
    frames = []
    for j in picked:
        frame = _frame(ref[j], ref[int(np.argmax(companions[j]))])
        frames.append(frame if frame is not None else np.eye(3))
    return np.asarray(frames)


def _target_frames(targets: np.ndarray) -> np.ndarray:
    """A frame per atom from its nearest neighbour and that neighbour's closest companion."""
    first = targets[:, 0, :]
    unit_first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-12)
    unit_all = targets / np.maximum(np.linalg.norm(targets, axis=2, keepdims=True), 1e-12)
    cosines = np.einsum("nmi,ni->nm", unit_all, unit_first)
    cosines[:, 0] = -np.inf
    companion = np.argmax(cosines, axis=1)
    second = targets[np.arange(len(targets)), companion, :]
    return _frames_from(first, second)


def _frames_from(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Orthonormal frames, rows (e1, e2, e1 x e2), for stacks of vector pairs."""
    e1 = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-12)
    rest = second - (np.einsum("ni,ni->n", second, e1))[:, None] * e1
    length = np.linalg.norm(rest, axis=1, keepdims=True)
    e2 = rest / np.maximum(length, 1e-12)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=1)


def _batch_kabsch(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Batched optimal rotations with ``source @ R ~ target``, one per leading index."""
    h = np.einsum("...mi,...mj->...ij", source, target)
    u, _s, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.einsum("...ij,...jk->...ik", u, vt)))
    flip = np.ones((*u.shape[:-2], 3))
    flip[..., -1] = d
    return np.einsum("...ij,...j,...jk->...ik", u, flip, vt)


def _batch_residual(rotated: np.ndarray, target: np.ndarray) -> np.ndarray:
    """RMSD at the best scale, batched. Same quantity as :func:`_residual`."""
    denominator = (rotated**2).sum(axis=(-2, -1))
    numerator = (target * rotated).sum(axis=(-2, -1))
    scale = np.where(denominator > 0, numerator / np.maximum(denominator, 1e-30), 1.0)
    diff = scale[..., None, None] * rotated - target
    return np.sqrt((diff**2).sum(axis=-1).mean(axis=-1))


def _template_angles(kind: str) -> np.ndarray:
    """Angle between every pair of template points, with the diagonal removed."""
    ref = template(kind)
    unit = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    angles = np.arccos(np.clip(unit @ unit.T, -1.0, 1.0))
    np.fill_diagonal(angles, np.inf)  # a point is not its own companion
    return angles


def _start_rotations(targets: np.ndarray, kind: str, every: bool = False) -> np.ndarray:
    """Candidate rotations per atom, from angle-matched pairs of points.

    This is the exact path's rule, vectorised. Two real neighbours and two
    template points **at the same angle** fix a rotation; two points chosen any
    other way do not. An earlier version paired each point with its own nearest
    companion instead, which is cheaper and wrong: in hcp the angle between a
    neighbour and its nearest companion is not the same on the two sublattices,
    so the frames did not correspond and half a perfect crystal came back
    unidentified at an RMSD of 0.36 where the exact path found 2e-16.

    So for each atom the template companion is chosen to match that atom's own
    measured angle. It is per-atom, but it is still one array operation.
    """
    ref = template(kind)
    m = len(ref)
    n = len(targets)

    # The atom's own first pair: its nearest neighbour, and the neighbour
    # closest to it in angle, which is a tie-free choice often enough.
    first = targets[:, 0, :]
    unit_first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-12)
    unit_all = targets / np.maximum(np.linalg.norm(targets, axis=2, keepdims=True), 1e-12)
    cosines = np.einsum("nmi,ni->nm", unit_all, unit_first)
    cosines[:, 0] = -np.inf
    companion = np.argmax(cosines, axis=1)
    second = targets[np.arange(n), companion, :]
    measured = np.arccos(np.clip(cosines[np.arange(n), companion], -1.0, 1.0))
    target_frame = _frames_from(first, second)  # (n, 3, 3)

    # The template point(s) to try as the image of the atom's nearest neighbour.
    which = range(m) if every else _orbit_starts(kind)
    angles = _template_angles(kind)  # (m, m)
    # For each atom and each start, the companion whose angle matches.
    gap = np.abs(angles[None, list(which), :] - measured[:, None, None])  # (n, S, m)
    # The nearest few partners, not only the nearest one: the measured angle
    # often matches several template pairs equally in a crystal, where ties are
    # everywhere, and an argmin breaks them by index. Taking PARTNERS of them
    # mirrors the exact path, which accepts every template pair inside an angle
    # tolerance. Four of sixteen hcp atoms were still unmatched with one.
    take = min(PARTNERS, m)
    partner = np.argsort(gap, axis=2)[:, :, :take]  # (n, S, take)

    starts = np.asarray(list(which))
    s_count = len(starts) * take
    ref_first = np.broadcast_to(ref[starts][:, None, :], (len(starts), take, 3))
    ref_first = np.broadcast_to(ref_first, (n, len(starts), take, 3)).reshape(-1, 3)
    ref_second = ref[partner].reshape(-1, 3)
    ref_frame = _frames_from(ref_first, ref_second).reshape(n, s_count, 3, 3)
    return np.einsum("nsji,njk->nsik", ref_frame, target_frame)


@cache
def _orbit_starts(kind: str) -> tuple[int, ...]:
    """One template point per symmetry orbit, plus spares, as starting points.

    Points of one orbit have the same distances to all the others, so a rounded
    distance spectrum separates the orbits without any group theory. One per
    orbit is the minimum that can work: in hcp the twelve nearest neighbours are
    two kinds, six in the basal plane and three above and three below, and a
    start on one kind cannot reach a correspondence that needs the other.
    """
    ref = template(kind)
    spectrum = np.sort(np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=-1).round(4), axis=1)
    _, orbit_first = np.unique(spectrum, axis=0, return_index=True)
    picked = sorted(int(i) for i in orbit_first)
    unit = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    cosines = unit @ unit.T
    while len(picked) < min(max(STARTS, len(picked)), len(ref)):
        angles = np.arccos(np.clip(cosines[:, picked], -1.0, 1.0))
        nxt = int(np.argmax(angles.min(axis=1)))
        if nxt in picked:
            break
        picked.append(nxt)
    return tuple(picked)


def _match_batch(targets: np.ndarray, kind: str, passes: int = PASSES, *, every: bool = False):
    """Best (rmsd, rotation, order) per atom for one template, for a chunk of atoms.

    ``targets`` is (atoms, M, 3), already unit-RMS. Returns arrays of shape
    (atoms,), (atoms, 3, 3) and (atoms, M), with the RMSD infinite for an atom
    whose assignment never came out a permutation — the caller sends those to the
    exact path rather than trusting a number from a bad correspondence.
    """
    ref = template(kind)
    n, m = len(targets), len(ref)
    rotations = _start_rotations(targets, kind, every)  # (n, S, 3, 3)
    best_rmsd = np.full(n, np.inf)
    best_rotation = np.tile(np.eye(3), (n, 1, 1))
    best_order = np.tile(np.arange(m), (n, 1))

    for _ in range(passes):
        rotated = np.einsum("mi,nsij->nsmj", ref, rotations)  # (n, S, M, 3)
        # Nearest target point for each rotated template point. |a-b|^2 is
        # expanded rather than differenced: the (n, S, M, M, 3) broadcast of the
        # difference is the largest array in the whole calculation, and the
        # inner-product form never builds it. The |a|^2 term is dropped because
        # it does not depend on the target index the argmin runs over.
        cross = np.einsum("nsmi,nki->nsmk", rotated, targets)  # (n, S, M, M)
        distance = (targets**2).sum(-1)[:, None, None, :] - 2.0 * cross
        order = np.argmin(distance, axis=-1)  # (n, S, M)

        # An argmin is only a correspondence if it is a permutation; two template
        # points claiming one neighbour would give a flatteringly small RMSD.
        # Checked by sorting, not by counting: np.add.at is a scatter-add with no
        # fast path and it cost more than the SVD it was guarding.
        good = (np.sort(order, axis=-1) == np.arange(m)).all(axis=-1)  # (n, S)

        assigned = np.take_along_axis(targets[:, None, :, :], order[..., None], axis=2)
        rotations = _batch_kabsch(np.broadcast_to(ref, assigned.shape), assigned)
        rotated = np.einsum("mi,nsij->nsmj", ref, rotations)
        rmsd = np.where(good, _batch_residual(rotated, assigned), np.inf)

        flat = np.argmin(rmsd, axis=1)
        rows = np.arange(n)
        improved = rmsd[rows, flat] < best_rmsd
        best_rmsd = np.where(improved, rmsd[rows, flat], best_rmsd)
        best_rotation = np.where(improved[:, None, None], rotations[rows, flat], best_rotation)
        best_order = np.where(improved[:, None], order[rows, flat], best_order)

    return best_rmsd, best_rotation, best_order
