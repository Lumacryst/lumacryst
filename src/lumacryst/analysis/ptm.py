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

**Speed.** The matching is in :mod:`lumacryst.analysis.ptm_engine`: all atoms at
once in NumPy, over threads. About 50 microseconds an atom for the three default
templates on two cores, so an 80,000-atom polycrystal is a few seconds. (The first
versions took 23 ms and then 1.4 ms an atom on a good crystal and far longer on a
real one, because every atom no template fitted, which is every atom of a grain
boundary, went to a slow exact search. A user's 82,699-atom polycrystal took over
ten minutes. There is no slow path now.)

**The RMSD is the paper's** (eq. 2: the atom and its neighbours with the barycentre
removed, the template scaled to a mean neighbour distance of 1, the best scale and
rotation), so a cutoff of 0.1 means what it means there.

**Clean-room, and one departure from the paper.** Written from the paper. The paper
finds the correspondence between neighbours and template points from a canonical
form of the neighbour graph; here it comes from trying the template's distinct
frames and refining (see the engine), which gives the same optimum for every atom
that passes a sensible cutoff: ``thorough=True`` runs an exhaustive search instead,
and the tests hold the two together.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import cache
from typing import ClassVar

import numpy as np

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
DEFAULT_KINDS = ("fcc", "hcp", "bcc")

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
    #: For lattices with two atoms per lattice point (hcp, the diamonds): 0 or 1, which
    #: of the two orientations of its surroundings the atom has, relative to the
    #: reduced ``orientation``. The two sublattices have opposite values. Empty unless
    #: orientations were asked for.
    variant: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))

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
    threads: int | None = None,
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

    from lumacryst.analysis import ptm_engine

    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    labels = (OTHER, *wanted)
    n = len(atoms)
    notes: list[str] = []

    most = max(KINDS[k] for k in wanted)
    key = None if thorough else _fingerprint(atoms, wanted)
    held = _REMEMBERED.get(key) if key is not None else None
    if held is not None and not strain:
        # the same atoms and templates as last time: only the cutoff can differ
        return _report(labels, *held, rmsd_max, orientations, [])
    vectors, found = ptm_engine.neighbour_table(atoms, most)
    best_rmsd = np.full(n, np.inf)
    best_index = np.zeros(n, dtype=int)
    best_rotation = np.tile(np.eye(3), (n, 1, 1))
    best_order = np.zeros((n, most), dtype=np.int64)
    workers = threads if threads else min(8, os.cpu_count() or 1)
    short = 0
    total = n * len(wanted)

    # The commonest structure first (from a sample), so that the atoms it settles
    # need not be tried against the others.
    order = list(enumerate(wanted, start=1))
    if not thorough and len(wanted) > 1 and n > 20 * SAMPLE:
        pick = np.random.default_rng(0).choice(n, SAMPLE, replace=False)
        share = []
        for _index, kind in order:
            need = KINDS[kind]
            ok = found[pick] >= need
            value = ptm_engine.match(vectors[pick[ok], :need], kind)[0] if ok.any() else []
            share.append(-int(np.sum(np.asarray(value) < ptm_engine.SURE)))
        order = [order[k] for k in np.argsort(share, kind="stable")]

    for position, (index, kind) in enumerate(order):
        need = KINDS[kind]
        short += int((found < need).sum())
        rows = np.flatnonzero((found >= need) & ~(best_rmsd <= ptm_engine.SURE))
        if not len(rows):
            continue
        done_before = position * n
        scale_to = n / max(len(rows), 1)

        def tick(done, kind=kind, done_before=done_before, scale_to=scale_to):
            if cancelled is not None and cancelled():
                raise PtmCancelled("structure identification was stopped")
            if progress is not None:
                progress(int(done_before + done * scale_to), total, kind)

        if cancelled is not None and cancelled():
            raise PtmCancelled("structure identification was stopped")
        if thorough:
            exact = [_exact(vectors[i, :need], kind) for i in rows]
            values = np.array([e[0] for e in exact])
            rotations = np.stack([e[1] for e in exact])
            orders = np.stack([e[2] for e in exact])
        else:
            values, rotations, orders, _scale = ptm_engine.match(
                vectors[rows, :need], kind, threads=workers, tick=tick
            )
        improved = values < best_rmsd[rows]
        hit = rows[improved]
        best_rmsd[hit] = values[improved]
        best_index[hit] = index
        best_rotation[hit] = rotations[improved]
        best_order[hit, :need] = orders[improved]

    if short:
        notes.append(
            f"{short} atom-template pairs were skipped for want of neighbours "
            "(there are fewer atoms than the template has points)"
        )
    if key is not None:
        _REMEMBERED.clear()  # one structure's worth: the arrays are the size of it
        _REMEMBERED[key] = (best_rmsd, best_index, best_rotation)
    report = _report(labels, best_rmsd, best_index, best_rotation, rmsd_max, orientations, notes)
    if strain:
        report.strain, strain_notes = _strains(labels, report.codes, best_order, vectors,
                                               lattice_constants)  # fmt: skip
        report.notes.extend(strain_notes)
    return report


#: Atoms tried against every template first, to see which structure is commonest.
SAMPLE = 1500

#: The matching of the structure last classified, so that trying another cutoff on
#: it (what a user does next) costs nothing: the cutoff only decides which of the
#: matches found are accepted.
_REMEMBERED: dict = {}


def _fingerprint(atoms, wanted) -> tuple:
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(atoms.positions).tobytes())
    h.update(np.ascontiguousarray(atoms.cell.array).tobytes())
    h.update(np.asarray(atoms.pbc, bool).tobytes())
    return (h.hexdigest(), tuple(wanted))


def _report(labels, best_rmsd, best_index, best_rotation, rmsd_max, orientations, notes):
    n = len(best_rmsd)
    codes = np.zeros(n, dtype=int)
    rmsd = np.full(n, np.nan)
    quats = np.zeros((n, 4))
    quats[:, 3] = 1.0
    finite = np.isfinite(best_rmsd)
    rmsd[finite] = best_rmsd[finite]  # kept whether or not it passes, for the histogram
    taken = finite & (best_index > 0) & (best_rmsd <= rmsd_max)
    codes[taken] = best_index[taken]
    variant = np.zeros(n if orientations else 0, np.int8)
    if orientations:
        for index, kind in enumerate(labels):
            members = np.flatnonzero(codes == index) if index else ()
            if len(members):
                quats[members], pick = _reduce_orientations(best_rotation[members], kind,
                                                            with_pick=True)  # fmt: skip
                variant[members] = ~own_symmetry(kind)[pick]
    return PtmReport(labels, codes, rmsd, quats, np.zeros((0, 6)), rmsd_max, list(notes), variant)


def _exact(neighbours: np.ndarray, kind: str):
    """One atom against one template by exhaustive search: every frame of the
    template as a start, the Hungarian assignment in place of nearest points.
    Slow, and what the fast engine is checked against (``thorough=True``)."""
    from scipy.optimize import linear_sum_assignment

    from lumacryst.analysis import ptm_engine as engine

    ref = engine.reference(kind)
    k = len(ref)
    u = np.asarray(neighbours, float)
    u = u / np.linalg.norm(u, axis=1).mean()
    centre = u.sum(axis=0) / (k + 1)
    x = np.vstack([-centre, u - centre])
    ref_centre = ref.sum(axis=0) / (k + 1)
    w_all = np.vstack([-ref_centre, ref - ref_centre])
    frames, _pairs = engine._all_frames(ref)
    unit = u / np.linalg.norm(u, axis=1, keepdims=True)
    partner = next((b for b in range(1, k) if abs(unit[0] @ unit[b]) < 0.95), 1)
    mine = engine._frames(u[None, 0], u[None, partner])[0]
    best = (np.inf, np.eye(3), np.arange(k))
    for frame in frames:
        rotation = frame @ mine.T
        for _ in range(4):
            turned = u @ rotation.T
            cost = ((turned[:, None, :] - ref[None, :, :]) ** 2).sum(axis=-1)
            _, perm = linear_sum_assignment(cost)
            w = np.vstack([w_all[0], w_all[1:][perm]])
            a, sing, bt = np.linalg.svd(x.T @ w)
            sign = np.sign(np.linalg.det(a) * np.linalg.det(bt))
            sing[2] *= sign
            a[:, 2] *= sign
            rotation = (a @ bt).T
            value = np.sqrt(max((w_all**2).sum() - sing.sum() ** 2 / (x**2).sum(), 0.0) / (k + 1))
        if value < best[0]:
            best = (float(value), rotation, np.argsort(perm))
    return best


@cache
def own_symmetry(kind: str) -> np.ndarray:
    """Which rotations of the lattice's group (cubic 24, hexagonal 12) turn the
    template of ``kind`` into itself. All of them for a lattice with one atom per
    point; half of them for hcp and the diamonds, where the other half turn an atom's
    surroundings into those of the other sublattice."""
    group = _cubic_rotations() if kind in _CUBIC else _hexagonal_rotations()
    try:
        points = template(kind)
    except PtmError:
        return np.ones(len(group), bool)
    out = np.zeros(len(group), bool)
    for k, rotation in enumerate(group):
        turned = points @ rotation.T
        apart = np.linalg.norm(turned[:, None, :] - points[None, :, :], axis=2).min(axis=1)
        out[k] = bool(apart.max() < 1e-6)
    return out


def _reduce_orientations(rotations: np.ndarray, kind: str, with_pick: bool = False):
    """:func:`_reduce_orientation` for many atoms at once: quaternions (N, 4), and with
    ``with_pick`` also which rotation of the group was applied to each."""
    from scipy.spatial.transform import Rotation

    group = _cubic_rotations() if kind in _CUBIC else _hexagonal_rotations()
    q = Rotation.from_matrix(rotations).as_quat()  # (N, 4) x y z w
    g = Rotation.from_matrix(group).as_quat()  # (G, 4)
    # the product S.M as quaternions, for every S
    ax, ay, az, aw = (g[None, :, k] for k in range(4))
    bx, by, bz, bw = (q[:, None, k] for k in range(4))
    prod = np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)  # fmt: skip
    prod *= np.where(prod[..., 3:] < 0, -1.0, 1.0)
    pick = np.argmax(prod[..., 3], axis=1)
    reduced = prod[np.arange(len(q)), pick]
    return (reduced, pick) if with_pick else reduced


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
        need = KINDS[kind]
        actual = np.asarray(neighbour_lists[members, :need], dtype=float)  # (m, k, 3)
        sizes = np.sqrt((actual**2).sum(axis=2).mean(axis=1))
        if kind.lower() in given:
            reference = given[kind.lower()] * radius
        else:
            reference = float(np.median(sizes))
            notes.append(
                f"{kind}: strain is measured against this structure's own median "
                f"spacing (a = {reference / radius:.4f} Å), since no lattice "
                "constant was given"
            )
        unit = template(kind) * reference
        # each template point's own neighbour, then least squares for the
        # deformation gradient of every atom at once
        placed = np.take_along_axis(actual, orders[members, :need, None], axis=1)
        gram = unit.T @ unit
        f = np.linalg.solve(gram, np.einsum("ki,nkj->nij", unit, placed))  # (m, 3, 3)
        e = 0.5 * (np.einsum("nki,nkj->nij", f, f) - np.eye(3))
        shear = (2 * e[:, 1, 2], 2 * e[:, 0, 2], 2 * e[:, 0, 1])
        strains[members] = np.stack([e[:, 0, 0], e[:, 1, 1], e[:, 2, 2], *shear], axis=1)
    return strains, notes


def _voigt_strain(deformation: np.ndarray) -> np.ndarray:
    """Green–Lagrange strain of the deformation gradient, in Voigt order.

    The same convention the elastic-constants work uses (K01), so a strain
    reported here means what it means there.
    """
    f = np.asarray(deformation, dtype=float)
    e = 0.5 * (f.T @ f - np.eye(3))
    return np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[1, 2], 2 * e[0, 2], 2 * e[0, 1]])
