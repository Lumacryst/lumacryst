"""Grain segmentation (N09): which atoms belong to which crystal grain.

A grain is a region where the lattice has one orientation. Polyhedral template
matching (N02) gives every crystalline atom its local orientation; neighbouring
atoms whose orientations differ by less than a threshold angle are joined, and the
connected sets are the grains. Atoms PTM could not name (the boundaries
themselves, dislocation cores) belong to no grain at first, and can then be
handed to the grain that most of their neighbours are in, so each grain reaches
its boundary instead of stopping an atom short.

The misorientation between two atoms is the smallest rotation angle taking one
lattice to the other *allowing for the lattice's own symmetry* (the 24 rotations of
a cubic crystal): without that, two atoms of one grain can look 90 degrees apart.

Two things this is not. It joins atoms pair by pair, so a low-angle boundary below
the threshold, or a gradual bend, does not divide a grain; raise or lower the
threshold to say what counts. And a coherent twin is a 60 degree misorientation
about <111>: it is a grain boundary here, as it is crystallographically, so a
twinned grain is reported as its parts (OVITO offers the same choice).

The joining rule is the simple one (threshold on neighbour pairs, as in the first
grain-tracking methods), not OVITO's graph clustering (Vimal et al., Modelling
Simul. Mater. Sci. Eng. 30, 025010 (2022)), which is more robust in hot,
defect-rich structures and is not reproduced here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class GrainError(ValueError):
    """The grains cannot be found."""


@dataclass
class Grain:
    index: int
    atoms: np.ndarray
    orientation: np.ndarray  # mean quaternion, x y z w
    structure: str
    volume: float  # Å^3, from the number of atoms and the mean atomic volume

    @property
    def size(self) -> int:
        return len(self.atoms)

    @property
    def diameter(self) -> float:
        """Diameter of the sphere of the same volume, Å."""
        return float((6.0 * self.volume / np.pi) ** (1.0 / 3.0))


@dataclass
class GrainResult:
    grains: list[Grain]
    labels: np.ndarray  # grain index per atom, -1 for none
    threshold: float
    n_boundary: int  # atoms left in no grain
    notes: list[str] = field(default_factory=list)

    @property
    def sizes(self) -> np.ndarray:
        return np.array([g.size for g in self.grains], int)

    def misorientation(self, a: int, b: int) -> float:
        """Angle in degrees between the mean orientations of two grains."""
        return float(np.degrees(_misorientation(self.grains[a].orientation[None],
                                                self.grains[b].orientation[None])[0]))  # fmt: skip

    def summary(self) -> str:
        n = len(self.labels)
        lines = [f"{len(self.grains)} grain(s) at a threshold of {self.threshold:g}°; "
                 f"{self.n_boundary} of {n} atoms ({100 * self.n_boundary / max(n, 1):.1f} %) "
                 "in no grain"]  # fmt: skip
        if self.grains:
            d = np.array([g.diameter for g in self.grains])
            lines.append(f"grain size (equivalent diameter): mean {d.mean():.1f} Å, "
                         f"smallest {d.min():.1f} Å, largest {d.max():.1f} Å")  # fmt: skip
        return "\n".join(lines + self.notes)


def _cubic_quaternions() -> np.ndarray:
    from scipy.spatial.transform import Rotation

    from lumacryst.analysis.ptm import _cubic_rotations

    return Rotation.from_matrix(_cubic_rotations()).as_quat()


def _hexagonal_quaternions() -> np.ndarray:
    """The 12 proper rotations of a hexagonal lattice (c along z)."""
    from scipy.spatial.transform import Rotation

    from lumacryst.analysis.ptm import _hexagonal_rotations

    return Rotation.from_matrix(_hexagonal_rotations()).as_quat()


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions stored x y z w (broadcasting)."""
    ax, ay, az, aw = (a[..., k] for k in range(4))
    bx, by, bz, bw = (b[..., k] for k in range(4))
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)  # fmt: skip


def _misorientation(qa: np.ndarray, qb: np.ndarray, symmetry: np.ndarray | None = None):
    """Smallest rotation angle (radians) between orientations, over the symmetry."""
    sym = _cubic_quaternions() if symmetry is None else symmetry
    # PTM's rotation M takes laboratory vectors to crystal axes and its equivalents
    # are S·M, so the rotation to compare with the symmetry is M_b·M_aᵀ, in crystal
    # axes. (M_aᵀ·M_b, in laboratory axes, is only right when one crystal is unrotated.)
    conj = qa * np.array([-1.0, -1.0, -1.0, 1.0])
    delta = _quat_multiply(qb, conj)  # (P, 4)
    # the w of delta composed with each symmetry element: only w matters for the angle
    w = np.abs(
        delta[:, None, 3] * sym[None, :, 3] - np.einsum("pk,sk->ps", delta[:, :3], sym[:, :3])
    )
    return 2.0 * np.arccos(np.clip(w.max(axis=1), 0.0, 1.0))


def segment(atoms, orientations: np.ndarray, crystalline: np.ndarray, *, threshold: float = 4.0,
            cutoff: float | None = None, min_size: int = 50, adopt: bool = True,
            structures=None, symmetry=None) -> GrainResult:  # fmt: skip
    """Grains from per-atom orientations.

    ``orientations`` are quaternions (N, 4), x y z w, as PTM reports them;
    ``crystalline`` marks the atoms that have one. ``threshold`` is in degrees.
    ``adopt`` hands boundary atoms to the grain most of their neighbours are in.
    ``symmetry``: the lattice's proper rotations as quaternions (default: the cube's 24;
    give :func:`_hexagonal_quaternions` for an hcp crystal).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from lumacryst.core.neighbors import neighbor_list

    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    n = len(atoms)
    q = np.asarray(orientations, float).reshape(n, 4)
    good = np.asarray(crystalline, bool)
    if not good.any():
        raise GrainError("no atom has a crystal structure: there are no grains to find "
                         "(check the structure types, or the RMSD cutoff)")  # fmt: skip
    if threshold <= 0 or threshold >= 62.8:
        raise GrainError("the threshold must be between 0 and 62.8° (the largest "
                         "misorientation a cubic crystal can have)")  # fmt: skip
    if cutoff is None:
        # the *typical* nearest-neighbour distance: the shortest one in the structure
        # is some squeezed pair in a boundary, and would leave the crystal unbonded
        ii, dd = neighbor_list("id", atoms, 4.5)
        nearest = np.full(n, np.inf)
        np.minimum.at(nearest, ii, dd)
        finite = nearest[np.isfinite(nearest)]
        cutoff = 1.2 * float(np.median(finite)) if len(finite) else 3.5
    i, j = neighbor_list("ij", atoms, cutoff)
    both = good[i] & good[j] & (i < j)
    pi, pj = i[both], j[both]
    angle = np.empty(len(pi))
    for start in range(0, len(pi), 200_000):
        sl = slice(start, start + 200_000)
        angle[sl] = _misorientation(q[pi[sl]], q[pj[sl]], symmetry)
    same = np.degrees(angle) < threshold
    graph = coo_matrix((np.ones(same.sum()), (pi[same], pj[same])), shape=(n, n))
    _count, label = connected_components(graph, directed=False)
    label = np.where(good, label, -1)
    ids, sizes = np.unique(label[label >= 0], return_counts=True)
    keep = ids[sizes >= min_size]
    order = keep[np.argsort(-sizes[sizes >= min_size], kind="stable")]
    new = np.full(label.max() + 2, -1)
    new[order] = np.arange(len(order))
    labels = np.where(label >= 0, new[label], -1)

    if adopt and len(order):
        for _ in range(3):  # a few passes fill a boundary a couple of atoms thick
            free = labels < 0
            if not free.any():
                break
            pairs = free[i] & (labels[j] >= 0)
            if not pairs.any():
                break
            votes = coo_matrix((np.ones(pairs.sum()), (i[pairs], labels[j[pairs]])),
                               shape=(n, len(order))).tocsr()  # fmt: skip
            has = np.asarray(votes.sum(axis=1)).ravel() > 0
            winner = np.asarray(votes.argmax(axis=1)).ravel()
            labels = np.where(free & has, winner, labels)

    # Pieces of one lattice that touch but were joined only through atoms PTM could
    # not name (a thin neck, a dislocation wall) are one grain: merge neighbouring
    # grains whose mean orientations agree within the threshold.
    if len(order) > 1:
        means = np.array(
            [_mean_orientation(q[(labels == g) & good], symmetry) for g in range(len(order))]
        )
        touching = (labels[i] >= 0) & (labels[j] >= 0) & (labels[i] < labels[j])
        pairs = np.unique(np.stack([labels[i[touching]], labels[j[touching]]], axis=1), axis=0)
        parent = np.arange(len(order))

        def root(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        if len(pairs):
            close = (
                np.degrees(_misorientation(means[pairs[:, 0]], means[pairs[:, 1]], symmetry))
                < threshold
            )
            for a, b in pairs[close]:
                ra, rb = root(int(a)), root(int(b))
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            roots = np.array([root(g) for g in range(len(order))])
            merged = np.where(labels >= 0, roots[np.clip(labels, 0, None)], -1)
            ids, sizes = np.unique(merged[merged >= 0], return_counts=True)
            rank = ids[np.argsort(-sizes, kind="stable")]
            new = np.full(len(order), -1)
            new[rank] = np.arange(len(rank))
            labels = np.where(merged >= 0, new[np.clip(merged, 0, None)], -1)
            order = rank

    volume_per_atom = float(abs(atoms.cell.volume)) / n if atoms.pbc.all() else 0.0
    names = np.asarray(structures, dtype=object) if structures is not None else None
    grains = []
    for g in range(len(order)):
        members = np.flatnonzero(labels == g)
        core = members[good[members]]
        mean = _mean_orientation(q[core], symmetry)
        kind = ""
        if names is not None and len(core):
            values, counts = np.unique(names[core].astype(str), return_counts=True)
            kind = str(values[np.argmax(counts)])
        grains.append(Grain(g, members, mean, kind, volume_per_atom * len(members)))
    notes = []
    if not atoms.pbc.all():
        notes.append("without a fully periodic cell there is no atomic volume, so grain "
                     "sizes are in atoms only")  # fmt: skip
    return GrainResult(grains, labels, float(threshold), int((labels < 0).sum()), notes)


def _mean_orientation(q: np.ndarray, symmetry: np.ndarray | None = None) -> np.ndarray:
    """Mean of quaternions that are already in one fundamental zone and close together."""
    if not len(q):
        return np.array([0.0, 0.0, 0.0, 1.0])
    ref = q[0]
    sym = _cubic_quaternions() if symmetry is None else symmetry
    # bring every quaternion to the symmetry-equivalent nearest the first
    cand = _quat_multiply(sym[None, :, :], q[:, None, :])  # (M, 24, 4): S·M
    dots = np.einsum("msk,k->ms", cand, ref)
    best = np.argmax(np.abs(dots), axis=1)
    chosen = cand[np.arange(len(q)), best]
    chosen *= np.sign(dots[np.arange(len(q)), best])[:, None]
    mean = chosen.mean(axis=0)
    return mean / np.linalg.norm(mean)


def find_grains(atoms, *, threshold: float = 4.0, min_size: int = 50, kinds=("fcc", "hcp", "bcc"),
                rmsd_max: float | None = None, adopt: bool = True, progress=None,
                cancelled=None) -> GrainResult:  # fmt: skip
    """PTM, then :func:`segment`. ``kinds`` are the structures a grain can have."""
    from lumacryst.analysis import ptm

    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    kwargs = {} if rmsd_max is None else {"rmsd_max": rmsd_max}
    try:
        report = ptm.classify(atoms, kinds=tuple(kinds), orientations=True,
                              progress=progress, cancelled=cancelled, **kwargs)  # fmt: skip
    except ptm.PtmError as e:
        raise GrainError(str(e)) from e
    names = report.names()
    # hcp atoms inside an fcc grain are stacking faults, not grains: they have a
    # hexagonal orientation that cannot be compared with a cubic one, so only the
    # majority structure defines grains and the rest are adopted by their neighbours
    crystalline = report.codes > 0
    if crystalline.any():
        values, counts = np.unique(names[crystalline].astype(str), return_counts=True)
        majority = str(values[np.argmax(counts)])
        crystalline &= names.astype(str) == majority
    result = segment(atoms, report.orientation, crystalline, threshold=threshold,
                     min_size=min_size, adopt=adopt, structures=names)  # fmt: skip
    result.notes.extend(report.notes)
    return result
