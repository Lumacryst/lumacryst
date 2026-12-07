"""The matching at the heart of polyhedral template matching (N02), for all atoms at once.

:mod:`lumacryst.analysis.ptm` holds the templates, the report and the options; this
module answers one question as fast as NumPy can: for every atom and one template,
what is the best rotation and correspondence, and how good is it?

**The measure is the paper's** (Larsen, Schmidt & Schiøtz 2016, eq. 2): the atom and
its k neighbours are k + 1 points with their barycentre removed; the template is the
same with a mean neighbour distance of 1; and

    RMSD² = min over rotation Q, scale s and correspondence of
            (1 / (k+1)) Σ |s·Q·v_i − w_i|²

so a cutoff of 0.1 means what it means in the paper and in the programs that follow
it. (The first version here normalised differently, so its 0.1 was not theirs.)

**The correspondence** is found without the paper's graph canonical form, in two steps
that are both exact for any atom that passes a sensible cutoff:

1. *Candidates.* Two neighbours fix a frame. If the atom's first neighbour and its
   most perpendicular one correspond to template points (p, q), then the rotation
   taking one frame to the other is right to within the noise. Every (p, q) is tried,
   less the ones that are the same under the template's own symmetry: 5 for fcc, 7 for
   bcc, 20 for hcp. Each is scored by how close the rotated neighbours fall to
   template points, and the best few are kept.
2. *Refinement.* Each neighbour takes its nearest template point, the best rotation
   for that correspondence is found in closed form (Kabsch), and the two are repeated
   until nothing changes. When the RMSD is below about 0.12 every neighbour is closer
   to its own template point than to any other, so "nearest" is then provably the
   best correspondence, not a guess at it. An assignment that is not one-to-one is
   not a match and gets an infinite RMSD.

There is no slow path: an atom no candidate fits is simply not that structure, which
is what a grain boundary is made of and what used to cost minutes.
"""

from __future__ import annotations

from functools import cache

import numpy as np

#: Atoms per batch. The largest array is batch x candidates x k x k float32.
BATCH = 4096
#: Candidates kept for refinement, and passes of assign-then-rotate over each.
KEEP = 2
PASSES = 4
#: Screening estimate (RMS distance to the template) past which a candidate is not
#: refined, and the RMSD below which a match needs no second candidate.
HOPELESS = 0.45
SETTLED = 0.12
#: An atom this close to one template cannot be closer to another: the nearest two
#: templates are 0.145 apart (a perfect bcc neighbourhood against the fcc template;
#: fcc against bcc is 0.164, hcp against bcc 0.158, anything against ico over 0.22).
SURE = 0.07


@cache
def reference(kind: str) -> np.ndarray:
    """Template points (k, 3) with a mean distance of 1 from the central atom."""
    from lumacryst.analysis import ptm

    points = np.asarray(ptm.template(kind), float)
    return points / np.linalg.norm(points, axis=1).mean()


@cache
def symmetry(kind: str) -> np.ndarray:
    """The proper rotations that take the template onto itself, (G, 3, 3)."""
    ref = reference(kind)
    frames, pairs = _all_frames(ref)
    base = frames[0]
    length = np.linalg.norm(ref, axis=1)
    cosine = _cosines(ref)
    p0, q0 = pairs[0]
    found = []
    for frame, (p, q) in zip(frames, pairs, strict=True):
        if (abs(length[p] - length[p0]) > 1e-6 or abs(length[q] - length[q0]) > 1e-6
                or abs(cosine[p, q] - cosine[p0, q0]) > 1e-6):  # fmt: skip
            continue
        rotation = frame @ base.T
        moved = ref @ rotation.T
        gaps = np.linalg.norm(moved[:, None, :] - ref[None, :, :], axis=-1).min(axis=1)
        if gaps.max() < 1e-6:
            found.append(rotation)
    return np.array(found)


#: How much further from square than the template's squarest pair a pair of template
#: points may be and still be a candidate (in |cos| of the angle between them).
SQUARE_SLACK = 0.4  # for candidates(kind, "likely"), which nothing uses by default


@cache
def candidates(kind: str, which: str = "all") -> np.ndarray:
    """Template frames (C, 3, 3) to try, one from each symmetry class of point pairs.

    The atom's frame is made from its nearest neighbour and the neighbour most nearly
    at right angles to it, so the template pairs that are themselves near a right
    angle are almost always what those two are: for hcp the pairs at 90° and 109.5°,
    5 frames of 15. ``which="likely"`` is those; ``"rest"`` the others, which matter
    for about one hot atom in a thousand (measured) and are tried only for atoms that
    nothing has matched; ``"all"`` is both.
    """
    ref = reference(kind)
    frames, pairs = _all_frames(ref)
    group = symmetry(kind)
    cosine = np.abs(_cosines(ref))
    np.fill_diagonal(cosine, np.inf)
    squarest = cosine.min(axis=1)
    kept: list[np.ndarray] = []
    seen: list[np.ndarray] = []
    likely: list[bool] = []
    for frame, (p, q) in zip(frames, pairs, strict=True):
        # the frames this one turns into under the template's symmetry
        images = np.einsum("gij,jk->gik", group, frame)
        if seen and np.abs(np.array(seen)[:, None] - images[None]).max(axis=(2, 3)).min() < 1e-6:
            continue
        seen.append(frame)
        kept.append(frame)
        likely.append(bool(cosine[p, q] <= squarest[p] + SQUARE_SLACK))
    chosen = np.array(likely)
    frames_kept = np.array(kept)
    if which == "likely":
        return frames_kept[chosen]
    if which == "rest":
        return frames_kept[~chosen]
    return frames_kept


def _cosines(points: np.ndarray) -> np.ndarray:
    unit = points / np.linalg.norm(points, axis=1, keepdims=True)
    return np.clip(unit @ unit.T, -1.0, 1.0)


def _all_frames(ref: np.ndarray):
    """A frame (columns e1, e2, e3) for every ordered pair of template points that
    are not in line with the centre."""
    cosine = _cosines(ref)
    frames, pairs = [], []
    for p in range(len(ref)):
        for q in range(len(ref)):
            if p == q or abs(cosine[p, q]) > 0.98:
                continue
            frames.append(_frames(ref[None, p], ref[None, q])[0])
            pairs.append((p, q))
    return np.array(frames), pairs


def _frames(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Orthonormal frames (N, 3, 3), columns e1 along ``first``, e2 towards ``second``."""
    e1 = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-12)
    rest = second - np.einsum("ni,ni->n", second, e1)[:, None] * e1
    e2 = rest / np.maximum(np.linalg.norm(rest, axis=1, keepdims=True), 1e-12)
    return np.stack([e1, e2, np.cross(e1, e2)], axis=2)


def match(neighbours: np.ndarray, kind: str, threads: int = 1, tick=None, which: str = "all"):
    """Match every atom against one template.

    ``neighbours`` is (N, k, 3): each atom's k nearest neighbour vectors, nearest
    first, in any length unit. Returns ``(rmsd, rotation, order, scale)``:

    * ``rmsd`` (N,): the paper's RMSD, infinite where nothing corresponds;
    * ``rotation`` (N, 3, 3): takes vectors in the atoms' axes to the template's;
    * ``order`` (N, k): for each template point, which neighbour it is;
    * ``scale`` (N,): the factor that brings the neighbourhood to the template.
    """
    ref = reference(kind)
    k = len(ref)
    v = np.asarray(neighbours, float)
    n = len(v)
    if v.shape[1:] != (k, 3):
        raise ValueError(f"the {kind} template needs {k} neighbours per atom")
    rmsd = np.full(n, np.inf)
    rotation = np.tile(np.eye(3), (n, 1, 1))
    order = np.tile(np.arange(k), (n, 1))
    scale = np.ones(n)
    spans = [slice(start, start + BATCH) for start in range(0, n, BATCH)]

    def work(rows):
        return rows, _match_batch(v[rows], kind, which)

    # NumPy lets go of the interpreter in its large operations, so threads help
    if threads > 1 and len(spans) > 1:
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(threads)
        results = pool.map(work, spans)  # in order, each as soon as it is ready
    else:
        pool = None
        results = map(work, spans)
    try:
        for rows, (r, q, o, s) in results:
            rmsd[rows], rotation[rows], order[rows], scale[rows] = r, q, o, s
            if tick is not None:
                tick(min(rows.stop, n))  # may raise to stop the run
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return rmsd, rotation, order, scale


def _match_batch(v: np.ndarray, kind: str, which: str = "all"):
    ref = reference(kind)
    ref32 = ref.astype(np.float32)
    k = len(ref)
    n = len(v)
    template_frames = candidates(kind, which)  # (C, 3, 3)
    mean = np.linalg.norm(v, axis=2).mean(axis=1)
    u = v / np.maximum(mean, 1e-12)[:, None, None]  # mean neighbour distance 1

    # 1. candidates: the frame of the nearest neighbour and the one most square to it
    first = u[:, 0]
    unit = u / np.maximum(np.linalg.norm(u, axis=2, keepdims=True), 1e-12)
    square = np.abs(np.einsum("nki,ni->nk", unit, unit[:, 0]))
    square[:, 0] = np.inf
    second = u[np.arange(n), np.argmin(square, axis=1)]
    atom_frames = _frames(first, second)  # (N, 3, 3)
    # rotation = template frame . atom frame^T, for every candidate
    start = np.einsum("cij,nkj->ncik", template_frames, atom_frames).astype(np.float32)
    u32 = u.astype(np.float32)
    turned = np.einsum("ncij,nkj->ncki", start, u32)  # (N, C, k, 3)
    cross = turned @ ref32.T  # (N, C, k, k)
    gap = (turned**2).sum(-1)[..., None] - 2.0 * cross + (ref32**2).sum(-1)
    score = gap.min(axis=-1).sum(axis=-1)  # (N, C)
    keep = min(KEEP, score.shape[1])
    best = np.argpartition(score, keep - 1, axis=1)[:, :keep] if keep < score.shape[1] else (
        np.tile(np.arange(score.shape[1]), (n, 1)))  # fmt: skip

    # 2. refine each kept candidate: assign, rotate, repeat
    # the k + 1 points with their barycentre removed (the central atom is the origin)
    centre = u.sum(axis=1) / (k + 1)
    x = np.concatenate([-centre[:, None, :], u - centre[:, None, :]], axis=1)  # (N, k+1, 3)
    x_norm = (x**2).sum(axis=(1, 2))
    ref_centre = ref.sum(axis=0) / (k + 1)
    w_all = np.concatenate([-ref_centre[None], ref - ref_centre[None]], axis=0)  # (k+1, 3)
    w_norm = float((w_all**2).sum())

    out_rmsd = np.full(n, np.inf)
    out_rotation = np.tile(np.eye(3), (n, 1, 1))
    out_perm = np.tile(np.arange(k), (n, 1))
    out_scale = np.ones(n)
    arange = np.arange(k)
    ref_sq = (ref**2).sum(-1)
    # a neighbourhood whose best candidate leaves the points this far from the
    # template (RMS) is not this structure: measured, nothing that ends below an
    # RMSD of 0.3 starts above 0.41
    estimate = np.sqrt(np.maximum(score.min(axis=1), 0.0) / (k + 1))
    for c in range(keep):
        # the second candidate is only for atoms the first did not settle: below
        # SETTLED the correspondence found is the best there is
        todo = np.flatnonzero((estimate < HOPELESS) & (out_rmsd > SETTLED))
        if not len(todo):
            break
        rot = start[todo, best[todo, c]].astype(float)
        uu, xx, xn = u[todo], x[todo], x_norm[todo]
        m = len(todo)
        value = np.full(m, np.inf)
        perm = np.full((m, k), -1, np.int64)
        s = np.ones(m)
        live = np.arange(m)  # rows whose correspondence is still changing
        for _ in range(PASSES):
            turned = np.einsum("nij,nkj->nki", rot[live], uu[live])
            gap = (turned**2).sum(-1)[..., None] - 2.0 * (turned @ ref.T) + ref_sq
            new = np.argmin(gap, axis=-1)  # neighbour -> template point
            moved = (new != perm[live]).any(axis=1)
            live = live[moved]
            if not len(live):
                break
            new = new[moved]
            perm[live] = new
            good = (np.sort(new, axis=1) == arange).all(axis=1)
            w = np.concatenate(
                [np.broadcast_to(w_all[0], (len(live), 1, 3)), w_all[1:][new]], axis=1
            )  # (m, k+1, 3), in the neighbours' order
            # Kabsch: the rotation that brings x onto w
            h = np.einsum("nki,nkj->nij", xx[live], w)
            a, sing, bt = np.linalg.svd(h)
            sign = np.sign(np.linalg.det(a) * np.linalg.det(bt))
            sing[:, 2] *= sign
            a[:, :, 2] *= sign[:, None]
            rot[live] = np.einsum("nji,nkj->nik", bt, a)
            overlap = sing.sum(axis=1)
            norm = np.maximum(xn[live], 1e-30)
            s[live] = overlap / norm
            found = np.sqrt(np.maximum(w_norm - overlap**2 / norm, 0.0) / (k + 1))
            found[~good] = np.inf
            value[live] = found
        better = value < out_rmsd[todo]
        hit = todo[better]
        out_rmsd[hit] = value[better]
        out_rotation[hit] = rot[better]
        out_perm[hit] = perm[better]
        out_scale[hit] = s[better]
    # template point -> neighbour, which is how the strain code reads it
    order = np.argsort(out_perm, axis=1)
    return out_rmsd, out_rotation, order, out_scale / np.maximum(mean, 1e-12)


def neighbour_table(atoms, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Each atom's ``count`` nearest neighbours through the periodic boundaries.

    Returns ``(vectors, found)``: vectors (N, count, 3) nearest first, and how many
    of them are real for each atom (fewer than ``count`` only in a tiny system).
    """
    from scipy.spatial import cKDTree

    n = len(atoms)
    pos = np.asarray(atoms.get_positions(wrap=True), float)
    cell = np.asarray(atoms.cell.array, float)
    pbc = np.asarray(atoms.pbc, bool)
    volume = abs(np.linalg.det(cell))
    points, owner = pos, np.arange(n)
    if pbc.any() and volume > 1e-9:
        # far enough to hold `count` neighbours at the crystal's own density
        dense = n / volume
        reach = 1.6 * (3.0 * (count + 1) / (4.0 * np.pi * dense)) ** (1.0 / 3.0)
        inv = np.linalg.inv(cell)
        heights = 1.0 / np.linalg.norm(inv, axis=0)
        frac = pos @ inv
        spans = [range(-int(np.ceil(reach / h)), int(np.ceil(reach / h)) + 1) if p else range(1)
                 for h, p in zip(heights, pbc, strict=True)]  # fmt: skip
        margin = reach / heights
        all_points, all_owner = [], []
        for i in spans[0]:
            for j in spans[1]:
                for m in spans[2]:
                    moved = frac + np.array((i, j, m))
                    near = np.all((moved > -margin) | ~pbc, axis=1) & np.all(
                        (moved < 1.0 + margin) | ~pbc, axis=1)  # fmt: skip
                    if near.any():
                        all_points.append(moved[near] @ cell)
                        all_owner.append(owner[near])
        points = np.vstack(all_points)
    wanted = min(count + 1, len(points))
    distance, index = cKDTree(points).query(pos, k=wanted)
    distance, index = np.atleast_2d(distance), np.atleast_2d(index)
    # the atom itself comes back first, at distance zero
    vectors = points[index[:, 1:]] - pos[:, None, :]
    found = np.full(n, wanted - 1)
    if vectors.shape[1] < count:
        pad = np.zeros((n, count - vectors.shape[1], 3))
        vectors = np.concatenate([vectors, pad], axis=1)
    return vectors, found
