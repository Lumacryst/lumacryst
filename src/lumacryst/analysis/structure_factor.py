"""Static structure factor and spatial correlations (M10).

**Structure factor.** For a periodic cell the only wave vectors that mean anything
are those of its reciprocal lattice, q = 2 pi (n1 b1 + n2 b2 + n3 b3): any other q
measures the cell's own boundaries. So S is evaluated on exactly those,

    S(q) = | sum_j exp(-i q . r_j) |^2 / N,

and averaged over the vectors of nearly equal length to give S(|q|). This is the
direct route, without going through g(r): it is exact for the cell it is given, it
has no truncation ripples, and the smallest q is 2 pi / L, which the report states
because a small cell simply cannot say anything about longer wavelengths.

Partials are Ashcroft-Langreth, S_ab(q) = Re[rho_a(q) conj(rho_b(q))] / sqrt(N_a
N_b), so each tends to delta_ab at large q. The total can be the plain
number-number one, or weighted with neutron scattering lengths (what a diffraction
experiment on a melt measures, normalised so that it tends to 1), for which the
coherent lengths are taken from pymatgen's tables.

For a perfect crystal S(q) is N at the Bragg vectors and 0 elsewhere; for an ideal
gas it is 1; both are in the validation.

**Spatial correlation** of a per-atom property p (a charge, an energy, a strain):

    C(r) = < dp_i dp_j >_(|r_ij| = r) / < dp^2 >,      dp = p - <p>,

over pairs a distance r apart (minimum image), so C is 1 for perfectly correlated
neighbours, 0 for none and negative for alternation, as for the charges of a salt.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.cancel import each_frame, tracked


class StructureFactorError(ValueError):
    """S(q) cannot be computed as asked."""


@dataclass
class StructureFactor:
    q: np.ndarray  # 1/Å, bin centres that hold at least one vector
    total: np.ndarray
    partials: dict[tuple[str, str], np.ndarray]
    counts: np.ndarray  # reciprocal vectors per bin
    q_min: float
    weighting: str
    n_frames: int
    notes: list[str] = field(default_factory=list)

    def first_peak(self) -> tuple[float, float]:
        k = int(np.argmax(self.total))
        return float(self.q[k]), float(self.total[k])

    def summary(self) -> str:
        qp, sp = self.first_peak()
        lines = [
            f"{self.n_frames} frame(s), {int(self.counts.sum())} wave vectors, "
            f"smallest q {self.q_min:.3f} 1/Å (2 pi / cell)",
            f"highest peak S = {sp:.2f} at q = {qp:.3f} 1/Å (a spacing of {2 * np.pi / qp:.3f} Å)"
            if qp > 0
            else "no peak",
            f"total: {self.weighting}",
        ]
        return "\n".join(lines + self.notes)


def _q_vectors(cell: np.ndarray, q_max: float, limit: int):
    recip = 2 * np.pi * np.linalg.inv(cell).T
    lengths = np.linalg.norm(recip, axis=1)
    reach = [int(np.ceil(q_max / (2 * np.pi) * np.linalg.norm(cell[i]))) for i in range(3)]
    grids = np.meshgrid(*[np.arange(-r, r + 1) for r in reach], indexing="ij")
    n = np.stack([g.ravel() for g in grids], axis=1)
    # half of the vectors: S(q) = S(-q)
    half = (n[:, 0] > 0) | ((n[:, 0] == 0) & (n[:, 1] > 0)) | (
        (n[:, 0] == 0) & (n[:, 1] == 0) & (n[:, 2] > 0))  # fmt: skip
    n = n[half]
    q = n @ recip
    size = np.linalg.norm(q, axis=1)
    keep = size <= q_max
    q, size = q[keep], size[keep]
    thinned = False
    if len(q) > limit:  # keep every low-q vector, sample the crowded shells
        order = np.argsort(size)
        low = order[: limit // 4]
        rest = order[limit // 4 :]
        rng = np.random.default_rng(0)
        pick = rng.choice(rest, size=limit - len(low), replace=False)
        chosen = np.concatenate([low, pick])
        q, size = q[chosen], size[chosen]
        thinned = True
    return q, size, float(lengths.min()), thinned


def s_of_q(atoms, q: np.ndarray) -> np.ndarray:
    """Number-number S at given wave vectors (K, 3), in 1/Å: |sum exp(-iq.r)|^2 / N."""
    q = np.asarray(q, float).reshape(-1, 3)
    return np.abs(np.exp(-1j * (q @ atoms.positions.T)).sum(axis=1)) ** 2 / len(atoms)


def structure_factor(frames, q_max: float = 12.0, bins: int = 240, weighting: str = "number",
                     max_vectors: int = 40_000) -> StructureFactor:  # fmt: skip
    """S(|q|) of ``frames`` (ASE Atoms; one frame is fine).

    ``weighting``: "number" (every atom counts 1) or "neutron" (coherent scattering
    lengths; the total then tends to 1 at large q).
    """
    frames = list(frames)
    if not frames:
        raise StructureFactorError("there are no frames")
    first = frames[0]
    if not first.pbc.all() or abs(first.cell.volume) < 1e-9:
        raise StructureFactorError("S(q) needs a cell periodic in all three directions; put "
                                   "a cluster in a box first (Build > Centre)")  # fmt: skip
    if weighting not in ("number", "neutron"):
        raise StructureFactorError("the weighting is 'number' or 'neutron'")
    symbols = np.array(first.get_chemical_symbols())
    elements = sorted(set(symbols))
    n_atoms = len(first)
    weights = {el: 1.0 for el in elements}
    notes = []
    if weighting == "neutron":
        from pymatgen.analysis.diffraction.neutron import ATOMIC_SCATTERING_LEN

        try:
            weights = {el: float(ATOMIC_SCATTERING_LEN[el]) for el in elements}
        except KeyError as e:
            raise StructureFactorError(f"no neutron scattering length for {e.args[0]}") from e
    edges = np.linspace(0.0, q_max, bins + 1)
    total = np.zeros(bins)
    partial = {(a, b): np.zeros(bins) for i, a in enumerate(elements) for b in elements[i:]}
    counts = np.zeros(bins)
    q_min = np.inf
    for atoms in each_frame(frames):
        if len(atoms) != n_atoms:
            raise StructureFactorError("the number of atoms changes during the run")
        q, size, smallest, thinned = _q_vectors(atoms.cell.array, q_max, max_vectors)
        q_min = min(q_min, smallest)
        which = np.clip(np.digitize(size, edges) - 1, 0, bins - 1)
        rho = {}
        for el in elements:
            r = atoms.positions[symbols == el]
            out = np.empty(len(q), complex)
            for start in tracked(range(0, len(q), 2000), lambda _k: "wave vectors"):
                # bounded memory: 2000 x N phases
                out[start : start + 2000] = np.exp(-1j * (q[start : start + 2000] @ r.T)).sum(1)
            rho[el] = out
        amp = sum(weights[el] * rho[el] for el in elements)
        norm = sum(weights[el] ** 2 * (symbols == el).sum() for el in elements)
        np.add.at(total, which, np.abs(amp) ** 2 / norm)
        np.add.at(counts, which, 1.0)
        for a, b in partial:
            na, nb = (symbols == a).sum(), (symbols == b).sum()
            np.add.at(partial[(a, b)], which, np.real(rho[a] * np.conj(rho[b])) / np.sqrt(na * nb))
    if thinned:
        notes.append(f"the crowded shells were sampled ({max_vectors} wave vectors per frame)")
    filled = counts > 0
    centres = 0.5 * (edges[:-1] + edges[1:])[filled]
    return StructureFactor(
        centres, total[filled] / counts[filled],
        {k: v[filled] / counts[filled] for k, v in partial.items()},
        counts[filled], float(q_min),
        "neutron-weighted" if weighting == "neutron" else "number-number", len(frames), notes,
    )  # fmt: skip


@dataclass
class SpatialCorrelation:
    r: np.ndarray
    correlation: np.ndarray  # normalised: 1 = as correlated as an atom with itself
    pairs: np.ndarray
    name: str = ""

    def length(self) -> float:
        """Distance at which the correlation first falls below 1/e (inf if never)."""
        below = np.flatnonzero(self.correlation < np.exp(-1))
        return float(self.r[below[0]]) if len(below) else float("inf")


def spatial_correlation(atoms, values, r_max: float = 10.0, bins: int = 100,
                        name: str = "") -> SpatialCorrelation:  # fmt: skip
    """C(r) of a per-atom property ``values`` (see the module docstring)."""
    from lumacryst.core.neighbors import neighbor_list

    p = np.asarray(values, float)
    if p.shape != (len(atoms),):
        raise StructureFactorError("one value per atom is needed")
    ok = np.isfinite(p)
    dp = np.where(ok, p - p[ok].mean(), 0.0)
    var = float((dp[ok] ** 2).mean()) if ok.any() else 0.0
    if var <= 0:
        raise StructureFactorError("the property is the same on every atom: nothing to correlate")
    i, j, d = neighbor_list("ijd", atoms, r_max)
    use = ok[i] & ok[j]
    i, j, d = i[use], j[use], d[use]
    edges = np.linspace(0.0, r_max, bins + 1)
    which = np.clip(np.digitize(d, edges) - 1, 0, bins - 1)
    num = np.bincount(which, weights=dp[i] * dp[j], minlength=bins)
    cnt = np.bincount(which, minlength=bins).astype(float)
    filled = cnt > 0
    return SpatialCorrelation(0.5 * (edges[:-1] + edges[1:])[filled],
                              num[filled] / cnt[filled] / var, cnt[filled], name)  # fmt: skip
