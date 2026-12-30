"""Molecular-dynamics analysis: radial distribution functions (M02) and mean squared
displacements with diffusion coefficients (M03).

**RDF.** g_ab(r) = V n_ab(r) / (N_a N_b 4π r² dr), averaged over frames, with n_ab the
number of (a, b) pairs at distance r counted from each a atom, the exact volume of each
spherical shell, and the cell volume of each frame (NPT runs). This is the
normalisation of LAMMPS ``compute rdf`` and ASE ``get_rdf``, so partial RDFs satisfy
g_ab = g_ba and g = Σ c_a c_b g_ab. Distances come from ASE's neighbour list, so r_max
may exceed half the cell (images are counted). The running coordination number
n_ab(r) is the average number of b atoms within r of an a atom.

**MSD.** Positions are unwrapped (each step taken as the minimum-image displacement
from the previous frame, so frames must be close enough in time that no atom moves
half a cell between them), the drift of the whole system is removed, and
MSD(τ) = <|r(t + τ) − r(t)|²> is averaged over all time origins with the FFT algorithm
(Calandrini et al. 2011). D comes from a least-squares line MSD = 2 d D τ + c over a
window (default 10–50 % of the longest lag: past the ballistic start, before the noisy
end), with d = 3, or 2 / 1 for planes and axes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

A2_PS_TO_CM2_S = 1e-4  # 1 Å²/ps = 1e-4 cm²/s


# --------------------------------------------------------------------------- RDF
@dataclass(frozen=True)
class RDFResult:
    r: np.ndarray  # bin centres, Å
    edges: np.ndarray
    g: dict[str, np.ndarray]  # "total" and "A-B" pairs
    coordination: dict[str, np.ndarray]  # running coordination numbers
    n_frames: int
    rmax: float

    def first_peak(self, key: str = "total") -> tuple[float, float]:
        """(r, height) of the highest bin."""
        k = int(np.argmax(self.g[key]))
        return float(self.r[k]), float(self.g[key][k])

    def first_shell(self, key: str = "total") -> tuple[float, float, float, float]:
        """(r of the first peak, its height, r of the first minimum after it, coordination
        number there). The peak is the first bin above half the maximum that is a local
        maximum; the minimum is the first local minimum after it (5-bin smoothing)."""
        g = self.g[key]
        s = np.convolve(g, np.ones(5) / 5, mode="same")
        peaks = [i for i in range(1, len(g) - 1)
                 if s[i] >= 0.5 * s.max() and s[i] >= s[i - 1] and s[i] >= s[i + 1]]  # fmt: skip
        k = peaks[0] if peaks else int(np.argmax(g))
        k = max(range(max(0, k - 2), min(len(g), k + 3)), key=lambda i: g[i])
        minima = [i for i in range(k + 1, len(g) - 1) if s[i] <= s[i - 1] and s[i] < s[i + 1]]
        m = minima[0] if minima else len(g) - 1
        return float(self.r[k]), float(g[k]), float(self.r[m]), float(self.coordination[key][m])


#: Above this many atoms the pairs are counted without being listed: 20,000 atoms have ten
#: million pairs within 10 Å, and the list of them takes several gigabytes.
COUNT_FROM = 3000


def _pair_counts(atoms, symbols, elements, edges) -> dict:
    """(A, B) -> the number of A-B distances in each bin, counted atom block by atom block."""
    from scipy.spatial import cKDTree

    from lumacryst.core.cancel import tracked
    from lumacryst.core.neighbors import with_images

    rmax = float(edges[-1])
    points, which = with_images(atoms, rmax, index=True)
    kind = np.array([elements.index(s) for s in symbols])
    home = points[: len(atoms)]
    every = cKDTree(points)
    bins, ne = len(edges) - 1, len(elements)
    out = np.zeros(ne * ne * bins)
    # as many atoms at a time as keep about two million pairs in memory
    around = len(atoms) / atoms.cell.volume * 4.2 * rmax**3
    block = max(50, int(2e6 / max(around, 1.0)))
    for start in tracked(range(0, len(home), block), lambda _k: "pairs of atoms"):
        some = home[start : start + block]
        near = cKDTree(some).sparse_distance_matrix(every, rmax, output_type="coo_matrix")
        real = near.col != near.row + start  # not the atom itself; its images are pairs
        d = near.data[real]
        at = np.minimum((d / rmax * bins).astype(int), bins - 1)
        at -= d < edges[at]  # rounding in the division, against the edges themselves
        at += (d >= edges[at + 1]) & (at < bins - 1)
        code = (kind[near.row[real] + start] * ne + kind[which[near.col[real]]]) * bins + at
        out += np.bincount(code, minlength=len(out))
    out = out.reshape(ne, ne, bins)
    return {(a, b): out[x, y] for x, a in enumerate(elements) for y, b in enumerate(elements)}


def rdf(frames, rmax: float = 8.0, nbins: int = 200, pairs=None) -> RDFResult:
    """RDFs of ASE Atoms ``frames`` (3D periodic). ``pairs``: (A, B) element pairs for
    partial RDFs; default every pair of elements present."""
    from lumacryst.core.cancel import each_frame
    from lumacryst.core.neighbors import neighbor_list

    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    first = frames[0]
    if not all(first.pbc) or first.cell.rank != 3:
        raise ValueError("the RDF needs a 3D periodic cell")
    if rmax <= 0 or nbins < 1:
        raise ValueError("r_max and the number of bins must be positive")
    symbols = first.get_chemical_symbols()
    elements = sorted(set(symbols), key=symbols.index)
    if pairs is None:
        pairs = [(a, b) for k, a in enumerate(elements) for b in elements[k:]]
    pairs = [tuple(p) for p in pairs]
    for a, b in pairs:
        if a not in elements or b not in elements:
            raise ValueError(f"no {a}–{b} pairs: the elements are {', '.join(elements)}")
    edges = np.linspace(0.0, rmax, nbins + 1)
    shell = 4.0 / 3.0 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    sym = np.array(symbols)
    counts = {e: int(np.sum(sym == e)) for e in elements}
    n = len(symbols)
    g = {"total": np.zeros(nbins), **{f"{a}-{b}": np.zeros(nbins) for a, b in pairs}}
    hist_sum = {k: np.zeros(nbins) for k in g}
    for atoms in each_frame(frames):
        if len(atoms) != n:
            raise ValueError("all frames must have the same atoms")
        vol = atoms.cell.volume
        if n > COUNT_FROM:
            for key, h in _pair_counts(atoms, sym, elements, edges).items():
                a, b = key
                hist_sum["total"] += h
                g["total"] += vol * h / (n * n * shell)
                if f"{a}-{b}" in g:
                    g[f"{a}-{b}"] += vol * h / (counts[a] * counts[b] * shell)
                    hist_sum[f"{a}-{b}"] += h
            continue
        i, j, d = neighbor_list("ijd", atoms, rmax)
        h, _ = np.histogram(d, bins=edges)
        g["total"] += vol * h / (n * n * shell)
        hist_sum["total"] += h
        for a, b in pairs:
            mask = (sym[i] == a) & (sym[j] == b)
            h, _ = np.histogram(d[mask], bins=edges)
            key = f"{a}-{b}"
            g[key] += vol * h / (counts[a] * counts[b] * shell)
            hist_sum[key] += h
    nf = len(frames)
    g = {k: v / nf for k, v in g.items()}
    centres = 0.5 * (edges[1:] + edges[:-1])
    coordination = {"total": np.cumsum(hist_sum["total"]) / (n * nf)}
    for a, b in pairs:
        coordination[f"{a}-{b}"] = np.cumsum(hist_sum[f"{a}-{b}"]) / (counts[a] * nf)
    return RDFResult(centres, edges, g, coordination, nf, float(rmax))


# --------------------------------------------------------------------------- MSD
def unwrap(positions: np.ndarray, cells: np.ndarray, pbc=(True, True, True)) -> np.ndarray:
    """Continuous trajectories: each step is the minimum-image displacement (in the
    cell of the later frame) from the previous position."""
    pos = np.asarray(positions, float)
    cells = np.asarray(cells, float)
    out = np.empty_like(pos)
    out[0] = pos[0]
    periodic = np.asarray(pbc, bool)
    for t in range(1, len(pos)):
        d = pos[t] - pos[t - 1]
        inv = np.linalg.inv(cells[t])
        f = d @ inv
        f[:, periodic] -= np.round(f[:, periodic])
        out[t] = out[t - 1] + f @ cells[t]
    return out


def msd_fft(x: np.ndarray) -> np.ndarray:
    """MSD(m) of trajectories ``x`` (F, ...,) averaged over time origins, for every lag
    m = 0 … F − 1, summed over the last axis (the components). O(F log F)."""
    x = np.asarray(x, float)
    nf = x.shape[0]
    d = np.square(x).sum(axis=-1)  # |r(t)|², (F, ...)
    d = np.concatenate([d, np.zeros((1, *d.shape[1:]))])
    q = 2.0 * d[:-1].sum(axis=0)
    s1 = np.zeros_like(d[:-1])
    for m in range(nf):
        q = q - d[m - 1] - d[nf - m]
        s1[m] = q / (nf - m)
    # S2(m) = <r(t)·r(t+m)>, from the autocorrelation of each component
    f = np.fft.rfft(x, n=2 * nf, axis=0)
    ac = np.fft.irfft(f * f.conj(), axis=0)[:nf].sum(axis=-1)
    s2 = ac / (nf - np.arange(nf)).reshape(-1, *([1] * (ac.ndim - 1)))
    return s1 - 2.0 * s2


def msd_direct(x: np.ndarray) -> np.ndarray:
    """The same, by the definition (O(F²); for checking)."""
    x = np.asarray(x, float)
    nf = x.shape[0]
    out = np.zeros((nf, *x.shape[1:-1]))
    for m in range(1, nf):
        out[m] = np.square(x[m:] - x[:-m]).sum(axis=-1).mean(axis=0)
    return out


DIMS = {"xyz": (0, 1, 2), "xy": (0, 1), "xz": (0, 2), "yz": (1, 2), "x": (0,), "y": (1,),
        "z": (2,)}  # fmt: skip


@dataclass(frozen=True)
class Diffusion:
    group: str
    d: float  # Å²/ps
    error: float  # standard error of the slope, Å²/ps
    intercept: float  # Å²
    n_atoms: int

    @property
    def cm2_s(self) -> float:
        return self.d * A2_PS_TO_CM2_S


@dataclass(frozen=True)
class MSDResult:
    time_ps: np.ndarray
    msd: dict[str, np.ndarray]  # Å², per group
    diffusion: dict[str, Diffusion]
    fit_window: tuple[float, float]  # ps
    dims: str
    dt_fs: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def text(self) -> str:
        lines = [f"MSD along {self.dims}, {len(self.time_ps)} frames {self.dt_fs:g} fs apart; "
                 f"D fitted over {self.fit_window[0]:.3g}–{self.fit_window[1]:.3g} ps", "",
                 "Group      Atoms   D (Å²/ps)          D (cm²/s)"]  # fmt: skip
        for dif in self.diffusion.values():
            lines.append(f"{dif.group:<10} {dif.n_atoms:<7} {dif.d:9.4g} ± {dif.error:<8.2g} "
                         f"{dif.cm2_s:.3e}")  # fmt: skip
        return "\n".join(lines + [f"Note: {n}" for n in self.notes])


def msd(unwrapped: np.ndarray, dt_fs: float, groups: dict[str, np.ndarray],
        dims: str = "xyz", masses=None, remove_drift: bool = True,
        fit: tuple[float, float] = (0.1, 0.5)) -> MSDResult:  # fmt: skip
    """MSD per group of atom indices and diffusion coefficients. ``fit``: the window as
    fractions of the longest lag."""
    pos = np.asarray(unwrapped, float)
    nf = pos.shape[0]
    if nf < 4:
        raise ValueError("an MSD needs at least 4 frames")
    if dt_fs <= 0:
        raise ValueError("the time between frames must be positive")
    if dims not in DIMS:
        raise ValueError(f"dims must be one of {', '.join(DIMS)}")
    notes = []
    if remove_drift:
        w = np.ones(pos.shape[1]) if masses is None else np.asarray(masses, float)
        com = (pos * w[None, :, None]).sum(axis=1) / w.sum()
        pos = pos - (com - com[0])[:, None, :]
    axes = DIMS[dims]
    x = pos[:, :, axes]
    per_atom = msd_fft(x)  # (F, N)
    t = np.arange(nf) * dt_fs / 1000.0
    lo, hi = sorted(fit)
    i0, i1 = max(1, int(lo * (nf - 1))), max(int(hi * (nf - 1)), 3)
    if i1 - i0 < 2:
        i0, i1 = 1, nf - 1
    out, diffusion = {}, {}
    for name, idx in groups.items():
        idx = np.asarray(idx, int)
        if len(idx) == 0:
            continue
        curve = per_atom[:, idx].mean(axis=1)
        out[name] = curve
        tt, yy = t[i0 : i1 + 1], curve[i0 : i1 + 1]
        a = np.vstack([tt, np.ones_like(tt)]).T
        coef, *_ = np.linalg.lstsq(a, yy, rcond=None)
        resid = yy - a @ coef
        dof = max(len(tt) - 2, 1)
        cov = np.linalg.inv(a.T @ a) * (resid @ resid) / dof
        scale = 2.0 * len(axes)
        diffusion[name] = Diffusion(name, float(coef[0] / scale),
                                    float(np.sqrt(cov[0, 0]) / scale), float(coef[1]),
                                    len(idx))  # fmt: skip
    if nf < 50:
        notes.append("few frames: D is rough")
    notes.append("the ± is the fit's standard error; correlated MSD points make it an "
                 "underestimate")  # fmt: skip
    return MSDResult(t, out, diffusion, (float(t[i0]), float(t[i1])), dims, float(dt_fs),
                     tuple(notes))  # fmt: skip
