"""Band unfolding for supercells (J05): an effective band structure.

A supercell (a defect, an alloy, a slab of a few cells) folds the primitive bands
into a small Brillouin zone where they are unreadable. Unfolding asks, for each
supercell state |K m⟩ and each primitive wave vector k that folds onto K, how much
of the state is made of plane waves of k (Popescu & Zunger, Phys. Rev. B 85, 085201
(2012)):

    P_Km(k) = Σ_g |C_Km(G)|²   over the G with K + G = k + g, g a primitive
                                reciprocal lattice vector.

In the supercell's fractional coordinates that condition is that (G + K − k) Mᵀ⁻¹
is a vector of integers, where M is the supercell matrix (A_super = M A_prim). The
weights of a state over all the k it unfolds to sum to one. Plotted as a spectral
function A(k, E) = Σ_m P_Km(k) δ(E − E_m), broadened, it is the band structure of
the primitive cell that the supercell would have, with its smearing showing how far
the disorder or the defect has broken it.

The workflow: write the supercell k-points that the primitive path folds onto
(:func:`kpoints_for_path`), run a non-self-consistent VASP calculation there with
LWAVE = .TRUE., and read the WAVECAR back (:func:`unfold_wavecar`). A Γ-only build
(vasp_gam) stores half the plane waves and cannot be unfolded.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class UnfoldError(ValueError):
    """The unfolding cannot be done as asked."""


def supercell_matrix(supercell_cell: np.ndarray, primitive_cell: np.ndarray, tol: float = 1e-3):
    """M with A_super = M A_prim (rows are lattice vectors); an error unless integer."""
    m = np.asarray(supercell_cell, float) @ np.linalg.inv(np.asarray(primitive_cell, float))
    if not np.allclose(m, np.round(m), atol=tol):
        raise UnfoldError("the supercell is not an integer multiple of the primitive cell "
                          "in this orientation")  # fmt: skip
    m = np.round(m).astype(int)
    if abs(np.linalg.det(m)) < 0.5:
        raise UnfoldError("the supercell matrix is singular")
    return m


def guess_primitive(structure, symprec: float = 0.1):
    """The primitive cell of the host, found with a loose tolerance (so a defect or a
    substitution does not stop it), as (lattice, scaled positions, numbers)."""
    import spglib

    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    cell = (atoms.cell.array, atoms.get_scaled_positions(), np.ones(len(atoms), int))
    found = spglib.find_primitive(cell, symprec=symprec)
    if found is None:
        raise UnfoldError("no primitive cell found; give the supercell matrix")
    return found


@dataclass
class PathPoints:
    """Primitive k-points along a path and the supercell K-points they fold onto."""

    k_cart: np.ndarray  # (N, 3) Å⁻¹ with 2π
    k_super: np.ndarray  # (N, 3) fractional in the supercell's reciprocal basis
    K: np.ndarray  # (N, 3) folded to [0, 1)
    distances: np.ndarray
    labels: list[tuple[float, str]]


def path_points(kpath, supercell_cell: np.ndarray, points_per_segment: int = 30) -> PathPoints:
    """Points along ``kpath`` (a :class:`~lumacryst.analysis.kpath.KPath` of the
    primitive cell) and where they land in the supercell's zone."""
    a_sc = np.asarray(supercell_cell, float)
    carts, labels, dist = [], [], []
    total = 0.0
    previous_end = None
    for segment in kpath.segments:
        for (la, fa), (lb, fb) in itertools.pairwise(segment):
            ca, cb = kpath.cartesian(fa), kpath.cartesian(fb)
            joined = bool(carts) and previous_end == la
            if not joined:  # a new start: no distance across the break
                text = la if previous_end is None else f"{previous_end}|{la}"
                labels.append((total, text))
            else:
                labels.append((total, la))
            for t in np.linspace(0, 1, points_per_segment)[1 if joined else 0 :]:
                p = ca + t * (cb - ca)
                if carts and t != 0:
                    total += float(np.linalg.norm(p - carts[-1]))
                carts.append(p)
                dist.append(total)
            previous_end = lb
    labels.append((dist[-1], previous_end))
    k_cart = np.array(carts)
    k_super = k_cart @ a_sc.T / (2 * np.pi)
    folded = k_super - np.floor(k_super + 1e-8)
    folded[np.abs(folded) < 1e-10] = 0.0  # no −1e-16 for a point on the zone face
    return PathPoints(k_cart, k_super, folded, np.array(dist), labels)


def kpoints_for_path(points: PathPoints, path, comment: str = "unfolding path") -> Path:
    """A KPOINTS file listing the distinct supercell K-points (explicit, reciprocal)."""
    unique = _unique_rows(points.K)
    lines = [comment, str(len(unique)), "Reciprocal"]
    lines += [f"{k[0]:.10f} {k[1]:.10f} {k[2]:.10f} 1.0" for k in unique]
    path = Path(path)
    path.write_text("\n".join(lines) + "\n")
    return path


def _unique_rows(k: np.ndarray, digits: int = 7) -> np.ndarray:
    seen, out = set(), []
    for row in np.asarray(k, float):
        key = tuple(np.round(row % 1.0, digits) % 1.0)
        if key not in seen:
            seen.add(key)
            out.append(row % 1.0)
    return np.array(out)


def spectral_weight(gvecs: np.ndarray, coeffs: np.ndarray, K: np.ndarray, k_super: np.ndarray,
                    matrix: np.ndarray, tol: float = 1e-4) -> float:  # fmt: skip
    """P_Km(k) for one state: the share of |C|² on plane waves of k."""
    g = np.asarray(gvecs, float)
    c = np.asarray(coeffs)
    power = np.abs(c) ** 2
    if power.ndim == 2:  # a spinor: (2, nplanes)
        power = power.sum(axis=0)
    shift = np.asarray(K, float) - np.asarray(k_super, float)
    v = (g + shift[None, :]) @ np.linalg.inv(np.asarray(matrix, float)).T
    on = np.all(np.abs(v - np.round(v)) < tol, axis=1)
    total = float(power.sum())
    return float(power[on].sum() / total) if total > 0 else 0.0


@dataclass
class Unfolded:
    distances: np.ndarray  # (N,)
    labels: list[tuple[float, str]]
    energies: np.ndarray  # (nspin, N, nbands) eV
    weights: np.ndarray  # (nspin, N, nbands)
    efermi: float
    notes: list[str] = field(default_factory=list)

    def spectral(self, grid: np.ndarray, sigma: float = 0.05, spin: int = 0) -> np.ndarray:
        """A(k, E) on an energy grid, Gaussian broadened: shape (N, len(grid))."""
        e = self.energies[spin][:, :, None]
        w = self.weights[spin][:, :, None]
        g = np.exp(-0.5 * ((grid[None, None, :] - e) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
        return (w * g).sum(axis=1)


def unfold_wavecar(wavecar, points: PathPoints, matrix: np.ndarray, efermi: float | None = None,
                   progress=None) -> Unfolded:  # fmt: skip
    """Weights of every state at every path point, from a WAVECAR of the K-points."""
    from pymatgen.io.vasp.outputs import Wavecar

    try:
        wf = Wavecar(str(wavecar))
    except Exception as e:
        raise UnfoldError(f"the WAVECAR could not be read: {e}") from e
    if str(wf.vasp_type).lower().startswith("g"):
        raise UnfoldError("a Γ-only WAVECAR (vasp_gam) stores half the plane waves and "
                          "cannot be unfolded; rerun with vasp_std")  # fmt: skip
    spin = 2 if isinstance(wf.band_energy[0], list) else 1
    kpts = np.asarray(wf.kpoints, float)
    nk = len(points.K)
    nb = wf.nb
    energies = np.zeros((spin, nk, nb))
    weights = np.zeros((spin, nk, nb))
    for i in range(nk):
        d = (kpts - points.K[i] + 0.5) % 1.0 - 0.5
        hit = np.flatnonzero(np.all(np.abs(d) < 1e-5, axis=1))
        if not len(hit):
            raise UnfoldError(f"the WAVECAR has no K-point at {np.round(points.K[i], 5)}; "
                              "run with the KPOINTS file written for this path")  # fmt: skip
        j = int(hit[0])
        K_stored = kpts[j]
        for s in range(spin):
            bands = wf.band_energy[s][j] if spin == 2 else wf.band_energy[j]
            coeffs = wf.coeffs[s][j] if spin == 2 else wf.coeffs[j]
            energies[s, i] = np.asarray(bands)[:, 0]
            for m in range(nb):
                weights[s, i, m] = spectral_weight(wf.Gpoints[j], coeffs[m], K_stored,
                                                   points.k_super[i], matrix)  # fmt: skip
        if progress is not None:
            progress(i + 1, nk)
    ef = float(wf.efermi if efermi is None else efermi)
    return Unfolded(points.distances, points.labels, energies, weights, ef)
