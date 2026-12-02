"""Carrier effective masses (J04) from a band-structure path.

Near a band extremum E(k) ≈ E0 + ħ²k²/(2m*), so m* = ħ² / (d²E/dk²). For each band
that reaches the VBM (holes) or the CBM (electrons) we fit a parabola to the points
next to the extremum along every path direction that leaves it, and report

    m*/m_e = (ħ²/m_e) / (d²E/dk²),   ħ²/m_e = 7.619964 eV·Å²

with k the true wave vector (Å⁻¹, including 2π, as in Bands.distances). Hole masses
are reported positive. Masses are along the path directions only; a full mass tensor
needs k-points off the path.

Written from the textbook definition (e.g. Ashcroft & Mermin, ch. 12); validated in
validation/electronic.py against exact parabolas and silicon's longitudinal mass.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.analysis.electronic import k_location, spins_identical

HBAR2_OVER_ME = 7.619964  # eV·Å² (ħ²/m_e)
DEGENERATE = 0.002  # eV: bands this close to the edge count as reaching it


@dataclass(frozen=True)
class EffectiveMass:
    carrier: str  # "electron" or "hole"
    spin: int
    band: int
    k: int  # index of the extremum
    location: str  # "Γ", "Γ–X", ...
    direction: str  # "Γ → X"
    mass: float  # m*/m_e, positive for a normal band edge
    n_points: int  # points in the fit (including the extremum)
    span: float  # Å⁻¹ covered by the fit
    residual: float  # RMS deviation from the parabola, eV

    @property
    def text(self) -> str:
        sign = "" if self.mass > 0 else " (curves the wrong way)"
        return (f"{self.carrier} band {self.band + 1}, {self.direction}: "
                f"m* = {self.mass:.3f} mₑ{sign}")  # fmt: skip


def _walk(bands, k: int, step: int, n_max: int) -> list[int]:
    """Indices from ``k`` along the path in direction ``step``, staying in one straight
    segment: stop at a break, a repeated joint point, or the next labelled point."""
    out = [k]
    d = bands.distances
    breaks = set(bands.breaks)
    labelled = {i for i, _ in bands.labels}
    i = k
    while len(out) < n_max:
        j = i + step
        if j < 0 or j >= bands.nk:
            break
        crossing = min(i, j)
        if crossing in breaks or abs(d[j] - d[i]) < 1e-9:
            break
        out.append(j)
        if j in labelled:
            break
        i = j
    return out


def _direction_label(bands, k: int, step: int, here: str) -> str:
    ahead = [(i, lab) for i, lab in bands.labels if (i - k) * step > 0]
    if not ahead:
        return f"{here} →"
    target = min(ahead, key=lambda t: abs(t[0] - k))[1]
    return f"{here} → {target}"


def fit_mass(x: np.ndarray, e: np.ndarray, symmetric: bool) -> tuple[float, float]:
    """Parabola through band energies ``e`` at path coordinates ``x`` (Å⁻¹, measured
    from the extremum). ``symmetric``: the extremum is a high-symmetry point, where
    dE/dk = 0, so fit E0 + c·x²; otherwise fit E0 + b·x + c·x², whose linear term
    absorbs an extremum that falls between k-points. Returns (m*/m_e, rms in eV)."""
    x, e = np.asarray(x, float), np.asarray(e, float)
    basis = [np.ones_like(x), x**2] if symmetric else [np.ones_like(x), x, x**2]
    a = np.stack(basis, axis=1)
    coeffs, *_ = np.linalg.lstsq(a, e, rcond=None)
    rms = float(np.sqrt(np.mean((a @ coeffs - e) ** 2)))
    curvature = 2 * coeffs[-1]  # d²E/dk²
    if abs(curvature) < 1e-9:
        return float("inf"), rms
    return HBAR2_OVER_ME / curvature, rms


def effective_masses(
    es,
    n_points: int = 3,
    max_energy: float = 1.0,
) -> list[EffectiveMass]:
    """Electron and hole masses at the band edges of ``es`` (an ElectronicStructure
    with a band path and a gap).

    At a high-symmetry extremum: one fit per direction leaving it, using the extremum
    and the next ``n_points - 1`` points. Between high-symmetry points: one fit across
    the extremum with ``n_points // 2`` (at least 1) points on each side. Points that
    move more than ``max_energy`` eV from the edge are left out (non-parabolic region);
    fits need at least 3 points.
    """
    b, g = es.bands, es.gap
    if b is None or not b.path or b.distances is None:
        raise ValueError("effective masses need a band-structure path")
    if g is None or g.is_metal:
        raise ValueError("effective masses need a band gap (this is a metal)")
    n_points = max(3, int(n_points))
    out: list[EffectiveMass] = []
    seen: set = set()
    for carrier, edge in (("hole", g.vbm), ("electron", g.cbm)):
        sign = -1.0 if carrier == "hole" else 1.0
        occupied = carrier == "hole"
        spins = [0] if spins_identical(es) else range(b.nspin)  # non-magnetic: one channel
        for s in spins:
            eig = b.eigenvalues[s]
            occ = b.occupations[s] > 0.5 if b.occupations is not None else None
            for k, n in np.argwhere(np.abs(eig - edge) < DEGENERATE):
                k, n = int(k), int(n)
                if occ is not None and bool(occ[k, n]) != occupied:
                    continue
                here = k_location(b, k)
                symmetric = bool(b.label_at(k))
                if symmetric:
                    fits = [(_walk(b, k, step, n_points), step) for step in (-1, 1)]
                else:
                    side = max(1, n_points // 2)
                    left, right = _walk(b, k, -1, side + 1), _walk(b, k, 1, side + 1)
                    fits = [(left[::-1] + right[1:], 0)]
                for idx, step in fits:
                    idx = [i for i in idx if abs(eig[i, n] - edge) <= max_energy or i == k]
                    if len(idx) < 3:
                        continue
                    direction = (_direction_label(b, k, step, here) if step
                                 else f"along {here}")  # fmt: skip
                    key = (carrier, s, n, here, direction)
                    if key in seen:  # the same point and direction met again on the path
                        continue
                    seen.add(key)
                    x = b.distances[idx] - b.distances[k]
                    if step:
                        x = np.abs(x)
                    mass, rms = fit_mass(x, eig[idx, n], symmetric)
                    out.append(EffectiveMass(
                        carrier=carrier, spin=s, band=n, k=k, location=here,
                        direction=direction, mass=sign * mass, n_points=len(idx),
                        span=float(np.ptp(x)), residual=rms,
                    ))  # fmt: skip
    return out


def summarize(masses: list[EffectiveMass]) -> dict[str, float]:
    """Lightest electron and hole masses (what most papers quote first)."""
    out = {}
    for carrier in ("electron", "hole"):
        ms = [m.mass for m in masses if m.carrier == carrier and m.mass > 0]
        if ms:
            out[carrier] = min(ms)
    return out
