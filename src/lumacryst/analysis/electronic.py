"""Band-gap analysis (J03), written from first principles: occupations decide which
states are filled; the gap is the distance between the highest filled and the lowest
empty state, over all k-points and spin channels.

A system is metallic when a band is filled at some k-points and empty at others,
i.e. the number of occupied bands is not the same at every k-point (in each spin
channel), or when the edges overlap.
"""

from __future__ import annotations

import numpy as np

from lumacryst.core.electronic import GapInfo

#: A state counts as occupied above this fraction (occupations are 0..1 per channel).
OCCUPIED = 0.5


def band_gap(
    eigenvalues: np.ndarray,
    occupations: np.ndarray | None = None,
    efermi: float | None = None,
) -> GapInfo:
    """Gap from eigenvalues (nspin, nk, nbands) and occupations (same shape, 0..1).

    Without occupations, states below ``efermi`` count as occupied.
    """
    eig = np.asarray(eigenvalues, float)
    if eig.ndim != 3:
        raise ValueError("eigenvalues must have shape (nspin, nk, nbands)")
    if occupations is not None:
        occ = np.asarray(occupations, float) > OCCUPIED
    elif efermi is not None:
        occ = eig <= efermi
    else:
        raise ValueError("need occupations or a Fermi level")

    n_occ = occ.sum(axis=2)  # (nspin, nk)
    partially_filled = np.any(n_occ.min(axis=1) != n_occ.max(axis=1))
    if not occ.any() or occ.all():
        return GapInfo(is_metal=True)

    filled = np.where(occ, eig, -np.inf)
    empty = np.where(~occ, eig, np.inf)
    vbm_s, vbm_k = np.unravel_index(np.argmax(filled.max(axis=2)), filled.shape[:2])
    cbm_s, cbm_k = np.unravel_index(np.argmin(empty.min(axis=2)), empty.shape[:2])
    vbm = float(filled[vbm_s, vbm_k].max())
    cbm = float(empty[cbm_s, cbm_k].min())

    # Direct gap: the smallest gap at a single k-point (spins combined).
    top_k = filled.max(axis=(0, 2))
    bottom_k = empty.min(axis=(0, 2))
    direct_k = int(np.argmin(bottom_k - top_k))
    direct_gap = float(bottom_k[direct_k] - top_k[direct_k])

    spin_gaps = ()
    if eig.shape[0] == 2:
        spin_gaps = tuple(_spin_gap(filled[s], empty[s]) for s in range(2))

    if partially_filled or cbm <= vbm:
        return GapInfo(is_metal=True, vbm=vbm, cbm=cbm, spin_gaps=spin_gaps)
    gap = cbm - vbm
    direct = bool(vbm_k == cbm_k or abs(direct_gap - gap) < 1e-6)
    return GapInfo(
        is_metal=False,
        gap=gap,
        direct=direct,
        vbm=vbm,
        cbm=cbm,
        vbm_k=int(vbm_k),
        cbm_k=int(cbm_k),
        vbm_spin=int(vbm_s),
        cbm_spin=int(cbm_s),
        direct_gap=direct_gap,
        direct_gap_k=direct_k,
        spin_gaps=spin_gaps,
    )


def _spin_gap(filled: np.ndarray, empty: np.ndarray) -> tuple[float, bool]:
    if not np.isfinite(filled).any() or not np.isfinite(empty).any():
        return (0.0, False)
    top = filled.max(axis=1)
    bottom = empty.min(axis=1)
    gap = float(bottom.min() - top.max())
    return (max(gap, 0.0), bool(np.argmax(top) == np.argmin(bottom)))


def k_location(bands, k: int | None) -> str:
    """Where k-point ``k`` lies: its label ("X"), the path segment it is on
    ("Γ–X"), or its fractional coordinates on a mesh."""
    if bands is None or k is None:
        return ""
    label = bands.label_at(k)
    if label:
        return label
    if bands.path and bands.labels:
        before = [lab for i, lab in bands.labels if i < k]
        after = [lab for i, lab in bands.labels if i > k]
        if before and after:
            return f"{before[-1]}–{after[0]}"
    f = bands.kpoints[k]
    if np.abs(f - np.round(f)).sum() < 1e-5:
        return "Γ"
    return "(" + ", ".join(f"{x:.3f}" for x in f) + ")"


def describe_gap(info: GapInfo | None, bands=None) -> str:
    """One line for status bars and the CLI, e.g. "Indirect gap 0.614 eV (Γ → Γ–X)"."""
    if info is None:
        return "No band information"
    if info.is_metal:
        text = "Metal"
        if info.vbm is not None and info.cbm is not None and info.cbm - info.vbm > 0.05:
            text += (f" (partially filled bands; filled and empty states "
                     f"{info.cbm - info.vbm:.2f} eV apart on this k-mesh)")  # fmt: skip
        return text
    kind = "Direct" if info.direct else "Indirect"
    text = f"{kind} gap {info.gap:.3f} eV"
    a, b = k_location(bands, info.vbm_k), k_location(bands, info.cbm_k)
    if info.direct and a:
        text += f" at {a}"
    elif a and b:
        text += f" ({a} → {b})"
    if not info.direct and info.direct_gap is not None:
        where = k_location(bands, info.direct_gap_k)
        text += f"; direct gap {info.direct_gap:.3f} eV" + (f" at {where}" if where else "")
    return text


def spins_identical(es, tol: float = 5e-3) -> bool:
    """Spin-polarised run that came out non-magnetic: the same occupations in both
    channels and eigenvalues that agree on average to ``tol`` eV (high, unconverged
    empty bands of non-self-consistent runs can differ by more)."""
    b = es.bands
    if b is not None and b.nspin == 2:
        if b.occupations is not None and np.max(np.abs(b.occupations[0] - b.occupations[1])) > 1e-3:
            return False
        return bool(np.mean(np.abs(b.eigenvalues[0] - b.eigenvalues[1])) < tol)
    d = es.dos
    if d is not None and d.nspin == 2:
        return bool(np.max(np.abs(d.total[0] - d.total[1])) < 1e-3 * max(d.total.max(), 1))
    return False
