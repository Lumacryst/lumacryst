"""Electronic structure data (A03): eigenvalues along a k-path or mesh, densities of
states and their projections. Plain NumPy arrays, independent of the DFT code that
produced them. Energies are absolute (eV, as written by the code); plots subtract a
reference (Fermi level or VBM).

Array layout: spin first (1 or 2 channels), then k-point, then band.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ORBITALS = ("s", "p", "d", "f")


@dataclass(frozen=True, eq=False)
class Bands:
    """Eigenvalues at a list of k-points.

    ``path`` is True for band-structure runs (a line through the Brillouin zone);
    then ``distances`` is the cumulative path length (1/Å, with the 2π) and ``labels``
    holds the high-symmetry points as ``(k index, label)``. Discontinuities in the path
    (e.g. "K|U") appear as consecutive k indices in ``breaks``: the line is not drawn
    from ``i`` to ``i + 1`` for ``i`` in ``breaks``.
    """

    kpoints: np.ndarray  # (nk, 3) fractional reciprocal coordinates
    eigenvalues: np.ndarray  # (nspin, nk, nbands) eV
    occupations: np.ndarray | None = None  # (nspin, nk, nbands), 0..1 per spin channel
    weights: np.ndarray | None = None  # (nk,)
    path: bool = False
    distances: np.ndarray | None = None  # (nk,)
    labels: tuple[tuple[int, str], ...] = ()
    breaks: tuple[int, ...] = ()
    #: Fat-band weights per element ("Fe") and element + orbital ("Fe d"),
    #: each (nspin, nk, nbands), summed over the atoms of that element.
    projections: dict[str, np.ndarray] = field(default_factory=dict)
    #: Weight on each atom, (nspin, nk, nbands, natoms), summed over orbitals; this is
    #: what the inverse participation ratio of F12 is computed from.
    site_projections: np.ndarray | None = None

    @property
    def nspin(self) -> int:
        return int(self.eigenvalues.shape[0])

    @property
    def nk(self) -> int:
        return int(self.eigenvalues.shape[1])

    @property
    def nbands(self) -> int:
        return int(self.eigenvalues.shape[2])

    def label_at(self, k: int) -> str:
        return next((lab for i, lab in self.labels if i == k), "")


@dataclass(frozen=True, eq=False)
class DOS:
    """Densities of states (states/eV per cell, per spin channel)."""

    energies: np.ndarray  # (ne,) eV
    total: np.ndarray  # (nspin, ne)
    #: "Fe", "Fe d", "O p", ... -> (nspin, ne)
    projected: dict[str, np.ndarray] = field(default_factory=dict)
    #: Integrated total DOS as written by the code (nspin, ne). More accurate than
    #: summing ``total``: narrow core states (e.g. Li 1s) can be missed by the DOS
    #: grid but are counted in the code's integral.
    integrated_total: np.ndarray | None = None

    @property
    def nspin(self) -> int:
        return int(self.total.shape[0])

    def integrated(self, up_to: float, key: str | None = None) -> float:
        """States below ``up_to`` (eV), both spins: the electron count at the Fermi level.

        Uses the code's own integrated DOS when available (total DOS only), otherwise
        sums the DOS bins (VASP's convention: N(E_i) = sum over j <= i of DOS_j dE)."""
        e = self.energies
        if key is None and self.integrated_total is not None:
            return float(sum(np.interp(up_to, e, ch) for ch in self.integrated_total))
        d = self.total if key is None else self.projected[key]
        if len(e) < 2:
            return 0.0
        de = float(np.mean(np.diff(e)))
        return float(sum(ch[e <= up_to].sum() * de for ch in d))


@dataclass(frozen=True)
class GapInfo:
    """Band edges. Energies in eV; k indices refer to :attr:`Bands.kpoints`."""

    is_metal: bool
    gap: float = 0.0
    direct: bool = False
    vbm: float | None = None
    cbm: float | None = None
    vbm_k: int | None = None
    cbm_k: int | None = None
    vbm_spin: int | None = None
    cbm_spin: int | None = None
    direct_gap: float | None = None  # smallest gap at one k-point
    direct_gap_k: int | None = None
    #: Per spin channel for spin-polarised runs: [(gap, direct), ...]
    spin_gaps: tuple[tuple[float, bool], ...] = ()


@dataclass(frozen=True, eq=False)
class ElectronicStructure:
    efermi: float
    bands: Bands | None = None
    dos: DOS | None = None
    gap: GapInfo | None = None
    nelect: float | None = None
    code: str = "VASP"
    #: Calculation details worth showing next to a plot (ISMEAR, SIGMA, functional...).
    details: dict = field(default_factory=dict)

    @property
    def nspin(self) -> int:
        if self.bands is not None:
            return self.bands.nspin
        return self.dos.nspin if self.dos is not None else 1

    def reference(self, kind: str = "auto") -> float:
        """Energy zero for plots: "fermi", "vbm", or "auto" (VBM for insulators,
        Fermi level for metals)."""
        if kind == "fermi" or self.gap is None or self.gap.is_metal or self.gap.vbm is None:
            return float(self.efermi)
        if kind in ("vbm", "auto"):
            return float(self.gap.vbm)
        raise ValueError(f"unknown energy reference {kind!r}")

    def with_dos(self, other: ElectronicStructure, source: str = "") -> ElectronicStructure:
        """This band structure with the DOS of another run (normally the SCF run the
        band path was computed from). Energies of both runs share one potential, so no
        shift is applied; the Fermi level is taken from the DOS run."""
        from dataclasses import replace

        if other.dos is None:
            raise ValueError("the other calculation has no DOS")
        details = {**self.details, "dos source": source or "other run"}
        return replace(self, dos=other.dos, efermi=other.efermi, details=details)

    @property
    def projection_keys(self) -> list[str]:
        keys = set(self.dos.projected) if self.dos is not None else set()
        if self.bands is not None:
            keys |= set(self.bands.projections)
        return sorted(keys, key=_key_order)


def _key_order(key: str):
    element, _, orbital = key.partition(" ")
    return (element, ORBITALS.index(orbital) if orbital in ORBITALS else -1)
