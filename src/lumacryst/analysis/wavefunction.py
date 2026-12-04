"""Wavefunction analysis (F12): what a state is made of, and how localised it is.

Three things a band-structure run can already answer, from the projections the code
writes (VASP's PROCAR / projected eigenvalues in vasprun.xml):

* **Orbital character** of one state (spin, k-point, band): how much of it sits on
  each element and each orbital.
* **Localisation** through the inverse participation ratio,
  ``IPR = Σ_i w_i² / (Σ_i w_i)²`` over the per-atom weights ``w_i`` (Wegner,
  *Z. Phys. B* 36, 209 (1980); Thouless, *Phys. Rep.* 13, 93 (1974)). A state spread
  evenly over N atoms has IPR = 1/N, a state on one atom has IPR = 1, so
  ``1/IPR`` reads as "how many atoms this state lives on".
* **Band- and k-resolved partial charge**: which states to ask VASP to write out as a
  PARCHG, and the INCAR that does it (``LPARD``, ``IBAND``, ``KPUSE``).

The numbers come from our own arrays, so any code whose output we read works.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class WavefunctionError(ValueError):
    pass


@dataclass(frozen=True)
class StateCharacter:
    """One state (spin, k-point, band) and what it is made of."""

    spin: int
    kpoint: int
    band: int
    energy: float  # eV
    occupation: float | None
    weights: dict[str, float]  # "Fe", "Fe d", … normalised to the projected total
    ipr: float  # inverse participation ratio over atoms
    sites: np.ndarray | None = None  # per-atom weights, normalised

    @property
    def participation(self) -> float:
        """How many atoms the state effectively lives on (1 / IPR)."""
        return float(1.0 / self.ipr) if self.ipr > 0 else 0.0

    @property
    def localised(self) -> bool:
        """True when the state sits on a handful of atoms rather than the whole cell."""
        n = len(self.sites) if self.sites is not None else 0
        return bool(n and self.participation < max(2.0, 0.1 * n))

    def main_character(self, limit: int = 3) -> str:
        """The largest contributions, e.g. "Fe d 62%, O p 21%"."""
        detailed = {k: v for k, v in self.weights.items() if " " in k}
        source = detailed or self.weights
        top = sorted(source.items(), key=lambda kv: -kv[1])[:limit]
        return ", ".join(f"{k} {100 * v:.0f}%" for k, v in top if v > 0.005)

    def top_atoms(self, limit: int = 5) -> list[tuple[int, float]]:
        """(atom index, weight) of the atoms carrying most of the state."""
        if self.sites is None:
            return []
        order = np.argsort(self.sites)[::-1][:limit]
        return [(int(i), float(self.sites[i])) for i in order if self.sites[i] > 1e-6]


def inverse_participation_ratio(weights) -> float:
    """``Σ w² / (Σ w)²`` over the per-atom weights of one state (F12)."""
    w = np.asarray(weights, float)
    w = np.where(w > 0, w, 0.0)
    total = w.sum()
    if total <= 0:
        return 0.0
    return float((w**2).sum() / total**2)


def site_weights(bands, spin: int, kpoint: int, band: int) -> np.ndarray | None:
    """Per-atom weights of one state, if the run carried site projections."""
    sites = getattr(bands, "site_projections", None)
    if sites is None:
        return None
    sites = np.asarray(sites, float)
    try:
        w = sites[spin, kpoint, band]
    except IndexError as e:
        raise WavefunctionError(f"no such state: spin {spin}, k {kpoint}, band {band}") from e
    total = float(w.sum())
    return w / total if total > 0 else w


def character(electronic, spin: int = 0, kpoint: int = 0, band: int = 0) -> StateCharacter:
    """What one state is made of, and how localised it is (F12)."""
    bands = getattr(electronic, "bands", electronic)
    if bands is None:
        raise WavefunctionError("this run has no bands")
    try:
        energy = float(bands.eigenvalues[spin, kpoint, band])
    except IndexError as e:
        raise WavefunctionError(f"no such state: spin {spin}, k {kpoint}, band {band}") from e
    occupation = None
    if bands.occupations is not None:
        occupation = float(bands.occupations[spin, kpoint, band])
    weights: dict[str, float] = {}
    totals = {k: float(np.asarray(v)[spin, kpoint, band]) for k, v in bands.projections.items()}
    element_total = sum(v for k, v in totals.items() if " " not in k)
    if element_total > 0:
        weights = {k: v / element_total for k, v in totals.items()}
    sites = site_weights(bands, spin, kpoint, band)
    ipr = inverse_participation_ratio(sites) if sites is not None else 0.0
    return StateCharacter(int(spin), int(kpoint), int(band), energy, occupation,
                          weights, ipr, sites)  # fmt: skip


def states_near(electronic, energy: float | None = None, window: float = 1.0,
                spin: int | None = None, limit: int = 200) -> list[StateCharacter]:  # fmt: skip
    """Every state within ``window`` eV of ``energy`` (the Fermi level by default),
    most localised first — the usual way to find a defect or gap state (F12)."""
    bands = getattr(electronic, "bands", electronic)
    if bands is None:
        raise WavefunctionError("this run has no bands")
    reference = energy if energy is not None else float(getattr(electronic, "efermi", 0.0))
    eig = np.asarray(bands.eigenvalues, float)
    spins = range(eig.shape[0]) if spin is None else [int(spin)]
    found = []
    for s in spins:
        picks = np.argwhere(np.abs(eig[s] - reference) <= window)
        for k, b in picks:
            found.append(character(electronic, s, int(k), int(b)))
            if len(found) >= limit:
                break
    found.sort(key=lambda c: (-c.ipr, abs(c.energy - reference)))
    return found


def projected_weight(bands, spin: int, kpoint: int, band: int) -> float:
    """How much of a state sits inside the PAW spheres at all (0 when unprojected)."""
    sites = getattr(bands, "site_projections", None)
    if sites is None:
        return 0.0
    return float(np.asarray(sites, float)[spin, kpoint, band].sum())


#: States whose projected weight is below this fraction of the largest are ignored
#: when ranking: high-lying free-electron-like states have almost nothing inside the
#: PAW spheres, so their IPR is noise rather than localisation.
MIN_PROJECTED = 0.05


@dataclass(frozen=True)
class Localisation:
    """IPR of every state, for a map over the bands."""

    values: np.ndarray  # (nspin, nk, nbands)
    energies: np.ndarray  # (nspin, nk, nbands) eV
    totals: np.ndarray | None = None  # projected weight of each state

    @property
    def participation(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.values > 0, 1.0 / self.values, 0.0)

    def reliable(self, min_projected: float = MIN_PROJECTED) -> np.ndarray:
        """Which states carry enough projected weight for their IPR to mean anything."""
        if self.totals is None:
            return self.values > 0
        largest = float(np.max(self.totals)) if self.totals.size else 0.0
        if largest <= 0:
            return np.zeros(self.values.shape, bool)
        return (self.totals >= min_projected * largest) & (self.values > 0)

    def most_localised(self, n: int = 10, min_projected: float = MIN_PROJECTED
                       ) -> list[tuple[int, int, int, float, float]]:  # fmt: skip
        """(spin, k, band, energy, IPR) of the ``n`` most localised states, leaving out
        states with too little projected weight to judge."""
        mask = self.reliable(min_projected)
        values = np.where(mask, self.values, -1.0)
        flat = np.argsort(values, axis=None)[::-1][:n]
        out = []
        for index in flat:
            s, k, b = np.unravel_index(index, values.shape)
            if values[s, k, b] < 0:
                break
            out.append((int(s), int(k), int(b), float(self.energies[s, k, b]),
                        float(self.values[s, k, b])))  # fmt: skip
        return out


def localisation(electronic) -> Localisation:
    """IPR of every state in the run (F12). Needs site projections (LORBIT = 11)."""
    bands = getattr(electronic, "bands", electronic)
    if bands is None:
        raise WavefunctionError("this run has no bands")
    sites = getattr(bands, "site_projections", None)
    if sites is None:
        raise WavefunctionError(
            "this run has no per-atom projections: run with LORBIT = 11 and read the "
            "vasprun.xml (or PROCAR) of that run"
        )
    w = np.asarray(sites, float)
    totals = w.sum(axis=-1)
    safe = np.where(totals > 0, totals, 1.0)
    values = np.where(totals > 0, (w**2).sum(axis=-1) / safe**2, 0.0)
    return Localisation(values, np.asarray(bands.eigenvalues, float), totals)


# ------------------------------------------------------------- partial charge (PARCHG)
@dataclass(frozen=True)
class PartialChargeRequest:
    """Which states VASP should write out as a PARCHG."""

    bands: tuple[int, ...] = ()  # 1-based band numbers, as VASP counts them
    kpoints: tuple[int, ...] = ()  # 1-based k-point numbers; empty = all
    energy_window: tuple[float, float] | None = None  # eV relative to E_F
    separate_bands: bool = True
    separate_kpoints: bool = False

    def incar_lines(self) -> list[tuple[str, object, str]]:
        """(tag, value, comment) for the INCAR of a partial-charge run."""
        out: list[tuple[str, object, str]] = [
            ("LPARD", True, "write partial charge densities (PARCHG)"),
            ("ISTART", 1, "read the WAVECAR of the finished run"),
            ("NSW", 0, "no ionic steps"),
            ("LWAVE", False, ""),
            ("LCHARG", False, ""),
        ]
        if self.energy_window:
            low, high = self.energy_window
            out.append(("NBMOD", -3, "EINT is relative to the Fermi level"))
            out.append(("EINT", f"{low:g} {high:g}", "energy window (eV) around E_F"))
        elif self.bands:
            out.append(("IBAND", " ".join(str(int(b)) for b in self.bands),
                        "bands to write out (1-based)"))  # fmt: skip
        if self.kpoints:
            out.append(("KPUSE", " ".join(str(int(k)) for k in self.kpoints),
                        "k-points to use (1-based)"))  # fmt: skip
        out.append(("LSEPB", self.separate_bands, "one file per band"))
        out.append(("LSEPK", self.separate_kpoints, "one file per k-point"))
        return out

    @property
    def text(self) -> str:
        parts = []
        if self.energy_window:
            parts.append(f"states within {self.energy_window[0]:g} … "
                         f"{self.energy_window[1]:g} eV of E_F")  # fmt: skip
        if self.bands:
            parts.append("bands " + ", ".join(str(b) for b in self.bands))
        if self.kpoints:
            parts.append("k-points " + ", ".join(str(k) for k in self.kpoints))
        return "; ".join(parts) or "every occupied state"


def request_for(states, separate_bands: bool = True,
                separate_kpoints: bool = False) -> PartialChargeRequest:  # fmt: skip
    """A PARCHG request for a list of states (as VASP counts them, from 1)."""
    bands = tuple(sorted({int(s.band) + 1 for s in states}))
    kpoints = tuple(sorted({int(s.kpoint) + 1 for s in states}))
    return PartialChargeRequest(bands=bands, kpoints=kpoints,
                                separate_bands=separate_bands,
                                separate_kpoints=separate_kpoints)  # fmt: skip
