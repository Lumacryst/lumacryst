"""Boltzmann transport coefficients in the constant-relaxation-time approximation,
with BoltzTraP2 (L02).

BoltzTraP2 does the physics: it interpolates the bands of a DFT run on a uniform
k-mesh with star functions and integrates the Onsager coefficients. This module
finds the run, chooses settings, and hands back plain arrays in everyday units.

Everything that involves the relaxation time τ is reported *divided by τ*: the
method does not know τ, and a conductivity quoted without saying which τ was
assumed cannot be compared with anything.

Licensed GPL-3.0-or-later, as BoltzTraP2 is. Not part of LumaCryst's core.
"""

from __future__ import annotations

import gzip
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HARTREE_EV = 27.211386245988
RUN_FILES = ("vasprun.xml", "vasprun.xml.gz")


class TransportError(ValueError):
    """The run cannot be used; the message says why."""


@dataclass
class TransportResult:
    mu: np.ndarray  # (n,) eV, chemical potential relative to the run's Fermi level
    temperature: float  # K
    seebeck: np.ndarray  # (n, 3, 3) V/K
    sigma: np.ndarray  # (n, 3, 3) S/(m·s): conductivity divided by τ
    kappa: np.ndarray  # (n, 3, 3) W/(m·K·s): electronic thermal conductivity over τ
    carriers: np.ndarray  # (n,) electrons added per cell (negative: holes)
    volume: float  # Å³
    fermi: float  # eV, of the run
    gap: tuple[float, float] | None  # eV relative to the Fermi level: band edges
    kpoints: int
    bands: int
    multiplier: int
    source: str = ""
    notes: list[str] = field(default_factory=list)

    def trace(self, tensor: np.ndarray) -> np.ndarray:
        return np.trace(tensor, axis1=1, axis2=2) / 3.0

    @property
    def power_factor(self) -> np.ndarray:
        """S² σ/τ, W/(m·K²·s), from the direction averages."""
        return self.trace(self.seebeck) ** 2 * self.trace(self.sigma)

    def doping(self) -> np.ndarray:
        """Carrier concentration, cm⁻³ (positive: electrons added)."""
        return self.carriers / (self.volume * 1e-24)

    def summary(self) -> str:
        s = 1e6 * self.trace(self.seebeck)
        lines = [f"Transport at {self.temperature:g} K from {self.source or 'the run'}: "
                 f"{self.kpoints} k-points, {self.bands} bands, interpolated ×{self.multiplier}",
                 f"  chemical potential from {self.mu.min():+.2f} to {self.mu.max():+.2f} eV "
                 "about the Fermi level"]  # fmt: skip
        if self.gap is not None:
            lines.append(f"  band edges at {self.gap[0]:+.3f} and {self.gap[1]:+.3f} eV: a gap of "
                         f"{self.gap[1] - self.gap[0]:.3f} eV")  # fmt: skip
        else:
            lines.append("  no gap at the Fermi level: a metal")
        k_max, k_min = int(np.argmax(s)), int(np.argmin(s))
        lines.append(
            f"  Seebeck coefficient from {s[k_min]:+.0f} µV/K (at {self.mu[k_min]:+.2f} eV) "
            f"to {s[k_max]:+.0f} µV/K (at {self.mu[k_max]:+.2f} eV)"
        )
        zero = int(np.argmin(np.abs(self.mu)))
        lines.append(f"  at the Fermi level: S = {s[zero]:+.1f} µV/K, "
                     f"σ/τ = {self.trace(self.sigma)[zero]:.3e} S/(m·s)")  # fmt: skip
        best = int(np.argmax(self.power_factor))
        lines.append(f"  largest power factor S²σ/τ = {self.power_factor[best]:.3e} W/(m·K²·s) "
                     f"at {self.mu[best]:+.2f} eV")  # fmt: skip
        spread = np.ptp(np.diagonal(self.sigma[zero]))
        if spread > 0.02 * abs(np.trace(self.sigma[zero]) / 3):
            d = np.diagonal(self.sigma[zero])
            lines.append(f"  anisotropic: σ/τ along x, y, z = {d[0]:.2e}, {d[1]:.2e}, {d[2]:.2e}")
        lines.append("  σ and κ are divided by the relaxation time τ, which this method does "
                     "not give (1e-14 s is a common first guess)")  # fmt: skip
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def _run_folder(path: Path, scratch: Path) -> Path:
    """A folder holding a plain vasprun.xml (BoltzTraP2 reads neither .gz nor a file
    path)."""
    path = Path(path)
    if path.is_dir():
        found = next((path / n for n in RUN_FILES if (path / n).is_file()), None)
    else:
        found = path if path.is_file() else None
    if found is None:
        raise TransportError(f"{path.name}: no vasprun.xml here. BoltzTraP2 needs a VASP run "
                             "on a uniform k-mesh")  # fmt: skip
    if found.name == "vasprun.xml" and path.is_dir():
        return path
    target = scratch / "vasprun.xml"
    if found.suffix == ".gz":
        with gzip.open(found, "rb") as source, open(target, "wb") as out:
            shutil.copyfileobj(source, out)
    else:
        shutil.copyfile(found, target)
    return scratch


def compute(path, temperature: float = 300.0, multiplier: int = 5, window: float = 1.0,
            points: int = 201, energy_points: int = 4000) -> TransportResult:  # fmt: skip
    """Transport coefficients against the chemical potential, ``window`` eV either
    side of the run's Fermi level. ``multiplier``: how many times more k-points the
    interpolation uses than the run."""
    try:
        from BoltzTraP2 import bandlib, fite, sphere
        from BoltzTraP2 import dft as btp_dft
    except ImportError as error:
        raise TransportError("BoltzTraP2 is not installed: pip install BoltzTraP2") from error

    if temperature <= 0:
        raise TransportError("the temperature must be above 0 K")
    if multiplier < 1:
        raise TransportError("the interpolation multiplier is 1 or more")
    path = Path(path)
    with tempfile.TemporaryDirectory() as scratch:
        folder = _run_folder(path, Path(scratch))
        try:
            data = btp_dft.DFTData(str(folder))
        except Exception as error:
            raise TransportError(f"BoltzTraP2 could not read the run: {error}") from error
        n_k = len(data.kpoints)
        try:
            equivalences = sphere.get_equivalences(data.atoms, data.magmom, n_k * multiplier)
            coefficients = fite.fitde3D(data, equivalences)
        except ValueError as error:
            raise TransportError(
                "the bands could not be interpolated from these k-points. BoltzTraP2 needs "
                "a uniform mesh over the whole zone (not a band path), and a larger "
                f"multiplier may help. ({error})"
            ) from error
        lattice = data.get_lattvec()
        eband, vvband, _c = fite.getBTPbands(equivalences, coefficients, lattice)
        epsilon, dos, vvdos, _cdos = bandlib.BTPDOS(eband, vvband, npts=energy_points)
        fermi = float(data.fermi)
        mu_ev = np.linspace(-window, window, points)
        mu = fermi + mu_ev / HARTREE_EV
        inside = (mu > epsilon[0]) & (mu < epsilon[-1])
        if inside.sum() < 3:
            raise TransportError("the bands of this run do not span the chemical potentials "
                                 "asked for")  # fmt: skip
        mu, mu_ev = mu[inside], mu_ev[inside]
        t = np.array([float(temperature)])
        n, l0, l1, l2, _lm = bandlib.fermiintegrals(epsilon, dos, vvdos, mur=mu, Tr=t,
                                                    dosweight=data.dosweight)  # fmt: skip
        volume = float(data.get_volume())
        sigma, seebeck, kappa, _hall = bandlib.calc_Onsager_coefficients(l0, l1, l2, mu, t,
                                                                         volume)  # fmt: skip
        n0 = bandlib.calc_N(epsilon, dos, fermi, float(temperature), dosweight=data.dosweight)
        carriers = -(n[0] - n0)  # calc_N counts electrons negatively
        gap = _gap(np.asarray(data.ebands), fermi)
        volume_a3 = volume * 0.529177210903**3
        notes = []
        if n_k < 50:
            notes.append(f"only {n_k} k-points in the run: the interpolation is coarse; "
                         "transport wants a dense mesh")  # fmt: skip
        source = path.name if path.is_dir() else path.parent.name
        return TransportResult(mu_ev, float(temperature), seebeck[0], sigma[0], kappa[0],
                               np.asarray(carriers, float), volume_a3, fermi * HARTREE_EV, gap,
                               n_k, int(np.asarray(data.ebands).shape[0]), int(multiplier),
                               source, notes)  # fmt: skip


def _gap(ebands: np.ndarray, fermi: float) -> tuple[float, float] | None:
    """Band edges (eV about the Fermi level) when no band crosses it."""
    below = ebands.max(axis=1) < fermi
    above = ebands.min(axis=1) > fermi
    if not (below | above).all() or not below.any() or not above.any():
        return None
    vbm = float(ebands[below].max() - fermi) * HARTREE_EV
    cbm = float(ebands[above].min() - fermi) * HARTREE_EV
    return (vbm, cbm)
