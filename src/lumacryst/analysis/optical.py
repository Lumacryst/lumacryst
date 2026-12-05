"""Optical constants from the dielectric function (L01).

A DFT run with ``LOPTICS`` writes the frequency-dependent dielectric function, and
everything an experimentalist measures follows from it by algebra. The formulas are
standard (Fox, *Optical Properties of Solids*; Dresselhaus's lecture notes) and are
written out here from the definitions rather than taken from another code:

With the complex dielectric function ``e = e1 + i e2`` and the complex refractive
index ``n + ik`` satisfying ``(n + ik)^2 = e``:

* **refractive index** ``n = sqrt((|e| + e1) / 2)``
* **extinction coefficient** ``k = sqrt((|e| - e1) / 2)``
* **absorption coefficient** ``alpha = 2 w k / c``, which in practical units is
  ``alpha [cm^-1] = 4 pi k / lambda`` with the vacuum wavelength in cm
* **reflectivity** at normal incidence ``R = ((n-1)^2 + k^2) / ((n+1)^2 + k^2)``
* **energy-loss function** ``L = e2 / (e1^2 + e2^2)``, whose peaks are the plasmons
* **optical conductivity** ``sigma1 = w e2 e0``

Two things are worth knowing about what these numbers mean. The dielectric function
from a standard run is computed in the independent-particle approximation: there are
no excitonic effects, so an absorption onset is typically at the band gap rather than
below it, and for many semiconductors that gap is itself underestimated. And the
tensor is anisotropic in anything but a cubic crystal; the average of the three
diagonal components is what a measurement on a powder compares with, so both the
average and the individual components are offered rather than silently averaged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Directions a tensor component can be reported for.
COMPONENTS = ("average", "xx", "yy", "zz", "xy", "yz", "zx")
#: The quantities we derive, with their units.
QUANTITIES = {
    "e1": ("Real dielectric function", ""),
    "e2": ("Imaginary dielectric function", ""),
    "n": ("Refractive index", ""),
    "k": ("Extinction coefficient", ""),
    "absorption": ("Absorption coefficient", "cm⁻¹"),
    "reflectivity": ("Reflectivity", ""),
    "loss": ("Energy-loss function", ""),
    "conductivity": ("Optical conductivity", "1/(Ω·cm)"),
}
#: hc in eV·nm, for turning a photon energy into a wavelength.
HC_EV_NM = 1239.841984


class OpticalError(Exception):
    """Raised when optical constants cannot be worked out, with the reason."""


@dataclass
class Optical:
    """The optical constants on the energy grid the run used."""

    energies: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    component: str = "average"
    #: Static dielectric constant: the real part extrapolated to zero energy.
    static: float = 0.0
    #: Where the imaginary part first rises above the noise, in eV.
    onset: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def modulus(self) -> np.ndarray:
        return np.hypot(self.e1, self.e2)

    @property
    def n(self) -> np.ndarray:
        """Refractive index."""
        return np.sqrt(np.maximum((self.modulus + self.e1) / 2.0, 0.0))

    @property
    def k(self) -> np.ndarray:
        """Extinction coefficient."""
        return np.sqrt(np.maximum((self.modulus - self.e1) / 2.0, 0.0))

    @property
    def absorption(self) -> np.ndarray:
        """Absorption coefficient in cm⁻¹."""
        with np.errstate(divide="ignore", invalid="ignore"):
            wavelength_nm = np.where(self.energies > 0, HC_EV_NM / self.energies, np.inf)
        wavelength_cm = wavelength_nm * 1e-7
        return np.where(np.isfinite(wavelength_cm), 4.0 * np.pi * self.k / wavelength_cm, 0.0)

    @property
    def reflectivity(self) -> np.ndarray:
        """Reflectivity at normal incidence, from vacuum."""
        n, k = self.n, self.k
        return ((n - 1.0) ** 2 + k**2) / ((n + 1.0) ** 2 + k**2)

    @property
    def loss(self) -> np.ndarray:
        """Energy-loss function; its peaks are the plasmon energies."""
        denominator = self.e1**2 + self.e2**2
        safe = np.where(denominator == 0, 1.0, denominator)
        return np.where(denominator > 0, self.e2 / safe, 0.0)

    @property
    def conductivity(self) -> np.ndarray:
        """Real optical conductivity in 1/(Ω·cm).

        ``sigma1 = w e2 e0``; in these units that is ``e2 E / (hbar) * e0``, which
        works out to ``e2 * E[eV] * 4.5546e3`` inverse ohm-centimetres.
        """
        return self.e2 * self.energies * 4554.6

    def quantity(self, name: str) -> np.ndarray:
        if name not in QUANTITIES:
            raise OpticalError(f"unknown quantity {name!r}; try one of {', '.join(QUANTITIES)}")
        return np.asarray(getattr(self, name), float)

    def at(self, energy: float, name: str = "n") -> float:
        """One quantity at one photon energy, interpolated."""
        return float(np.interp(float(energy), self.energies, self.quantity(name)))

    def describe(self) -> str:
        text = (
            f"{self.component}: static dielectric constant {self.static:.3f}, "
            f"n(0) = {np.sqrt(max(self.static, 0.0)):.3f}"
        )
        if self.onset:
            text += f", absorption rises from {self.onset:.2f} eV"
        peak = int(np.argmax(self.loss)) if len(self.loss) else 0
        if len(self.energies) > peak:
            text += f", loss peaks at {self.energies[peak]:.2f} eV"
        return text


def _component(tensor: np.ndarray, component: str) -> np.ndarray:
    """One component of a (frequency, 6) Voigt-ordered tensor, or the average."""
    order = {"xx": 0, "yy": 1, "zz": 2, "xy": 3, "yz": 4, "zx": 5}
    if component == "average":
        return tensor[:, :3].mean(axis=1)
    if component not in order:
        raise OpticalError(f"unknown component {component!r}; try one of {', '.join(COMPONENTS)}")
    index = order[component]
    if tensor.shape[1] <= index:
        raise OpticalError(f"this run has no {component} component")
    return tensor[:, index]


def from_dielectric(energies, real, imaginary, component: str = "average") -> Optical:
    """Optical constants from a dielectric function as VASP writes it.

    ``real`` and ``imaginary`` are (frequency, 6) in Voigt order, which is what
    pymatgen's ``Vasprun.dielectric`` gives; a plain (frequency,) array is taken as
    already-averaged.
    """
    energies = np.asarray(energies, float).reshape(-1)
    if energies.size < 2:
        raise OpticalError("the dielectric function needs at least two energies")
    real = np.asarray(real, float)
    imaginary = np.asarray(imaginary, float)
    if real.ndim == 1:
        if component not in ("average", "xx"):
            raise OpticalError("this dielectric function is already averaged over directions")
        e1, e2 = real, imaginary
    else:
        e1 = _component(real, component)
        e2 = _component(imaginary, component)
    if not (len(e1) == len(e2) == len(energies)):
        raise OpticalError("the energies and the dielectric function are different lengths")

    order = np.argsort(energies)
    energies, e1, e2 = energies[order], e1[order], e2[order]
    result = Optical(energies=energies, e1=e1, e2=e2, component=component)
    result.static = float(np.interp(0.0, energies, e1))
    result.onset = _onset(energies, e2)
    if np.any(e2 < -1e-6):
        result.warnings.append(
            "The imaginary part goes negative somewhere, which it cannot physically do: "
            "the run's frequency grid or NBANDS is probably too coarse."
        )
    if energies[-1] < 10.0:
        result.warnings.append(
            f"The dielectric function stops at {energies[-1]:.1f} eV. Sum rules and the "
            "loss function need a wider range to be trusted."
        )
    return result


def _onset(energies: np.ndarray, e2: np.ndarray, fraction: float = 0.01) -> float:
    """The energy at which absorption first rises above a fraction of its peak."""
    peak = float(np.max(e2)) if len(e2) else 0.0
    if peak <= 0:
        return 0.0
    above = np.flatnonzero(e2 > fraction * peak)
    return float(energies[above[0]]) if above.size else 0.0


def from_electronic(electronic, component: str = "average") -> Optical:
    """Optical constants out of a parsed run, if it carries a dielectric function."""
    dielectric = (getattr(electronic, "details", {}) or {}).get("dielectric")
    if not dielectric:
        raise OpticalError(
            "this run has no dielectric function. Re-run with LOPTICS = .TRUE. (and "
            "enough empty bands) and open the vasprun.xml it writes."
        )
    energies, real, imaginary = dielectric
    return from_dielectric(energies, real, imaginary, component)


# ------------------------------------------------------------------- the d band
#: Default window for a band centre, in eV about the Fermi level. A moment has to be
#: taken over *something*, and the answer depends on what: this is stated rather than
#: guessed, and :attr:`BandCentre.captured` says how much of the band it caught.
DEFAULT_WINDOW = (-15.0, 15.0)
#: Below this fraction of the projection's weight, the window is cutting the band off
#: and the number is not the band centre.
ENOUGH_WEIGHT = 0.9
#: Below this fraction there is nothing in the window worth taking a moment of.
NEGLIGIBLE = 1e-6


@dataclass
class BandCentre:
    """Where a projected band sits and how wide it is (D15)."""

    key: str = ""
    #: First moment of the projected DOS about the Fermi level, in eV.
    centre: float = 0.0
    #: Second moment (root mean square width), in eV.
    width: float = 0.0
    #: Filling: states below the Fermi level over all states in the window, 0 to 1.
    filling: float = 0.0
    #: The window the moments were taken over, in eV relative to the Fermi level.
    window: tuple[float, float] = (0.0, 0.0)
    #: States inside the window.
    states: float = 0.0
    #: What fraction of the projection's whole weight the window caught.
    captured: float = 1.0
    warnings: list[str] = field(default_factory=list)

    @property
    def trustworthy(self) -> bool:
        """Did the window catch enough of the band for the moment to mean anything?"""
        return self.captured >= ENOUGH_WEIGHT

    def describe(self) -> str:
        text = (
            f"{self.key}: centre {self.centre:+.3f} eV relative to the Fermi level, "
            f"width {self.width:.3f} eV, {100 * self.filling:.1f}% filled "
            f"({self.states:.2f} states in {self.window[0]:+g} to {self.window[1]:+g} eV, "
            f"{100 * self.captured:.0f}% of the projection)"
        )
        return text


def band_centre(dos, key: str, efermi: float = 0.0, window=None,
                orbital: str | None = None) -> BandCentre:  # fmt: skip
    """The centre and width of a projected band — the d-band centre (D15).

    The d-band centre is the first moment of the d-projected density of states about
    the Fermi level, and with the width (the second moment) it is the usual descriptor
    for the reactivity of a transition-metal surface (Hammer & Nørskov).

    A moment has to be taken over some window, and the answer depends on which: a
    projected DOS has small numerical tails across the whole grid, and integrating all
    of them gives a "centre" tens of eV from the Fermi level that describes nothing.
    So the window is :data:`DEFAULT_WINDOW` unless given, the report states it, and
    :attr:`BandCentre.captured` says what fraction of the projection's weight fell
    inside — below 90% the result carries a warning, because then the window is
    cutting the band off rather than bounding it.
    """
    if dos is None:
        raise OpticalError("there is no density of states to take moments of")
    name = key if orbital is None else f"{key} {orbital}"
    projected = getattr(dos, "projected", {}) or {}
    if name not in projected:
        available = ", ".join(sorted(projected)[:12]) or "none"
        raise OpticalError(f"this run has no {name!r} projection. It has: {available}")
    energies = np.asarray(dos.energies, float) - float(efermi)
    density = np.asarray(projected[name], float)
    if density.ndim == 2:
        density = density.sum(axis=0)  # both spin channels together
    if len(density) != len(energies):
        raise OpticalError("the projection and the energy grid are different lengths")
    density = np.maximum(density, 0.0)

    if window is None:
        low, high = DEFAULT_WINDOW
    else:
        low, high = (float(v) for v in window)
    low = max(low, float(energies[0]))
    high = min(high, float(energies[-1]))
    if high <= low:
        raise OpticalError("the energy window must run upwards")
    inside = (energies >= low) & (energies <= high)
    if inside.sum() < 2:
        raise OpticalError("that window holds too little of the grid to take a moment over")

    e = energies[inside]
    d = density[inside]
    total = float(np.trapezoid(d, e))
    whole = float(np.trapezoid(density, energies))
    # a Gaussian tail 20 eV out is not zero, but a window holding a millionth of the
    # band's weight gives a "centre" of nothing in particular: refuse it rather than
    # returning a number with a warning attached
    if total <= 0 or (whole > 0 and total < NEGLIGIBLE * whole):
        raise OpticalError(
            f"the {name!r} projection has effectively no weight between {low:+g} and {high:+g} eV"
        )
    centre = float(np.trapezoid(d * e, e) / total)
    variance = float(np.trapezoid(d * (e - centre) ** 2, e) / total)
    filled = e <= 0.0
    occupied = float(np.trapezoid(d[filled], e[filled])) if filled.sum() > 1 else 0.0
    result = BandCentre(
        key=name, centre=centre, width=float(np.sqrt(max(variance, 0.0))),
        filling=occupied / total, window=(low, high), states=total,
        captured=(total / whole if whole > 0 else 1.0),
    )  # fmt: skip
    if not result.trustworthy:
        result.warnings.append(
            f"The window holds only {100 * result.captured:.0f}% of the {name} "
            "projection, so this is the centre of what is inside it rather than of the "
            "band. Widen the window, or treat the number as window-dependent."
        )
    return result


def band_centres(dos, efermi: float = 0.0, orbital: str = "d") -> list[BandCentre]:
    """One band centre per element that has this orbital projected."""
    projected = getattr(dos, "projected", {}) or {}
    found = []
    for name in sorted(projected):
        parts = name.split()
        if len(parts) == 2 and parts[1] == orbital:
            try:
                found.append(band_centre(dos, parts[0], efermi, orbital=orbital))
            except OpticalError as error:
                log.info("no %s centre for %s: %s", orbital, parts[0], error)
    return found
