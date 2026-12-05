"""Simulated diffraction: powder X-ray and neutron (H06), electron (H09).

A diffraction pattern is the most direct comparison there is between a structure on
screen and a measurement on a bench, which is why VESTA's powder pattern is one of its
most used windows. pymatgen computes the structure factors; what this module adds is
the part that makes a pattern comparable with an experiment:

* **a profile, not a stick plot.** A measured pattern is a set of broadened peaks on a
  background, so the reflections are convolved with a pseudo-Voigt of a given width.
  Comparing a stick plot with a diffractometer trace by eye is guesswork.
* **the peaks named.** Each reflection carries its hkl, its multiplicity and its
  d-spacing, so a peak in the plot can be read off rather than counted along to.
* **the wavelength made explicit.** Peak positions depend on it entirely — the same
  crystal gives quite different angles with Cu and Mo radiation — so it is chosen by
  name from the standard anode lines, and the pattern reports which was used.
* **both radiations from one place.** X-rays see electrons and neutrons see nuclei, so
  the intensities differ, sometimes dramatically (hydrogen is nearly invisible to
  X-rays and strongly scattering to neutrons). The same call does both.

Electron diffraction (H09) is a different geometry: a nearly flat Ewald sphere cutting
a reciprocal-lattice plane, giving a spot pattern rather than rings. The spots are
returned with their positions on the detector so they can be plotted as a single-crystal
pattern for a chosen beam direction.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Anode lines a laboratory diffractometer offers, with their wavelengths in Å.
X_RAY_SOURCES = {
    "CuKa": 1.54184, "CuKa1": 1.54056, "CuKa2": 1.54439, "CuKb1": 1.39222,
    "MoKa": 0.71073, "MoKa1": 0.70930, "MoKa2": 0.71359, "MoKb1": 0.63229,
    "CrKa": 2.29100, "FeKa": 1.93735, "CoKa": 1.79026, "AgKa": 0.56087,
}  # fmt: skip
#: A typical neutron wavelength, and the default for the neutron pattern.
NEUTRON_WAVELENGTH = 1.54184
#: Peak shapes for the profile.
SHAPES = ("pseudo-voigt", "gaussian", "lorentzian")
#: Default full width at half maximum of the simulated peaks, in degrees 2θ.
DEFAULT_WIDTH = 0.15
#: How many points the profile is sampled on.
PROFILE_POINTS = 2000
#: Electron-diffraction spots weaker than this fraction of the strongest are dropped:
#: a forbidden reflection comes back at 1e-32 rather than 0, and plotting thousands of
#: them hides the pattern.
MIN_SPOT = 1e-6


class DiffractionError(Exception):
    """Raised when a pattern cannot be computed, with the reason in words."""


@dataclass(frozen=True)
class Reflection:
    """One reflection: where it is, how strong, and which plane it comes from."""

    two_theta: float
    intensity: float
    d_spacing: float
    hkl: tuple[int, int, int]
    multiplicity: int = 1

    def label(self) -> str:
        h, k, l = self.hkl  # noqa: E741 - hkl is the name in the field
        return f"({h} {k} {l})"

    def describe(self) -> str:
        return (
            f"{self.label()}  2θ = {self.two_theta:.3f}°  d = {self.d_spacing:.4f} Å  "
            f"I = {self.intensity:.1f}"
        )


@dataclass
class Pattern:
    """A powder pattern: the reflections, and the radiation that produced them."""

    reflections: list[Reflection] = field(default_factory=list)
    radiation: str = "CuKa"
    wavelength: float = X_RAY_SOURCES["CuKa"]
    kind: str = "xray"
    two_theta_range: tuple[float, float] = (10.0, 90.0)

    @property
    def two_theta(self) -> np.ndarray:
        return np.array([r.two_theta for r in self.reflections], float)

    @property
    def intensity(self) -> np.ndarray:
        return np.array([r.intensity for r in self.reflections], float)

    def strongest(self, count: int = 5) -> list[Reflection]:
        return sorted(self.reflections, key=lambda r: -r.intensity)[: int(count)]

    def profile(self, width: float = DEFAULT_WIDTH, shape: str = "pseudo-voigt",
                points: int = PROFILE_POINTS, mixing: float = 0.5):  # fmt: skip
        """The pattern as a measured trace would show it: broadened peaks on a grid.

        Returns ``(two_theta, intensity)``. ``width`` is the full width at half maximum
        in degrees; ``mixing`` is the Lorentzian fraction of a pseudo-Voigt.
        """
        if shape not in SHAPES:
            raise DiffractionError(f"unknown peak shape {shape!r}; try one of {', '.join(SHAPES)}")
        if width <= 0:
            raise DiffractionError("the peak width must be positive")
        low, high = self.two_theta_range
        grid = np.linspace(float(low), float(high), max(int(points), 16))
        total = np.zeros_like(grid)
        if not self.reflections:
            return grid, total
        gauss_sigma = width / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        half = width / 2.0
        for reflection in self.reflections:
            offset = grid - reflection.two_theta
            gaussian = np.exp(-0.5 * (offset / gauss_sigma) ** 2)
            lorentzian = 1.0 / (1.0 + (offset / half) ** 2)
            if shape == "gaussian":
                peak = gaussian
            elif shape == "lorentzian":
                peak = lorentzian
            else:
                blend = float(np.clip(mixing, 0.0, 1.0))
                peak = blend * lorentzian + (1.0 - blend) * gaussian
            total += reflection.intensity * peak
        return grid, total

    def describe(self) -> str:
        name = "neutron" if self.kind == "neutron" else "X-ray"
        source = self.radiation if self.kind == "xray" else f"{self.wavelength:.5f} Å"
        return (
            f"{len(self.reflections)} {name} reflections from "
            f"{self.two_theta_range[0]:g} to {self.two_theta_range[1]:g}° 2θ ({source})"
        )


def _pymatgen(structure):
    if hasattr(structure, "to_pymatgen"):
        return structure.to_pymatgen()
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_structure(structure)


def powder(structure, kind: str = "xray", radiation: str = "CuKa",
           wavelength: float | None = None, two_theta_range=(10.0, 90.0),
           symprec: float = 0.0, scaled: bool = True) -> Pattern:  # fmt: skip
    """A powder diffraction pattern (H06).

    ``kind`` is ``"xray"`` or ``"neutron"``. For X-rays, ``radiation`` names an anode
    line; for neutrons, give a ``wavelength`` in Å.
    """
    from pymatgen.analysis.diffraction.neutron import NDCalculator
    from pymatgen.analysis.diffraction.xrd import XRDCalculator

    if kind not in ("xray", "neutron"):
        raise DiffractionError(f"unknown radiation {kind!r}; use xray or neutron")
    low, high = (float(v) for v in two_theta_range)
    if not 0.0 <= low < high <= 180.0:
        raise DiffractionError("the 2θ range must run upwards and lie within 0–180°")
    if kind == "xray":
        if wavelength is None and radiation not in X_RAY_SOURCES:
            raise DiffractionError(
                f"unknown radiation {radiation!r}; try one of {', '.join(X_RAY_SOURCES)}"
            )
        used = float(wavelength) if wavelength else X_RAY_SOURCES[radiation]
        name = radiation if wavelength is None else f"{used:.5f} Å"
        calculator = XRDCalculator(wavelength=used, symprec=float(symprec))
    else:
        used = float(wavelength) if wavelength else NEUTRON_WAVELENGTH
        name = f"{used:.5f} Å"
        calculator = NDCalculator(wavelength=used, symprec=float(symprec))
    if used <= 0:
        raise DiffractionError("the wavelength must be positive")

    crystal = _pymatgen(structure)
    if len(crystal) == 0:
        raise DiffractionError("there are no atoms to diffract from")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = calculator.get_pattern(crystal, scaled=bool(scaled),
                                         two_theta_range=(low, high))  # fmt: skip
        except Exception as error:
            raise DiffractionError(f"the pattern could not be computed: {error}") from error

    reflections = []
    for angle, strength, planes, spacing in zip(raw.x, raw.y, raw.hkls, raw.d_hkls, strict=True):
        first = planes[0] if planes else {}
        hkl = tuple(int(v) for v in first.get("hkl", (0, 0, 0)))
        reflections.append(
            Reflection(
                two_theta=float(angle),
                intensity=float(strength),
                d_spacing=float(spacing),
                hkl=hkl,
                multiplicity=int(first.get("multiplicity", 1)),
            )
        )
    return Pattern(reflections=reflections, radiation=name, wavelength=used, kind=kind,
                   two_theta_range=(low, high))  # fmt: skip


# ------------------------------------------------------------------- electrons
@dataclass(frozen=True)
class Spot:
    """One diffraction spot on an electron-diffraction pattern."""

    x: float
    y: float
    intensity: float
    hkl: tuple[int, int, int]
    d_spacing: float = 0.0

    def label(self) -> str:
        h, k, l = self.hkl  # noqa: E741
        return f"({h} {k} {l})"


@dataclass
class ElectronPattern:
    """A single-crystal electron-diffraction pattern down one beam direction."""

    spots: list[Spot] = field(default_factory=list)
    voltage: float = 200.0
    beam: tuple[int, int, int] = (0, 0, 1)
    #: The electron wavelength at this accelerating voltage, in Å.
    wavelength: float = 0.0

    def describe(self) -> str:
        beam = "".join(str(v) for v in self.beam)
        return (
            f"{len(self.spots)} spots down [{beam}] at {self.voltage:g} kV "
            f"(λ = {self.wavelength:.4f} Å)"
        )


def electron_wavelength(voltage_kv: float) -> float:
    """The relativistic electron wavelength in Å at an accelerating voltage in kV.

    ``λ = h / √(2 m₀ e V (1 + eV / 2 m₀ c²))`` — the relativistic correction matters:
    at 200 kV it shortens the wavelength by about 5%.
    """
    if voltage_kv <= 0:
        raise DiffractionError("the accelerating voltage must be positive")
    from scipy import constants as si

    volts = float(voltage_kv) * 1e3
    rest = si.m_e * si.c**2
    numerator = si.h
    denominator = np.sqrt(2.0 * si.m_e * si.e * volts * (1.0 + si.e * volts / (2.0 * rest)))
    return float(numerator / denominator * 1e10)


def electron(structure, voltage: float = 200.0, beam=(0, 0, 1),
             symprec: float | None = None) -> ElectronPattern:  # fmt: skip
    """A selected-area electron-diffraction pattern (H09)."""
    from pymatgen.analysis.diffraction.tem import TEMCalculator

    if not any(int(v) for v in beam):
        raise DiffractionError("the beam direction cannot be [0 0 0]")
    crystal = _pymatgen(structure)
    if len(crystal) == 0:
        raise DiffractionError("there are no atoms to diffract from")
    calculator = TEMCalculator(voltage=float(voltage),
                               beam_direction=tuple(int(v) for v in beam),
                               symprec=symprec)  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            table = calculator.get_pattern(crystal)
        except Exception as error:
            raise DiffractionError(f"the pattern could not be computed: {error}") from error
    # pymatgen returns a DataFrame whose column names contain spaces and brackets, so
    # the rows are read by label rather than by attribute
    spots = []
    for _index, row in table.iterrows():
        position = np.asarray(row["Position"], float).reshape(-1)
        hkl = tuple(int(v) for v in row["(hkl)"])
        intensity = float(row["Intensity (norm)"])
        if intensity < MIN_SPOT:
            continue  # a forbidden reflection, down at 1e-32
        spots.append(
            Spot(
                x=float(position[0]),
                y=float(position[1]),
                intensity=intensity,
                hkl=hkl,
                d_spacing=float(row["Interplanar Spacing"]),
            )
        )
    return ElectronPattern(spots=spots, voltage=float(voltage),
                           beam=tuple(int(v) for v in beam),
                           wavelength=electron_wavelength(voltage))  # fmt: skip
