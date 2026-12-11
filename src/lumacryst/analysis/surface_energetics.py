"""Surface energetics from total energies you already have (D19, D20, D21).

**Surface energy (D19).** A slab of N bulk units with two equal faces of area A has

    E_slab(N) = N·E_bulk + 2·A·gamma

so gamma = (E_slab − N·E_bulk) / 2A. Taking E_bulk from a separate bulk run makes gamma drift
linearly with thickness, because the two calculations never agree exactly on the bulk
energy (Boettger 1994; Fiorentini & Methfessel 1996). With slabs of three or more
thicknesses the same relation is fitted as a line in N: the slope is the bulk energy
the slabs themselves imply and the intercept is 2Agamma. Both are reported, and the
drift of the first is the reason to prefer the second.

**Adsorption energy (D20).** For n adsorbates on a slab, per adsorbate,

    E_ads = (E_slab+n − E_slab − n·E_ref) / n

with E_ref the energy of one adsorbate in its reference (½ E(O2) for an O atom).
Negative binds. The *differential* energy between two successive coverages,
(E(n2) − E(n1))/(n2 − n1) − E_ref, is what the next adsorbate gains, and is what
turns positive when a layer is full.

**Surface phase diagram (D21).** Ab initio atomistic thermodynamics (Reuter &
Scheffler, Phys. Rev. B 65, 035406 (2001)). Against the clean surface, a phase with n
adsorbates on area A has the surface free energy

    Δgamma(Δμ) = (E − E_clean − n·E_ref − n·Δμ) / A

where Δμ is the chemical potential of the adsorbate measured from E_ref. The phase
with the lowest Δgamma is the stable one. Δμ is set by the gas: for an ideal gas of
molecules that each supply m adsorbates,

    Δμ(T, p) = [H(T) − H(0) − T·S(T, p°)] / m + (k_B·T / m)·ln(p / p°)

computed here from the molecule's own rotational and vibrational constants. Solid
vibrations are left out, as in the paper: their differences between phases are
usually a few meV/Å².

Energies in eV, areas in Å², temperatures in K, pressures in bar.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EV_A2_TO_J_M2 = 16.02176634
KB = 8.617333262e-5  # eV/K
STANDARD_PRESSURE = 1.0  # bar


class EnergeticsError(ValueError):
    pass


# ------------------------------------------------------------------ D19
@dataclass
class SurfaceEnergy:
    units: np.ndarray  # bulk units in each slab
    energies: np.ndarray  # eV
    area: float  # Å², of one face
    bulk_given: float | None  # eV per bulk unit, from a bulk run
    direct: np.ndarray | None  # gamma of each slab with the given bulk energy, eV/Å²
    fitted: float | None  # gamma from the line through the slabs, eV/Å²
    bulk_fitted: float | None  # the bulk energy the slabs imply, eV per unit
    fit_rms: float | None  # eV, misfit of the line
    notes: list[str] = field(default_factory=list)

    @property
    def best(self) -> float:
        """The value to quote: the fit when there is one."""
        return self.fitted if self.fitted is not None else float(self.direct[-1])

    def summary(self) -> str:
        lines = [f"Area of one face {self.area:.4f} Å²; two equal faces assumed."]
        if self.direct is not None:
            lines.append(f"With the bulk energy given ({self.bulk_given:.6f} eV per unit):")
            for n, e, g in zip(self.units, self.energies, self.direct, strict=True):
                lines.append(
                    f"  {n:6.2f} units  {e:14.6f} eV   {g:8.5f} eV/Å² = "
                    f"{g * EV_A2_TO_J_M2:7.4f} J/m²"
                )
        if self.fitted is not None:
            lines.append(
                f"Line through the {len(self.units)} slabs: surface energy "
                f"{self.fitted:.5f} eV/Å² = "
                f"{self.fitted * EV_A2_TO_J_M2:.4f} J/m², bulk energy "
                f"{self.bulk_fitted:.6f} eV per unit, misfit {1000 * self.fit_rms:.2f} meV."
            )
        lines += self.notes
        return "\n".join(lines)


def surface_energy(units, energies, area: float, bulk_energy: float | None = None) -> SurfaceEnergy:
    """gamma from slab energies. ``units`` is how many bulk units (atoms, or formula units,
    whichever ``bulk_energy`` is per) each slab holds."""
    n = np.atleast_1d(np.asarray(units, float))
    e = np.atleast_1d(np.asarray(energies, float))
    if n.shape != e.shape or n.ndim != 1 or len(n) == 0:
        raise EnergeticsError("give one energy for each slab")
    if not area > 0:
        raise EnergeticsError("the area of the face must be positive")
    if np.any(n <= 0):
        raise EnergeticsError("a slab holds a positive number of bulk units")
    order = np.argsort(n)
    n, e = n[order], e[order]
    notes: list[str] = []
    direct = None
    if bulk_energy is not None:
        direct = (e - n * float(bulk_energy)) / (2 * area)
    fitted = bulk_fitted = rms = None
    if len(np.unique(n)) >= 3:
        slope, intercept = np.polyfit(n, e, 1)
        fitted, bulk_fitted = float(intercept / (2 * area)), float(slope)
        rms = float(np.sqrt(np.mean((np.polyval([slope, intercept], n) - e) ** 2)))
        if direct is not None and len(direct) > 1:
            drift = float((direct[-1] - direct[0]) / (n[-1] - n[0]))
            if abs(drift) * EV_A2_TO_J_M2 > 2e-3:
                notes.append(
                    "With the given bulk energy the surface energy changes by "
                    f"{1000 * drift * EV_A2_TO_J_M2:+.1f} "
                    "mJ/m² for each unit of thickness: the bulk run and the slabs disagree "
                    f"by {1000 * (float(bulk_energy) - bulk_fitted):+.2f} meV per unit. "
                    "Quote the fitted value."
                )
    elif bulk_energy is None:
        raise EnergeticsError(
            "give the bulk energy per unit, or slabs of at least three thicknesses to take it from"
        )
    elif len(n) < 3:
        notes.append(
            "One thickness cannot show whether the surface energy has converged: add thicker slabs."
        )
    if (fitted if fitted is not None else direct[-1]) < 0:
        notes.append(
            "A negative surface energy means the bulk would fall apart: check "
            "the number of units and that the energies belong together."
        )
    return SurfaceEnergy(n, e, float(area), bulk_energy, direct, fitted, bulk_fitted, rms, notes)


@dataclass
class BoundaryEnergy:
    """Grain-boundary energies of one or more cells (``boundary_energy``)."""

    labels: list[str]
    atoms: np.ndarray  # bulk units in each cell
    energies: np.ndarray  # eV
    area: float  # Å², of one boundary
    bulk: float  # eV per bulk unit
    boundaries: int  # in the cell: 2 when periodic across the boundary, else 1
    gamma: np.ndarray  # eV/Å²
    notes: list[str] = field(default_factory=list)

    @property
    def lowest(self) -> int:
        return int(np.argmin(self.gamma))

    def summary(self) -> str:
        lines = [
            f"Area of one boundary {self.area:.4f} Å²; {self.boundaries} "
            f"{'boundaries' if self.boundaries > 1 else 'boundary'} in the cell; bulk energy "
            f"{self.bulk:.6f} eV per unit."
        ]
        for label, n, e, g in zip(self.labels, self.atoms, self.energies, self.gamma, strict=True):
            lines.append(
                f"  {label}: {n:g} units, {e:.6f} eV   {g:.5f} eV/Å² = "
                f"{g * EV_A2_TO_J_M2:.4f} J/m² = {1000 * g * EV_A2_TO_J_M2:.1f} mJ/m²"
            )
        if len(self.gamma) > 1:
            k = self.lowest
            lines.append(
                f"Lowest: {self.labels[k]}, {self.gamma[k] * EV_A2_TO_J_M2:.4f} J/m²; the others "
                f"are up to {(self.gamma.max() - self.gamma[k]) * EV_A2_TO_J_M2:.4f} J/m² above it."
            )
        return "\n".join([*lines, *self.notes])


def boundary_energy(atoms, energies, area: float, bulk_energy: float, boundaries: int = 2,
                    labels=None) -> BoundaryEnergy:  # fmt: skip
    """Grain-boundary energy, gamma = (E − N·E_bulk) / (n·A).

    ``atoms`` is how many bulk units (atoms, or formula units, whichever
    ``bulk_energy`` is per) each cell holds, ``area`` the area of one boundary and
    ``boundaries`` how many the cell holds: a cell that is periodic across the
    boundary has two (as Build → Bicrystal and Grain Boundary make them), one with
    vacuum there has one boundary and two free surfaces, whose energy is then in the
    number as well. The bulk energy must come from a run with the same settings; an
    error in it grows with the size of the cell.
    """
    n = np.atleast_1d(np.asarray(atoms, float))
    e = np.atleast_1d(np.asarray(energies, float))
    if n.shape != e.shape or n.ndim != 1 or len(n) == 0:
        raise EnergeticsError("give one energy for each cell")
    if not area > 0:
        raise EnergeticsError("the area of the boundary must be positive")
    if np.any(n <= 0):
        raise EnergeticsError("a cell holds a positive number of bulk units")
    if boundaries not in (1, 2):
        raise EnergeticsError("a cell holds one boundary or two")
    gamma = (e - n * float(bulk_energy)) / (int(boundaries) * float(area))
    names = list(labels) if labels is not None else [f"row {k + 1}" for k in range(len(n))]
    result = BoundaryEnergy(names, n, e, float(area), float(bulk_energy), int(boundaries), gamma)
    if np.any(gamma < -1e-6):
        result.notes.append(
            "A negative boundary energy means the bulk energy does not belong to these runs "
            "(another cutoff, k-mesh or potential), or the cell holds another number of "
            "units than was typed."
        )
    if boundaries == 1:
        result.notes.append(
            "With one boundary the cell has free surfaces too, and their energy is part of "
            "these numbers."
        )
    return result


def parse_boundaries(text: str):
    """Lines of ``[label] units energy`` → (labels, units, energies)."""
    rows = _rows(text, 2, "a label, the number of bulk units and the cell's energy")
    return [r[0] for r in rows], np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def parse_slabs(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Lines of ``units energy`` (anything after a # is a comment)."""
    rows = _rows(text, 2, "the number of bulk units and the slab's energy")
    return np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


def _rows(text: str, numbers: int, what: str, labelled: bool = False):
    """(label, numbers…) of every line; the label is whatever precedes the numbers."""
    out = []
    for count, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < numbers + (1 if labelled else 0):
            raise EnergeticsError(f"line {count}: expected {what}")
        try:
            values = [float(p) for p in parts[-numbers:]]
        except ValueError:
            raise EnergeticsError(f"line {count}: expected {what}") from None
        out.append((" ".join(parts[:-numbers]) or f"row {len(out) + 1}", *values))
    if not out:
        raise EnergeticsError(f"nothing to read: each line is {what}")
    return out


def face_area(cell, axis: int = 2) -> float:
    """Area of the face of a cell perpendicular to lattice vector ``axis``."""
    cell = np.asarray(cell, float)
    u, v = (cell[k] for k in range(3) if k != axis)
    return float(np.linalg.norm(np.cross(u, v)))


# ------------------------------------------------------------------ D20
@dataclass
class AdsorptionRow:
    label: str
    count: float
    energy: float
    average: float  # eV per adsorbate
    differential: float | None  # eV, for the adsorbates added since the row before
    coverage: float | None  # of the sites, if their number was given


@dataclass
class AdsorptionResult:
    rows: list[AdsorptionRow]
    clean: float
    reference: float
    correction: float
    sites: float | None

    def summary(self) -> str:
        what = "ΔG" if self.correction else "E_ads"
        lines = [
            f"{what} per adsorbate, against the clean slab and a reference of "
            f"{self.reference:.6f} eV"
            + (f" (+ {self.correction:+.3f} eV correction)" if self.correction else "")
            + ":"
        ]
        for r in self.rows:
            cover = f"  θ = {r.coverage:5.3f}" if r.coverage is not None else ""
            step = f"   next: {r.differential:+.4f} eV" if r.differential is not None else ""
            lines.append(f"  {r.label:<16} n = {r.count:g}{cover}   {r.average:+.4f} eV{step}")
        strongest = min(self.rows, key=lambda r: r.average)
        lines.append(
            f"Strongest binding per adsorbate: {strongest.label} ({strongest.average:+.4f} eV)."
        )
        full = next(
            (r for r in self.rows if r.differential is not None and r.differential > 0), None
        )
        if full is not None:
            lines.append(
                f"From {full.label} on, adding an adsorbate costs energy "
                f"({full.differential:+.3f} eV): the layer before it is the full one."
            )
        lines.append(
            'Negative binds. "next" is the differential energy of the adsorbates '
            "added since the row above."
        )
        return "\n".join(lines)


def adsorption(
    rows, clean: float, reference: float, sites: float | None = None, correction: float = 0.0
) -> AdsorptionResult:
    """``rows`` are (label, number of adsorbates, total energy). ``correction`` is added
    per adsorbate (a free-energy correction from D16, say), turning E into ΔG."""
    rows = sorted(rows, key=lambda r: r[1])
    if not rows:
        raise EnergeticsError("give at least one slab with adsorbates")
    if sites is not None and sites <= 0:
        raise EnergeticsError("the number of sites must be positive")
    out, before = [], (0.0, float(clean))
    for label, count, energy in rows:
        if count <= 0:
            raise EnergeticsError(f"{label}: the number of adsorbates must be positive")
        average = (energy - clean - count * reference) / count + correction
        differential = None
        if count > before[0]:
            differential = (energy - before[1]) / (count - before[0]) - reference + correction
        out.append(
            AdsorptionRow(
                str(label),
                float(count),
                float(energy),
                float(average),
                differential,
                count / sites if sites else None,
            )
        )
        before = (float(count), float(energy))
    return AdsorptionResult(out, float(clean), float(reference), float(correction), sites)


def parse_adsorption(text: str):
    """Lines of ``label  adsorbates  energy``."""
    return [
        (r[0], r[1], r[2])
        for r in _rows(text, 2, "a label, the number of adsorbates and the energy", True)
    ]


# ------------------------------------------------------------------ D21
@dataclass(frozen=True)
class Gas:
    """What an ideal gas needs: one molecule supplies ``per_molecule`` adsorbates."""

    name: str
    symbols: tuple[str, ...]
    positions: tuple[tuple[float, float, float], ...]  # Å
    wavenumbers: tuple[float, ...]  # cm⁻¹
    geometry: str  # "linear" or "nonlinear"
    symmetry: int
    spin: float
    per_molecule: int
    adsorbate: str


#: Experimental constants (NIST): bond lengths, fundamentals, ground-state spin.
GASES = {
    "O2": Gas("O2", ("O", "O"), ((0, 0, 0), (0, 0, 1.2075)), (1580.2,), "linear", 2, 1.0, 2, "O"),
    "H2": Gas("H2", ("H", "H"), ((0, 0, 0), (0, 0, 0.7414)), (4401.2,), "linear", 2, 0.0, 2, "H"),
    "N2": Gas("N2", ("N", "N"), ((0, 0, 0), (0, 0, 1.0977)), (2358.6,), "linear", 2, 0.0, 2, "N"),
    "CO": Gas("CO", ("C", "O"), ((0, 0, 0), (0, 0, 1.1283)), (2169.8,), "linear", 1, 0.0, 1, "CO"),
    "H2O": Gas(
        "H2O",
        ("O", "H", "H"),
        ((0, 0, 0.1173), (0, 0.7572, -0.4692), (0, -0.7572, -0.4692)),
        (3657.1, 1594.7, 3755.9),
        "nonlinear",
        2,
        0.0,
        1,
        "H2O",
    ),
}


def delta_mu(gas: str | Gas, temperature, pressure=STANDARD_PRESSURE):
    """Chemical potential of one adsorbate from the gas, measured from the molecule's
    total energy with its zero-point energy: zero at T = 0 and falling with T."""
    from ase import Atoms
    from ase.thermochemistry import IdealGasThermo
    from ase.units import invcm

    g = GASES.get(gas) if isinstance(gas, str) else gas
    if g is None:
        raise EnergeticsError(f"unknown gas {gas!r}; choose from {', '.join(GASES)}")
    t = np.asarray(temperature, float)
    p = np.asarray(pressure, float)
    if np.any(t < 0) or np.any(p <= 0):
        raise EnergeticsError(
            "the temperature cannot be negative and the pressure must be positive"
        )
    thermo = IdealGasThermo(
        np.array(g.wavenumbers) * invcm,
        g.geometry,
        atoms=Atoms(g.symbols, positions=g.positions),
        symmetrynumber=g.symmetry,
        spin=g.spin,
    )
    zpe = thermo.get_ZPE_correction()

    def one(kelvin: float) -> float:
        if kelvin < 1e-9:
            return 0.0
        return (thermo.get_gibbs_energy(kelvin, 1e5, verbose=False) - zpe) / g.per_molecule

    standard = np.vectorize(one)(t)
    return standard + KB * t * np.log(p / STANDARD_PRESSURE) / g.per_molecule


@dataclass(frozen=True)
class SurfacePhase:
    label: str
    count: float  # adsorbates in the cell
    energy: float  # eV


@dataclass
class PhaseDiagram1D:
    phases: list[SurfacePhase]  # the clean surface first
    area: float
    reference: float
    slopes: np.ndarray  # dΔgamma/dΔμ of each phase, Å⁻²
    offsets: np.ndarray  # Δgamma at Δμ = 0, eV/Å²
    stable: list[tuple[float, float, int]]  # (from Δμ, to Δμ, phase index), in order
    notes: list[str] = field(default_factory=list)

    def gamma(self, mu) -> np.ndarray:
        """Δgamma of every phase at ``mu`` (… × phases), eV/Å²."""
        return self.offsets + self.slopes * np.asarray(mu, float)[..., None]

    def stable_at(self, mu) -> np.ndarray:
        return np.argmin(self.gamma(mu), axis=-1)

    @property
    def transitions(self) -> list[tuple[float, int, int]]:
        return [(b[0], a[2], b[2]) for a, b in zip(self.stable, self.stable[1:], strict=False)]

    def summary(self) -> str:
        lines = ["Stable phase against the chemical potential of the adsorbate (Δμ, eV):"]
        for lo, hi, k in self.stable:
            left = "−∞" if not np.isfinite(lo) else f"{lo:+.3f}"
            right = "+∞" if not np.isfinite(hi) else f"{hi:+.3f}"
            lines.append(f"  {left:>7} … {right:<7}  {self.phases[k].label}")
        never = [p.label for k, p in enumerate(self.phases) if k not in {s[2] for s in self.stable}]
        if never:
            lines.append("Never the most stable: " + ", ".join(never) + ".")
        lines += self.notes
        return "\n".join(lines)


def lower_envelope(offsets, slopes) -> list[tuple[float, float, int]]:
    """Which of the lines ``offset + slope·x`` is lowest, for every x.

    Returns (from x, to x, index of the line) in order of increasing x. Found by
    walking from x → −∞, where the steepest rising line is lowest, from crossing to
    crossing: exact, with nothing sampled."""
    offsets = np.asarray(offsets, float)
    slopes = np.asarray(slopes, float)
    if offsets.shape != slopes.shape or offsets.ndim != 1 or len(offsets) == 0:
        raise EnergeticsError("give one offset and one slope for each line")
    stable, at = [], -np.inf
    current = int(np.lexsort((offsets, -slopes))[0])
    while True:
        best, where = None, np.inf
        for k in range(len(offsets)):
            if slopes[k] >= slopes[current] - 1e-15:
                continue  # only a line falling faster can take over further on
            cross = (offsets[k] - offsets[current]) / (slopes[current] - slopes[k])
            if cross < where - 1e-12 or (abs(cross - where) <= 1e-12 and slopes[k] < slopes[best]):
                best, where = k, cross
        stable.append((at, where, current))
        if best is None:
            return stable
        current, at = best, where


def surface_phases(
    phases, clean: float, reference: float, area: float, window=(-3.0, 0.5)
) -> PhaseDiagram1D:
    """``phases`` are (label, adsorbates, energy) for the same cell as the clean slab
    (one face covered: for a slab covered on both faces give twice the area)."""
    if not area > 0:
        raise EnergeticsError("the area must be positive")
    listed = [SurfacePhase("clean", 0.0, float(clean))]
    for label, count, energy in phases:
        if count <= 0:
            raise EnergeticsError(f"{label}: the number of adsorbates must be positive")
        listed.append(SurfacePhase(str(label), float(count), float(energy)))
    if len(listed) < 2:
        raise EnergeticsError("give at least one phase besides the clean surface")
    counts = np.array([p.count for p in listed])
    energies = np.array([p.energy for p in listed])
    offsets = (energies - clean - counts * reference) / area
    slopes = -counts / area
    stable = lower_envelope(offsets, slopes)
    notes = []
    lo, hi = window
    inside = [s for s in stable if s[1] > lo and s[0] < hi]
    if len(inside) == 1:
        notes.append(
            f"Between Δμ = {lo:+.1f} and {hi:+.1f} eV only {listed[inside[0][2]].label} is stable."
        )
    if stable[-1][0] > 0:
        notes.append(
            "The last transition is at Δμ > 0, where the gas would condense: "
            "that phase cannot be reached from the gas."
        )
    return PhaseDiagram1D(listed, float(area), float(reference), slopes, offsets, stable, notes)


def phase_map(diagram: PhaseDiagram1D, gas: str, temperatures, pressures) -> np.ndarray:
    """Index of the stable phase on a grid: rows are pressures (bar), columns
    temperatures (K)."""
    t, p = np.meshgrid(np.asarray(temperatures, float), np.asarray(pressures, float))
    return diagram.stable_at(delta_mu(gas, t, p))


def pressure_at(gas: str, mu: float, temperature: float) -> float:
    """The pressure (bar) at which the gas has chemical potential ``mu`` at T."""
    g = GASES[gas]
    if temperature <= 0:
        raise EnergeticsError("the temperature must be positive")
    standard = float(delta_mu(gas, temperature))
    return float(STANDARD_PRESSURE * np.exp((mu - standard) * g.per_molecule / (KB * temperature)))
