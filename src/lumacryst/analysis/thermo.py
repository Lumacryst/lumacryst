"""Free-energy corrections from vibrational frequencies (D16).

Two models, both ASE's (``ase.thermochemistry``):

* **adsorbate** (and any species bound to a surface or in a solid): every mode is a
  harmonic oscillator; F = E + ZPE + ∫Cv dT − TS  (HarmonicThermo);
* **gas**: ideal gas, rigid rotor, harmonic oscillators for the 3N − 6 (3N − 5 if linear)
  highest modes; G = E + ZPE + ∫Cp dT − TS at pressure p  (IdealGasThermo).

Modes below a floor (e.g. 50 cm⁻¹) can be raised to it: such soft modes are poorly
described by the harmonic model and dominate the entropy. Imaginary modes are left out
and reported. Everything is in eV (S in eV/K) unless the name says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from ase import units

INVCM = units.invcm  # eV per cm⁻¹
KB = units.kB  # eV/K
EV_TO_J_MOL = units.mol / units.J
GEOMETRIES = ("nonlinear", "linear", "monatomic")


@dataclass(frozen=True)
class ThermoResult:
    model: str  # "adsorbate" or "gas"
    temperature: float  # K
    pressure: float | None  # Pa (gas only)
    energy: float  # electronic energy E (eV), 0 if not known
    zpe: float
    heat: float  # ∫Cv dT (adsorbate) or ∫Cp dT (gas), 0 K → T
    entropy: float  # eV/K
    used: np.ndarray  # frequencies used, cm⁻¹ (after the floor)
    original: np.ndarray  # the same modes before the floor
    imaginary: np.ndarray  # cm⁻¹, left out
    dropped: np.ndarray  # gas: the modes taken as translations and rotations
    geometry: str = ""
    symmetry_number: int | None = None
    spin: float | None = None
    floor: float | None = None
    warnings: tuple[str, ...] = ()
    contributions: dict = field(default_factory=dict)  # gas: S by kind (eV/K)

    @property
    def ts(self) -> float:
        return self.temperature * self.entropy

    @property
    def correction(self) -> float:
        """ZPE + ∫C dT − TS: add to the electronic energy."""
        return self.zpe + self.heat - self.ts

    @property
    def free_energy(self) -> float:
        return self.energy + self.correction

    @property
    def symbol(self) -> str:
        return "G" if self.model == "gas" else "F"

    @property
    def text(self) -> str:
        t = self.temperature
        c = "Cp" if self.model == "gas" else "Cv"
        head = (f"Ideal gas ({self.geometry}, symmetry number {self.symmetry_number}, spin "
                f"{self.spin:g}) at {t:.2f} K and {self.pressure:.6g} Pa"
                if self.model == "gas" else f"Harmonic (adsorbate) at {t:.2f} K")  # fmt: skip
        modes = f"Modes used: {len(self.used)}"
        if self.floor:
            raised = int(np.sum(self.used != self.original))
            modes += f" ({raised} raised to {self.floor:g} cm⁻¹)"
        if len(self.imaginary):
            modes += f", {len(self.imaginary)} imaginary left out"
        if len(self.dropped):
            modes += f", {len(self.dropped)} taken as translations/rotations"
        lines = [
            head,
            modes,
            f"ZPE            {self.zpe:10.4f} eV",
            f"∫{c} dT         {self.heat:10.4f} eV",
            f"S              {self.entropy * 1000:10.4f} meV/K  "
            f"({self.entropy * EV_TO_J_MOL:.2f} J/mol/K)",
            f"-TS            {-self.ts:10.4f} eV",
            f"ZPE + ∫{c} dT - TS {self.correction:8.4f} eV",
        ]
        if self.energy:
            lines.append(f"E              {self.energy:10.4f} eV")
            lines.append(f"{self.symbol} = E + correction {self.free_energy:.4f} eV")
        lines += [f"Warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def _split(frequencies, imaginary):
    f = np.asarray(frequencies, float).ravel()
    im = [*np.abs(f[f < 0]), *np.abs(np.asarray(imaginary if imaginary is not None else [],
                                                float).ravel())]  # fmt: skip
    return np.sort(f[f > 0])[::-1], np.sort(np.asarray(im, float))[::-1]


def _floor(f: np.ndarray, floor: float | None) -> np.ndarray:
    return f if not floor else np.maximum(f, floor)


def adsorbate(frequencies, temperature: float = 298.15, energy: float = 0.0,
              floor: float | None = None, imaginary=None) -> ThermoResult:  # fmt: skip
    """Harmonic free energy. ``frequencies`` in cm⁻¹ (negative values count as
    imaginary, as do ``imaginary``)."""
    from ase.thermochemistry import HarmonicThermo

    real, im = _split(frequencies, imaginary)
    if len(real) == 0:
        raise ValueError("no real vibrational frequencies")
    used = _floor(real, floor)
    notes = _imaginary_notes(im)
    soft = int(np.sum(real < 50))
    if soft and not floor:
        notes.append(f"{soft} mode(s) below 50 cm⁻¹ dominate the entropy; consider a floor")
    thermo = HarmonicThermo(used * INVCM, potentialenergy=0.0)
    t = float(temperature)
    zpe = float(thermo.get_ZPE_correction())
    with _quiet():
        u = float(thermo.get_internal_energy(t, verbose=False)) if t > 0 else zpe
        s = float(thermo.get_entropy(t, verbose=False)) if t > 0 else 0.0
    return ThermoResult("adsorbate", t, None, float(energy), zpe, u - zpe, s, used, real, im,
                        np.array([]), floor=floor, warnings=tuple(notes))  # fmt: skip


def gas(frequencies, atoms, temperature: float = 298.15, pressure: float = 101325.0,
        energy: float = 0.0, geometry: str | None = None, symmetry_number: int | None = None,
        spin: float = 0.0, floor: float | None = None, imaginary=None) -> ThermoResult:  # fmt: skip
    """Ideal-gas free energy of the molecule ``atoms`` (ASE Atoms: masses and moments of
    inertia). Geometry and symmetry number are found from the point group when not given."""
    from ase.thermochemistry import IdealGasThermo

    if atoms.pbc.any() and atoms.cell.rank == 3:
        from lumacryst.analysis.dimensionality import classify
        from lumacryst.core.data import Structure

        kind = classify(Structure.from_ase(atoms))[0]
        if kind not in ("molecule", "cluster"):
            raise ValueError(f"the ideal-gas model needs a molecule; this structure is a {kind}")
    atoms = whole_molecule(atoms)
    n = len(atoms)
    if geometry is None or symmetry_number is None:
        g, sigma = point_group(atoms)
        geometry = geometry or g
        symmetry_number = symmetry_number or sigma
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {', '.join(GEOMETRIES)}")
    need = {"monatomic": 0, "linear": 3 * n - 5, "nonlinear": 3 * n - 6}[geometry]
    real, im = _split(frequencies, imaginary)
    notes = []
    if len(real) < need:
        # small imaginary modes are often translations/rotations: count them as such
        raise ValueError(f"a {geometry} molecule of {n} atoms has {need} vibrations, but only "
                         f"{len(real)} real frequencies were given")  # fmt: skip
    vib, dropped = real[:need], real[need:]
    used = _floor(vib, floor)
    if len(dropped) and dropped.max() > 100:
        notes.append(f"a mode of {dropped.max():.0f} cm⁻¹ was taken as a translation or rotation "
                     "(expected near 0): check the geometry and the frequencies")  # fmt: skip
    big_im = im[im > 100] if len(im) else im
    if len(big_im) > max(0, (3 * n) - need - len(dropped)) or (len(im) and im.max() > 200):
        notes.extend(_imaginary_notes(im))
    t, p = float(temperature), float(pressure)
    thermo = IdealGasThermo(used * INVCM, geometry, potentialenergy=0.0, atoms=atoms,
                            symmetrynumber=int(symmetry_number), spin=float(spin),
                            vib_selection="exact")  # fmt: skip
    zpe = float(thermo.get_ZPE_correction())
    with _quiet():
        h = float(thermo.get_enthalpy(t, verbose=False))
        s = float(thermo.get_entropy(t, p, verbose=False))
    parts = gas_entropy_parts(used, atoms, t, p, geometry, int(symmetry_number), float(spin))
    return ThermoResult("gas", t, p, float(energy), zpe, h - zpe, s, used, vib, im, dropped,
                        geometry, int(symmetry_number), float(spin), floor, tuple(notes),
                        parts)  # fmt: skip


def _imaginary_notes(im: np.ndarray) -> list[str]:
    if not len(im):
        return []
    note = f"{len(im)} imaginary mode(s) left out (largest {im.max():.0f}i cm⁻¹)"
    if im.max() > 50:
        note += ": not a minimum (a transition state, or not fully relaxed)"
    return [note]


class _quiet:
    def __enter__(self):
        import contextlib
        import io

        self._ctx = contextlib.redirect_stdout(io.StringIO())
        return self._ctx.__enter__()

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


# --------------------------------------------------------------------------- per mode
def mode_table(frequencies, temperature: float) -> list[tuple[float, float, float, float]]:
    """(frequency cm⁻¹, ZPE eV, ∫Cv dT eV, S eV/K) for each harmonic mode (textbook formulas)."""
    out = []
    for nu in np.asarray(frequencies, float):
        e = nu * INVCM
        if temperature <= 0:
            out.append((nu, e / 2, 0.0, 0.0))
            continue
        x = e / (KB * temperature)
        heat = e / np.expm1(x)
        s = KB * (x / np.expm1(x) - np.log(-np.expm1(-x)))
        out.append((float(nu), e / 2, float(heat), float(s)))
    return out


def gas_entropy_parts(vib, atoms, temperature, pressure, geometry, sigma, spin) -> dict:
    """S (eV/K) split into translation, rotation, vibration and electronic parts; the
    rotation is what is left of ASE's total."""
    from ase.thermochemistry import IdealGasThermo

    th = IdealGasThermo(np.asarray(vib) * INVCM, geometry, atoms=atoms, symmetrynumber=sigma,
                        spin=spin, vib_selection="exact")  # fmt: skip
    t = float(temperature)
    with _quiet():
        total = float(th.get_entropy(t, pressure, verbose=False))
    tr = _trans_entropy(atoms, t, pressure)
    s_vib = sum(r[3] for r in mode_table(vib, t))
    s_el = KB * np.log(2 * spin + 1)
    return {"translation": tr, "rotation": total - tr - s_vib - s_el, "vibration": s_vib,
            "electronic": s_el}  # fmt: skip


def _trans_entropy(atoms, t, p) -> float:
    from ase.units import _amu, _hplanck, _k

    m = atoms.get_masses().sum() * _amu
    q = (2 * np.pi * m * _k * t / _hplanck**2) ** 1.5 * _k * t / p
    return KB * (np.log(q) + 2.5)


# --------------------------------------------------------------------------- geometry
def whole_molecule(atoms):
    """A copy without periodicity, each atom moved to the image nearest the previous
    atoms (a molecule split across the cell boundary becomes whole)."""
    a = atoms.copy()
    if a.cell.rank == 3 and a.pbc.any():
        pos = a.positions.copy()
        inv = np.linalg.inv(a.cell[:])
        for i in range(1, len(a)):
            d = pos[i] - pos[:i]
            frac = d @ inv
            shifted = pos[i] - np.round(frac) @ a.cell[:]
            nearest = np.argmin(np.linalg.norm(shifted - pos[:i], axis=1))
            pos[i] = pos[i] - np.round((pos[i] - pos[nearest]) @ inv) @ a.cell[:]
        a.positions = pos
    a.pbc = False
    a.calc = None
    return a


def point_group(atoms) -> tuple[str, int]:
    """(geometry, rotational symmetry number) from pymatgen's point-group analysis."""
    if len(atoms) == 1:
        return "monatomic", 1
    from pymatgen.core import Molecule
    from pymatgen.symmetry.analyzer import PointGroupAnalyzer

    a = whole_molecule(atoms)
    pga = PointGroupAnalyzer(Molecule(a.get_chemical_symbols(), a.positions))
    linear = "*" in pga.sch_symbol
    sigma = 2 if pga.sch_symbol == "D*h" else 1 if linear else pga.get_rotational_symmetry_number()
    return ("linear" if linear else "nonlinear"), int(sigma)


def scan(model_fn, temperatures, **kwargs) -> list[ThermoResult]:
    """``model_fn`` (adsorbate or gas) at each temperature."""
    return [model_fn(temperature=float(t), **kwargs) for t in temperatures]
