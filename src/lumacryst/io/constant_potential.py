"""Constant-potential (grand-canonical) DFT set-up and its read-back (R26).

An electrode in an electrolyte sits at a potential, not at a number of electrons.
The usual way to compute it with plane waves is a series of slabs in an implicit
electrolyte, each with a different electron count N0 + dN: each sets the Fermi level
somewhere against the potential deep in the electrolyte, which is the electrode
potential, and the grand free energy Omega(U) = E + dN Phi follows (Phi = V_sol - E_F
is the work function against the electrolyte, dN the excess electrons).

**Writing.** A folder per dN with the solvent switched on:

* **VASP + VASPsol** (needs a VASP built with it): ``LSOL``, ``EB_K`` (permittivity),
  ``TAU`` (cavity surface tension, 0 by default, which converges more readily),
  ``NC_K`` and ``SIGMA_K`` (where the cavity starts and how sharply), ``LAMBDA_D_K``
  (Debye length of the linearised Poisson-Boltzmann electrolyte, from the ionic
  strength: 3.04 Å / sqrt(I / M) in water at 25 °C), ``NELECT`` from the POTCARs, and
  ``LVHAR`` so the LOCPOT is the electrostatic potential the reading needs. A
  ``vacuum`` folder, neutral and without solvent, comes first: VASPsol's authors
  start the solvated runs from its WAVECAR.
* **Quantum ESPRESSO + Environ**: ``pw.in`` with ``tot_charge = -dN`` and
  ``environ.in`` with water's permittivity, a 1:1 electrolyte of the given
  concentration (linearised), and the parabolic correction for a slab along c.

**Reading** (VASP): for each folder the total energy and E_F (OUTCAR) and the
plateau of the planar-averaged LOCPOT in the electrolyte, V_sol. Then
U = (V_sol - E_F)/e - U_SHE with U_SHE = 4.44 V (the IUPAC value; 4.6 V is used in
some VASPsol work and can be typed); the surface charge per face sigma = -dN e / 2A
for a slab with both faces in the electrolyte; and the differential capacitance
C = d sigma / dU, also from the curvature of Omega(U).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EPS0 = 8.8541878128e-12  # F/m
KB = 1.380649e-23
E = 1.602176634e-19
NA = 6.02214076e23
UC_PER_CM2 = E / 1e-16 * 1e6  # one e per Å^2 in µC/cm^2


def _write(path: Path, text: str) -> None:
    """UTF-8 with Unix line ends: these files are run on a Linux cluster."""
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def _append(path: Path, text: str) -> None:
    _write(path, Path(path).read_text(encoding="utf-8") + text)


class ConstantPotentialError(ValueError):
    """The series cannot be written or read."""


def debye_length(ionic_strength: float, permittivity: float = 78.4,
                 temperature: float = 298.15) -> float:  # fmt: skip
    """Debye length in Å of a 1:1 electrolyte of ionic strength ``ionic_strength`` mol/L."""
    if ionic_strength <= 0:
        return math.inf
    n = 2 * ionic_strength * 1000 * NA  # ions per m^3 (both signs)
    return math.sqrt(permittivity * EPS0 * KB * temperature / (n * E**2)) * 1e10


@dataclass
class Solvent:
    permittivity: float = 78.4
    tau: float = 0.0  # eV/Å^2; VASPsol's own default is 0.000525
    nc: float = 0.0025  # Å^-3
    sigma: float = 0.6
    ionic_strength: float = 1.0  # mol/L; 0 for a pure dielectric
    temperature: float = 298.15

    @property
    def debye(self) -> float:
        return debye_length(self.ionic_strength, self.permittivity, self.temperature)

    def vaspsol(self) -> list[tuple[str, object, str]]:
        tags = [("LSOL", ".TRUE.", "implicit solvent (VASPsol)"),
                ("EB_K", self.permittivity, "relative permittivity of the solvent"),
                ("TAU", self.tau, "cavity surface tension (eV/A^2), 0 converges best"),
                ("NC_K", self.nc, "density where the cavity starts (A^-3)"),
                ("SIGMA_K", self.sigma, "width of the cavity's edge")]  # fmt: skip
        if math.isfinite(self.debye):
            why = f"Debye length (A) of a {self.ionic_strength:g} M 1:1 electrolyte"
            tags.append(("LAMBDA_D_K", round(self.debye, 4), why))
        tags += [("LVHAR", ".TRUE.", "LOCPOT = electrostatic potential, for the reading"),
                 ("LWAVE", ".TRUE.", ""),
                 ("ISTART", 1, "start from the vacuum run's WAVECAR")]  # fmt: skip
        return tags


def folder_name(dn: float) -> str:
    return f"dN_{dn:+.3f}"


def _series(excess) -> list[float]:
    values = sorted({round(float(x), 6) for x in excess})
    if not values:
        raise ConstantPotentialError("give at least one electron count")
    if 0.0 not in values:
        values = sorted([*values, 0.0])  # the neutral slab: the potential of zero charge
    return values


@dataclass
class Series:
    folders: list[Path]
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        names = ", ".join(p.name for p in self.folders)
        return "\n".join([f"Wrote {len(self.folders)} folders: {names}", *self.notes])


def write_vasp(structure, excess, folder, solvent: Solvent | None = None, settings=None,
               library=None) -> Series:  # fmt: skip
    """A ``vacuum`` folder and one VASPsol folder per excess electron count dN."""
    from dataclasses import replace

    from lumacryst.core.cancel import tracked
    from lumacryst.io import vasp_inputs as vi

    solvent = solvent or Solvent()
    base = settings or vi.VaspSettings(task="static", dipole="off")
    base = replace(base, task="static", dipole="off")
    folder = Path(folder)
    written, notes, potcars = [], [], {}
    vacuum = vi.prepare(structure, replace(base, charge=0.0), library)
    written += vi.write_inputs(vacuum, folder / "vacuum", library, potcar_cache=potcars)
    _append(folder / "vacuum" / "INCAR", "\nLWAVE = .TRUE.\n")
    for dn in tracked(_series(excess), folder_name):
        files = vi.prepare(structure, replace(base, charge=-dn), library)
        target = folder / folder_name(dn)
        vi.write_inputs(files, target, library, potcar_cache=potcars)
        lines = ["", "# Implicit electrolyte (R26): copy the WAVECAR of ../vacuum here first"]
        for tag, value, comment in solvent.vaspsol():
            lines.append(f"{tag} = {value}" + (f"   # {comment}" if comment else ""))
        incar = target / "INCAR"
        _append(incar, "\n".join(lines) + "\n")
        if "# NELECT" in incar.read_text(encoding="utf-8"):
            notes.append(f"{target.name}: NELECT needs the POTCAR ZVALs; set your POTCAR "
                         "folder in Electronic → VASP Inputs or fill it in")  # fmt: skip
        written.append(target)
    _write(
        folder / "README.txt",
        "Constant-potential series (LumaCryst R26)\n"
        "1. Run vacuum/ (neutral, no solvent).\n"
        "2. Copy vacuum/WAVECAR into each dN_* folder and run them with a VASP built with "
        "VASPsol.\n"
        "3. Read the folder in Surface → Constant Potential → Read Runs.\n"
        f"Solvent: permittivity {solvent.permittivity:g}, ionic strength "
        f"{solvent.ionic_strength:g} M (Debye length {solvent.debye:.3g} Å).\n",
    )
    return Series(written, notes)


def environ_in(solvent: Solvent, axis: int = 3) -> str:
    """Environ's input for a charged slab along ``axis`` (1-3) in water with a 1:1
    electrolyte (linearised Poisson-Boltzmann) and the parabolic correction."""
    lines = ["&ENVIRON", "   verbose = 1", "   environ_thr = 1.d-1", "   environ_type = 'input'",
             f"   env_static_permittivity = {solvent.permittivity:g}",
             "   env_surface_tension = 0.D0", "   env_pressure = 0.D0",
             f"   temperature = {solvent.temperature:g}"]  # fmt: skip
    if solvent.ionic_strength > 0:
        lines += ["   env_electrolyte_ntyp = 2", "   zion(1) = 1", "   zion(2) = -1",
                  f"   cion(1) = {solvent.ionic_strength:g}",
                  f"   cion(2) = {solvent.ionic_strength:g}", "   cionmax = 10.0",
                  "   electrolyte_linearized = .true.", "   system_dim = 2",
                  f"   system_axis = {axis}"]  # fmt: skip
    lines += ["/", "&BOUNDARY", "   solvent_mode = 'electronic'", "/", "&ELECTROSTATIC",
              "   pbc_correction = 'parabolic'", "   pbc_dim = 2", f"   pbc_axis = {axis}",
              "/"]  # fmt: skip
    return "\n".join(lines) + "\n"


def write_environ(structure, excess, folder, solvent: Solvent | None = None,
                  pseudopotentials: dict[str, str] | None = None) -> Series:  # fmt: skip
    """A folder per dN with pw.in (``tot_charge = -dN``) and environ.in."""
    from lumacryst.core.cancel import tracked
    from lumacryst.io.codes import CodeError, write_input

    solvent = solvent or Solvent()
    folder = Path(folder)
    written, notes = [], []
    for dn in tracked(_series(excess), folder_name):
        target = folder / folder_name(dn)
        target.mkdir(parents=True, exist_ok=True)
        try:
            report = write_input(structure, target / "pw.in", "espresso",
                                 pseudopotentials=pseudopotentials)  # fmt: skip
        except CodeError as error:
            raise ConstantPotentialError(str(error)) from error
        text = (target / "pw.in").read_text(encoding="utf-8")
        charge = f"   tot_charge       = {-dn:.6f}\n"
        text = re.sub(r"(&SYSTEM\s*\n)", lambda m, line=charge: m.group(1) + line, text,
                      count=1, flags=re.IGNORECASE)  # fmt: skip
        _write(target / "pw.in", text)
        _write(target / "environ.in", environ_in(solvent))
        written.append(target)
        if dn == 0.0:
            notes += report.prepared
    notes.append("Run each folder with pw.x --environ -in pw.in (Environ reads environ.in "
                 "from the folder).")  # fmt: skip
    return Series(written, notes)


# --------------------------------------------------------------------------- reading
SHE_ABSOLUTE = 4.44  # V: the IUPAC absolute potential of the standard hydrogen electrode
_ENERGY = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([-\d.]+)")
_SHIFT = re.compile(r"FERMI_SHIFT\s*=\s*([-\d.Ee+]+)")


@dataclass
class Point:
    name: str
    excess: float  # dN, electrons added
    energy: float  # eV
    fermi: float  # eV
    v_solvent: float  # eV, electrostatic energy of an electron deep in the electrolyte
    fermi_shift: float | None = None

    @property
    def work_function(self) -> float:
        return self.v_solvent - self.fermi

    def potential(self, she: float) -> float:
        return self.work_function - she

    @property
    def grand(self) -> float:
        """E + dN Phi: the grand free energy at the electrode potential of this run."""
        return self.energy + self.excess * self.work_function


@dataclass
class Capacitance:
    points: list[Point]
    area: float  # Å^2, one face
    she: float
    notes: list[str] = field(default_factory=list)

    @property
    def potentials(self) -> np.ndarray:
        return np.array([p.potential(self.she) for p in self.points])

    @property
    def charges(self) -> np.ndarray:
        """Surface charge per face, µC/cm² (electrons added make it negative)."""
        return np.array([-p.excess / (2 * self.area) for p in self.points]) * UC_PER_CM2

    @property
    def pzc(self) -> float | None:
        zero = [p for p in self.points if abs(p.excess) < 1e-9]
        return zero[0].potential(self.she) if zero else None

    def capacitance(self) -> float | None:
        """dσ/dU from a straight line through (U, σ), µF/cm² per face."""  # noqa: RUF002
        if len(self.points) < 2:
            return None
        return float(np.polyfit(self.potentials, self.charges, 1)[0])

    def from_curvature(self) -> float | None:
        """From Ω(U) = Ω0 - (1/2) C 2A (U - U0)^2: the same capacitance another way."""
        if len(self.points) < 3:
            return None
        u = self.potentials
        omega = np.array([p.grand for p in self.points])
        curvature = np.polyfit(u, omega, 2)[0]  # eV / V^2
        return float(-2 * curvature / (2 * self.area) * UC_PER_CM2)  # C_total / 2A

    def differential(self) -> tuple[np.ndarray, np.ndarray]:
        """C(U) by central differences between neighbouring runs, µF/cm²."""
        order = np.argsort(self.potentials)
        u, s = self.potentials[order], self.charges[order]
        if len(u) < 2:
            return np.array([]), np.array([])
        return (u[1:] + u[:-1]) / 2, np.diff(s) / np.diff(u)

    def summary(self) -> str:
        lines = [f"{len(self.points)} runs; U against SHE taken as {self.she:g} V absolute"]
        for p, u, s in zip(self.points, self.potentials, self.charges, strict=True):
            lines.append(f"  dN {p.excess:+.3f}: U = {u:+.3f} V, σ = {s:+.2f} µC/cm², "  # noqa: RUF001
                         f"Ω = {p.grand:.4f} eV")  # fmt: skip
        if self.pzc is not None:
            lines.append(f"potential of zero charge {self.pzc:+.3f} V")
        c, c2 = self.capacitance(), self.from_curvature()
        if c is not None:
            lines.append(f"capacitance dσ/dU {c:.2f} µF/cm²"  # noqa: RUF001
                         + (f"; from the curvature of Ω(U) {c2:.2f} µF/cm²"
                            if c2 is not None else ""))  # fmt: skip
        return "\n".join(lines + self.notes)


def read_point(folder) -> Point:
    """One finished run: energy, E_F and the electrolyte's potential plateau."""
    from lumacryst.analysis.potential import planar_average, work_function
    from lumacryst.io.volumetric import read_volumetric

    folder = Path(folder)
    match = re.match(r"dN_([-+]?\d*\.?\d+)", folder.name)
    if not match:
        raise ConstantPotentialError(f"{folder.name}: not a dN_… folder")
    outcar = folder / "OUTCAR"
    if not outcar.is_file():
        raise ConstantPotentialError(f"{folder.name}: no OUTCAR")
    text = outcar.read_text(errors="replace")
    energies = _ENERGY.findall(text)
    fermi = re.findall(r"E-fermi\s*:\s*([-\d.]+)", text)
    if not energies or not fermi:
        raise ConstantPotentialError(f"{folder.name}: no final energy or E-fermi in the OUTCAR")
    if not (folder / "LOCPOT").is_file():
        raise ConstantPotentialError(f"{folder.name}: no LOCPOT (set LVHAR = .TRUE.)")
    structure, grid = read_volumetric(folder / "LOCPOT")
    average = planar_average(grid, axis=2)
    wf = work_function(average, structure, float(fermi[-1]))
    v_sol = (wf.top.level + wf.bottom.level) / 2
    shift = _SHIFT.findall(text)
    return Point(folder.name, float(match.group(1)), float(energies[-1]), float(fermi[-1]),
                 float(v_sol), float(shift[-1]) if shift else None)  # fmt: skip


def read_series(folder, she: float = SHE_ABSOLUTE) -> Capacitance:
    """Every dN_… folder of a series written by :func:`write_vasp`."""
    from lumacryst.core.cancel import tracked
    from lumacryst.io.volumetric import read_volumetric

    folder = Path(folder)
    points, notes = [], []
    area = None
    runs = sorted(p for p in folder.iterdir() if p.is_dir() and p.name.startswith("dN_"))
    for sub in tracked(runs, lambda p: p.name):
        try:
            points.append(read_point(sub))
        except (ConstantPotentialError, ValueError, OSError) as error:
            notes.append(str(error))
            continue
        if area is None:
            structure, _grid = read_volumetric(sub / "LOCPOT")
            cell = np.asarray(structure.cell, float)
            area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    if not points:
        raise ConstantPotentialError("no finished dN_… runs in that folder")
    points.sort(key=lambda p: p.excess)
    if any(p.fermi_shift is not None for p in points):
        notes.append(
            "VASPsol's FERMI_SHIFT is in the OUTCARs; the potential here is read "
            "from the LOCPOT's plateau instead, which needs no sign convention"
        )
    return Capacitance(points, area, she, notes)
