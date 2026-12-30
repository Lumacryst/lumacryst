"""Phonons by finite displacements, through phonopy (K05), and their modes (E17).

The workflow is phonopy's: displace each symmetry-distinct atom of a supercell a
little, get the forces, build the force constants, and from them the dynamical
matrix anywhere in the Brillouin zone. LumaCryst adds the two ends of it:

* **the forces**: from a calculator in the app (EMT or a machine-learned potential,
  as Quick Relax) for a quick look, or from DFT runs the user does — the displaced
  supercells are written as numbered POSCAR folders and their vasprun.xml or
  OUTCAR files read back;
* **what to look at**: bands along the same high-symmetry path as the electronic
  bands (C07), the DOS, the harmonic thermal properties (free energy, entropy and
  heat capacity against temperature), and any mode at any q as an animated
  trajectory that opens in a tab of its own (E17).

phonopy is BSD-3 and an optional install (``pip install lumacryst[phonons]``).

Imaginary frequencies are reported as negative numbers, phonopy's convention, and
the report says when any were found below a small tolerance: a structure that is not
at a minimum, or a supercell too small for the force constants, is the usual cause,
and a free energy from such a spectrum means nothing.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.core.cancel import tracked

log = logging.getLogger(__name__)

#: Atoms of the cell whose phonons are asked for.
LARGEST_CELL = 1000
#: THz below which a negative (imaginary) frequency is put down to numerical noise.
IMAGINARY_TOLERANCE = 0.05
#: THz → cm⁻¹ and THz → meV.
THZ_TO_CM = 33.35641
THZ_TO_MEV = 4.135668


class PhononError(ValueError):
    """The phonons cannot be computed as asked."""


def available() -> bool:
    import importlib.util

    return importlib.util.find_spec("phonopy") is not None


def _need() -> None:
    if not available():
        from lumacryst.core import addons

        raise PhononError("Phonons need phonopy. " + addons.hint("phonopy"))


def _to_phonopy(atoms):
    from phonopy.structure.atoms import PhonopyAtoms

    return PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=atoms.cell.array,
                        scaled_positions=atoms.get_scaled_positions(),
                        masses=atoms.get_masses())  # fmt: skip


def _to_ase(cell):
    from ase import Atoms

    return Atoms(cell.symbols, cell=cell.cell, scaled_positions=cell.scaled_positions,
                 masses=cell.masses, pbc=True)  # fmt: skip


def suggested_supercell(atoms, length: float = 10.0) -> tuple[int, int, int]:
    """A diagonal supercell at least ``length`` Å along every cell vector."""
    lengths = np.linalg.norm(atoms.cell.array, axis=1)
    return tuple(int(max(1, np.ceil(length / max(x, 1e-6)))) for x in lengths)


@dataclass
class PhononSetup:
    """The displaced supercells of a phonon calculation."""

    phonopy: object
    supercells: list  # ase.Atoms, one per displacement
    supercell_matrix: tuple[int, int, int]
    amplitude: float
    kpath: object = None  # the k-path the bands are drawn along

    @property
    def n_displacements(self) -> int:
        return len(self.supercells)


def setup(structure, supercell=(2, 2, 2), amplitude: float = 0.01,
          symprec: float = 1e-5) -> PhononSetup:  # fmt: skip
    """The supercells to compute forces for."""
    _need()
    from phonopy import Phonopy

    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    if not atoms.pbc.all():
        raise PhononError("phonons need a crystal periodic in all three directions")
    if len(atoms) > LARGEST_CELL:
        raise PhononError(f"the open structure has {len(atoms)} atoms, and phonons need several "
                          "runs for each distinct one: open the unit cell, up to "
                          f"{LARGEST_CELL} atoms")  # fmt: skip
    if amplitude <= 0 or amplitude > 0.2:
        raise PhononError("the displacement must be between 0 and 0.2 Å")
    matrix = tuple(int(v) for v in supercell)
    if any(v < 1 for v in matrix):
        raise PhononError("the supercell must be at least 1 along each vector")
    kpath, primitive = _path_for(atoms)
    ph = Phonopy(_to_phonopy(atoms), supercell_matrix=np.diag(matrix), symprec=symprec,
                 primitive_matrix=primitive)  # fmt: skip
    ph.generate_displacements(distance=amplitude)
    cells = [_to_ase(c) for c in ph.supercells_with_displacements]
    return PhononSetup(ph, cells, matrix, float(amplitude), kpath)


def _path_for(atoms):
    """The standard k-path, and the primitive matrix that puts phonopy's q-points in
    the same basis; the cell's own path when the standard cell is rotated from it."""
    from lumacryst.analysis.kpath import standard_kpath
    from lumacryst.core.data import Structure

    s = Structure.from_ase(atoms)
    try:
        kp = standard_kpath(s, "setyawan_curtarolo")
        p = np.linalg.inv(atoms.cell.array.T) @ np.asarray(kp.lattice, float).T
        if np.allclose(p * 12, np.round(p * 12), atol=1e-6) and abs(np.linalg.det(p)) > 1e-6:
            return kp, np.round(p * 12) / 12
    except Exception as e:  # an unusual cell: fall through to its own path
        log.info("standard k-path not usable for phonons: %s", e)
    try:
        return standard_kpath(s, "latimer_munro"), None
    except Exception as e:
        # pymatgen's Latimer-Munro search gives up on some cells ("Failed to find
        # rotation boundaries", met on an fcc tungsten cell). A path is only where
        # the bands are drawn: the calculation must not stop for want of one.
        log.info("Latimer-Munro k-path failed too: %s", e)
    return plain_kpath(s), None


def plain_kpath(structure):
    """A path along the cell's own reciprocal vectors, for a cell no standard path
    could be found for: Γ to the zone faces and edges it certainly has."""
    from lumacryst.analysis.kpath import KPath

    points = (("Γ", (0.0, 0.0, 0.0)), ("X", (0.5, 0.0, 0.0)), ("M", (0.5, 0.5, 0.0)),
              ("Γ", (0.0, 0.0, 0.0)), ("Z", (0.0, 0.0, 0.5)), ("R", (0.5, 0.5, 0.5)),
              ("Γ", (0.0, 0.0, 0.0)), ("Y", (0.0, 0.5, 0.0)))  # fmt: skip
    segment = tuple((label, np.array(frac, float)) for label, frac in points)
    return KPath(np.asarray(structure.cell, float), (segment,), "cell", None)


def forces_from_calculator(setup_: PhononSetup, key: str = "emt", structure=None,
                           progress=None) -> np.ndarray:  # fmt: skip
    """Forces on every displaced supercell from a calculator in the app (I08)."""
    from lumacryst.analysis.calculators import CalculatorError, make, plain_info

    try:
        calc = make(key, structure)
    except CalculatorError as e:
        raise PhononError(str(e)) from e
    out = []
    if progress is not None:
        progress(0, len(setup_.supercells))  # may raise Cancelled, like the calls below
    for k, cell in enumerate(setup_.supercells):
        cell = cell.copy()
        plain_info(cell).calc = calc
        out.append(np.asarray(cell.get_forces(), float))
        if progress is not None:
            progress(k + 1, len(setup_.supercells))
    forces = np.array(out)
    # remove the drift a finite-difference force set always has a little of
    return forces - forces.mean(axis=1, keepdims=True)


def write_displacements(setup_: PhononSetup, folder) -> list[Path]:
    """Displaced supercells as ``disp-001/POSCAR`` …, plus phonopy_disp.yaml."""
    from ase.io import write

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    cells = list(enumerate(setup_.supercells, start=1))
    for k, cell in tracked(cells, lambda item: f"disp-{item[0]:03d}"):
        sub = folder / f"disp-{k:03d}"
        sub.mkdir(exist_ok=True)
        write(sub / "POSCAR", cell, format="vasp", direct=True, sort=False)
        paths.append(sub / "POSCAR")
    setup_.phonopy.save(folder / "phonopy_disp.yaml")
    return paths


def forces_from_folder(setup_: PhononSetup, folder) -> np.ndarray:
    """Forces read back from ``disp-NNN/vasprun.xml`` (or OUTCAR) under ``folder``."""
    from ase.io import read

    folder = Path(folder)
    out = []
    for k in tracked(range(1, setup_.n_displacements + 1), lambda k: f"disp-{k:03d}"):
        sub = folder / f"disp-{k:03d}"
        for name in ("vasprun.xml", "OUTCAR"):
            if (sub / name).is_file():
                try:
                    atoms = read(sub / name, index=-1)
                    out.append(np.asarray(atoms.get_forces(), float))
                except Exception as e:
                    raise PhononError(f"{sub.name}/{name} could not be read: {e}") from e
                break
        else:
            raise PhononError(f"no vasprun.xml or OUTCAR in {sub.name}: has that run finished?")
    forces = np.array(out)
    if forces.shape[1] != len(setup_.supercells[0]):
        raise PhononError("the runs have a different number of atoms from the supercells")
    return forces - forces.mean(axis=1, keepdims=True)


@dataclass
class PhononResult:
    phonopy: object
    distances: np.ndarray  # path coordinate per q-point (1/Å)
    frequencies: np.ndarray  # (nq, nbands) THz
    labels: list[tuple[float, str]]  # (distance, label) at the special points
    dos_frequencies: np.ndarray
    dos: np.ndarray
    temperatures: np.ndarray
    free_energy: np.ndarray  # kJ/mol
    entropy: np.ndarray  # J/K/mol
    heat_capacity: np.ndarray  # J/K/mol
    n_atoms: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def lowest(self) -> float:
        return float(self.frequencies.min())

    @property
    def stable(self) -> bool:
        return self.lowest > -IMAGINARY_TOLERANCE

    def summary(self) -> str:
        top = float(self.frequencies.max())
        lines = [
            f"{self.frequencies.shape[1]} branches; highest {top:.3f} THz "
            f"({top * THZ_TO_CM:.0f} cm⁻¹, {top * THZ_TO_MEV:.1f} meV)",
        ]
        if self.stable:
            lines.append("no imaginary modes: the structure is dynamically stable here")
        else:
            lines.append(f"IMAGINARY modes down to {self.lowest:.3f} THz: the structure is "
                         "not at a minimum, or the supercell is too small; the thermal "
                         "properties below are not meaningful")  # fmt: skip
        k300 = int(np.argmin(np.abs(self.temperatures - 300)))
        if self.temperatures.size:
            lines.append(f"at {self.temperatures[k300]:.0f} K: F = {self.free_energy[k300]:.3f} "
                         f"kJ/mol, S = {self.entropy[k300]:.3f} J/K/mol, "
                         f"Cv = {self.heat_capacity[k300]:.3f} J/K/mol (per formula unit of the "
                         "cell)")  # fmt: skip
        return "\n".join(lines + self.notes)


def compute(setup_: PhononSetup, forces: np.ndarray, *, path_points: int = 51,
            mesh=(20, 20, 20), t_max: float = 1000.0,
            t_step: float = 10.0) -> PhononResult:  # fmt: skip
    """Force constants, bands along the standard path, DOS and thermal properties."""
    ph = setup_.phonopy
    forces = np.asarray(forces, float)
    if forces.shape != (setup_.n_displacements, len(setup_.supercells[0]), 3):
        raise PhononError("one force array per displaced supercell is needed")
    ph.forces = forces
    ph.produce_force_constants()
    ph.symmetrize_force_constants()

    unit = _to_ase(ph.primitive)
    segments = _segments(setup_.kpath, path_points)
    ph.run_band_structure(segments["paths"], labels=None)
    bands = ph.get_band_structure_dict()
    dist = np.concatenate(bands["distances"])
    freq = np.concatenate(bands["frequencies"])
    labels, previous_end = [], None
    for k, seg in enumerate(bands["distances"]):
        start, end = segments["labels"][k]
        text = start if previous_end in (None, start) else f"{previous_end}|{start}"
        labels.append((float(seg[0]), text))
        previous_end = end
    labels.append((float(bands["distances"][-1][-1]), previous_end))
    ph.run_mesh(list(mesh), is_gamma_center=True)
    ph.run_total_dos()
    dos = ph.get_total_dos_dict()
    ph.run_thermal_properties(t_min=0, t_max=t_max, t_step=t_step)
    tp = ph.get_thermal_properties_dict()
    result = PhononResult(
        ph, dist, freq, labels, np.asarray(dos["frequency_points"]),
        np.asarray(dos["total_dos"]), np.asarray(tp["temperatures"]),
        np.asarray(tp["free_energy"]), np.asarray(tp["entropy"]),
        np.asarray(tp["heat_capacity"]), n_atoms=len(unit),
    )  # fmt: skip
    gamma = ph.get_frequencies([0, 0, 0])
    acoustic = np.sort(np.abs(gamma))[:3]
    if acoustic.max() > 0.1:
        result.notes.append(
            f"the three acoustic modes at Γ are {acoustic.max():.2f} THz rather than 0: "
            "the forces are noisy or the cell is strained"
        )
    return result


def _segments(kp, points: int = 51) -> dict:
    """phonopy band paths (lists of q-point lists) from a LumaCryst k-path."""
    paths, labels = [], []
    for segment in kp.segments:
        for (la, qa), (lb, qb) in itertools.pairwise(segment):
            qa, qb = np.asarray(qa, float), np.asarray(qb, float)
            paths.append([qa + (qb - qa) * t for t in np.linspace(0, 1, points)])
            labels.append((la, lb))
    return {"paths": paths, "labels": labels}


def write_modes(result: PhononResult, folder, amplitude: float = 0.25, n_frames: int = 20,
                animations: bool = True) -> list[Path]:  # fmt: skip
    """Every mode at Γ, written out: ``modes.csv`` (frequency of each mode and the
    displacement of each atom in it) and, with ``animations``, one
    ``mode-NNN.extxyz`` per mode to play in any viewer.

    The displacement is the eigenvector divided by the square root of the mass (what
    the atoms actually do), scaled so the largest is 1; real and imaginary parts are
    both given, although at Γ the imaginary part is zero.
    """
    from ase.io import write

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ph = result.phonopy
    freqs, vecs = ph.get_frequencies_with_eigenvectors([0.0, 0.0, 0.0])
    unit = _to_ase(ph.primitive)
    masses = unit.get_masses()
    symbols = unit.get_chemical_symbols()
    lines = ["mode,frequency_THz,frequency_cm-1,atom,element,dx_re,dy_re,dz_re,dx_im,dy_im,dz_im"]
    for band, freq in enumerate(freqs):
        e = vecs[:, band].reshape(-1, 3) / np.sqrt(masses)[:, None]
        e = e / (np.abs(e).max() or 1.0)
        for atom, (symbol, row) in enumerate(zip(symbols, e, strict=True)):
            lines.append(
                f"{band + 1},{float(freq):.6f},{float(freq) * THZ_TO_CM:.4f},{atom + 1},{symbol},"
                + ",".join(f"{v:.6f}" for v in (*row.real, *row.imag))
            )
    table = folder / "modes.csv"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths = [table]
    if animations:
        for band in tracked(range(len(freqs)), lambda band: f"mode-{band + 1:03d}"):
            path = folder / f"mode-{band + 1:03d}.extxyz"
            write(path, mode_frames(result, band, amplitude=amplitude, n_frames=n_frames))
            paths.append(path)
    return paths


def gamma_modes(result: PhononResult) -> list[tuple[int, float]]:
    """(band index, frequency THz) of every mode at Γ."""
    freqs = result.phonopy.get_frequencies([0, 0, 0])
    return list(enumerate(float(f) for f in freqs))


def mode_frames(result: PhononResult, band: int, q=(0.0, 0.0, 0.0), amplitude: float = 0.25,
                n_frames: int = 20, cells=(1, 1, 1)) -> list:  # fmt: skip
    """One mode as frames of a trajectory, a full period (E17).

    ``amplitude`` is the largest displacement of any atom, in Å. ``cells`` repeats
    the unit cell so a mode at q away from Γ shows its wave (choose a repeat that
    is commensurate with q, e.g. 2 along a for q = ½ b₁).
    """
    ph = result.phonopy
    freqs, vecs = ph.get_frequencies_with_eigenvectors(list(q))
    if not 0 <= band < len(freqs):
        raise PhononError(f"there are {len(freqs)} modes; band {band} is not one of them")
    unit = _to_ase(ph.primitive)  # the modes belong to the primitive cell
    reps = tuple(int(c) for c in cells)
    big = unit.repeat(reps)
    n = len(unit)
    e = vecs[:, band].reshape(n, 3)
    masses = unit.get_masses()
    # the unit cell index of each atom of the repeat, in fractions of the unit cell
    images = np.array([(i, j, k) for i in range(reps[0]) for j in range(reps[1])
                       for k in range(reps[2]) for _ in range(n)], float)  # fmt: skip
    phase = np.exp(2j * np.pi * images @ np.asarray(q, float))
    shape = (e[np.tile(np.arange(n), int(np.prod(reps)))] / np.sqrt(
        masses[np.tile(np.arange(n), int(np.prod(reps)))])[:, None]) * phase[:, None]  # fmt: skip
    peak = np.abs(shape).max() or 1.0
    shape *= amplitude / peak
    frames = []
    for t in np.linspace(0, 2 * np.pi, n_frames, endpoint=False):
        f = big.copy()
        f.positions = big.positions + np.real(shape * np.exp(-1j * t))
        f.info["mode"] = f"{freqs[band]:.3f} THz"
        frames.append(f)
    return frames
