"""Properties against temperature by the quasi-harmonic approximation (R51a).

A crystal expands on heating because its vibrations soften as it grows: a larger volume
costs elastic energy and gains vibrational entropy. Take the phonons at several volumes, add
their free energy to the static energy, F(V, T) = E(V) + F_vib(V, T), and the volume that
minimises F at each temperature gives the thermal expansion, the bulk modulus and the heat
capacity at constant pressure. phonopy does the fit (``phonopy.qha``); this module makes the
volumes, gets the energies and forces from a calculator in the app or from DFT runs, and
says when the answer should not be trusted.

What is left out: the vibrations of one volume are harmonic, so they do not themselves
change with temperature. That is good to roughly half the melting point, and wrong for
crystals stabilised by their own motion (bcc titanium, cubic zirconia); electrons, magnetism
and vacancies add nothing here. With Mishin's copper potential the volumes agree with
molecular dynamics to 0.2 % up to 700 K and the expansion is a tenth too small.

Volumes are scaled evenly in all directions. In the app the atoms, and in a non-cubic crystal
the shape of the cell, are relaxed at each volume first.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.analysis import phonons as ph
from lumacryst.analysis.phonons import PhononError
from lumacryst.core.cancel import tracked

log = logging.getLogger(__name__)

MANIFEST = "quasi_harmonic.json"
KJ_MOL = 96.48533212  # kJ/mol in an eV
EV_A3 = 160.2176634  # GPa in an eV/Å³
#: Below this many volumes the five-parameter fits mean little.
LEAST = 5


@dataclass
class QhaResult:
    temperatures: np.ndarray  # K
    volume: np.ndarray  # Å³ per atom
    expansion: np.ndarray  # volumetric, 1/K
    bulk_modulus: np.ndarray  # GPa
    heat_capacity: np.ndarray  # J/K per mole of atoms, constant pressure
    gruneisen: np.ndarray
    volumes: np.ndarray  # sampled, Å³ per atom
    energies: np.ndarray  # static, eV per atom
    free: np.ndarray  # F(T, V) = E + F_vib, eV per atom
    reference: float  # volume per atom of the crystal that was open
    static_volume: float  # minimum of E(V), no vibrations
    calculator: str = ""
    left_out: list[float] = field(default_factory=list)  # volumes with imaginary modes
    notes: list[str] = field(default_factory=list)

    @property
    def linear(self) -> np.ndarray:
        """Mean linear expansion coefficient (1/K): exact for a cubic crystal."""
        return self.expansion / 3

    def at(self, name: str, t: float) -> float:
        return float(np.interp(t, self.temperatures, getattr(self, name)))

    def table(self) -> str:
        lines = ["T_K,volume_A3_per_atom,linear_expansion_1e-6_per_K,bulk_modulus_GPa,"
                 "Cp_J_per_K_mol_atoms,gruneisen"]  # fmt: skip
        for k, t in enumerate(self.temperatures):
            lines.append(f"{t:g},{self.volume[k]:.6f},{self.linear[k] * 1e6:.4f},"
                         f"{self.bulk_modulus[k]:.3f},{self.heat_capacity[k]:.4f},"
                         f"{self.gruneisen[k]:.4f}")  # fmt: skip
        return "\n".join(lines) + "\n"

    def summary(self) -> str:
        lines = [f"{'T (K)':>7} {'V (Å³/atom)':>12} {'\u03b1 (1e-6/K)':>11} {'B (GPa)':>8} "
                 f"{'Cp (J/K/mol)':>13}"]  # fmt: skip
        top = self.temperatures[-1]
        for t in [t for t in (0, 100, 300, 500, 700, 1000, 1500, 2000) if t <= top]:
            lines.append(f"{t:7.0f} {self.at('volume', t):12.4f} "
                         f"{self.at('expansion', t) / 3 * 1e6:11.2f} "
                         f"{self.at('bulk_modulus', t):8.1f} "
                         f"{self.at('heat_capacity', t):13.2f}")  # fmt: skip
        zero = 100 * (self.volume[0] / self.static_volume - 1)
        lines.append("")
        lines.append("\u03b1 is the linear coefficient (a third of the volume's); Cp is per "
                     "mole of atoms.")  # fmt: skip
        lines.append(f"At 0 K the vibrations make the volume {zero:.2f} % larger than the static "
                     f"minimum, {self.static_volume:.4f} Å³/atom.")  # fmt: skip
        return "\n".join([*lines, *self.notes])


def volume_factors(points: int = 9, low: float = -0.04, high: float = 0.08) -> np.ndarray:
    """Volumes to sample over the open crystal's. More above than below: heat expands."""
    if points < LEAST:
        raise PhononError(f"at least {LEAST} volumes are needed (7 or more advised)")
    if not -0.2 <= low < 0 < high <= 0.4:
        raise PhononError("the volumes must reach both below and above the open crystal's")
    return np.linspace(1 + low, 1 + high, int(points))


def _scaled(atoms, factor: float):
    out = atoms.copy()
    out.set_cell(atoms.cell.array * factor ** (1 / 3), scale_atoms=True)
    return out


def _sorted(atoms):
    """Grouped by element, as every DFT code will list them."""
    return atoms[np.argsort(atoms.get_chemical_symbols(), kind="stable")]


def _is_fixed_by_symmetry(atoms) -> bool:
    """Whether scaling evenly is all a volume needs: a cubic crystal whose atoms sit where
    symmetry holds them."""
    import warnings

    import spglib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data = spglib.get_symmetry_dataset(
            (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers), symprec=1e-3
        )
    if data is None or data.number < 195:
        return False
    free = np.zeros((len(atoms), 3, 3))
    frac = atoms.get_scaled_positions()
    for turn, shift in zip(data.rotations, data.translations, strict=True):
        image = frac @ turn.T + shift
        same = np.linalg.norm(image - frac - np.round(image - frac), axis=1) < 1e-3
        free[same] += turn
    return bool(np.abs(free).max() < 1e-6)


def combine(volumes, energies, thermal, reference: float, calculator: str = "",
            left_out=(), t_max: float = 1000.0) -> QhaResult:  # fmt: skip
    """The fit. ``volumes`` (Å³) and ``energies`` (eV) per atom; ``thermal``: for each volume
    (temperatures, F in kJ/mol, S and Cv in J/K/mol), per mole of atoms."""
    from phonopy import PhonopyQHA

    v, e = np.asarray(volumes, float), np.asarray(energies, float)
    if len(v) < LEAST:
        raise PhononError(f"only {len(v)} volumes are usable; at least {LEAST} are needed")
    order = np.argsort(v)
    v, e = v[order], e[order]
    t = np.asarray(thermal[0][0], float)
    f, s, cv = (np.array([thermal[k][c] for k in order]).T for c in (1, 2, 3))
    try:
        fit = PhonopyQHA(volumes=v, electronic_energies=e, temperatures=t, free_energy=f,
                         cv=cv, entropy=s, eos="vinet", t_max=t_max)  # fmt: skip
    except Exception as error:
        raise PhononError(f"the free energies could not be fitted ({error}): are the volumes "
                          "around the minimum?") from error  # fmt: skip
    n = len(fit.thermal_expansion)
    total = e[None, :] + f / KJ_MOL
    static = np.asarray(fit.get_bulk_modulus_parameters(), float)
    result = QhaResult(
        t[:n], np.asarray(fit.volume_temperature)[:n], np.asarray(fit.thermal_expansion)[:n],
        np.asarray(fit.bulk_modulus_temperature)[:n],
        np.asarray(fit.heat_capacity_P_numerical)[:n], np.asarray(fit.gruneisen_temperature)[:n],
        v, e, total[:n], float(reference), float(static[3]), calculator, list(left_out),
    )  # fmt: skip
    if result.left_out:
        gone = ", ".join(f"{x:.3f}" for x in result.left_out)
        result.notes.append(f"Left out, imaginary modes: {gone} Å³/atom. A crystal unstable at "
                            "some volumes may be held up by its own motion, which this method "
                            "cannot see.")  # fmt: skip
    if len(v) >= LEAST + 2 and t_max > 320:
        try:
            less = PhonopyQHA(volumes=v[1:-1], electronic_energies=e[1:-1], temperatures=t,
                              free_energy=f[:, 1:-1], cv=cv[:, 1:-1], entropy=s[:, 1:-1],
                              eos="vinet", t_max=t_max).thermal_expansion  # fmt: skip
            here = result.at("expansion", 300.0)
            there = float(np.interp(300.0, t[: len(less)], less))
            result.notes.append(f"Without the outermost two volumes, expansion at 300 K changes "
                                f"by {100 * (there / here - 1):+.0f} %.")  # fmt: skip
        except Exception as error:  # a check only: the result stands without it
            log.info("no fit without the outermost volumes: %s", error)
    past = result.volume > v.max()
    if past.any():
        result.notes.append(f"Above {result.temperatures[past][0]:.0f} K the crystal is larger "
                            "than the largest volume computed: extend the range.")  # fmt: skip
    if result.volume.min() < v.min():
        result.notes.append("The crystal is smaller than the smallest volume computed: extend "
                            "the range downwards.")  # fmt: skip
    return result


# ------------------------------------------------------------------------- in the app
def compute(structure, calculator: str = "emt", supercell=(2, 2, 2), amplitude: float = 0.01,
            points: int = 9, low: float = -0.04, high: float = 0.08, t_max: float = 1000.0,
            progress=None) -> QhaResult:  # fmt: skip
    """Energies and phonons at every volume from a calculator in the app.

    The volumes are around the calculator's own equilibrium. ``progress(done, total, text)``
    may raise :class:`~lumacryst.core.cancel.Cancelled`."""
    from lumacryst.analysis.calculators import CalculatorError, caveat, make, plain_info
    from lumacryst.core.data import Structure

    factors = volume_factors(points, low, high)
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    atoms = plain_info(atoms.copy())
    atoms.set_constraint()
    reference = atoms.get_volume() / len(atoms)
    try:
        calc = make(calculator, Structure.from_ase(atoms))
    except CalculatorError as error:
        raise PhononError(str(error)) from error
    held = _is_fixed_by_symmetry(atoms)

    def say(done, total, text):
        if progress is not None:
            progress(done, total, text)

    say(0, len(factors), "the calculator's own volume")
    middle = atoms.copy()
    middle.calc = calc
    _relax(middle, held, free_volume=True)
    middle.calc = None
    volumes, energies, thermal, bad = [], [], [], []
    total, done = len(factors), 0
    for k, factor in enumerate(factors):
        cell = _scaled(middle, float(factor))
        text = f"volume {k + 1} of {len(factors)}"
        say(done, total, text)
        cell.calc = calc
        if not held:
            _relax(cell, held, free_volume=False)
        energy = float(cell.get_potential_energy())
        cell.calc = None
        setup = ph.setup(cell, supercell, amplitude)
        if k == 0:
            total = len(factors) * (setup.n_displacements + 1)
        start = k * (setup.n_displacements + 1) + 1
        forces = ph.forces_from_calculator(
            setup, calculator, Structure.from_ase(cell),
            progress=lambda d, _n, start=start, text=text, total=total: say(
                min(start + d, total), total, text),
        )  # fmt: skip
        done = min(start + setup.n_displacements, total)
        volume = cell.get_volume() / len(cell)
        heat = _thermal(setup, forces, t_max)
        if heat is None:
            bad.append(volume)
            continue
        volumes.append(volume)
        energies.append(energy / len(cell))
        thermal.append(heat)
    result = combine(volumes, energies, thermal, reference, calculator, bad, t_max)
    if not held:
        result.notes.append("Atoms and cell shape were relaxed at each volume; the linear "
                            "coefficient is the average over directions.")  # fmt: skip
    result.notes.append(caveat(calculator))
    return result


def _relax(atoms, held: bool, free_volume: bool) -> None:
    from ase.filters import FrechetCellFilter, UnitCellFilter
    from ase.optimize import BFGS

    if held:
        target = UnitCellFilter(atoms, hydrostatic_strain=True)
    else:
        target = FrechetCellFilter(atoms, constant_volume=not free_volume)
    if not BFGS(target, logfile=None).run(fmax=1e-4 if held else 1e-3, steps=300):
        raise PhononError("the crystal could not be relaxed with this calculator")


def _thermal(setup, forces, t_max: float):
    """(T, F, S, Cv) per mole of atoms; None when a mode is imaginary."""
    result = ph.compute(setup, forces, path_points=11, t_max=t_max + 20, t_step=10.0)
    lowest = min(result.lowest, float(result.phonopy.get_mesh_dict()["frequencies"].min()))
    if lowest < -ph.IMAGINARY_TOLERANCE:
        return None
    n = result.n_atoms
    return (result.temperatures, result.free_energy / n, result.entropy / n,
            result.heat_capacity / n)  # fmt: skip


# ------------------------------------------------------------------------ from DFT runs
def runs(structure, supercell=(2, 2, 2), amplitude: float = 0.01, points: int = 9,
         low: float = -0.04, high: float = 0.08) -> tuple[list, dict]:  # fmt: skip
    """The structures to run, (name, atoms), and the manifest that reads them back: one
    unit cell and the displaced supercells at each volume."""
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    atoms = _sorted(atoms.copy())
    out, listed = [], []
    for factor in volume_factors(points, low, high):
        cell = _scaled(atoms, float(factor))
        name = f"v{round(1000 * factor):04d}"
        setup = ph.setup(cell, supercell, amplitude)
        out.append((f"{name}-static", cell))
        out += [(f"{name}-disp-{k:03d}", s) for k, s in enumerate(setup.supercells, start=1)]
        listed.append({"name": name, "factor": float(factor), "runs": setup.n_displacements})
    manifest = {"written_by": "LumaCryst R51", "supercell": [int(x) for x in supercell],
                "amplitude_A": float(amplitude), "volumes": listed,
                "symbols": atoms.get_chemical_symbols(), "cell_A": atoms.cell.array.tolist(),
                "positions": atoms.get_scaled_positions().tolist(),
                "fixed_by_symmetry": _is_fixed_by_symmetry(atoms)}  # fmt: skip
    return out, manifest


def write(structure, folder, settings=None, library=None, job=None, parallel=None,
          **sampling) -> list[Path]:  # fmt: skip
    """A VASP folder per run (static: nothing moves), and ``quasi_harmonic.json``."""
    from dataclasses import replace

    from lumacryst.core.data import Structure
    from lumacryst.io import vasp_inputs as vi
    from lumacryst.io.run_folders import write_runs

    listed, manifest = runs(structure, **sampling)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    settings = replace(settings or vi.VaspSettings(), task="static", ediff=1e-8, lreal=False)
    # one mesh for the unit cell and one for the supercells at every volume: where the mesh
    # changes, the energy steps, and the steps would be taken for elasticity
    meshes: dict = {}
    for kind in ("static", "disp"):
        own = [(name, atoms) for name, atoms in listed if name.split("-")[1] == kind]
        smallest = min(own, key=lambda run: run[1].get_volume())[1]
        mesh = vi.kpoint_mesh(Structure.from_ase(smallest), settings.kspacing)
        meshes.update({name: mesh for name, _atoms in own})
    return write_runs(listed, folder, settings, library, job, parallel, meshes)


def read(folder, t_max: float = 1000.0) -> QhaResult:
    """The runs of :func:`write` back. A volume with a run missing is left out and named."""
    from ase import Atoms

    from lumacryst.io.run_energy import RunEnergyError, final_energy

    folder = Path(folder)
    if not (folder / MANIFEST).is_file():
        raise PhononError(f"no {MANIFEST} in {folder.name}: choose the folder that Write Inputs "
                          "made")  # fmt: skip
    m = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
    atoms = Atoms(m["symbols"], cell=m["cell_A"], scaled_positions=m["positions"], pbc=True)
    volumes, energies, thermal, bad, missing = [], [], [], [], []
    for item in tracked(m["volumes"], lambda item: item["name"]):
        cell = _scaled(atoms, item["factor"])
        setup = ph.setup(cell, m["supercell"], m["amplitude_A"])
        name = item["name"]
        try:
            run = final_energy(folder / f"{name}-static")
            forces = np.array([_forces(folder / f"{name}-disp-{k:03d}", s)
                               for k, s in enumerate(setup.supercells, start=1)])  # fmt: skip
        except (RunEnergyError, PhononError) as error:
            missing.append(str(error))
            continue
        heat = _thermal(setup, forces - forces.mean(axis=1, keepdims=True), t_max)
        volume = cell.get_volume() / len(cell)
        if heat is None:
            bad.append(volume)
            continue
        volumes.append(volume)
        energies.append(run.energy / len(cell))
        thermal.append(heat)
    if len(volumes) < LEAST and missing:
        raise PhononError(f"only {len(volumes)} volumes are complete, {LEAST} are needed. "
                          + "; ".join(missing[:4]))  # fmt: skip
    result = combine(volumes, energies, thermal, atoms.get_volume() / len(atoms), "", bad, t_max)
    if missing:
        result.notes.append(f"{len(missing)} volume(s) left out: " + "; ".join(missing[:4]))
    if not m.get("fixed_by_symmetry", True):
        result.notes.append("The volumes were scaled evenly: atoms and cell shape were not "
                            "relaxed at each one, which this crystal's symmetry would "
                            "allow.")  # fmt: skip
    return result


def _forces(folder: Path, cell) -> np.ndarray:
    """Forces of one displaced cell in the order of ``cell``: matched by place."""
    from ase.io import read as read_file

    for name in ("vasprun.xml", "vasprun.xml.gz", "OUTCAR"):
        if (folder / name).is_file():
            try:
                run = read_file(folder / name, index=-1)
                forces = np.asarray(run.get_forces(), float)
            except Exception as error:
                raise PhononError(f"{folder.name}/{name} could not be read: {error}") from error
            break
    else:
        raise PhononError(f"{folder.name}: no vasprun.xml or OUTCAR")
    if len(run) != len(cell):
        raise PhononError(f"{folder.name}: {len(run)} atoms, not {len(cell)}")
    from scipy.spatial import cKDTree

    frac = run.get_scaled_positions() % 1.0 % 1.0
    far, at = cKDTree(frac, boxsize=1.0).query(cell.get_scaled_positions() % 1.0 % 1.0)
    if far.max() > 1e-3 or len(set(at.tolist())) != len(cell):
        raise PhononError(f"{folder.name}: its atoms are not where they were written; the "
                          "displaced cells must not be relaxed")  # fmt: skip
    return forces[at]
