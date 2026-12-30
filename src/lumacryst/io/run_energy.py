"""The final energy of a finished calculation, from its folder or output file.

Several tools need only this: the energies of a set of runs written by LumaCryst
(boundary shifts, stacking-fault grids, cleavage openings), matched back to the
inputs by folder or file name. What is read:

* VASP: ``vasprun.xml``, ``OUTCAR`` (either may be gzipped), or ``OSZICAR`` with the
  structure from ``CONTCAR`` or ``POSCAR``;
* LAMMPS: ``log.lammps`` (the last potential energy of the thermo table; the atom
  count from its ``Loop time ... with N atoms`` line);
* any file ASE reads with an energy on it (extended XYZ, ASE trajectories, ...).

Nothing is computed; the numbers are the code's own.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

from lumacryst.core.cancel import tracked

VASP_FILES = ("vasprun.xml", "vasprun.xml.gz", "OUTCAR", "OUTCAR.gz")


class RunEnergyError(ValueError):
    """No final energy could be read."""


@dataclass
class RunEnergy:
    name: str
    energy: float  # eV, of the whole cell
    atoms: int
    structure: object | None = None  # ase.Atoms when the run has one
    source: str = ""


def _ase_energy(path: Path, name: str, fmt: str | None = None) -> RunEnergy:
    from ase.io import read

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = read(path, index=-1, format=fmt)
        energy = float(atoms.get_potential_energy())
    except Exception as error:
        raise RunEnergyError(f"{name}: no final energy in {path.name} ({error})") from error
    return RunEnergy(name, energy, len(atoms), atoms, path.name)


def _oszicar(folder: Path, name: str) -> RunEnergy:
    from ase.io import read

    text = (folder / "OSZICAR").read_text(errors="replace")
    found = re.findall(r"F=\s*([-+0-9.Ee]+)\s+E0=\s*([-+0-9.Ee]+)", text)
    if not found:
        raise RunEnergyError(f"{name}: OSZICAR has no ionic step")
    for structure in ("CONTCAR", "POSCAR"):
        if (folder / structure).is_file() and (folder / structure).stat().st_size:
            atoms = read(folder / structure, format="vasp")
            return RunEnergy(name, float(found[-1][1]), len(atoms), atoms, "OSZICAR")
    raise RunEnergyError(f"{name}: OSZICAR but no CONTCAR or POSCAR to count the atoms")


def _lammps_log(path: Path, name: str) -> RunEnergy:
    from lumacryst.io.runlog import RunLogError, read_lammps_log

    try:
        run = read_lammps_log(path)
    except RunLogError as error:
        raise RunEnergyError(f"{name}: {error}") from error
    series = run.series.get("Potential energy")
    if series is None or not len(series.values):
        raise RunEnergyError(f"{name}: the log has no PotEng column (thermo_style pe)")
    atoms = re.findall(r"Loop time of .* with (\d+) atoms", path.read_text(errors="replace"))
    if not atoms:
        raise RunEnergyError(f"{name}: the log does not say how many atoms there were")
    return RunEnergy(name, float(series.values[-1]), int(atoms[-1]), None, path.name)


def final_energy(path) -> RunEnergy:
    """The last energy of a run: a folder (VASP or LAMMPS) or an output file."""
    path = Path(path)
    name = path.name
    if path.is_dir():
        for file in VASP_FILES:
            if (path / file).is_file():
                fmt = "vasp-xml" if file.startswith("vasprun") else "vasp-out"
                return _ase_energy(path / file, name, fmt)
        if (path / "OSZICAR").is_file():
            return _oszicar(path, name)
        for file in ("log.lammps", "log.lammps.gz"):
            if (path / file).is_file():
                return _lammps_log(path / file, name)
        raise RunEnergyError(f"{name}: no vasprun.xml, OUTCAR, OSZICAR or log.lammps here")
    if not path.is_file():
        raise RunEnergyError(f"{name}: not found")
    if name.lower().startswith("log.lammps") or name.lower().endswith(".log"):
        return _lammps_log(path, path.stem)
    return _ase_energy(path, path.stem)


def read_folders(parent, names=None) -> tuple[dict[str, RunEnergy], list[str]]:
    """Final energies of the runs in ``parent``: its sub-folders, or the files named.

    Returns (energies by name, notes on what could not be read)."""
    parent = Path(parent)
    if not parent.is_dir():
        raise RunEnergyError(f"{parent}: not a folder")
    entries = sorted(p for p in parent.iterdir() if p.is_dir()) if names is None else [
        parent / n for n in names
    ]  # fmt: skip
    found: dict[str, RunEnergy] = {}
    notes: list[str] = []
    for entry in tracked(entries, lambda p: p.name):
        try:
            run = final_energy(entry)
        except RunEnergyError as error:
            notes.append(str(error))
            continue
        found[entry.name if entry.is_dir() else entry.stem] = run
    return found, notes
