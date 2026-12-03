"""Read structure files into a :class:`DataCollection` (A01)."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.electronic import ElectronicReadError, is_vasprun, read_vasprun
from lumacryst.io.magnetism import MagnetismReadError, is_outcar, outcar_next_to, read_moments
from lumacryst.io.volumetric import FORMATS as VOLUMETRIC_FORMATS
from lumacryst.io.volumetric import (
    VolumetricReadError,
    guess_volumetric_format,
    read_volumetric,
)

log = logging.getLogger(__name__)

#: Formats we test and list in the Open dialog. ASE can read many more; anything
#: else is attempted through ASE's own format detection.
KNOWN_FORMATS: dict[str, str] = {
    ".cif": "cif",
    ".vasp": "vasp",
    ".poscar": "vasp",
    ".xyz": "extxyz",
    ".extxyz": "extxyz",
    ".pdb": "proteindatabank",
    ".xsf": "xsf",
    ".cube": "cube",
    ".traj": "traj",
    ".lmp": "lammps-data",
    ".data": "lammps-data",
    ".in": "espresso-in",
    ".pwi": "espresso-in",
    ".gen": "gen",
}
VASP_NAMES = ("POSCAR", "CONTCAR")

FILE_FILTER = (
    "Projects, structure and volumetric files (*.lumacryst *.cif *.vasp *.poscar POSCAR* "
    "CONTCAR* *.xyz *.extxyz *.pdb *.xsf *.cube *.traj *.lmp *.data *.in *.pwi *.gen CHGCAR* "
    "CHG PARCHG* AECCAR* "
    "LOCPOT* ELFCAR* vasprun*.xml vasprun*.xml.gz OUTCAR*);;"
    "LumaCryst project (*.lumacryst);;"
    "VASP output (vasprun*.xml vasprun*.xml.gz OUTCAR*);;"
    "Volumetric data (CHGCAR* CHG PARCHG* AECCAR* LOCPOT* ELFCAR* *.cube *.xsf);;"
    "All files (*)"
)


class ReadError(Exception):
    """Raised when a file cannot be read as a structure."""


def guess_format(path: Path) -> str | None:
    name = path.name
    if any(name.upper().startswith(v) for v in VASP_NAMES):
        return "vasp"
    return KNOWN_FORMATS.get(path.suffix.lower())


def _read_project(path: Path) -> DataCollection:
    """The result of a project's pipeline (A07): command-line tools see the structure
    as it was when the project was saved."""
    from lumacryst.io.project import ProjectError, load
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import StepError

    try:
        return Document.from_state(load(path).state).data
    except (ProjectError, StepError) as e:
        raise ReadError(str(e)) from e


def read_structure(
    path: str | Path,
    format: str | None = None,
    index: int = 0,
    bonds: bool = True,
) -> DataCollection:
    """Read one frame of a structure file.

    Parameters
    ----------
    format : ASE format name; guessed from the file name when omitted.
    index : frame to read from multi-frame files.
    bonds : detect bonds with the default rule.
    """
    from ase.io import read

    path = Path(path)
    if not path.is_file():
        raise ReadError(f"File not found: {path}")
    if format == "lumacryst" or (format is None and path.suffix.lower() == ".lumacryst"):
        return _read_project(path)
    vol_fmt = format if format in VOLUMETRIC_FORMATS else None
    if format is None:
        vol_fmt = guess_volumetric_format(path)
    if vol_fmt is not None:
        return _read_volumetric(path, vol_fmt, bonds)
    if format in (None, "vasprun") and is_vasprun(path):
        return _read_vasprun(path, bonds)
    if format in (None, "vasp-out") and is_outcar(path):
        return _read_outcar(path, bonds)
    fmt = format or guess_format(path)
    kwargs = {}
    if fmt == "lammps-data":
        kwargs["atom_style"] = "atomic"
    try:
        atoms = read(path, index=index, format=fmt, **kwargs)
    except Exception as first:
        if fmt == "lammps-data":
            try:
                atoms = read(path, index=index, format=fmt, atom_style="full")
            except Exception:
                raise ReadError(f"Could not read {path.name}: {first}") from first
        else:
            raise ReadError(f"Could not read {path.name}: {first}") from first
    if isinstance(atoms, list):  # defensive: some readers return lists
        atoms = atoms[0]
    if len(atoms) == 0:
        raise ReadError(f"{path.name} contains no atoms")

    metadata = {"format": fmt or "auto"}
    if fmt == "lammps-data" and not atoms.has("masses"):
        # Without a Masses section, LAMMPS types cannot be mapped to elements.
        metadata["warning"] = "No Masses section: atom types shown as elements 1, 2, 3, ..."
        log.warning("%s: %s", path.name, metadata["warning"])

    structure = Structure.from_ase(atoms)
    log.info("Read %s: %s (format %s)", path.name, structure.formula, fmt or "auto")
    return DataCollection(
        structure=structure,
        bonds=detect_bonds(structure) if bonds else None,
        source=str(path),
        metadata=metadata,
    )


def _read_volumetric(path: Path, fmt: str, bonds: bool) -> DataCollection:
    try:
        structure, grid = read_volumetric(path, fmt)
    except VolumetricReadError as e:
        raise ReadError(str(e)) from e
    return DataCollection(
        structure=structure,
        bonds=detect_bonds(structure) if bonds else None,
        source=str(path),
        metadata={"format": fmt},
        volumetric=grid,
    )


def _read_vasprun(path: Path, bonds: bool) -> DataCollection:
    try:
        structure, es = read_vasprun(path)
    except ElectronicReadError as e:
        raise ReadError(str(e)) from e
    magnetism = None
    outcar = outcar_next_to(path)
    if outcar is not None and es.details.get("ISPIN") == 2:
        try:
            magnetism = read_moments(outcar, len(structure))
        except MagnetismReadError as e:
            log.info("%s: no moments (%s)", outcar.name, e)
    return DataCollection(
        structure=structure,
        bonds=detect_bonds(structure) if bonds else None,
        source=str(path),
        metadata={"format": "vasprun"},
        electronic=es,
        magnetism=magnetism,
    )


def _read_outcar(path: Path, bonds: bool) -> DataCollection:
    """The final structure (ASE) with the site moments (pymatgen) of an OUTCAR."""
    from ase.io import read

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            atoms = read(path, index=-1, format="vasp-out")
    except Exception as e:
        raise ReadError(f"Could not read {path.name}: {e}") from e
    structure = Structure.from_ase(atoms)
    metadata = {"format": "vasp-out"}
    try:
        magnetism = read_moments(path, len(structure))
    except MagnetismReadError as e:
        magnetism = None
        metadata["warning"] = str(e)
    return DataCollection(
        structure=structure,
        bonds=detect_bonds(structure) if bonds else None,
        source=str(path),
        metadata=metadata,
        magnetism=magnetism,
    )
