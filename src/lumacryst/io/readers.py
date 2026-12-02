"""Read structure files into a :class:`DataCollection` (A01)."""

from __future__ import annotations

import logging
from pathlib import Path

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure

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
    "Structure files (*.cif *.vasp *.poscar POSCAR* CONTCAR* *.xyz *.extxyz *.pdb *.xsf "
    "*.cube *.traj *.lmp *.data *.in *.pwi *.gen);;All files (*)"
)


class ReadError(Exception):
    """Raised when a file cannot be read as a structure."""


def guess_format(path: Path) -> str | None:
    name = path.name
    if any(name.upper().startswith(v) for v in VASP_NAMES):
        return "vasp"
    return KNOWN_FORMATS.get(path.suffix.lower())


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
