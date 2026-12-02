"""Write structures to files (A06).

POSCAR/CONTCAR output groups atoms by element (VASP needs one block per species,
matching the POTCAR order) and writes selective dynamics when atoms are fixed.
"""

from __future__ import annotations

import logging
from pathlib import Path

from lumacryst.core.data import DataCollection

log = logging.getLogger(__name__)

WRITE_FORMATS: dict[str, str] = {
    ".vasp": "vasp",
    ".poscar": "vasp",
    ".cif": "cif",
    ".xyz": "extxyz",
    ".extxyz": "extxyz",
    ".pdb": "proteindatabank",
    ".xsf": "xsf",
    ".lmp": "lammps-data",
    ".data": "lammps-data",
    ".traj": "traj",
    ".gen": "gen",
    ".json": "json",
}

SAVE_FILTER = (
    "VASP POSCAR (POSCAR *.vasp);;CIF (*.cif);;Extended XYZ (*.xyz);;PDB (*.pdb);;"
    "XCrySDen (*.xsf);;LAMMPS data (*.lmp *.data);;ASE trajectory (*.traj);;"
    "DFTB+ (*.gen);;ASE JSON (*.json)"
)


class WriteError(Exception):
    pass


def guess_write_format(path: Path) -> str | None:
    if path.name.upper().startswith(("POSCAR", "CONTCAR")):
        return "vasp"
    return WRITE_FORMATS.get(path.suffix.lower())


def write_structure(data: DataCollection, path: str | Path, format: str | None = None) -> Path:
    from ase.io import write

    if data is None or data.structure is None:
        raise WriteError("there is no structure to save")
    path = Path(path)
    fmt = format or guess_write_format(path)
    if fmt is None:
        raise WriteError(f"unknown file type for {path.name}; use e.g. POSCAR, .cif or .xyz")
    atoms = data.structure.to_ase()
    kwargs = {}
    if fmt == "vasp":
        atoms.wrap()  # fractional coordinates in [0, 1)
        atoms = _grouped_by_element(atoms)
        kwargs = {"direct": True, "vasp5": True}
    elif fmt == "lammps-data":
        kwargs = {"masses": True, "atom_style": "atomic"}
    elif fmt in ("cif", "proteindatabank", "extxyz", "xsf", "gen"):
        atoms.set_constraint()  # these formats cannot store constraints
    try:
        write(path, atoms, format=fmt, **kwargs)
    except Exception as e:
        raise WriteError(f"could not write {path.name}: {e}") from e
    log.info("Wrote %s (%s, %d atoms)", path.name, fmt, len(atoms))
    return path


def _grouped_by_element(atoms):
    """Stable reorder so each element forms one block, in order of first appearance.
    ASE re-indexes FixAtoms constraints when atoms are reordered this way."""
    symbols = atoms.get_chemical_symbols()
    order_of = {}
    for s in symbols:
        order_of.setdefault(s, len(order_of))
    perm = sorted(range(len(atoms)), key=lambda i: (order_of[symbols[i]], i))
    return atoms[perm]
