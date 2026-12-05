"""Write structures to files (A06).

POSCAR/CONTCAR output groups atoms by element (VASP needs one block per species,
matching the POTCAR order) and writes selective dynamics when atoms are fixed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from lumacryst.core.data import DataCollection

log = logging.getLogger(__name__)

#: Suffixes we decide ourselves; everything else comes from ASE's own table (A01).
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


def write_formats() -> dict[str, str]:
    """Suffix → format for everything that can be written, ours taking precedence."""
    from lumacryst.io import formats

    table = {f".{e.lstrip('.')}": name
             for name, fmt in formats.writable().items() for e in fmt.extensions}  # fmt: skip
    table.update(WRITE_FORMATS)
    return table


def save_filter() -> str:
    """Filters for the Save dialog: every format the installed ASE can write."""
    from lumacryst.io import formats

    return formats.save_filter()


#: Writers added by plugins (O04): suffix -> (write(data, path), needs a cell).
PLUGIN_WRITERS: dict[str, tuple] = {}

#: Formats that cannot store a molecule without a cell.
NEEDS_CELL = ("vasp", "xsf", "castep-cell", "struct", "wout", "crystal")

SAVE_FILTER = save_filter()


class WriteError(Exception):
    pass


def guess_write_format(path: Path) -> str | None:
    if path.name.upper().startswith(("POSCAR", "CONTCAR")):
        return "vasp"
    return write_formats().get(path.suffix.lower())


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


# ------------------------------------------------------------ batch conversion (A06)
@dataclass(frozen=True)
class Converted:
    """One file of a batch conversion."""

    source: Path
    output: Path | None
    error: str = ""
    n_atoms: int = 0

    @property
    def ok(self) -> bool:
        return self.output is not None and not self.error


def output_path(source: str | Path, directory: str | Path | None, format: str,
                suffix: str = "") -> Path:  # fmt: skip
    """Where a converted file goes: the chosen folder (or the source's own), with the
    name of the target format."""
    source = Path(source)
    folder = Path(directory) if directory else source.parent
    name = source.stem or source.name
    if format == "vasp":
        return folder / (f"POSCAR_{name}" if not suffix else f"POSCAR_{name}{suffix}")
    from lumacryst.io import formats

    return folder / f"{name}{suffix}{formats.extension_for(format)}"


def convert_files(paths, format: str, directory: str | Path | None = None,
                  suffix: str = "", overwrite: bool = True,
                  progress=None) -> list[Converted]:  # fmt: skip
    """Convert many structure files to one format (A06). Nothing stops at the first
    failure: every file gets a row, with the error if it has one. ``progress`` is
    called with (index, total, source) before each file."""
    from lumacryst.io.readers import ReadError, read_structure

    if format not in set(WRITE_FORMATS.values()):
        raise WriteError(f"unknown output format {format!r}")
    paths = [Path(p) for p in paths]
    out: list[Converted] = []
    for k, source in enumerate(paths):
        if progress is not None:
            progress(k, len(paths), source)
        target = output_path(source, directory, format, suffix)
        if _same_file(source, target):
            out.append(Converted(source, None, "this would overwrite the file it reads"))
            continue
        if target.exists() and not overwrite:
            out.append(Converted(source, None, "a file of that name is already there"))
            continue
        try:
            data = read_structure(source, bonds=False)
            if format in NEEDS_CELL and not data.structure.has_cell:
                raise WriteError(f"{format} needs a cell and this file has none")
            written = write_structure(data, target, format)
        except (ReadError, WriteError, OSError, ValueError) as e:
            out.append(Converted(source, None, str(e)))
            continue
        out.append(Converted(source, written, "", len(data.structure)))
    return out


def _same_file(source: Path, target: Path) -> bool:
    try:
        return target.resolve() == source.resolve()
    except OSError:
        return False


def summary(results: list[Converted]) -> str:
    done = sum(1 for r in results if r.ok)
    failed = len(results) - done
    if not results:
        return "Nothing to convert."
    text = f"Converted {done} of {len(results)} files"
    return text + (f"; {failed} failed." if failed else ".")
