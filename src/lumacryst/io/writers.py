"""Write structures to files (A06).

POSCAR/CONTCAR output groups atoms by element (VASP needs one block per species,
matching the POTCAR order) and writes selective dynamics when atoms are fixed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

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


@lru_cache(maxsize=1)
def save_filter() -> str:
    """Filters for the Save dialog: every format the installed ASE can write."""
    from lumacryst.io import formats

    return formats.save_filter()


#: Writers added by plugins (O04): suffix -> (write(data, path), needs a cell).
PLUGIN_WRITERS: dict[str, tuple] = {}

#: Formats that cannot store a molecule without a cell.
NEEDS_CELL = ("vasp", "xsf", "castep-cell", "struct", "wout", "crystal")


def __getattr__(name: str):
    """``SAVE_FILTER``, built when first asked for: it loads ASE's table of formats,
    which the start of the program should not wait for (R43)."""
    if name == "SAVE_FILTER":
        return save_filter()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
        # ASE refuses to write a POSCAR at all when a line or plane constraint is not
        # along a cell axis. Leave out what the format cannot say (constraint_notes
        # tells the user) rather than fail to save the structure.
        atoms.set_constraint(_poscar_constraints(atoms)[0])
        atoms = _grouped_by_element(atoms)
        kwargs = {"direct": True, "vasp5": True}
    elif fmt == "lammps-data":
        charged = atoms.has("initial_charges") and bool(np.any(atoms.get_initial_charges()))
        kwargs = {"masses": True, "atom_style": "charge" if charged else "atomic"}
    elif fmt in ("cif", "proteindatabank", "extxyz", "xsf", "gen"):
        atoms.set_constraint()  # these formats cannot store constraints
    try:
        write(path, atoms, format=fmt, **kwargs)
    except Exception as e:
        raise WriteError(f"could not write {path.name}: {e}") from e
    log.info("Wrote %s (%s, %d atoms)", path.name, fmt, len(atoms))
    return path


def constraint_notes(
    data: DataCollection, path: str | Path, format: str | None = None
) -> list[str]:
    """What a saved file does not carry of the structure's constraints, in words.

    A POSCAR holds one move/hold flag per atom and cell axis, so a fixed atom, or
    a line or a plane along the cell axes, is written exactly; a line or plane in
    another direction and a spring are not, and ASE leaves them out without a
    word. Most other formats hold no constraints at all. An empty list means
    nothing was lost.
    """
    if data is None or data.structure is None:
        return []
    atoms = data.structure.to_ase()
    if not atoms.constraints:
        return []
    fmt = format or guess_write_format(Path(path))
    notes = []
    if fmt == "vasp":
        _kept, n, springs = _poscar_constraints(atoms)
        if n:
            notes.append(
                f"{n} atom{'s are' if n != 1 else ' is'} held to a line or plane that does "
                "not lie along the cell axes. A POSCAR cannot say that, so "
                f"{'they are' if n != 1 else 'it is'} written as free to move."
            )
        if springs:
            many = springs != 1
            notes.append(f"{springs} spring{'s' if many else ''} cannot be written to a "
                         f"POSCAR and {'are' if many else 'is'} left out.")  # fmt: skip
    elif fmt in ("cif", "proteindatabank", "extxyz", "xsf", "gen"):
        notes.append("This format holds no constraints: fixed atoms, lines, planes and "
                     "springs are not in the file.")  # fmt: skip
    return notes


def _poscar_constraints(atoms):
    """Split a structure's constraints into those a POSCAR can hold and the rest.

    Returns ``(kept, atoms on a line or plane that is left out, springs left out)``.
    Selective dynamics is a flag per atom and cell axis: a line must run along a
    cell axis, and a plane must contain two of them (its normal perpendicular to
    both), for the flags to mean the same thing.
    """
    from ase.constraints import FixedLine, FixedPlane, Hookean

    cell = np.asarray(atoms.cell.array, float)
    lengths = np.linalg.norm(cell, axis=1)
    kept, oblique, springs = [], 0, 0
    for c in atoms.constraints:
        if isinstance(c, Hookean):
            springs += 1
        elif isinstance(c, FixedLine | FixedPlane):
            d = np.asarray(c.dir, float)
            cosines = np.abs(cell @ d) / np.where(lengths > 0, lengths, 1.0)
            along = int((cosines > 1 - 1e-6).sum())  # axes the direction runs along
            across = int((cosines < 1e-6).sum())  # axes it is perpendicular to
            fits = along == 1 if isinstance(c, FixedLine) else across == 2
            if fits:
                kept.append(c)
            else:
                oblique += len(np.atleast_1d(c.index))
        else:
            kept.append(c)
    return kept, oblique, springs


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
            target.parent.mkdir(parents=True, exist_ok=True)  # a new output folder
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
