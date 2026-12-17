"""Read structure files into a :class:`DataCollection` (A01)."""

from __future__ import annotations

import logging
import warnings
from functools import lru_cache
from pathlib import Path

from lumacryst.analysis.bonding import bond_limit, detect_bonds, too_many_for_bonds
from lumacryst.core.cancel import Cancelled
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.electronic import ElectronicReadError, is_vasprun, read_vasprun
from lumacryst.io.magnetism import MagnetismReadError, is_outcar, outcar_next_to, read_moments
from lumacryst.io.trajectory import trajectory_format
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
    ".lammpstrj": "lammps-dump-text",
    ".dump": "lammps-dump-text",
}
VASP_NAMES = ("POSCAR", "CONTCAR")

#: Readers added by plugins (O04): suffix -> (read(path), format name). Consulted
#: before our own table and ASE's, so a plugin can support a format we do not know —
#: but not replace one we do, since :meth:`lumacryst.api.Extensions.add_reader`
#: refuses a suffix that is already taken.
PLUGIN_READERS: dict[str, tuple] = {}

#: The patterns this app knows by name rather than by extension, and the ones its
#: own readers handle (volumes, trajectories, VASP output).
OWN_PATTERNS = (
    "*.lumacryst *.xyz.gz *.extxyz.gz *.xyz.bz2 *.extxyz.bz2 *.xyz.xz *.extxyz.xz "
    "CHGCAR* CHG PARCHG* AECCAR* XDATCAR* *.lammpstrj *.dump dump.* LOCPOT* ELFCAR* "
    "vasprun*.xml vasprun*.xml.gz OUTCAR*"
)


@lru_cache(maxsize=1)
def file_filter() -> str:
    """Filters for the Open dialog: everything LumaCryst reads (A01).

    The list comes from the installed ASE, so a format ASE gains is offered here
    without anyone editing a list.
    """
    from lumacryst.io import formats

    ours = (
        "LumaCryst project (*.lumacryst);;"
        "Trajectories (*.xyz *.extxyz *.xyz.gz *.extxyz.gz *.xyz.bz2 *.extxyz.bz2 "
        "*.xyz.xz *.extxyz.xz XDATCAR* *.lammpstrj *.lammpstrj.gz *.dump dump.* *.traj);;"
        "VASP output (vasprun*.xml vasprun*.xml.gz OUTCAR*);;"
        "Volumetric data (CHGCAR* CHG PARCHG* AECCAR* LOCPOT* ELFCAR* *.cube *.xsf);;"
    )
    whole = formats.open_filter(OWN_PATTERNS)
    everything, rest = whole.split(";;", 1)
    return f"{everything};;{ours}{rest}"


def __getattr__(name: str):
    """``FILE_FILTER``, for the dialogs that use it: built when first asked for, not
    when this module is imported. Building it loads ASE's table of formats, a third
    of a second of every start for a list only the Open dialog shows (R43)."""
    if name == "FILE_FILTER":
        return file_filter()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class ReadError(Exception):
    """Raised when a file cannot be read as a structure."""


def guess_format(path: Path) -> str | None:
    """Which format a file is, by its name or its extension (A01).

    Our own names win — VASP's POSCAR and the handful of suffixes where several
    codes disagree — and everything else comes from ASE's own table.
    """
    from lumacryst.io import formats
    from lumacryst.io.trajectory import COMPRESSION

    name = path.name
    if any(name.upper().startswith(v) for v in VASP_NAMES):
        return "vasp"
    for stem, known in formats.BY_NAME.items():  # a file named for its code
        if name.lower() == stem.lower():
            return known
    if path.suffix.lower() in COMPRESSION:  # the format is under the compression
        path = Path(path.stem)
    suffix = path.suffix.lower()
    if suffix in KNOWN_FORMATS:
        return KNOWN_FORMATS[suffix]
    return formats.format_for(path)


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


def bond_note(structure) -> str:
    """A note for the metadata when a structure is too large for automatic bonds."""
    if not too_many_for_bonds(structure):
        return ""
    return (f"{len(structure)} atoms: bonds were not worked out automatically (the limit "
            f"is {bond_limit()}). Build \u2192 Bond Rules can find them anyway, which "
            "takes a few seconds per 100,000 atoms.")  # fmt: skip


#: Above this size a file must be readable frame by frame; reading it whole would
#: exhaust memory (A05, item 6).
HUGE_FILE = 256 << 20


def _read_trajectory(path: Path, fmt: str, index: int, bonds: bool,
                     progress=None, background: bool = False) -> DataCollection | None:  # fmt: skip
    """Multi-frame files (A05): the frame ``index`` with the whole trajectory attached;
    None for a single frame (read as a plain structure)."""
    from lumacryst.io.trajectory import (
        TrajectoryError,
        TrajectoryReader,
        TrajectoryTooLarge,
    )

    def report(done: int, total: int) -> None:
        if progress is not None:
            progress(done, total, "Indexing frames")

    try:
        # With ``background``, the scan runs behind us: the two frames needed to
        # answer "is this a trajectory at all?" cost the first blocks of the file,
        # not all of it, and the rest arrives while the structure is on screen. The
        # frame count is then only what is known so far, so the caller has to follow
        # the reader as it grows -- which is why this is not the default.
        reader = TrajectoryReader(path, fmt, progress=report, background=background)
        if background:
            reader.wait_for_frames(2)
    except Cancelled:
        raise  # the user asked to stop: not a problem with the file
    except TrajectoryTooLarge as e:
        raise ReadError(str(e)) from e  # reading it whole would need the same room
    except Exception as e:  # not indexable: the plain reader tries, and reports errors
        log.warning("%s: read as a single structure (%s)", path.name, e)
        if path.stat().st_size > HUGE_FILE:
            tried = f"the {fmt} format" if fmt else "a format it recognises"
            raise ReadError(
                f"{path.name} is {path.stat().st_size / 1e9:.1f} GB and holds no frames "
                f"of {tried} ({e}), and a file this large cannot be read in one piece "
                "instead. The format is worked out from the first lines of the file, so "
                "if those are a kind LumaCryst does not know yet, please report it with "
                "the first few lines attached."
            ) from e
        return None
    if len(reader) < 2 and not reader.indexing:
        # One frame: an ordinary structure. The index pass has just read the whole
        # file, so it is parsed from those bytes rather than read again -- on a mount
        # a few MB/s wide, reading it twice more was most of the time to open it.
        try:
            atoms = reader[index] if reader.in_memory(0) else None
        except Exception as e:  # anything odd: the plain reader has the last word
            log.debug("%s: single frame not taken from the index pass (%s)", path.name, e)
            atoms = None
        finally:
            reader.close()
        if atoms is None or len(atoms) == 0:
            return None
        structure = Structure.from_ase(atoms)
        log.info("Read %s: %s (format %s, one read)", path.name, structure.formula, fmt)
        note = bond_note(structure) if bonds else ""
        return DataCollection(
            structure=structure,
            bonds=detect_bonds(structure) if bonds else None,
            source=str(path),
            metadata={"format": fmt, **({"warning": note} if note else {})},
        )
    try:
        atoms = reader[index]
    except (IndexError, TrajectoryError) as e:
        raise ReadError(f"{path.name}: {e}") from e
    structure = Structure.from_ase(atoms)
    n = len(reader)
    if index < 0:
        index += n
    return DataCollection(
        structure=structure,
        bonds=detect_bonds(structure) if bonds else None,
        source=str(path),
        metadata={
            "format": fmt,
            "n_frames": n,
            "frame": int(index),
            "timestep_fs": reader.timestep_fs,
            **({"warning": note} if (note := bond_note(structure)) else {}),
        },
        trajectory=reader,
    )


def _read_with_plugin(path: Path, read, format: str, bonds: bool = True) -> DataCollection:
    """Read a file with a plugin's reader (O04), whatever shape it hands back.

    A plugin may return a whole DataCollection (a reader that also brings a grid or
    bands), our Structure, or plain ase.Atoms; all three are accepted so the simplest
    possible reader is a one-liner. Anything it raises becomes a ReadError, so a
    plugin cannot crash the open dialog.
    """
    from lumacryst.core.data import DataCollection as Collection

    try:
        result = read(path)
    except Exception as error:
        raise ReadError(f"Could not read {path.name}: {error}") from error
    if isinstance(result, Collection):
        data = result
    else:
        atoms = result.to_ase() if hasattr(result, "to_ase") else result
        if atoms is None or not hasattr(atoms, "get_positions"):
            raise ReadError(f"the reader for {path.suffix} returned {type(result).__name__}")
        data = Collection(structure=Structure.from_ase(atoms))
    if data.structure is None or not len(data.structure):
        raise ReadError(f"{path.name} contains no atoms")
    metadata = {"format": format, **dict(data.metadata or {})}
    if bonds and data.bonds is None and not too_many_for_bonds(data.structure):
        data = data.replace(bonds=detect_bonds(data.structure))
    return data.replace(metadata=metadata)


def _second_guess(
    path: Path, index, fmt: str | None, first: Exception
) -> tuple[object, str | None]:
    """Try the other formats that share this extension before giving up (A01).

    Several codes use the same suffix — ``.in`` is Quantum ESPRESSO's and FHI-aims',
    ``.out`` belongs to half a dozen — so a file that does not parse as the first
    guess is offered to the others rather than refused.
    """
    from ase.io import read

    from lumacryst.io import formats

    tried = {fmt}
    if fmt == "lammps-data":  # the two atom styles we see in the wild
        try:
            return read(path, index=index, format=fmt, atom_style="full"), fmt
        except Exception:
            pass
    suffix = path.suffix.lower()
    others = [n for n, f in formats.readable().items()
              if n not in tried and suffix in f.extensions]  # fmt: skip
    for other in others:
        try:
            found = read(path, index=index, format=other)
        except Exception:
            continue
        if found is not None and (not hasattr(found, "__len__") or len(found)):
            log.info("%s is not %s after all; read it as %s", path.name, fmt, other)
            return found, other
    raise ReadError(f"Could not read {path.name}: {first}") from first


def read_structure(
    path: str | Path,
    format: str | None = None,
    index: int = 0,
    bonds: bool = True,
    progress=None,
    background: bool = False,
) -> DataCollection:
    """Read one frame of a structure file.

    Parameters
    ----------
    format : ASE format name; guessed from the file name when omitted.
    index : frame to read from multi-frame files.
    background : return as soon as the frame asked for can be read, and go on
        finding the rest on a thread. ``metadata["n_frames"]`` is then the count
        *so far*; follow ``data.trajectory.frames_known`` and ``.indexing`` for the
        rest. Off by default, so every other caller still gets a final count.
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
    traj_fmt = (
        trajectory_format(path)
        if format is None
        else (format if format in ("extxyz", "vasp-xdatcar", "lammps-dump-text", "traj") else None)
    )
    if traj_fmt is not None:
        data = _read_trajectory(path, traj_fmt, index, bonds, progress, background)
        if data is not None:
            return data
    plugin = PLUGIN_READERS.get(path.suffix.lower()) if not format else None
    if plugin is not None:
        return _read_with_plugin(path, *plugin, bonds=bonds)
    fmt = format or guess_format(path)
    kwargs = {}
    if fmt == "lammps-data":
        kwargs["atom_style"] = "atomic"
    try:
        atoms = read(path, index=index, format=fmt, **kwargs)
    except Exception as first:
        atoms, fmt = _second_guess(path, index, fmt, first)
    if isinstance(atoms, list):  # defensive: some readers return lists
        atoms = atoms[0]
    if fmt == "lammps-dump-text":  # types only: the elements chosen for this file
        from lumacryst.io.trajectory import apply_species, remembered_species

        atoms = apply_species(atoms, remembered_species(path))
    if len(atoms) == 0:
        raise ReadError(f"{path.name} contains no atoms")

    metadata = {"format": fmt or "auto"}
    if fmt == "cif":  # partial occupancy and mixed sites (A02)
        from lumacryst.io import occupancy as occ

        atoms, sites = occ.attach(atoms, path)
        if sites:
            metadata["occupancy"] = occ.to_metadata(sites)
            metadata["warning"] = (
                f"{occ.summary(sites)}: the view shows the mixture, but each site holds "
                "its majority element. Build → Resolve Disorder makes an ordered copy."
            )
            log.info("%s: %s", path.name, occ.summary(sites))
        # displacement parameters, which ASE's CIF reader drops (E08)
        try:
            from lumacryst.analysis.adp import AdpError, read_cif

            adps = read_cif(path)
            metadata["adps"] = {
                "tensors": adps.tensors.tolist(),
                "anisotropic": adps.anisotropic.tolist(),
                "labels": list(adps.labels),
            }
        except AdpError:
            pass  # most CIFs are not refined structures; this is not a problem
        except Exception as e:
            log.debug("%s: displacement parameters not read (%s)", path.name, e)
    if fmt == "lammps-data" and not atoms.has("masses"):
        # Without a Masses section, LAMMPS types cannot be mapped to elements.
        metadata["warning"] = "No Masses section: atom types shown as elements 1, 2, 3, ..."
        log.warning("%s: %s", path.name, metadata["warning"])

    structure = Structure.from_ase(atoms)
    log.info("Read %s: %s (format %s)", path.name, structure.formula, fmt or "auto")
    note = bond_note(structure) if bonds else ""
    if note:
        metadata["warning"] = note
        log.info("%s: %s", path.name, note)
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
        metadata={"format": fmt, **({"warning": note} if (note := bond_note(structure)) else {})},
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


def is_wavecar(path) -> bool:
    """A VASP WAVECAR by its name (WAVECAR, WAVECAR.run2, run2.WAVECAR …). It holds
    plane-wave coefficients and no atoms, so it is not a structure file."""
    return "WAVECAR" in Path(path).name.upper()


def structure_beside(path) -> Path | None:
    """The structure file of the same run as a WAVECAR: CONTCAR, POSCAR, vasprun.xml or
    OUTCAR in its folder, the one decorated like it first (WAVECAR.run2 → CONTCAR.run2)."""
    path = Path(path)
    name = path.name
    at = name.upper().find("WAVECAR")
    before, after = (name[:at], name[at + 7 :]) if at >= 0 else ("", "")
    for stem in ("CONTCAR", "POSCAR", "vasprun.xml", "OUTCAR"):
        for candidate in (f"{before}{stem}{after}", stem):
            for ending in ("", ".gz"):
                found = path.parent / f"{candidate}{ending}"
                if found.is_file() and found.stat().st_size > 0:
                    return found
    return None
