"""Read volumetric data (A04): VASP CHGCAR family, LOCPOT, ELFCAR, Gaussian cube, XSF.

Units after reading:

* VASP charge files (CHGCAR, CHG, PARCHG, AECCAR*) store rho*V; we divide by the cell
  volume, so densities are in e/Å³ and integrate to the electron count. Spin
  polarized files also carry the magnetization density rho_up - rho_down (μB/Å³).
* LOCPOT: electrostatic potential in eV (spin-polarised: one per spin).
* ELFCAR: ELF, dimensionless in [0, 1], per spin channel when spin polarized.
* Cube and XSF: values as stored (cube files are usually in atomic units, e/bohr³).
"""

from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path

import numpy as np

from lumacryst.core.data import Structure, VolumetricGrid

log = logging.getLogger(__name__)

#: File-name patterns for VASP volumetric outputs, checked case-insensitively.
_VASP_KINDS = (
    (re.compile(r"^(chgcar|chg|parchg|aeccar[012]?)", re.I), "charge"),
    (re.compile(r"(^|[._-])(chgcar|parchg|aeccar[012]?)([._-]|$)", re.I), "charge"),
    (re.compile(r"(^|[._-])locpot([._-]|$)", re.I), "potential"),
    (re.compile(r"(^|[._-])elfcar([._-]|$)", re.I), "elf"),
)

#: Format names accepted by :func:`read_volumetric` (``format=``).
FORMATS = ("vasp-charge", "vasp-potential", "vasp-elf", "cube", "xsf")


class VolumetricReadError(Exception):
    """Raised when a file cannot be read as volumetric data."""


def guess_volumetric_format(path: str | Path) -> str | None:
    """Volumetric format from the file name, or None if it does not look volumetric."""
    path = Path(path)
    name = path.name
    suffix = path.suffix.lower()  # an explicit suffix wins over a VASP-looking name
    if suffix in (".cube", ".cub"):
        return "cube"
    if suffix == ".xsf" and _xsf_has_grid(path):
        return "xsf"
    for pattern, kind in _VASP_KINDS:
        if pattern.search(name):
            return f"vasp-{kind}"
    return None


def _xsf_has_grid(path: Path) -> bool:
    try:
        with open(path, errors="replace") as fh:
            return any("BEGIN_BLOCK_DATAGRID_3D" in line for line in fh)
    except OSError:
        return False


def read_volumetric(path: str | Path, format: str | None = None):
    """Read a volumetric file. Returns ``(Structure, VolumetricGrid)``."""
    path = Path(path)
    if not path.is_file():
        raise VolumetricReadError(f"File not found: {path}")
    fmt = format or guess_volumetric_format(path)
    if fmt not in FORMATS:
        raise VolumetricReadError(f"{path.name} is not a recognised volumetric file")
    try:
        if fmt.startswith("vasp-"):
            return _read_vasp(path, fmt.removeprefix("vasp-"))
        if fmt == "cube":
            return _read_cube(path)
        return _read_xsf(path)
    except VolumetricReadError:
        raise
    except Exception as e:
        raise VolumetricReadError(f"Could not read {path.name}: {e}") from e


# --------------------------------------------------------------------------- VASP
def _read_vasp(path: Path, kind: str):
    from pymatgen.io.vasp.outputs import VolumetricData

    poscar, data, _aug = VolumetricData.parse_file(str(path))
    pmg = poscar.structure
    structure = Structure.from_pymatgen(pmg)
    cell = pmg.lattice.matrix
    volume = float(pmg.lattice.volume)
    channels: dict[str, np.ndarray] = {}
    units: dict[str, str] = {}

    def add(name: str, arr, unit: str, scale: float = 1.0) -> None:
        channels[name] = np.ascontiguousarray(np.asarray(arr, np.float64) * scale, np.float32)
        units[name] = unit

    if kind == "charge":
        add("density", data["total"], "e/Å³", 1 / volume)
        if "diff" in data:
            add("magnetization", data["diff"], "μB/Å³", 1 / volume)
        for axis in "xyz":
            if f"diff_{axis}" in data:
                add(f"magnetization {axis}", data[f"diff_{axis}"], "μB/Å³", 1 / volume)
    elif kind == "potential":
        # A spin-polarised LOCPOT holds the potential of each spin (not total and
        # difference, as charge files do).
        if "diff" in data:
            add("potential up", data["total"], "eV")
            add("potential down", data["diff"], "eV")
        else:
            add("potential", data["total"], "eV")
    elif kind == "elf":
        if "diff" in data:  # spin polarized: one ELF per spin
            add("ELF up", data["total"], "")
            add("ELF down", data["diff"], "")
        else:
            add("ELF", data["total"], "")
    else:  # pragma: no cover - guarded by FORMATS
        raise VolumetricReadError(f"unknown VASP volumetric kind {kind}")

    grid = VolumetricGrid(channels, cell, np.zeros(3), kind=kind, units=units, periodic=True)
    log.info("Read %s: %s grid %s, channels %s", path.name, kind, grid.shape, grid.names)
    return structure, grid


# --------------------------------------------------------------------------- cube
BOHR = 0.529177210903


def _read_cube(path: Path):
    from ase.io.cube import read_cube

    with open(path) as fh:
        d = read_cube(fh, read_data=True)
    data = np.asarray(d["data"], np.float32)
    atoms = d["atoms"]
    origin = np.asarray(d["origin"], float)  # Å (ASE converts the header)
    spacing = np.asarray(d["spacing"], float)  # (3, 3) voxel vectors in Å
    span = spacing * np.asarray(data.shape, float)[:, None]
    has_cell = atoms.cell.rank == 3
    periodic = bool(has_cell and np.allclose(span, atoms.cell.array, atol=1e-3))
    if not has_cell:
        atoms.cell = span
    kind = "charge" if "dens" in _cube_comment(path).lower() else "generic"
    if kind == "charge":
        # A cube holds densities in e/Bohr³; keep every format in e/Å³ so levels match.
        data = (data / BOHR**3).astype(np.float32)
    grid = VolumetricGrid(
        {"value": data},
        span if periodic else spacing * np.maximum(np.asarray(data.shape) - 1, 1)[:, None],
        origin,
        kind=kind,
        units={"value": "e/Å³" if kind == "charge" else "a.u."},
        periodic=periodic,
    )
    return Structure.from_ase(atoms), grid


def _cube_comment(path: Path) -> str:
    with open(path, errors="replace") as fh:
        return fh.readline() + fh.readline()


# --------------------------------------------------------------------------- XSF
def _read_xsf(path: Path):
    from ase.io.xsf import read_xsf

    with open(path) as fh:
        data, origin, span, atoms = read_xsf(fh, read_data=True)
    data = np.asarray(data, np.float32)
    span = np.asarray(span, float)
    origin = np.asarray(origin, float)
    # XSF "general grids" include both faces. When the grid spans the cell, the last
    # plane repeats the first: drop it and treat the grid as periodic.
    periodic = bool(atoms.cell.rank == 3 and np.allclose(span, atoms.cell.array, atol=1e-3))
    if periodic:
        data = np.ascontiguousarray(data[:-1, :-1, :-1])
    grid = VolumetricGrid(
        {"value": data}, span, origin, kind="generic", units={"value": ""}, periodic=periodic
    )
    return Structure.from_ase(atoms), grid


_EFERMI_OUTCAR = re.compile(r"E-fermi\s*:\s*([-\d.]+)")
_EFERMI_VASPRUN = re.compile(r'<i name="efermi">\s*([-\d.]+)')


def fermi_candidates(path: str | Path) -> list[Path]:
    """Existing files that may hold the Fermi level of a volumetric file's run: the
    OUTCAR next to it (same suffix first), then the vasprun.xml."""
    path = Path(path)
    suffix = ""
    for prefix in ("LOCPOT", "CHGCAR", "CHG", "ELFCAR", "PARCHG", "AECCAR0", "AECCAR2"):
        if path.name.upper().startswith(prefix):
            suffix = path.name[len(prefix) :].removesuffix(".gz")
            break
    names = [f"OUTCAR{suffix}", f"OUTCAR{suffix}.gz", "OUTCAR", "OUTCAR.gz",
             f"vasprun{suffix}.xml", "vasprun.xml", "vasprun.xml.gz"]  # fmt: skip
    return [path.parent / n for n in dict.fromkeys(names) if (path.parent / n).is_file()]


def fermi_level_near(path: str | Path) -> tuple[float, str] | None:
    """The Fermi level of the run a volumetric file belongs to: the last "E-fermi" of
    the OUTCAR next to it, else the vasprun.xml's efermi. Returns (eV, file name)."""
    for f in fermi_candidates(path):
        name = f.name
        try:
            text = _read_text(f)
        except OSError:
            continue
        found = (_EFERMI_VASPRUN if "vasprun" in name else _EFERMI_OUTCAR).findall(text)
        if found:
            return float(found[-1]), name
    return None


def _read_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as f:
            return f.read()
    return path.read_text(errors="replace")


def guess_write_format(path: str | Path) -> str:
    """Which grid format a file name asks for: ``"cube"``, ``"xsf"`` or ``"vasp"``."""
    name = Path(path).name
    suffix = Path(name).suffix.lower()
    if suffix in (".cube", ".cub"):
        return "cube"
    if suffix in (".xsf", ".bxsf"):
        return "xsf"
    return "vasp"


def write_volumetric(path: str | Path, structure: Structure, grid: VolumetricGrid,
                     channel: str | None = None, format: str | None = None) -> Path:  # fmt: skip
    """Write one channel. ``.cube``: Gaussian cube in atomic units (densities in
    e/Bohr³); ``.xsf``: XCrySDen 3D datagrid in the file's own units; anything else:
    VASP format (CHGCAR style: charge densities times the cell volume, as VASP stores
    them; potentials and other data as they are). Name VASP files so they are
    recognised again, e.g. ``CHGCAR_diff``."""
    path = Path(path)
    channel = channel or grid.names[0]
    data = np.asarray(grid[channel], np.float64)
    fmt = format or guess_write_format(path)
    if fmt == "cube":
        from ase.io.cube import write_cube

        # A cube is in atomic units; the reader takes the comment's "density" as the cue.
        charge = grid.kind == "charge"
        scale = BOHR**3 if charge else 1.0
        what = "density" if charge else grid.kind
        with open(path, "w") as fh:
            write_cube(fh, structure.to_ase(), data=data * scale, origin=grid.origin,
                       comment=f"LumaCryst {channel} ({what})")  # fmt: skip
        return path
    if fmt == "xsf":
        _write_xsf(path, structure, grid, channel, data)
        return path
    if not grid.periodic or not grid.matches_cell(structure.cell, tol=1e-3):
        raise ValueError("VASP format needs a periodic grid on the structure's cell")
    from pymatgen.io.vasp.outputs import VolumetricData

    pmg = structure.to_pymatgen()
    # VASP stores charge densities multiplied by the cell volume, and whether a file
    # holds one is decided by its name, so scale by what the file will be read as.
    charge = guess_volumetric_format(path) == "vasp-charge" or (
        grid.kind == "charge" and guess_volumetric_format(path) is None
    )
    scale = pmg.lattice.volume if charge else 1.0
    VolumetricData(pmg, {"total": data * scale}).write_file(str(path))
    return path


def _write_xsf(path: Path, structure: Structure, grid: VolumetricGrid, channel: str,
               data: np.ndarray) -> None:  # fmt: skip
    """XCrySDen 3D datagrid (clean-room, from the XSF format documentation). A general
    grid includes both faces, so a periodic grid gets its first plane repeated."""
    atoms = structure.to_ase()
    cell = np.asarray(grid.cell, float)
    if grid.periodic:
        data = np.pad(data, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    nx, ny, nz = data.shape
    flat = np.asarray(data, float).ravel(order="F")  # XSF runs over x fastest
    out = []
    if atoms.cell.rank == 3:
        lat = atoms.cell.array
        out.append("CRYSTAL\nPRIMVEC")
        out += [f" {v[0]:14.8f} {v[1]:14.8f} {v[2]:14.8f}" for v in lat]
        out.append("PRIMCOORD")
        out.append(f" {len(atoms)} 1")
    else:
        out.append("ATOMS")
    for n, pos in zip(atoms.get_atomic_numbers(), atoms.get_positions(), strict=True):
        out.append(f" {int(n):3d} {pos[0]:14.8f} {pos[1]:14.8f} {pos[2]:14.8f}")
    out.append(f"BEGIN_BLOCK_DATAGRID_3D\n {_xsf_name(channel, grid)}")
    out.append(" BEGIN_DATAGRID_3D_value")
    out.append(f" {nx} {ny} {nz}")
    out.append(f" {grid.origin[0]:14.8f} {grid.origin[1]:14.8f} {grid.origin[2]:14.8f}")
    out += [f" {v[0]:14.8f} {v[1]:14.8f} {v[2]:14.8f}" for v in cell]
    out += ["".join(f" {v:14.6e}" for v in flat[i : i + 6]) for i in range(0, flat.size, 6)]
    out.append(" END_DATAGRID_3D")
    out.append("END_BLOCK_DATAGRID_3D")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _xsf_name(channel: str, grid: VolumetricGrid) -> str:
    unit = grid.units.get(channel, "")
    name = f"lumacryst_{channel}".replace(" ", "_")
    return f"{name}_{unit.replace('/', '_per_')}" if unit else name


def convert(source: str | Path, destination: str | Path, *, channel: str | None = None,
            format: str | None = None, source_format: str | None = None) -> Path:  # fmt: skip
    """Read a grid file and write it in another format (F11): CHGCAR, cube and XSF in
    any direction. Returns the file written."""
    structure, grid = read_volumetric(source, source_format)
    if structure is None:
        raise VolumetricReadError(f"{Path(source).name} has no structure to write")
    return write_volumetric(destination, structure, grid, channel, format)
