"""Read magnetic moments from VASP output (L04).

Site moments come from the OUTCAR's "magnetization (x)" tables (parsed by pymatgen's
``Outcar``; for non-collinear runs the x, y and z tables). The cell's total moment is
the last "number of electron ... magnetization ..." line, and the starting moments are
MAGMOM from the INCAR next to the OUTCAR (VASP's default of 1 μB per atom when a
spin-polarised INCAR has none).
"""

from __future__ import annotations

import gzip
import logging
import re
import warnings
from pathlib import Path

import numpy as np

from lumacryst.core.magnetism import MagneticMoments

log = logging.getLogger(__name__)

_TOTAL = re.compile(r"number of electron\s+[-\d.]+\s+magnetization\s+([-\d.\s]+)")


class MagnetismReadError(Exception):
    pass


def is_outcar(path: str | Path) -> bool:
    name = Path(path).name.upper()
    return name.startswith("OUTCAR") or name.endswith(".OUTCAR") or name.endswith("OUTCAR.GZ")


def outcar_next_to(path: str | Path) -> Path | None:
    """The OUTCAR that belongs with a vasprun.xml (same suffix first: vasprun.relax2.xml
    -> OUTCAR.relax2), or None."""
    path = Path(path)
    folder = path.parent
    suffix = ""
    m = re.match(r"vasprun(\..+?)?\.xml(\.gz)?$", path.name)
    if m and m.group(1):
        suffix = m.group(1)
    for name in (f"OUTCAR{suffix}", f"OUTCAR{suffix}.gz", "OUTCAR", "OUTCAR.gz"):
        if (folder / name).is_file():
            return folder / name
    return None


def read_moments(path: str | Path, n_atoms: int | None = None) -> MagneticMoments:
    """Moments from an OUTCAR. Raises MagnetismReadError for runs without spin."""
    from pymatgen.io.vasp.outputs import Outcar

    path = Path(path)
    if not path.is_file():
        raise MagnetismReadError(f"File not found: {path}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = Outcar(str(path))
    except Exception as e:
        raise MagnetismReadError(f"Could not read {path.name}: {e}") from e
    table = out.magnetization or ()
    if not table:
        raise MagnetismReadError(f"{path.name} has no site moments (not spin polarised, or "
                                 "LORBIT unset)")  # fmt: skip
    if n_atoms is not None and len(table) != n_atoms:
        raise MagnetismReadError(f"{path.name} lists {len(table)} moments for {n_atoms} atoms")
    collinear = not _is_vector(table[0]["tot"])
    keys = [k for k in ("s", "p", "d", "f") if k in table[0]]

    def column(key):
        return np.array([_vector(row[key], collinear) for row in table])

    total = _total(path)
    notes = []
    if total is None:
        total = getattr(out, "total_mag", None)
    initial, note = initial_moments(path, len(table), collinear)
    if note:
        notes.append(note)
    energy = getattr(out, "final_energy", None)
    return MagneticMoments(
        moments=column("tot"),
        collinear=collinear,
        orbital={k: column(k) for k in keys},
        total=None if total is None else np.asarray(total, float),
        initial=initial,
        energy=None if energy is None else float(energy),
        source=str(path),
        notes=tuple(notes),
    )


def _is_vector(x) -> bool:
    return np.ndim(getattr(x, "moment", x)) == 1


def _vector(x, collinear: bool) -> np.ndarray:
    if collinear:
        return np.array([0.0, 0.0, float(x)])
    return np.asarray(getattr(x, "moment", x), float).reshape(3)


def _open_text(path: Path) -> str:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as f:
            return f.read()
    return path.read_text(errors="replace")


def _total(path: Path):
    """The last cell moment printed (a number, or x y z for non-collinear runs)."""
    found = _TOTAL.findall(_open_text(path))
    if not found:
        return None
    values = [float(x) for x in found[-1].split()]
    return values[0] if len(values) == 1 else values[:3]


def incar_candidates(outcar: Path) -> list[Path]:
    """Where the INCAR of an OUTCAR may be, most specific first (OUTCAR.relax2 ->
    INCAR.relax2, then INCAR)."""
    outcar = Path(outcar)
    suffix = outcar.name[len("OUTCAR") :] if outcar.name.upper().startswith("OUTCAR") else ""
    suffix = suffix.removesuffix(".gz")
    return list(dict.fromkeys([outcar.parent / f"INCAR{suffix}", outcar.parent / "INCAR"]))


def initial_moments(outcar: Path, n_atoms: int, collinear: bool):
    """MAGMOM of the INCAR next to the OUTCAR, as (N,) or (N, 3); with a note when it
    is VASP's default or missing. Returns (moments or None, note or None)."""
    from pymatgen.io.vasp.inputs import Incar

    incar_path = next((p for p in incar_candidates(outcar) if p.is_file()), None)
    if incar_path is None:
        return None, "No INCAR next to the OUTCAR: starting moments unknown."
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            incar = Incar.from_file(str(incar_path))
    except Exception as e:  # unreadable INCAR: moments are still useful
        return None, f"Could not read {incar_path.name} ({e}): starting moments unknown."
    magmom = incar.get("MAGMOM")
    width = 1 if collinear else 3
    if magmom is None:
        return np.ones(
            n_atoms
        ) if collinear else None, "MAGMOM not set: VASP starts from 1 μB per atom."
    flat = np.asarray(magmom, float).reshape(-1)
    if len(flat) != n_atoms * width:
        return None, (f"MAGMOM in {incar_path.name} has {len(flat)} values for {n_atoms} atoms: "
                      "starting moments ignored.")  # fmt: skip
    return (flat if collinear else flat.reshape(-1, 3)), None
