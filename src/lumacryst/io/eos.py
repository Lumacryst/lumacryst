"""E(V) points for equation-of-state fits (K04), and strained inputs to make them.

Points come from:

* VASP runs: a vasprun.xml (energy(sigma→0) of the last ionic step, via pymatgen) or,
  when there is none, an OUTCAR (the same energy, via ASE); a folder means the run in
  it;
* any multi-frame file with energies that ASE reads (extxyz, traj, ...), one point per
  frame;
* a table: two or three columns, volume (Å³), energy (eV) and optionally the number of
  atoms, separated by commas, tabs or spaces; lines starting with # are skipped.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from lumacryst.analysis.eos import EosPoint, strained_volumes
from lumacryst.core.data import Structure


class EosReadError(Exception):
    pass


def read_points(paths) -> list[EosPoint]:
    out: list[EosPoint] = []
    for path in paths:
        out.extend(read_path(path))
    return out


def read_path(path: str | Path) -> list[EosPoint]:
    path = Path(path)
    if path.is_dir():
        run = _run_file(path)
        if run is None:
            raise EosReadError(f"{path.name}: no vasprun.xml or OUTCAR in the folder")
        return [_vasp_point(run, label=path.name)]
    if not path.is_file():
        raise EosReadError(f"File not found: {path}")
    name = path.name.lower()
    if name.startswith("vasprun") or name.startswith("outcar"):
        return [_vasp_point(path, label=f"{path.parent.name}/{path.name}")]
    if path.suffix.lower() in (".csv", ".txt", ".dat", ".tsv"):
        return read_table(path)
    return _frames(path)


def _run_file(folder: Path) -> Path | None:
    for name in ("vasprun.xml", "vasprun.xml.gz", "OUTCAR", "OUTCAR.gz"):
        if (folder / name).is_file():
            return folder / name
    return None


def _vasp_point(path: Path, label: str) -> EosPoint:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if path.name.lower().startswith("vasprun"):
                from pymatgen.io.vasp.outputs import Vasprun

                run = Vasprun(str(path), parse_dos=False, parse_eigen=False,
                              parse_potcar_file=False)  # fmt: skip
                s = run.final_structure
                energy = float(run.final_energy)
                volume, n, formula = float(s.volume), len(s), s.composition.reduced_formula
            else:
                from ase.io import read

                atoms = read(path, index=-1, format="vasp-out")
                energy = float(atoms.get_potential_energy())
                volume, n = float(atoms.get_volume()), len(atoms)
                formula = Structure.from_ase(atoms).to_pymatgen().composition.reduced_formula
    except Exception as e:
        raise EosReadError(f"{label}: could not read the energy ({e})") from e
    if not np.isfinite(energy):
        raise EosReadError(f"{label}: no total energy (unfinished or non-SCF run)")
    return EosPoint(volume, energy, n, label, formula)


def _frames(path: Path) -> list[EosPoint]:
    from ase.io import read

    try:
        frames = read(path, index=":")
    except Exception as e:
        raise EosReadError(f"{path.name}: {e}") from e
    out = []
    for k, atoms in enumerate(frames):
        try:
            energy = float(atoms.get_potential_energy())
        except Exception as e:
            raise EosReadError(f"{path.name}, frame {k}: no energy") from e
        formula = Structure.from_ase(atoms).to_pymatgen().composition.reduced_formula
        out.append(EosPoint(float(atoms.get_volume()), energy, len(atoms),
                            f"{path.name}[{k}]", formula))  # fmt: skip
    return out


def read_table(path: str | Path) -> list[EosPoint]:
    path = Path(path)
    out = []
    for k, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cells = [c for c in re.split(r"[,\t; ]+", line) if c]
        try:
            values = [float(c) for c in cells]
        except ValueError:
            if not out:  # a header line
                continue
            raise EosReadError(f"{path.name}, line {k}: not numbers: {line!r}") from None
        if len(values) < 2:
            raise EosReadError(f"{path.name}, line {k}: need volume and energy")
        n = int(values[2]) if len(values) > 2 else 1
        out.append(EosPoint(values[0], values[1], n, f"{path.name}:{k}"))
    if not out:
        raise EosReadError(f"{path.name}: no data rows")
    return out


def strained_structures(structure: Structure, points: int = 7,
                        span: float = 0.06) -> list[tuple[float, Structure]]:  # fmt: skip
    """The structure with its cell scaled isotropically to each volume factor (atoms in
    the same fractional positions). Only for bulk crystals: scaling a slab or a
    molecule's box would stretch the vacuum too."""
    from lumacryst.analysis.dimensionality import classify

    kind = classify(structure)[0]
    if kind != "bulk":
        raise ValueError(f"equations of state are for bulk crystals; this structure looks like "
                         f"a {kind}")  # fmt: skip
    out = []
    for f in strained_volumes(points, span):
        atoms = structure.to_ase()
        atoms.set_cell(atoms.cell[:] * f ** (1 / 3), scale_atoms=True)
        out.append((float(f), Structure.from_ase(atoms)))
    return out


def write_strained_inputs(structure: Structure, folder: str | Path, settings, library=None,
                          points: int = 7, span: float = 0.06) -> list[Path]:  # fmt: skip
    """VASP inputs for every strained cell, in folders V_0.940, V_0.960, ..."""
    from lumacryst.core.cancel import tracked
    from lumacryst.io.vasp_inputs import prepare, write_inputs

    folder = Path(folder)
    written, potcars = [], {}
    cells = strained_structures(structure, points, span)
    for f, s in tracked(cells, lambda cell: f"V_{cell[0]:.3f}"):
        files = prepare(s, settings, library)
        written.extend(
            write_inputs(
                files, folder / f"V_{f:.3f}", library, settings.potcar_set, potcar_cache=potcars
            )
        )
    return written
