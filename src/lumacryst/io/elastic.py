"""Strain–stress pairs for elastic constants (K01), and the deformed inputs that make them.

Each run gives a cell and a stress. Stresses are converted to GPa, tensile positive:

* VASP (vasprun.xml via pymatgen, or OUTCAR via ASE) prints the stress in kB with the
  sign of a pressure (its average is the "external pressure"), so stress = −0.1 × value;
  this is the convention of pymatgen's elastic workflow (``vasp=True``);
* ASE-readable files with a stress (extxyz, traj) are already tensile positive, in eV/Å³.

The strain of each run is computed from its cell and the reference cell
(:func:`lumacryst.analysis.elastic.green_lagrange`), so the pairs do not depend on how
the runs were named. The reference is the undeformed run (its residual stress is
subtracted in the fit) or a structure file.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumacryst.analysis.elastic import VOIGT, StrainStress, deformations, green_lagrange
from lumacryst.core.data import Structure

EV_A3_TO_GPA = 160.21766208
MANIFEST = "deformations.json"


class ElasticReadError(Exception):
    pass


@dataclass(frozen=True)
class Run:
    cell: np.ndarray
    stress: np.ndarray  # 3×3 GPa, tensile positive
    n_atoms: int
    source: str
    structure: Structure | None = None
    energy: float | None = None  # eV per cell, for the energy route


def read_run(path: str | Path) -> list[Run]:
    path = Path(path)
    if path.is_dir():
        for name in ("vasprun.xml", "vasprun.xml.gz", "OUTCAR", "OUTCAR.gz"):
            if (path / name).is_file():
                return [_vasp(path / name, path.name)]
        raise ElasticReadError(f"{path.name}: no vasprun.xml or OUTCAR in the folder")
    if not path.is_file():
        raise ElasticReadError(f"File not found: {path}")
    low = path.name.lower()
    if low.startswith("vasprun") or low.startswith("outcar"):
        return [_vasp(path, f"{path.parent.name}/{path.name}")]
    return _frames(path)


def _vasp(path: Path, label: str) -> Run:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if path.name.lower().startswith("vasprun"):
                from pymatgen.io.vasp.outputs import Vasprun

                run = Vasprun(str(path), parse_dos=False, parse_eigen=False,
                              parse_potcar_file=False)  # fmt: skip
                raw = run.ionic_steps[-1].get("stress")
                if raw is None:
                    raise ElasticReadError(f"{label}: no stress (set ISIF ≥ 1)")
                stress = -0.1 * np.asarray(raw, float)
                s = Structure.from_pymatgen(run.final_structure)
                energy = float(run.final_energy)
            else:
                from ase.io import read

                atoms = read(path, index=-1, format="vasp-out")
                stress = atoms.get_stress(voigt=False) * EV_A3_TO_GPA
                s = Structure.from_ase(atoms)
                energy = float(atoms.get_potential_energy())
    except ElasticReadError:
        raise
    except Exception as e:
        raise ElasticReadError(f"{label}: could not read the stress ({e})") from e
    return Run(np.asarray(s.cell, float), np.asarray(stress, float), len(s), label, s, energy)


def _frames(path: Path) -> list[Run]:
    from ase.io import read

    try:
        frames = read(path, index=":")
    except Exception as e:
        raise ElasticReadError(f"{path.name}: {e}") from e
    out = []
    for k, atoms in enumerate(frames):
        try:
            stress = atoms.get_stress(voigt=False) * EV_A3_TO_GPA
        except Exception as e:
            raise ElasticReadError(f"{path.name}, frame {k}: no stress") from e
        try:
            energy = float(atoms.get_potential_energy())
        except Exception:
            energy = None
        out.append(Run(atoms.cell[:].copy(), stress, len(atoms), f"{path.name}[{k}]",
                       Structure.from_ase(atoms), energy))  # fmt: skip
    return out


def pairs_from_runs(runs: list[Run], reference_cell, tol: float = 1e-6):
    """(pairs, eq_stress): strain of every run relative to ``reference_cell``; runs
    with (almost) no strain are averaged into the equilibrium stress."""
    pairs, eq = [], []
    n_ref = None
    for r in runs:
        e = green_lagrange(reference_cell, r.cell)
        if np.abs(e).max() < tol:
            eq.append(r.stress)
            n_ref = r.n_atoms
            continue
        pairs.append(StrainStress(e, r.stress, r.source))
    if n_ref is not None and any(r.n_atoms != n_ref for r in runs):
        raise ElasticReadError("the runs have different numbers of atoms than the reference")
    return pairs, (np.mean(eq, axis=0) if eq else None)


def fit_energies(runs: list[Run], reference: Structure):
    """Cij from the energies of the runs (K01, energy–strain); see
    :func:`lumacryst.analysis.elastic.fit_energy`."""
    from lumacryst.analysis.elastic import fit_energy

    usable = [r for r in runs if r.energy is not None]
    if len(usable) < len(runs):
        raise ElasticReadError(f"{len(runs) - len(usable)} run(s) have no energy")
    if any(r.n_atoms != len(reference) for r in usable):
        raise ElasticReadError("the runs have different numbers of atoms than the reference")
    strains = [green_lagrange(reference.cell, r.cell) for r in usable]
    volume = abs(float(np.linalg.det(np.asarray(reference.cell, float))))
    try:
        return fit_energy(strains, [r.energy for r in usable], volume, reference)
    except ValueError as e:
        raise ElasticReadError(str(e)) from e


def deformed_structures(structure: Structure, norm_strains=(-0.01, -0.005, 0.005, 0.01),
                        shear_strains=(-0.01, -0.005, 0.005, 0.01),
                        route: str = "stress"):  # fmt: skip
    """(name, strain 3×3, deformed structure) for every independent deformation. Only
    for bulk crystals: a slab's or molecule's vacuum would be strained too."""
    from lumacryst.analysis.dimensionality import classify

    kind = classify(structure)[0]
    if kind != "bulk":
        raise ValueError(f"elastic constants here are for bulk crystals; this structure looks "
                         f"like a {kind}")  # fmt: skip
    if route == "energy":
        from lumacryst.analysis.elastic import deformation_from_strain, energy_deformations

        out = []
        for name, strain in energy_deformations(tuple(norm_strains)):
            atoms = structure.to_ase()
            atoms.set_cell(atoms.cell[:] @ deformation_from_strain(strain).T, scale_atoms=True)
            s = Structure.from_ase(atoms)
            out.append((name, green_lagrange(structure.cell, s.cell), s))
        return out
    if route != "stress":
        raise ValueError(f"route {route!r} is not known: stress or energy")
    out = []
    values = [*[(k, e) for k in range(3) for e in norm_strains],
              *[(k, e) for k in range(3, 6) for e in shear_strains]]  # fmt: skip
    for (k, e), f in zip(values, deformations(norm_strains, shear_strains), strict=True):
        atoms = structure.to_ase()
        atoms.set_cell(atoms.cell[:] @ f.T, scale_atoms=True)
        s = Structure.from_ase(atoms)
        out.append((f"{VOIGT[k]}_{e:+.4f}", green_lagrange(structure.cell, s.cell), s))
    return out


def write_deformed_inputs(structure: Structure, folder, settings, library=None,
                          norm_strains=(-0.01, -0.005, 0.005, 0.01),
                          shear_strains=(-0.01, -0.005, 0.005, 0.01),
                          route: str = "stress") -> list[Path]:  # fmt: skip
    """VASP inputs: ``reference/`` (the undeformed cell, for its residual stress) and one
    folder per deformation, plus ``deformations.json`` listing the strains."""
    from lumacryst.core.cancel import tracked
    from lumacryst.io.vasp_inputs import prepare, write_inputs

    folder = Path(folder)
    items = deformed_structures(structure, norm_strains, shear_strains, route)
    written, manifest, potcars = [], {}, {}
    for name, strain, s in tracked([("reference", None, structure), *items], lambda item: item[0]):
        written.extend(write_inputs(prepare(s, settings, library), folder / name, library,
                                    settings.potcar_set, potcar_cache=potcars))  # fmt: skip
        manifest[name] = None if strain is None else np.round(strain, 10).tolist()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).write_text(json.dumps({"strains": manifest, "note": "Green-Lagrange "
                                   "strains relative to reference/; LumaCryst infers them from "
                                   "the cells, this file is for reference"}, indent=1),
                                   encoding="utf-8")  # fmt: skip
    return written


def run_folders(folder: str | Path) -> list[Path]:
    """The run folders under a folder written by :func:`write_deformed_inputs` (or any
    folder whose subfolders hold runs)."""
    folder = Path(folder)
    names = ("vasprun.xml", "vasprun.xml.gz", "OUTCAR", "OUTCAR.gz")
    return sorted(p for p in folder.iterdir()
                  if p.is_dir() and any((p / n).is_file() for n in names))  # fmt: skip


def collect(paths, reference: Structure | None = None):
    """Runs from ``paths`` (run folders, files, or folders of run folders) and the
    reference: ``reference`` if given, else the run in a folder named "reference".
    Returns (pairs, eq_stress, reference structure, runs)."""
    runs: list[Run] = []
    for p in paths:
        p = Path(p)
        if p.is_dir() and not any((p / n).is_file() for n in ("vasprun.xml", "vasprun.xml.gz",
                                                               "OUTCAR", "OUTCAR.gz")):  # fmt: skip
            subs = run_folders(p)
            if not subs:
                raise ElasticReadError(f"{p.name}: no runs in the folder or its subfolders")
            for s in subs:
                runs.extend(read_run(s))
        else:
            runs.extend(read_run(p))
    if reference is None:
        named = [r for r in runs if r.source.split("/")[0] == "reference"]
        if not named:
            raise ElasticReadError("no reference: give the undeformed structure, or include "
                                   "its run in a folder named 'reference'")  # fmt: skip
        reference = named[0].structure
    pairs, eq = pairs_from_runs(runs, reference.cell)
    return pairs, eq, reference, runs
