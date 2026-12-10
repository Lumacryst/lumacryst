"""Molecules from a library or from SMILES (B06).

The library is ASE's G2/G2-1 collection (``ase.build.molecule``) plus a few common
adsorbates and solvents built here, each with a plain-English name so the search box
finds "water" as well as "H2O". SMILES needs RDKit, which is an optional extra: when
it is missing the error says so instead of failing obscurely.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
from ase import Atoms

from lumacryst.builders.crystals import BuildError

#: Common names for molecules in ASE's collection, so a search finds either spelling.
NAMES: dict[str, str] = {
    "H2O": "water",
    "NH3": "ammonia",
    "CH4": "methane",
    "CO2": "carbon dioxide",
    "CO": "carbon monoxide",
    "O2": "oxygen",
    "N2": "nitrogen",
    "H2": "hydrogen",
    "CH3OH": "methanol",
    "C2H6": "ethane",
    "C2H4": "ethene (ethylene)",
    "C2H2": "acetylene",
    "C6H6": "benzene",
    "CH3CH2OH": "ethanol",
    "HCOOH": "formic acid",
    "CH3COOH": "acetic acid",
    "H2O2": "hydrogen peroxide",
    "SO2": "sulfur dioxide",
    "NO": "nitric oxide",
    "NO2": "nitrogen dioxide",
    "N2O": "nitrous oxide",
    "HCN": "hydrogen cyanide",
    "CH3CN": "acetonitrile",
    "C3H8": "propane",
    "CH2O": "formaldehyde",
    "CH3CHO": "acetaldehyde",
    "C6H5OH": "phenol",
    "CH3SH": "methanethiol",
    "H2S": "hydrogen sulfide",
    "PH3": "phosphine",
    "SiH4": "silane",
    "Cl2": "chlorine",
    "F2": "fluorine",
    "HCl": "hydrogen chloride",
    "HF": "hydrogen fluoride",
    "C60": "buckminsterfullerene",
}

#: Fragments that are not in ASE's collection but are wanted all the time.
EXTRA: dict[str, tuple[str, tuple[tuple[str, tuple[float, float, float]], ...]]] = {
    "OH": ("hydroxyl", (("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.97)))),
    "H": ("atomic hydrogen", (("H", (0.0, 0.0, 0.0)),)),
    "O": ("atomic oxygen", (("O", (0.0, 0.0, 0.0)),)),
    "N": ("atomic nitrogen", (("N", (0.0, 0.0, 0.0)),)),
    "C": ("atomic carbon", (("C", (0.0, 0.0, 0.0)),)),
    "CH": ("methylidyne", (("C", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.09)))),
    "CH2": (
        "methylene",
        (("C", (0.0, 0.0, 0.0)), ("H", (0.86, 0.0, 0.67)), ("H", (-0.86, 0.0, 0.67))),
    ),
    "NH": ("imidogen", (("N", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.04)))),
    "COOH": (
        "carboxyl",
        (
            ("C", (0.0, 0.0, 0.0)),
            ("O", (1.20, 0.0, 0.42)),
            ("O", (-1.01, 0.0, 0.79)),
            ("H", (-0.90, 0.0, 1.75)),
        ),
    ),
}


@dataclass(frozen=True)
class LibraryEntry:
    formula: str
    name: str
    n_atoms: int

    @property
    def label(self) -> str:
        return f"{self.formula} — {self.name}" if self.name else self.formula

    def matches(self, query: str) -> bool:
        q = query.strip().lower()
        return not q or q in self.formula.lower() or q in self.name.lower()


def _ase_collection() -> list[str]:
    from ase.collections import g2

    return sorted(g2.names)


def library() -> list[LibraryEntry]:
    """Everything that can be built by name, named molecules first."""
    out = [LibraryEntry(f, name, len(EXTRA[f][1])) for f, (name, _) in EXTRA.items()]
    for formula in _ase_collection():
        out.append(LibraryEntry(formula, NAMES.get(formula, ""), 0))
    seen: dict[str, LibraryEntry] = {}
    for entry in out:
        seen.setdefault(entry.formula, entry)
    named = [e for e in seen.values() if e.name]
    rest = [e for e in seen.values() if not e.name]
    return sorted(named, key=lambda e: e.name) + sorted(rest, key=lambda e: e.formula)


def search(query: str, limit: int = 0) -> list[LibraryEntry]:
    found = [e for e in library() if e.matches(query)]
    return found[:limit] if limit else found


def build_molecule(name: str = "", smiles: str = "", vacuum: float = 0.0,
                   center: bool = True) -> Atoms:  # fmt: skip
    """A molecule from the library (``name``) or from SMILES. ``vacuum`` puts it in a
    box with that much space around it; without it the molecule has no cell."""
    if smiles.strip():
        atoms = from_smiles(smiles.strip())
    elif name.strip():
        atoms = from_library(name.strip())
    else:
        raise BuildError("Give a molecule name or a SMILES string")
    if center:
        atoms.positions -= atoms.positions.mean(axis=0)
    if vacuum > 0:
        atoms.center(vacuum=float(vacuum))
        atoms.pbc = True  # a molecule in a box is what a periodic code expects
    return atoms


def from_library(name: str) -> Atoms:
    """Build by formula or by common name (B06)."""
    key = name.strip()
    if key in EXTRA:
        symbols = [s for s, _ in EXTRA[key][1]]
        positions = [p for _, p in EXTRA[key][1]]
        return Atoms(symbols=symbols, positions=np.asarray(positions, float))
    for formula, common in NAMES.items():
        if key.lower() in (formula.lower(), common.lower()):
            key = formula
            break
    from ase.build import molecule as ase_molecule

    try:
        return ase_molecule(key)
    except (KeyError, NotImplementedError, ValueError):
        raise BuildError(f"{name!r} is not in the molecule library") from None


def smiles_available() -> bool:
    from importlib.util import find_spec

    return find_spec("rdkit") is not None


def from_smiles(smiles: str) -> Atoms:
    """3D coordinates from SMILES, through RDKit (an optional extra)."""
    if not smiles_available():
        from lumacryst.core import addons

        raise BuildError("SMILES needs RDKit. " + addons.hint("rdkit"))
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise BuildError(f"{smiles!r} is not valid SMILES")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=0xF00D) != 0:
        raise BuildError(f"RDKit could not find 3D coordinates for {smiles!r}")
    with contextlib.suppress(Exception):  # a force field is a nicety, not a requirement
        AllChem.MMFFOptimizeMolecule(mol)
    conf = mol.GetConformer()
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    positions = np.array([list(conf.GetAtomPosition(k)) for k in range(mol.GetNumAtoms())])
    if not len(symbols):
        raise BuildError(f"{smiles!r} has no atoms")
    return Atoms(symbols=symbols, positions=positions)
