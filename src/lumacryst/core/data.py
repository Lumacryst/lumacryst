"""Core data model: what flows through the pipeline.

Objects are treated as immutable: steps return new objects instead of
modifying their inputs, which keeps undo and caching simple.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ase import Atoms
    from pymatgen.core import Structure as PmgStructure


class Structure:
    """An atomic structure. Thin, read-only wrapper around :class:`ase.Atoms`."""

    __slots__ = ("_atoms",)

    def __init__(self, atoms: Atoms):
        self._atoms = atoms.copy()
        self._atoms.calc = None

    # --- construction / conversion -------------------------------------------------
    @classmethod
    def from_ase(cls, atoms: Atoms) -> Structure:
        return cls(atoms)

    @classmethod
    def from_pymatgen(cls, structure: PmgStructure) -> Structure:
        from pymatgen.io.ase import AseAtomsAdaptor

        return cls(AseAtomsAdaptor.get_atoms(structure))

    def to_ase(self) -> Atoms:
        """A copy as ``ase.Atoms`` (safe to modify)."""
        return self._atoms.copy()

    def to_pymatgen(self) -> PmgStructure:
        from pymatgen.io.ase import AseAtomsAdaptor

        if any(self.pbc):
            return AseAtomsAdaptor.get_structure(self._atoms)
        return AseAtomsAdaptor.get_molecule(self._atoms)

    # --- read-only views -------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._atoms)

    @property
    def positions(self) -> np.ndarray:
        p = self._atoms.positions.view()
        p.flags.writeable = False
        return p

    @property
    def numbers(self) -> np.ndarray:
        n = self._atoms.numbers.view()
        n.flags.writeable = False
        return n

    @property
    def symbols(self) -> list[str]:
        return self._atoms.get_chemical_symbols()

    @property
    def cell(self) -> np.ndarray:
        return np.array(self._atoms.cell.array)

    @property
    def pbc(self) -> tuple[bool, bool, bool]:
        return tuple(bool(x) for x in self._atoms.pbc)

    @property
    def has_cell(self) -> bool:
        return bool(self._atoms.cell.rank == 3)

    @property
    def formula(self) -> str:
        return self._atoms.get_chemical_formula(mode="hill", empirical=False)

    @property
    def fixed(self) -> np.ndarray:
        """Boolean mask of atoms held fixed (ASE FixAtoms constraints)."""
        from ase.constraints import FixAtoms

        mask = np.zeros(len(self._atoms), bool)
        for c in self._atoms.constraints:
            if isinstance(c, FixAtoms):
                mask[c.get_indices()] = True
        return mask

    def get_property(self, name: str) -> np.ndarray | None:
        """Per-atom auxiliary property (charges, forces, tags, ...) or None."""
        if name in self._atoms.arrays:
            return np.array(self._atoms.arrays[name])
        return None

    @property
    def property_names(self) -> list[str]:
        return sorted(k for k in self._atoms.arrays if k not in ("positions", "numbers"))

    def __repr__(self) -> str:
        return f"Structure({self.formula}, {len(self)} atoms, pbc={self.pbc})"


@dataclass(frozen=True)
class Bonds:
    """Bonds as index pairs ``(i, j)`` plus the periodic image of ``j`` they connect to.

    The bond vector is ``pos[j] + offsets @ cell - pos[i]``. Each bond is stored once.
    """

    pairs: np.ndarray  # (M, 2) int
    offsets: np.ndarray  # (M, 3) int

    def __len__(self) -> int:
        return len(self.pairs)

    @classmethod
    def empty(cls) -> Bonds:
        return cls(np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64))

    @property
    def periodic(self) -> np.ndarray:
        """Boolean mask of bonds that cross a periodic boundary."""
        return np.any(self.offsets != 0, axis=1)


@dataclass(frozen=True)
class DataCollection:
    """One frame of everything the scene knows about."""

    structure: Structure | None = None
    bonds: Bonds | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def replace(self, **changes: Any) -> DataCollection:
        return replace(self, **changes)
