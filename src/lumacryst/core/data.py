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
        self._keep_results(atoms)
        self._atoms.calc = None

    def _keep_results(self, atoms: Atoms) -> None:
        """Keep what a calculation attached to the atoms.

        A relaxation step read from an extended-XYZ or an OUTCAR carries its forces on
        a calculator, which this wrapper does not hold. Per-atom results become
        ordinary per-atom properties (so forces can be drawn, coloured by and written
        out) and the rest go to ``info``, where the energy of a frame belongs.
        """
        results = getattr(getattr(atoms, "calc", None), "results", None) or {}
        for name, value in results.items():
            array = np.asarray(value)
            if array.ndim >= 1 and array.shape[0] == len(atoms):
                if name not in self._atoms.arrays:
                    self._atoms.set_array(name, array)
            elif name not in self._atoms.info:
                self._atoms.info[name] = value

    # --- construction / conversion -------------------------------------------------
    @classmethod
    def from_ase(cls, atoms: Atoms) -> Structure:
        return cls(atoms)

    @classmethod
    def from_pymatgen(cls, structure: PmgStructure) -> Structure:
        from pymatgen.io.ase import AseAtomsAdaptor

        magmoms = structure.site_properties.get("magmom")
        if magmoms is not None and any(hasattr(m, "global_moment") for m in magmoms):
            # Magmom (non-collinear, see to_pymatgen): back to x y z, which the
            # adaptor would otherwise reduce to one number per atom
            vectors = [np.asarray(m.global_moment, float) if hasattr(m, "global_moment")
                       else np.array([0.0, 0.0, float(m)]) for m in magmoms]  # fmt: skip
            structure = structure.copy()
            structure.add_site_property("magmom", vectors)
        return cls(AseAtomsAdaptor.get_atoms(structure))

    def to_ase(self) -> Atoms:
        """A copy as ``ase.Atoms`` (safe to modify)."""
        return self._atoms.copy()

    def to_pymatgen(self) -> PmgStructure:
        from pymatgen.io.ase import AseAtomsAdaptor

        if any(self.pbc):
            out = AseAtomsAdaptor.get_structure(self._atoms)
        else:
            out = AseAtomsAdaptor.get_molecule(self._atoms)
        magmoms = out.site_properties.get("magmom")
        if magmoms is not None and np.ndim(magmoms) == 2:
            # non-collinear moments (a spin spiral, L05) arrive as arrays, which
            # pymatgen's symmetry finder cannot hash; its own Magmom type it can
            from pymatgen.electronic_structure.core import Magmom

            out.add_site_property("magmom", [Magmom(m) for m in np.asarray(magmoms, float)])
        return out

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
    #: What each bond is: 0 covalent, 1 hydrogen bond (E04). None = all covalent.
    kinds: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.pairs)

    @classmethod
    def empty(cls) -> Bonds:
        return cls(np.zeros((0, 2), dtype=np.int64), np.zeros((0, 3), dtype=np.int64),
                   np.zeros(0, dtype=np.int8))  # fmt: skip

    @property
    def kind(self) -> np.ndarray:
        """Kind of every bond, zeros when none were recorded."""
        if self.kinds is None:
            return np.zeros(len(self.pairs), dtype=np.int8)
        return np.asarray(self.kinds, dtype=np.int8)

    @property
    def periodic(self) -> np.ndarray:
        """Boolean mask of bonds that cross a periodic boundary."""
        return np.any(self.offsets != 0, axis=1)


@dataclass(frozen=True, eq=False)
class VolumetricGrid:
    """Scalar fields sampled on a regular grid (charge density, potential, ELF, ...).

    ``cell`` rows span the whole grid and ``origin`` is the position of point
    ``(0, 0, 0)``. On a *periodic* grid (VASP, most cube files from periodic codes)
    point ``(i, j, k)`` sits at fractional coordinate ``(i/nx, j/ny, k/nz)`` and the
    field repeats with the cell. On a non-periodic grid it sits at ``i/(nx-1)``, so the
    grid includes both faces of the box.

    Channels share one grid; ``units`` names the unit of each channel.
    """

    channels: dict[str, np.ndarray]
    cell: np.ndarray
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    kind: str = "generic"  # "charge", "potential", "elf", "generic"
    units: dict[str, str] = field(default_factory=dict)
    periodic: bool = True

    def __post_init__(self):
        if not self.channels:
            raise ValueError("a volumetric grid needs at least one channel")
        shapes = {np.shape(v) for v in self.channels.values()}
        if len(shapes) != 1 or len(next(iter(shapes))) != 3:
            raise ValueError(f"channels must be 3D arrays of one shape, got {shapes}")
        object.__setattr__(self, "cell", np.asarray(self.cell, float).reshape(3, 3))
        object.__setattr__(self, "origin", np.asarray(self.origin, float).reshape(3))
        for v in self.channels.values():
            if isinstance(v, np.ndarray):
                v.flags.writeable = False

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(np.shape(next(iter(self.channels.values()))))

    @property
    def names(self) -> list[str]:
        return list(self.channels)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.channels[name]

    @property
    def step_matrix(self) -> np.ndarray:
        """Rows are the vectors between neighbouring grid points along a, b and c."""
        n = np.asarray(self.shape, float)
        div = n if self.periodic else np.maximum(n - 1, 1)
        return self.cell / div[:, None]

    @property
    def voxel_volume(self) -> float:
        return float(abs(np.linalg.det(self.step_matrix)))

    def to_cartesian(self, index_coords: np.ndarray) -> np.ndarray:
        """Cartesian positions (Å) of fractional grid-index coordinates, shape (..., 3)."""
        return self.origin + np.asarray(index_coords, float) @ self.step_matrix

    def integrate(self, name: str) -> float:
        """Integral of a channel over the grid (e.g. electrons for a density in e/Å³)."""
        if not self.periodic:
            raise ValueError("integration needs a periodic grid")
        return float(np.sum(self.channels[name], dtype=np.float64) * self.voxel_volume)

    def tile(self, repeat: tuple[int, int, int]) -> VolumetricGrid:
        """The grid repeated along a, b and c (for supercells of periodic data)."""
        if not self.periodic:
            raise ValueError("only periodic grids can be tiled")
        r = tuple(int(x) for x in repeat)
        return VolumetricGrid(
            channels={k: np.tile(v, r) for k, v in self.channels.items()},
            cell=self.cell * np.asarray(r, float)[:, None],
            origin=self.origin,
            kind=self.kind,
            units=dict(self.units),
            periodic=True,
        )

    def matches_cell(self, cell: np.ndarray, tol: float = 1e-4) -> bool:
        return bool(np.allclose(self.cell, cell, atol=tol))

    def __repr__(self) -> str:
        return f"VolumetricGrid({self.kind}, {self.shape}, channels={self.names})"


@dataclass(frozen=True)
class DataCollection:
    """One frame of everything the scene knows about."""

    structure: Structure | None = None
    bonds: Bonds | None = None
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    volumetric: VolumetricGrid | None = None
    #: Bands, DOS and gap from DFT output (lumacryst.core.electronic.ElectronicStructure).
    electronic: Any = None
    #: Site moments from DFT output (lumacryst.core.magnetism.MagneticMoments).
    magnetism: Any = None
    #: All frames of a trajectory file (lumacryst.io.trajectory.TrajectoryReader); the
    #: structure is the frame in ``metadata["frame"]``.
    trajectory: Any = None

    def replace(self, **changes: Any) -> DataCollection:
        return replace(self, **changes)
