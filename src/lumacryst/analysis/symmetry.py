"""Symmetry of crystals and molecules (C01, C02, C05), via spglib and pymatgen.

:func:`analyze` reports the space group (Hermann–Mauguin symbol, number, Hall symbol,
crystal system, point group) and the Wyckoff positions of the atoms: one row per orbit
of symmetry-equivalent atoms, with the Wyckoff letter, the multiplicity in the
conventional cell and the site symmetry. Structures without a periodic cell get their
molecular point group instead. A slab's space group is that of its 3D cell, vacuum
included (a layer group is not computed).

The tolerances are spglib's: ``symprec`` (Å) for positions, ``angle_tolerance`` (°)
for the lattice; -1 for the angle means spglib's own choice. Tight tolerances see only
exact symmetry; loose ones forgive small distortions (relaxed structures).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.data import Structure

DEFAULT_SYMPREC = 0.01
DEFAULT_ANGLE = 5.0


def spacegroup_label(s: Structure, symprec: float = 1e-3) -> str:
    """e.g. "Fd-3m (227)", or "" when spglib finds nothing (no cell, bad geometry)."""
    try:
        import spglib

        cell = (s.cell, s.to_ase().get_scaled_positions(), s.numbers)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sg = spglib.get_spacegroup(cell, symprec=symprec)
        return sg or ""
    except Exception:
        return ""


@dataclass(frozen=True)
class WyckoffSite:
    element: str
    letter: str
    multiplicity: int  # in the conventional cell
    site_symmetry: str
    atoms: tuple[int, ...]  # the equivalent atoms of the given structure
    frac: tuple[float, float, float]  # fractional coordinates of the first of them

    @property
    def label(self) -> str:
        return f"{self.multiplicity}{self.letter}"


@dataclass(frozen=True)
class SymmetryInfo:
    periodic: bool
    symbol: str  # space group (crystals) or Schoenflies point group (molecules)
    number: int | None = None
    hall: str = ""
    crystal_system: str = ""
    point_group: str = ""
    n_operations: int = 0
    symprec: float = DEFAULT_SYMPREC
    angle_tolerance: float = DEFAULT_ANGLE
    sites: tuple[WyckoffSite, ...] = ()
    n_atoms: int = 0
    n_primitive: int = 0
    n_conventional: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def label(self) -> str:
        return f"{self.symbol} ({self.number})" if self.number else self.symbol

    @property
    def text(self) -> str:
        if not self.periodic:
            lines = [f"Point group {self.symbol} ({self.n_operations} operations)"]
            return "\n".join(lines + list(self.notes))
        lines = [
            f"Space group {self.symbol} ({self.number}), Hall {self.hall}",
            f"{self.crystal_system.capitalize()}, point group {self.point_group}, "
            f"{self.n_operations} operations in this cell",
            f"Atoms: {self.n_atoms} here, {self.n_primitive} in the primitive cell, "
            f"{self.n_conventional} in the conventional cell",
            f"Tolerance {self.symprec:g} Å, {self.angle_tolerance:g}°",
            "",
            "Element  Wyckoff  Site symmetry  Atoms  Fractional coordinates",
        ]
        for w in self.sites:
            x, y, z = w.frac
            lines.append(f"{w.element:<8} {w.label:<8} {w.site_symmetry:<14} "
                         f"{len(w.atoms):<6} {x:8.5f} {y:8.5f} {z:8.5f}")  # fmt: skip
        return "\n".join(lines + (["", *self.notes] if self.notes else []))


def crystal_system(number: int) -> str:
    for top, name in ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"),
                      (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal"),
                      (230, "cubic")):  # fmt: skip
        if number <= top:
            return name
    raise ValueError(number)


def _cell(s: Structure):
    return (np.asarray(s.cell, float), s.to_ase().get_scaled_positions(wrap=True),
            np.asarray(s.numbers))  # fmt: skip


def dataset(s: Structure, symprec=DEFAULT_SYMPREC, angle_tolerance=DEFAULT_ANGLE):
    import spglib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return spglib.get_symmetry_dataset(_cell(s), symprec=symprec,
                                           angle_tolerance=angle_tolerance)  # fmt: skip


def analyze(s: Structure, symprec: float = DEFAULT_SYMPREC,
            angle_tolerance: float = DEFAULT_ANGLE) -> SymmetryInfo:  # fmt: skip
    """Space group and Wyckoff positions, or the point group of a molecule."""
    if len(s) == 0:
        raise ValueError("there are no atoms")
    if not s.has_cell or not any(s.pbc):
        return molecule_point_group(s, symprec)
    notes = []
    from lumacryst.analysis.dimensionality import classify

    kind = classify(s)[0]
    if kind != "bulk":
        notes.append(f"This is a {kind}: the space group is that of its 3D cell, vacuum "
                     "included.")  # fmt: skip
    ds = dataset(s, symprec, angle_tolerance)
    if ds is None:
        raise ValueError("spglib found no symmetry (atoms too close?); try another tolerance")
    n_std = len(ds.std_types)
    prim = _primitive_count(s, symprec, angle_tolerance)
    symbols = s.symbols
    sites = []
    orbits: dict[int, list[int]] = {}
    for i, rep in enumerate(ds.equivalent_atoms):
        orbits.setdefault(int(rep), []).append(i)
    frac = _cell(s)[1]
    for rep, members in sorted(orbits.items()):
        mult = len(members) * n_std / len(s)
        sites.append(WyckoffSite(symbols[rep], ds.wyckoffs[rep], round(mult),
                                 ds.site_symmetry_symbols[rep], tuple(members),
                                 tuple(float(x) for x in frac[rep])))  # fmt: skip
    return SymmetryInfo(True, ds.international, int(ds.number), ds.hall,
                        crystal_system(int(ds.number)), ds.pointgroup, len(ds.rotations),
                        symprec, angle_tolerance, tuple(sites), len(s), prim, n_std,
                        tuple(notes))  # fmt: skip


def _primitive_count(s: Structure, symprec, angle_tolerance) -> int:
    import spglib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cell = spglib.standardize_cell(_cell(s), to_primitive=True, no_idealize=True,
                                       symprec=symprec,
                                       angle_tolerance=angle_tolerance)  # fmt: skip
    return len(cell[2]) if cell is not None else len(s)


def molecule_point_group(s: Structure, tolerance: float = 0.3) -> SymmetryInfo:
    """Schoenflies point group of a molecule or cluster (C05), via pymatgen."""
    from pymatgen.core import Molecule
    from pymatgen.symmetry.analyzer import PointGroupAnalyzer

    from lumacryst.analysis.thermo import whole_molecule

    atoms = whole_molecule(s.to_ase())
    if len(atoms) == 1:
        return SymmetryInfo(False, "Kh", n_operations=0, n_atoms=1,
                            notes=("A single atom: full spherical symmetry.",))  # fmt: skip
    pga = PointGroupAnalyzer(Molecule(atoms.get_chemical_symbols(), atoms.positions),
                             tolerance=max(tolerance, 0.01))  # fmt: skip
    ops = len(pga.get_symmetry_operations())
    notes = ("Linear molecule: infinitely many rotations.",) if "*" in pga.sch_symbol else ()
    return SymmetryInfo(False, pga.sch_symbol, n_operations=ops, n_atoms=len(s),
                        symprec=tolerance, notes=notes)  # fmt: skip


# --------------------------------------------------------------------------- cells (B04, C03)
def standard_cell(s: Structure, kind: str, symprec=DEFAULT_SYMPREC,
                  angle_tolerance=DEFAULT_ANGLE):  # fmt: skip
    """ASE Atoms of the primitive or conventional cell (spglib, not idealised: the
    lattice keeps its orientation and the atoms their relaxed positions)."""
    import spglib
    from ase import Atoms

    if kind not in ("primitive", "conventional"):
        raise ValueError(f"unknown cell kind {kind!r}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        out = spglib.standardize_cell(_cell(s), to_primitive=kind == "primitive",
                                      no_idealize=True, symprec=symprec,
                                      angle_tolerance=angle_tolerance)  # fmt: skip
    if out is None:
        raise ValueError("spglib could not find the cell (try another tolerance)")
    lattice, frac, numbers = out
    return Atoms(numbers=numbers, cell=lattice, scaled_positions=frac, pbc=True)


def symmetrize(s: Structure, symprec=DEFAULT_SYMPREC):
    """ASE Atoms with positions and cell made exactly symmetric for the space group
    found at ``symprec`` (ASE's ``refine_symmetry``): same cell setting, same atom
    order, only small moves. Returns (atoms, largest displacement in Å)."""
    from ase.geometry import find_mic
    from ase.spacegroup.symmetrize import refine_symmetry

    atoms = s.to_ase()
    before = atoms.positions.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refine_symmetry(atoms, symprec=symprec, verbose=False)
    d, _ = find_mic(atoms.positions - before, atoms.cell, atoms.pbc)
    return atoms, float(np.linalg.norm(d, axis=1).max()) if len(atoms) else 0.0
