"""Pipeline steps (architecture §5).

A step is an immutable, serializable operation ``DataCollection → DataCollection``.
Indices in a step refer to the atoms of *its input*, i.e. the output of the
previous step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from ase.units import Bohr

from lumacryst.analysis.bonding import BondRule, detect_bonds, rule_of
from lumacryst.core.data import DataCollection, Structure

STEP_TYPES: dict[str, type[Step]] = {}


class StepError(ValueError):
    """A step cannot be applied to its input."""


def register_step(cls: type[Step]) -> type[Step]:
    if cls.type_name in STEP_TYPES:
        raise ValueError(f"duplicate step type {cls.type_name!r}")
    STEP_TYPES[cls.type_name] = cls
    return cls


@dataclass(frozen=True)
class Step:
    type_name: ClassVar[str] = "step"

    def apply(self, data: DataCollection) -> DataCollection:
        raise NotImplementedError

    def describe(self) -> str:
        """Short label used for undo/redo, e.g. 'Delete 3 atoms'."""
        return self.type_name

    def python(self) -> list[str] | None:
        """Plain ASE code for this step (O03), working on a variable ``atoms``; None
        when the step has no short equivalent and the script should call it instead."""
        return None

    def apply_to(self, atoms):
        """Run this step on plain ``ase.Atoms`` and return ``ase.Atoms`` (O03 scripts)."""
        from lumacryst.core.data import DataCollection, Structure

        data = DataCollection(structure=Structure.from_ase(atoms))
        return self.apply(data).structure.to_ase()

    def file_paths(self) -> tuple[str, ...]:
        """Data files this step reads (project files embed them, A07)."""
        return ()

    def relocate(self, mapping: dict[str, str]) -> Step:
        """The same step reading its files from new places (``mapping``: old -> new)."""
        return self

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {"type": self.type_name, **{k: _jsonable(v) for k, v in d.items()}}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Step:
        d = dict(d)
        cls = STEP_TYPES[d.pop("type")]
        kwargs = {}
        for f in fields(cls):
            if f.name in d:
                v = d[f.name]
                kwargs[f.name] = tuple(v) if isinstance(v, list) else v
        return cls(**kwargs)


def _jsonable(v):
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    return v


def _structure(data: DataCollection) -> Structure:
    if data.structure is None:
        raise StepError("there is no structure to modify")
    return data.structure


def _rebuild(data: DataCollection, atoms, magnetism=...) -> DataCollection:
    """New structure from ``atoms``, keeping what still applies. ``magnetism``: the
    moments of the new atoms when the step knows them; by default they are kept only
    while the atoms are the same ones (same count, same cell)."""
    s = Structure.from_ase(atoms)
    vol, elec = data.volumetric, data.electronic
    old_cell = data.structure.cell if data.structure is not None else None
    if vol is not None and not (s.has_cell and vol.matches_cell(s.cell)):
        vol = None  # the grid no longer fits the cell (cleave, vacuum, ...)
    if old_cell is None or not np.allclose(old_cell, s.cell, atol=1e-4):
        elec = None  # bands and DOS belong to the computed cell
    if magnetism is ...:
        magnetism = data.magnetism
        same = data.structure is not None and len(data.structure) == len(s)
        same = same and old_cell is not None and np.allclose(old_cell, s.cell, atol=1e-4)
        if not same:
            magnetism = None
    bonds = detect_bonds(s, rule_of(data)) if len(s) else None
    return data.replace(structure=s, bonds=bonds, volumetric=vol, electronic=elec,
                        magnetism=magnetism)  # fmt: skip


def _check_indices(indices: tuple[int, ...], n: int) -> np.ndarray:
    idx = np.asarray(indices, dtype=int)
    if len(idx) == 0:
        raise StepError("no atoms given")
    if idx.min() < 0 or idx.max() >= n:
        raise StepError(f"atom index out of range (structure has {n} atoms)")
    return idx


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------------------------
@register_step
@dataclass(frozen=True)
class DeleteAtoms(Step):
    """Remove atoms (B05)."""

    type_name: ClassVar[str] = "delete_atoms"
    indices: tuple[int, ...] = ()

    def apply(self, data):
        s = _structure(data)
        idx = _check_indices(self.indices, len(s))
        atoms = s.to_ase()
        del atoms[np.unique(idx).tolist()]
        mag = data.magnetism
        if mag is not None:
            mag = mag.take(np.setdiff1d(np.arange(len(s)), idx))
        return _rebuild(data, atoms, magnetism=mag)

    def python(self):
        return [f"del atoms[{sorted(set(int(i) for i in self.indices))}]"]

    def describe(self):
        return f"Delete {_plural(len(set(self.indices)), 'atom')}"


@register_step
@dataclass(frozen=True)
class SetElement(Step):
    """Change the element of atoms (B05)."""

    type_name: ClassVar[str] = "set_element"
    indices: tuple[int, ...] = ()
    symbol: str = "H"

    def apply(self, data):
        from ase.data import atomic_numbers

        if self.symbol not in atomic_numbers or self.symbol == "X":
            raise StepError(f"unknown element {self.symbol!r}")
        s = _structure(data)
        idx = _check_indices(self.indices, len(s))
        atoms = s.to_ase()
        numbers = atoms.numbers.copy()
        numbers[idx] = atomic_numbers[self.symbol]
        atoms.numbers = numbers
        return _rebuild(data, atoms)

    def python(self):
        indices = sorted(set(int(i) for i in self.indices))
        return [f"atoms.symbols[{indices}] = {self.symbol!r}"]

    def describe(self):
        return f"Replace {_plural(len(set(self.indices)), 'atom')} with {self.symbol}"


@register_step
@dataclass(frozen=True)
class Supercell(Step):
    """Repeat the cell along a, b and c (B03)."""

    type_name: ClassVar[str] = "supercell"
    repeat: tuple[int, int, int] = (1, 1, 1)

    def apply(self, data):
        s = _structure(data)
        if not s.has_cell:
            raise StepError("a supercell needs a unit cell")
        if len(self.repeat) != 3 or min(self.repeat) < 1:
            raise StepError("repeats must be three positive integers")
        repeat = tuple(int(r) for r in self.repeat)
        if data.volumetric is not None and data.volumetric.periodic:
            data = data.replace(volumetric=data.volumetric.tile(repeat))
        mag = None if data.magnetism is None else data.magnetism.tile(int(np.prod(repeat)))
        return _rebuild(data, s.to_ase().repeat(repeat), magnetism=mag)

    def python(self):
        return [f"atoms = atoms.repeat({tuple(int(r) for r in self.repeat)})"]

    def describe(self):
        a, b, c = self.repeat
        return f"Supercell {a}×{b}×{c}"


@register_step
@dataclass(frozen=True)
class GrainBoundary(Step):
    """Build a coincidence-site-lattice grain boundary from the open crystal (B18).

    The angle is not a free parameter: for a rotation axis only a discrete set of
    angles makes the two grains share a sublattice, and each is labelled by Σ. Give
    the Σ and the boundary plane; the exact angle is looked up, because a rounded one
    describes no coincidence lattice at all.
    """

    type_name: ClassVar[str] = "grain_boundary"
    axis: tuple[int, int, int] = (0, 0, 1)
    sigma: int = 5
    plane: tuple[int, int, int] = (1, 2, 0)
    expand_times: int = 2
    vacuum: float = 0.0
    ab_shift: tuple[float, float] = (0.0, 0.0)
    #: Which of the angles for this Σ to use; they are not equivalent boundaries.
    angle_index: int = 0
    normal: bool = False

    def apply(self, data):
        from lumacryst.builders.boundaries import BoundaryError, angles_for, grain_boundary

        s = _structure(data)
        if not s.has_cell:
            raise StepError("a grain boundary needs a periodic crystal")
        try:
            angles = angles_for(s, self.axis, int(self.sigma))
            index = int(self.angle_index) % len(angles)
            atoms, report = grain_boundary(
                s,
                axis=self.axis,
                sigma=int(self.sigma),
                angle=angles[index],
                plane=self.plane,
                expand_times=int(self.expand_times),
                vacuum=float(self.vacuum),
                ab_shift=self.ab_shift,
                normal=bool(self.normal),
            )
        except BoundaryError as error:
            raise StepError(str(error)) from error
        out = _rebuild(data, atoms, magnetism=None)
        return out.replace(metadata={**out.metadata, "grain_boundary": report.summary()})

    def python(self):
        axis = tuple(int(v) for v in self.axis)
        plane = tuple(int(v) for v in self.plane)
        return [
            "from lumacryst.builders.boundaries import grain_boundary",
            f"atoms, report = grain_boundary(atoms, axis={axis}, sigma={int(self.sigma)},",
            f"                               plane={plane}, "
            f"expand_times={int(self.expand_times)}, vacuum={float(self.vacuum)!r})",
        ]

    def describe(self):
        axis = "".join(str(int(v)) for v in self.axis)
        plane = " ".join(str(int(v)) for v in self.plane)
        text = f"Grain boundary Σ{int(self.sigma)} [{axis}] ({plane})"
        if self.vacuum:
            text += f" + {float(self.vacuum):g} Å vacuum"
        return text


@register_step
@dataclass(frozen=True)
class BuildInterface(Step):
    """Put a film on the open crystal as a lattice-matched interface (B17).

    The film is carried in the step itself, the way a console edit is, because a film
    is an arbitrary structure that no list of numbers would describe. That keeps the
    interface on the same footing as every other edit: undoable, saved in a project,
    and replayed without needing the file it came from to still be there.
    """

    type_name: ClassVar[str] = "build_interface"
    #: Atoms above which carrying the film in the history is refused.
    LIMIT: ClassVar[int] = 50_000

    film_symbols: tuple[str, ...] = ()
    film_positions: tuple[tuple[float, float, float], ...] = ()
    film_cell: tuple[tuple[float, float, float], ...] = ()
    film_name: str = "film"
    film_miller: tuple[int, int, int] = (0, 0, 1)
    substrate_miller: tuple[int, int, int] = (0, 0, 1)
    gap: float = 2.0
    vacuum: float = 15.0
    film_layers: int = 2
    substrate_layers: int = 2
    termination: int = 0
    offset: int = 0
    max_area: float = 400.0
    #: Which lattice match to build, least strained first (0 is the best). -1: the
    #: way interfaces were chosen before 10 Dec 2026 (pymatgen's own order with
    #: ``offset``), which is what a project saved before then carries.
    match: int = -1

    def __post_init__(self):
        object.__setattr__(self, "film_symbols", tuple(str(v) for v in self.film_symbols))
        positions = tuple(tuple(float(x) for x in p) for p in self.film_positions)
        object.__setattr__(self, "film_positions", positions)
        object.__setattr__(self, "film_cell",
                           tuple(tuple(float(x) for x in r) for r in self.film_cell))  # fmt: skip

    @classmethod
    def of(cls, film, name: str = "", **options) -> BuildInterface:
        """The step that puts ``film`` (an ``ase.Atoms``) on the open crystal."""
        if len(film) > cls.LIMIT:
            raise StepError(
                f"a {len(film)}-atom film is too large to keep in the history "
                f"(limit {cls.LIMIT}); use a primitive cell of it instead"
            )
        return cls(
            film_symbols=tuple(str(v) for v in film.symbols),
            film_positions=tuple(tuple(float(x) for x in p) for p in film.positions),
            film_cell=tuple(tuple(float(x) for x in r) for r in np.asarray(film.cell)),
            film_name=str(name or film.get_chemical_formula()),
            **options,
        )

    def film(self):
        """The film this step carries, as ``ase.Atoms``."""
        from ase import Atoms

        return Atoms(
            symbols=list(self.film_symbols),
            positions=np.asarray(self.film_positions, float).reshape(-1, 3),
            cell=np.asarray(self.film_cell, float).reshape(3, 3),
            pbc=True,
        )

    def apply(self, data):
        from lumacryst.builders.interfaces import InterfaceError, build_interface

        s = _structure(data)
        if not s.has_cell:
            raise StepError("an interface needs a periodic substrate")
        if not self.film_symbols:
            raise StepError("this step carries no film")
        try:
            atoms, report = build_interface(
                self.film(), s,
                film_miller=self.film_miller, substrate_miller=self.substrate_miller,
                gap=float(self.gap), vacuum=float(self.vacuum),
                film_layers=int(self.film_layers),
                substrate_layers=int(self.substrate_layers),
                termination=int(self.termination), offset=int(self.offset),
                max_area=float(self.max_area),
                match=None if int(self.match) < 0 else int(self.match),
            )  # fmt: skip
        except InterfaceError as error:
            raise StepError(str(error)) from error
        out = _rebuild(data, atoms, magnetism=None)
        return out.replace(metadata={**out.metadata, "interface": report.summary()})

    def python(self):
        return [
            "from lumacryst.builders.interfaces import build_interface",
            "# the film travels with the step; here it is read from a file instead",
            f"film = ase.io.read({self.film_name!r})",
            f"atoms, report = build_interface(film, atoms, "
            f"film_miller={tuple(int(v) for v in self.film_miller)},",
            f"                                substrate_miller="
            f"{tuple(int(v) for v in self.substrate_miller)}, gap={float(self.gap)!r}, "
            f"vacuum={float(self.vacuum)!r},",
            f"                                film_layers={int(self.film_layers)}, "
            f"substrate_layers={int(self.substrate_layers)}, "
            f"termination={int(self.termination)},",
            f"                                max_area={float(self.max_area)!r}, "
            + (
                f"match={int(self.match)})"
                if int(self.match) >= 0
                else f"offset={int(self.offset)})"
            ),
        ]

    def describe(self):
        fm = "".join(str(int(v)) for v in self.film_miller)
        sm = "".join(str(int(v)) for v in self.substrate_miller)
        return f"Interface: {self.film_name}({fm}) on ({sm})"


@register_step
@dataclass(frozen=True)
class StackWith(Step):
    """Stack the open 2D layer with another one in a chosen registry (B24).

    ``layer`` is a name from the layer library, or ``"self"`` to stack the open layer
    with a copy of itself — the usual way to make a bilayer.
    """

    type_name: ClassVar[str] = "stack_with"
    layer: str = "self"
    stacking: str = "AB"
    spacing: float = 3.35
    vacuum: float = 15.0
    repeat: int = 2

    def apply(self, data):
        from lumacryst.builders.crystals import BuildError
        from lumacryst.builders.interfaces import InterfaceError, stack_layers
        from lumacryst.builders.moire import standard_layer

        s = _structure(data)
        base = s.to_ase()
        plane = np.asarray(base.cell, float)[:2]
        # a 2D layer often has no third lattice vector at all, so ``has_cell`` (which
        # wants rank 3) is the wrong question here: what stacking needs is two
        # independent in-plane vectors.
        if np.linalg.norm(np.cross(plane[0], plane[1])) < 1e-8:
            raise StepError("stacking needs a layer with two in-plane lattice vectors")
        if int(self.repeat) < 2:
            raise StepError("a stack needs at least two layers")
        try:
            if self.layer in ("", "self"):
                sheets = [base] * int(self.repeat)
            else:
                sheets = [base, standard_layer(self.layer)]
            atoms, report = stack_layers(sheets, stacking=self.stacking,
                                         spacing=float(self.spacing),
                                         vacuum=float(self.vacuum))  # fmt: skip
        except (InterfaceError, BuildError) as error:
            raise StepError(str(error)) from error
        out = _rebuild(data, atoms, magnetism=None)
        return out.replace(metadata={**out.metadata, "stack": report.summary()})

    def python(self):
        return [
            "from lumacryst.builders.interfaces import stack_layers",
            f"atoms, report = stack_layers([atoms] * {int(self.repeat)}, "
            f"stacking={self.stacking!r},",
            f"                             spacing={float(self.spacing)!r}, "
            f"vacuum={float(self.vacuum)!r})",
        ]

    def describe(self):
        other = "itself" if self.layer in ("", "self") else self.layer
        return f"Stack with {other} ({self.stacking}, {float(self.spacing):g} Å)"


@register_step
@dataclass(frozen=True)
class TidyCell(Step):
    """Reduce, unskew or rebox the cell without touching the crystal (B34).

    Every operation here is lattice-preserving: the matrix taking the old lattice
    vectors to the new ones is an integer matrix of determinant ±1, so the crystal is
    the same crystal, described differently.
    """

    type_name: ClassVar[str] = "tidy_cell"
    #: ``reduce``, ``unskew`` or ``rebox``.
    operation: str = "reduce"
    #: For ``reduce``: ``minkowski`` or ``niggli``.
    method: str = "minkowski"
    #: For ``unskew``: also rotate into the lower-triangular form MD codes store.
    orient: bool = False
    #: For ``rebox`` on a finite structure: the margin around the atoms.
    padding: float = 10.0
    cubic: bool = False

    def apply(self, data):
        from lumacryst.builders.cells import CellError, rebox, reduce_cell, unskew

        s = _structure(data)
        atoms = s.to_ase()
        try:
            if self.operation == "reduce":
                out, report = reduce_cell(atoms, self.method)
            elif self.operation == "unskew":
                out, report = unskew(atoms, orient=bool(self.orient))
            elif self.operation == "rebox":
                out, report = rebox(atoms, padding=float(self.padding), cubic=bool(self.cubic))
            else:
                raise StepError(
                    f"unknown cell operation {self.operation!r}; use reduce, unskew or rebox"
                )
        except CellError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "cell": report.summary()})

    def python(self):
        if self.operation == "reduce":
            return ["from lumacryst.builders.cells import reduce_cell",
                    f"atoms, report = reduce_cell(atoms, {self.method!r})"]  # fmt: skip
        if self.operation == "unskew":
            return ["from lumacryst.builders.cells import unskew",
                    f"atoms, report = unskew(atoms, orient={bool(self.orient)!r})"]  # fmt: skip
        return ["from lumacryst.builders.cells import rebox",
                f"atoms, report = rebox(atoms, padding={float(self.padding)!r}, "
                f"cubic={bool(self.cubic)!r})"]  # fmt: skip

    def describe(self):
        if self.operation == "reduce":
            return f"Reduce the cell ({self.method})"
        if self.operation == "unskew":
            return "Unskew the cell" + (" and orient it" if self.orient else "")
        return f"Rebox ({float(self.padding):g} Å margin)"


@register_step
@dataclass(frozen=True)
class Roll(Step):
    """Roll or bend a sheet about an axis (B29).

    A full 360° turn closes a sheet into a tube; less than that bends it. Give
    ``radius`` instead of ``turn`` to bend to a particular radius.
    """

    type_name: ClassVar[str] = "roll"
    along: int = 0
    normal: int = 2
    turn: float = 360.0
    vacuum: float = 12.0
    radius: float = 0.0

    def apply(self, data):
        from lumacryst.builders.deform import DeformError, roll

        s = _structure(data)
        try:
            out, report = roll(
                s.to_ase(), along=int(self.along), normal=int(self.normal),
                turn=float(self.turn), vacuum=float(self.vacuum),
                radius=float(self.radius) if self.radius else None,
            )  # fmt: skip
        except DeformError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out, magnetism=None)
        return built.replace(metadata={**built.metadata, "deformation": report.summary()})

    def python(self):
        radius = f", radius={float(self.radius)!r}" if self.radius else ""
        return [
            "from lumacryst.builders.deform import roll",
            f"atoms, report = roll(atoms, along={int(self.along)}, "
            f"normal={int(self.normal)}, turn={float(self.turn)!r}{radius})",
        ]

    def describe(self):
        if self.radius:
            return f"Bend to a {float(self.radius):g} Å radius"
        if float(self.turn) >= 359.999:
            return "Roll into a tube"
        return f"Bend through {float(self.turn):g}°"


@register_step
@dataclass(frozen=True)
class InsertCrack(Step):
    """Apply the displacement field of a crack tip (B32): mode I, II or III, for a
    stress intensity ``k`` (MPa·√m) in an isotropic solid of shear modulus ``mu``
    (GPa) and Poisson's ratio ``nu``. ``tip`` is fractional; ``front`` and ``normal``
    are Cartesian axes; ``vacuum`` (Å) is added across the crack."""

    type_name: ClassVar[str] = "insert_crack"
    mode: str = "I"
    k: float = 1.0
    mu: float = 50.0
    nu: float = 0.3
    tip: tuple[float, float, float] = (0.5, 0.5, 0.5)
    front: str = "z"
    normal: str = "y"
    plane_stress: bool = False
    vacuum: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "tip", tuple(float(v) for v in self.tip))

    def _arguments(self) -> dict:
        return dict(mode=self.mode, k=float(self.k), mu=float(self.mu), nu=float(self.nu),
                    tip=self.tip, front=self.front, normal=self.normal,
                    plane_stress=bool(self.plane_stress), vacuum=float(self.vacuum))  # fmt: skip

    def apply(self, data):
        from lumacryst.builders.crack import CrackError, insert_crack

        s = _structure(data)
        try:
            out, report = insert_crack(s.to_ase(), **self._arguments())
        except CrackError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "crack": report.summary()})

    def python(self):
        arguments = ", ".join(f"{k}={v!r}" for k, v in self._arguments().items())
        return ["from lumacryst.builders.crack import insert_crack",
                f"atoms, report = insert_crack(atoms, {arguments})"]  # fmt: skip

    def describe(self):
        return f"Crack, mode {self.mode}, K = {float(self.k):g} MPa·√m"


@register_step
@dataclass(frozen=True)
class InsertDislocation(Step):
    """Cut the bulk crystal to a cylinder round a dislocation line and insert a
    straight dislocation with its elastic displacement field (B19)."""

    type_name: ClassVar[str] = "insert_dislocation"
    line: tuple[int, int, int] = (1, 1, -2)
    plane: tuple[int, int, int] = (1, 1, 1)
    burgers: tuple[float, float, float] = (-0.5, 0.5, 0.0)
    radius: float = 30.0
    length: float = 0.0
    nu: float = 0.33
    cubic: tuple[float, ...] = ()  # (C11, C12, C44) for the anisotropic field
    fixed_shell: float = 5.0

    def __post_init__(self):
        object.__setattr__(self, "line", tuple(int(v) for v in self.line))
        object.__setattr__(self, "plane", tuple(int(v) for v in self.plane))
        object.__setattr__(self, "burgers", tuple(float(v) for v in self.burgers))
        object.__setattr__(self, "cubic", tuple(float(v) for v in self.cubic))

    def apply(self, data):
        from lumacryst.builders.crystals import BuildError
        from lumacryst.builders.dislocation import build_dislocation

        s = _structure(data)
        try:
            out, report = build_dislocation(
                s.to_ase(), self.line, self.plane, self.burgers, radius=float(self.radius),
                length=float(self.length), nu=float(self.nu),
                cubic=tuple(self.cubic) if len(self.cubic) == 3 else None,
                fixed_shell=float(self.fixed_shell),
            )  # fmt: skip
        except BuildError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out, magnetism=None)
        return built.replace(metadata={**built.metadata, "dislocation": report.summary()})

    def python(self):
        cubic = f", cubic={tuple(self.cubic)!r}" if len(self.cubic) == 3 else ""
        return [
            "from lumacryst.builders.dislocation import build_dislocation",
            f"atoms, report = build_dislocation(atoms, {self.line!r}, {self.plane!r}, "
            f"{self.burgers!r}, radius={float(self.radius)!r}, length={float(self.length)!r}, "
            f"nu={float(self.nu)!r}{cubic}, fixed_shell={float(self.fixed_shell)!r})",
        ]

    def describe(self):
        u, v, w = self.line
        h, k, l = self.plane  # noqa: E741
        return f"Dislocation along [{u} {v} {w}] on ({h} {k} {l}), r = {float(self.radius):g} Å"


@register_step
@dataclass(frozen=True)
class InsertLoop(Step):
    """A prismatic dislocation loop: a disc of planes taken out or put in; Frank loops
    in fcc, ½<111> and <100> loops in bcc (R53)."""

    type_name: ClassVar[str] = "dislocation_loop"
    plane: tuple[int, int, int] = (1, 1, 1)
    radius: float = 10.0
    kind: str = "vacancy"
    centre: tuple[float, float, float] = (0.5, 0.5, 0.5)

    def __post_init__(self):
        object.__setattr__(self, "plane", tuple(int(v) for v in self.plane))
        object.__setattr__(self, "centre", tuple(float(v) for v in self.centre))

    def apply(self, data):
        from lumacryst.builders.crystals import BuildError
        from lumacryst.builders.dislocation_loop import build_loop

        s = _structure(data)
        if not s.has_cell:
            raise StepError("a loop needs a periodic crystal")
        try:
            out, report = build_loop(s.to_ase(), self.plane, float(self.radius), self.kind,
                                     self.centre)  # fmt: skip
        except BuildError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out, magnetism=None)
        text = "\n".join([report.summary(), *report.notes])
        return built.replace(metadata={**built.metadata, "dislocation": text})

    def python(self):
        return [
            "from lumacryst.builders.dislocation_loop import build_loop",
            f"atoms, report = build_loop(atoms, {self.plane!r}, {float(self.radius)!r}, "
            f"{self.kind!r}, {self.centre!r})",
        ]

    def describe(self):
        h, k, l = self.plane  # noqa: E741
        return f"{self.kind.capitalize()} loop on ({h} {k} {l}), r = {float(self.radius):g} Å"


@register_step
@dataclass(frozen=True)
class InsertStackingFault(Step):
    """Cut the crystal with its close-packed planes normal to z and change their
    stacking: an intrinsic or extrinsic fault, a twin boundary or planes of hcp
    stacking in fcc; I1, I2 or E in hcp (R54)."""

    type_name: ClassVar[str] = "stacking_fault"
    kind: str = "intrinsic"
    layers: int = 12
    hcp_layers: int = 2
    position: float = 0.5
    slab: bool = False
    vacuum: float = 15.0
    repeat: tuple[int, int] = (1, 1)

    def __post_init__(self):
        object.__setattr__(self, "repeat", tuple(int(v) for v in self.repeat))

    def apply(self, data):
        from lumacryst.builders.planar_fault import insert_fault
        from lumacryst.builders.stacking_fault import FaultError

        s = _structure(data)
        if not s.has_cell:
            raise StepError("a stacking fault needs a crystal with a unit cell")
        try:
            out, report = insert_fault(
                s.to_ase(), self.kind, layers=int(self.layers), hcp_layers=int(self.hcp_layers),
                position=float(self.position), slab=bool(self.slab),
                vacuum=float(self.vacuum), repeat=self.repeat,
            )  # fmt: skip
        except FaultError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out, magnetism=None)
        text = "\n".join([report.summary(), *report.notes])
        return built.replace(metadata={**built.metadata, "stacking_fault": text})

    def python(self):
        return [
            "from lumacryst.builders.planar_fault import insert_fault",
            f"atoms, report = insert_fault(atoms, {self.kind!r}, layers={int(self.layers)}, "
            f"hcp_layers={int(self.hcp_layers)}, position={float(self.position)!r}, "
            f"slab={bool(self.slab)}, vacuum={float(self.vacuum)!r}, repeat={self.repeat!r})",
        ]

    def describe(self):
        from lumacryst.builders.planar_fault import LABELS

        label = LABELS.get(self.kind, self.kind)
        if self.kind == "hcp":
            label = f"{int(self.hcp_layers)} planes of hcp stacking"
        where = "a slab" if self.slab else "a periodic cell"
        return f"{label} in {where} of {int(self.layers)} planes"


@register_step
@dataclass(frozen=True)
class Twist(Step):
    """Twist about an axis: each slice rotated by an angle set by its position (B29)."""

    type_name: ClassVar[str] = "twist"
    axis: int = 2
    turn: float = 360.0

    def apply(self, data):
        from lumacryst.builders.deform import DeformError, twist

        s = _structure(data)
        try:
            out, report = twist(s.to_ase(), axis=int(self.axis), turn=float(self.turn))
        except DeformError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out, magnetism=None)
        return built.replace(metadata={**built.metadata, "deformation": report.summary()})

    def python(self):
        return [
            "from lumacryst.builders.deform import twist",
            f"atoms, report = twist(atoms, axis={int(self.axis)}, turn={float(self.turn)!r})",
        ]

    def describe(self):
        return f"Twist {float(self.turn):g}° about {'xyz'[int(self.axis) % 3]}"


@register_step
@dataclass(frozen=True)
class FillRegion(Step):
    """Fill a box of the cell with copies of an atom or a molecule (B37).

    ``lo`` and ``hi`` are fractional coordinates. ``seed`` is kept in the step, so a
    project reopened later holds the same arrangement it was saved with.
    """

    type_name: ClassVar[str] = "fill_region"
    species: str = "H2O"
    count: int = 10
    lo: tuple[float, float, float] = (0.0, 0.0, 0.0)
    hi: tuple[float, float, float] = (1.0, 1.0, 1.0)
    min_distance: float = 2.0
    seed: int = 0
    #: A mixture, as ((species, count), ...): a molten salt with its impurities.
    #: When given it is what is placed, and ``species`` is only the label.
    mixture: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "lo", tuple(float(x) for x in self.lo))
        object.__setattr__(self, "hi", tuple(float(x) for x in self.hi))
        object.__setattr__(self, "mixture", tuple((str(n), int(c)) for n, c in self.mixture))

    def apply(self, data):
        from lumacryst.builders.fill import FillError, fill_region

        s = _structure(data)
        if not s.has_cell:
            raise StepError("filling a region needs a unit cell")
        try:
            if self.mixture:
                from lumacryst.builders.fill import fill_mixture

                out, reports = fill_mixture(s.to_ase(), self.mixture, self.lo, self.hi,
                                            float(self.min_distance), int(self.seed))  # fmt: skip
            else:
                out, report = fill_region(
                    s.to_ase(), self.species, int(self.count), self.lo, self.hi,
                    float(self.min_distance), int(self.seed),
                )  # fmt: skip
                reports = [report]
        except FillError as error:
            raise StepError(str(error)) from error
        if sum(r.placed for r in reports) == 0:
            raise StepError("nothing fitted in that region: allow the copies closer together, "
                            "or choose a larger region")  # fmt: skip
        built = _rebuild(data, out)
        if len(reports) == 1:
            summary = reports[0].summary()
        else:
            placed = ", ".join(f"{r.placed} {r.species}" for r in reports)
            density = sum(r.density for r in reports)
            missing = sum(r.asked - r.placed for r in reports)
            summary = (f"Placed {placed} ({density:.3f} g/cm³ over the region)"
                       + (f"; {missing} did not fit" if missing else "") + ".")  # fmt: skip
        return built.replace(metadata={**built.metadata, "fill": summary})

    def describe(self):
        if self.mixture:
            return f"Fill with {self.species or 'a mixture'}"
        return f"Fill with {self.count} {self.species}"


@register_step
@dataclass(frozen=True)
class SetVelocities(Step):
    """Draw initial velocities from a Maxwell–Boltzmann distribution (B36).

    ``seed`` is kept in the step so a project reopened later has the same velocities
    it had when it was saved; without it a replay of the pipeline would quietly give
    a different starting point every time.
    """

    type_name: ClassVar[str] = "set_velocities"
    temperature: float = 300.0
    stationary: bool = True
    no_rotation: bool = False
    exact: bool = False
    seed: int = 0

    def apply(self, data):
        from lumacryst.builders.deform import DeformError, maxwell_boltzmann

        s = _structure(data)
        try:
            out, report = maxwell_boltzmann(
                s.to_ase(), temperature=float(self.temperature),
                stationary=bool(self.stationary), no_rotation=bool(self.no_rotation),
                exact=bool(self.exact), seed=int(self.seed),
            )  # fmt: skip
        except DeformError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "velocities": report.summary()})

    def python(self):
        return [
            "from lumacryst.builders.deform import maxwell_boltzmann",
            f"atoms, report = maxwell_boltzmann(atoms, {float(self.temperature)!r}, "
            f"stationary={bool(self.stationary)!r}, exact={bool(self.exact)!r}, "
            f"seed={int(self.seed)})",
        ]

    def describe(self):
        return f"Velocities at {float(self.temperature):g} K"


@register_step
@dataclass(frozen=True)
class CutWire(Step):
    """A wire cut from the crystal that is open, an element or a compound (R34)."""

    type_name: ClassVar[str] = "cut_wire"
    direction: tuple[int, int, int] = (0, 0, 1)
    diameter: float = 12.0
    length: int = 2
    section: str = "round"
    vacuum: float = 10.0
    passivate: bool = False

    def _arguments(self) -> dict:
        return {"direction": tuple(int(x) for x in self.direction),
                "diameter": float(self.diameter), "length": int(self.length),
                "section": self.section, "vacuum": float(self.vacuum),
                "saturate": bool(self.passivate)}  # fmt: skip

    def apply(self, data):
        from lumacryst.builders.lowdim import BuildError as WireError
        from lumacryst.builders.lowdim import wire_from

        try:
            out = wire_from(_structure(data).to_ase(), **self._arguments())
        except WireError as error:
            raise StepError(str(error)) from error
        return _rebuild(data, out)

    def python(self):
        return ["from lumacryst.builders.lowdim import wire_from",
                f"atoms = wire_from(atoms, **{self._arguments()!r})"]  # fmt: skip

    def describe(self):
        d = " ".join(str(int(x)) for x in self.direction)
        return f"Cut a {float(self.diameter):g} Å wire along [{d}]"


@register_step
@dataclass(frozen=True)
class CutRibbon(Step):
    """A ribbon cut from the sheet that is open, whatever it is made of (R34)."""

    type_name: ClassVar[str] = "cut_ribbon"
    width: int = 3
    length: int = 4
    axis: int = 0
    vacuum: float = 10.0
    passivate: bool = False

    def _arguments(self) -> dict:
        return {"width": int(self.width), "length": int(self.length), "axis": int(self.axis),
                "vacuum": float(self.vacuum), "saturate": bool(self.passivate)}  # fmt: skip

    def apply(self, data):
        from lumacryst.builders.lowdim import BuildError as RibbonError
        from lumacryst.builders.lowdim import ribbon_from

        try:
            out = ribbon_from(_structure(data).to_ase(), **self._arguments())
        except RibbonError as error:
            raise StepError(str(error)) from error
        return _rebuild(data, out)

    def python(self):
        return ["from lumacryst.builders.lowdim import ribbon_from",
                f"atoms = ribbon_from(atoms, **{self._arguments()!r})"]  # fmt: skip

    def describe(self):
        return f"Cut a ribbon {int(self.width)} cells wide"


@register_step
@dataclass(frozen=True)
class SetGeometry(Step):
    """Set the distance (two atoms), angle (three) or dihedral (four) of the picked
    atoms to a value (R29). The last atom moves, alone or with what is bonded to it."""

    type_name: ClassVar[str] = "set_geometry"
    indices: tuple[int, ...] = ()
    value: float = 1.0
    move: str = "fragment"

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(int(i) for i in self.indices))

    def apply(self, data):
        from lumacryst.builders.geometry import GeometryError, set_geometry

        s = _structure(data)
        pairs = data.bonds.pairs if data.bonds is not None else None
        try:
            out = set_geometry(s.to_ase(), self.indices, float(self.value), self.move, pairs)
        except GeometryError as error:
            raise StepError(str(error)) from error
        return _rebuild(data, out)

    def python(self):
        return [
            "from ase.neighborlist import natural_cutoffs, neighbor_list",
            "from lumacryst.builders.geometry import set_geometry",
            'bonds = list(zip(*neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=1.1))))',
            f"atoms = set_geometry(atoms, {tuple(self.indices)!r}, {float(self.value)!r}, "
            f"{self.move!r}, bonds)",
        ]

    def describe(self):
        from lumacryst.builders.geometry import KINDS, UNITS

        kind = KINDS.get(len(self.indices), "geometry")
        names = "-".join(str(i + 1) for i in self.indices)
        return f"Set {kind} {names} to {float(self.value):g} {UNITS.get(kind, '')}".rstrip()


@register_step
@dataclass(frozen=True)
class SetRecoil(Step):
    """Give one atom the recoil that starts a displacement cascade (R37): a primary
    knock-on atom with a kinetic energy and a direction, over whatever velocities the
    structure has."""

    type_name: ClassVar[str] = "set_recoil"
    atom: int = 0
    energy: float = 1000.0  # eV
    direction: tuple = (1.0, 3.0, 5.0)
    crystal: bool = True  # the direction is [u v w] of the cell, not Cartesian
    keep_thermal: bool = True

    def apply(self, data):
        from lumacryst.analysis.radiation import RadiationError, set_recoil

        s = _structure(data)
        try:
            out, report = set_recoil(
                s.to_ase(), int(self.atom), float(self.energy),
                tuple(float(v) for v in self.direction), crystal=bool(self.crystal),
                keep_thermal=bool(self.keep_thermal),
            )  # fmt: skip
        except RadiationError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "recoil": report.summary()})

    def python(self):
        direction = tuple(float(v) for v in self.direction)
        return [
            "from lumacryst.analysis.radiation import set_recoil",
            f"atoms, report = set_recoil(atoms, {int(self.atom)}, {float(self.energy)!r}, "
            f"{direction!r}, crystal={bool(self.crystal)!r}, "
            f"keep_thermal={bool(self.keep_thermal)!r})",
        ]

    def describe(self):
        from lumacryst.analysis.radiation import format_energy

        return f"Recoil of {format_energy(float(self.energy))} on atom {int(self.atom) + 1}"


@register_step
@dataclass(frozen=True)
class NearSurfaceAlloy(Step):
    """Put a solute in chosen layers below the surface of a slab (R23)."""

    type_name: ClassVar[str] = "near_surface_alloy"
    element: str = "Cu"
    layers: tuple = (2,)
    fraction: float = 1.0
    side: str = "top"
    host: str = ""  # empty: the commonest element in those layers
    seed: int = 0

    def apply(self, data):
        from lumacryst.builders.near_surface import NearSurfaceError, near_surface_alloy

        s = _structure(data)
        try:
            out, report = near_surface_alloy(
                s.to_ase(), self.element, tuple(int(k) for k in self.layers),
                float(self.fraction), self.side, self.host or None, int(self.seed),
            )  # fmt: skip
        except NearSurfaceError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "near_surface": report.summary()})

    def python(self):
        layers = tuple(int(k) for k in self.layers)
        return [
            "from lumacryst.builders.near_surface import near_surface_alloy",
            f"atoms, report = near_surface_alloy(atoms, {self.element!r}, {layers!r}, "
            f"{float(self.fraction)!r}, {self.side!r}, {self.host or None!r}, {int(self.seed)})",
        ]

    def describe(self):
        layers = ", ".join(str(int(k)) for k in self.layers)
        return f"{self.element} in layer {layers} below the {self.side} surface"


@register_step
@dataclass(frozen=True)
class CleaveStack(Step):
    """Open a gap along a plane parallel to the a-b face (R24)."""

    type_name: ClassVar[str] = "cleave_stack"
    height: float = 5.0  # Å along the normal of the a-b face
    gap: float = 10.0  # Å

    def apply(self, data):
        from lumacryst.builders.cleave import CleaveError, cleave

        s = _structure(data)
        try:
            out, report = cleave(s.to_ase(), float(self.height), float(self.gap))
        except CleaveError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "cleave": report.summary()})

    def python(self):
        return [
            "from lumacryst.builders.cleave import cleave",
            f"atoms, report = cleave(atoms, {float(self.height)!r}, {float(self.gap)!r})",
        ]

    def describe(self):
        return f"Opened {float(self.gap):g} Å at {float(self.height):.2f} Å"


@register_step
@dataclass(frozen=True)
class ProcessTrajectory(Step):
    """Unwrap, hold the centre of mass still, smooth or time-average a run (M07).

    Each correction is well defined for a single frame given the frames around it, so
    this behaves like any other step: it runs on whichever frame is being shown, is
    undoable, and is saved in a project. Unwrapping frame *k* needs frames 0…*k*,
    smoothing needs the window around it, and the time average needs all of them —
    which is why the average is capped and says so rather than reading a 40 GB file.
    """

    type_name: ClassVar[str] = "process_trajectory"
    #: Frames above which the time average refuses rather than reading the lot.
    LIMIT: ClassVar[int] = 5_000

    unwrap: bool = True
    centre: bool = False
    window: int = 1
    average: bool = False

    def apply(self, data):
        from lumacryst.analysis.trajectory_tools import TrajectoryToolError, process

        s = _structure(data)
        reader = data.trajectory
        if reader is None or len(reader) < 2:
            raise StepError("this works on a trajectory: open a multi-frame file first")
        frame = int(data.metadata.get("frame", 0) or 0)
        if self.average and len(reader) > self.LIMIT:
            raise StepError(
                f"averaging {len(reader)} frames would read the whole file "
                f"(the limit is {self.LIMIT}); use a trajectory with fewer frames, or "
                "gather every Nth frame first with `lumacryst gather`"
            )
        start, stop, step = self._range(frame, len(reader))
        try:
            positions, cells, numbers = reader.positions(start, stop, step)
            out, report = process(
                positions, cells,
                pbc=tuple(bool(v) for v in s.pbc), masses=s.to_ase().get_masses(),
                unwrap_jumps=bool(self.unwrap), centre=bool(self.centre),
                window=int(self.window), average=bool(self.average),
            )  # fmt: skip
        except (TrajectoryToolError, ValueError) as error:
            raise StepError(str(error)) from error
        atoms = s.to_ase()
        if len(out[0]) != len(atoms):
            raise StepError(
                f"frame {frame} has {len(atoms)} atoms but the frames used have "
                f"{len(out[0])}; a trajectory whose atom count changes cannot be "
                "processed this way"
            )
        which = 0 if self.average else int(np.argmin(np.abs(numbers - frame)))
        atoms.set_positions(out[which])
        built = _rebuild(data, atoms)
        return built.replace(metadata={**built.metadata, "trajectory": report.summary()})

    def _range(self, frame: int, total: int) -> tuple[int, int, int]:
        """Which frames this correction needs: all of them, or a window."""
        if self.average or self.unwrap or self.centre:
            return 0, total, 1  # unwrapping and drift are measured from the start
        half = max(int(self.window) // 2, 0)
        return max(0, frame - half), min(total, frame + half + 1), 1

    def python(self):
        return [
            "from lumacryst.analysis.trajectory_tools import process",
            "positions, cells, _frames = reader.positions()",
            f"positions, report = process(positions, cells, unwrap_jumps={bool(self.unwrap)!r},",
            f"                            centre={bool(self.centre)!r}, "
            f"window={int(self.window)}, average={bool(self.average)!r})",
        ]

    def describe(self):
        parts = []
        if self.unwrap:
            parts.append("unwrapped")
        if self.centre:
            parts.append("centre of mass held")
        if int(self.window) > 1:
            parts.append(f"smoothed over {int(self.window)}")
        if self.average:
            parts.append("time-averaged")
        return "Trajectory: " + (", ".join(parts) if parts else "unchanged")


@register_step
@dataclass(frozen=True)
class CarveNanocrystal(Step):
    """Carve a faceted nanocrystal out of the open crystal (B21).

    The facet distances follow Wulff's construction — each proportional to its surface
    energy — so with equal energies this gives the shape bounded by those planes, and
    with real energies the equilibrium habit.
    """

    type_name: ClassVar[str] = "carve_nanocrystal"
    facets: tuple[tuple[int, int, int], ...] = ((1, 1, 1), (1, 0, 0))
    energies: tuple[float, ...] = (1.0, 1.15)
    size: float = 20.0
    stoichiometric: bool = False

    def __post_init__(self):
        object.__setattr__(self, "facets",
                           tuple(tuple(int(v) for v in f) for f in self.facets))  # fmt: skip
        object.__setattr__(self, "energies", tuple(float(v) for v in self.energies))

    def apply(self, data):
        from lumacryst.builders.wulff import WulffError, nanocrystal

        s = _structure(data)
        if not s.has_cell:
            raise StepError("carving a nanocrystal needs a periodic crystal")
        try:
            atoms, report = nanocrystal(
                s, facets=self.facets, energies=self.energies, size=float(self.size),
                stoichiometric=bool(self.stoichiometric),
            )  # fmt: skip
        except WulffError as error:
            raise StepError(str(error)) from error
        out = _rebuild(data, atoms, magnetism=None)
        return out.replace(metadata={**out.metadata, "nanocrystal": report.summary()})

    def python(self):
        return [
            "from lumacryst.builders.wulff import nanocrystal",
            f"atoms, report = nanocrystal(atoms, facets={self.facets!r},",
            f"                            energies={self.energies!r}, size={float(self.size)!r})",
        ]

    def describe(self):
        shown = ", ".join("(" + " ".join(str(v) for v in f) + ")" for f in self.facets[:3])
        return f"Nanocrystal {float(self.size):g} Å: {shown}"


@register_step
@dataclass(frozen=True)
class BuildPolycrystal(Step):
    """Fill a box with randomly oriented grains of the open crystal (B26).

    The seed is part of the step, so a project reopened later has the polycrystal it
    was saved with rather than a fresh set of grains.
    """

    type_name: ClassVar[str] = "build_polycrystal"
    size: float = 40.0
    grains: int = 8
    seed: int = 0
    merge: float = 0.0
    #: More phases (R55): each (formula, crystal structure, a in Å, volume fraction);
    #: the open crystal is the first phase and takes the rest.
    phases: tuple = ()
    relationship: str = "random"

    def __post_init__(self):
        object.__setattr__(self, "phases", tuple(
            (str(n), str(k), float(a), float(f)) for n, k, a, f in self.phases))  # fmt: skip

    def _phase_args(self):
        return [((n, k, a), f) for n, k, a, f in self.phases]

    def apply(self, data):
        from lumacryst.builders.polycrystal import (
            PolycrystalError,
            phase_polycrystal,
            polycrystal,
        )  # fmt: skip

        s = _structure(data)
        if not s.has_cell:
            raise StepError("a polycrystal is built from a periodic crystal")
        merge = float(self.merge) if self.merge else None
        try:
            if self.phases:
                atoms, report = phase_polycrystal(
                    s, phases=self._phase_args(), size=float(self.size), grains=int(self.grains),
                    seed=int(self.seed), relationship=self.relationship, merge=merge,
                )  # fmt: skip
            else:
                atoms, report = polycrystal(s, size=float(self.size), grains=int(self.grains),
                                            seed=int(self.seed), merge=merge)  # fmt: skip
        except PolycrystalError as error:
            raise StepError(str(error)) from error
        out = _rebuild(data, atoms, magnetism=None)
        return out.replace(metadata={**out.metadata, "polycrystal": report.summary()})

    def python(self):
        if self.phases:
            return [
                "from lumacryst.builders.polycrystal import phase_polycrystal",
                f"atoms, report = phase_polycrystal(atoms, phases={self._phase_args()!r}, "
                f"size={float(self.size)!r}, grains={int(self.grains)}, seed={int(self.seed)}, "
                f"relationship={self.relationship!r})",
            ]
        return [
            "from lumacryst.builders.polycrystal import polycrystal",
            f"atoms, report = polycrystal(atoms, size={float(self.size)!r}, "
            f"grains={int(self.grains)}, seed={int(self.seed)})",
        ]

    def describe(self):
        text = f"Polycrystal: {int(self.grains)} grains in {float(self.size):g} Å"
        if self.phases:
            text += ", " + ", ".join(f"{100 * f:.0f} % {n} ({k})" for n, k, _a, f in self.phases)
        return text


@register_step
@dataclass(frozen=True)
class BuildBicrystal(Step):
    """Two grains of the open crystal with flat boundaries, at any angle (B26):
    see ``builders.polycrystal.bicrystal``."""

    type_name: ClassVar[str] = "build_bicrystal"
    box: tuple[float, float, float] = (80.0, 40.0, 40.0)
    normal: str = "x"
    axis: str = "z"
    angle: float = 20.0
    symmetric: bool = True
    fit: bool = True
    merge: float = 0.0
    #: Rigid shift of the second grain's lattice, Å along the box axes.
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Lattice directions put along the rotation axis and across it first (or None).
    direction: tuple[int, int, int] | None = None
    reference: tuple[int, int, int] | None = None
    #: Fit the other sides in the boundary plane to a repeat of both grains (R36).
    coincident: bool = False
    #: A second crystal for the second grain (R36): empty for the same crystal.
    second_symbols: tuple = ()
    second_positions: tuple = ()
    second_cell: tuple = ()
    second_name: str = ""

    def __post_init__(self):
        object.__setattr__(self, "box", tuple(float(v) for v in self.box))
        object.__setattr__(self, "shift", tuple(float(v) for v in self.shift))
        for name in ("direction", "reference"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, tuple(int(v) for v in value))
        object.__setattr__(self, "second_symbols", tuple(str(v) for v in self.second_symbols))
        for name in ("second_positions", "second_cell"):
            rows = tuple(tuple(float(x) for x in row) for row in getattr(self, name))
            object.__setattr__(self, name, rows)

    def second(self):
        """The second grain's crystal as ase.Atoms, or None."""
        if not self.second_symbols:
            return None
        from ase import Atoms

        return Atoms(symbols=list(self.second_symbols), positions=self.second_positions,
                     cell=self.second_cell, pbc=True)  # fmt: skip

    def _arguments(self) -> dict:
        out = dict(box=self.box, normal=self.normal, axis=self.axis, angle=float(self.angle),
                   symmetric=bool(self.symmetric), fit=bool(self.fit),
                   merge=float(self.merge) if self.merge else None)  # fmt: skip
        if any(self.shift):
            out["shift"] = self.shift
        if self.direction is not None:
            out["direction"] = self.direction
            if self.reference is not None:
                out["reference"] = self.reference
        if self.coincident:
            out["coincident"] = True
        if self.second_symbols:
            out["second"] = self.second()
        return out

    def apply(self, data):
        from lumacryst.builders.polycrystal import PolycrystalError, bicrystal

        s = _structure(data)
        if not s.has_cell:
            raise StepError("a bicrystal is built from a periodic crystal")
        try:
            atoms, report = bicrystal(s, **self._arguments())
        except PolycrystalError as error:
            raise StepError(str(error)) from error
        out = _rebuild(data, atoms, magnetism=None)
        return out.replace(metadata={**out.metadata, "bicrystal": report.summary()})

    def python(self):
        arguments = {k: v for k, v in self._arguments().items() if k != "second"}
        lines = ["from lumacryst.builders.polycrystal import bicrystal"]
        if self.second_symbols:
            lines += [
                "from ase import Atoms",
                f"second = Atoms(symbols={list(self.second_symbols)!r}, "
                f"positions={[list(p) for p in self.second_positions]!r}, "
                f"cell={[list(c) for c in self.second_cell]!r}, pbc=True)",
            ]
        text = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
        if self.second_symbols:
            text += ", second=second"
        lines.append(f"atoms, report = bicrystal(atoms, {text})")
        return lines

    def describe(self):
        kind = "Twist" if self.axis == self.normal else "Tilt"
        about = self.axis
        if self.direction is not None:
            about = "[{} {} {}]".format(*self.direction)
        text = f"{kind} bicrystal: {float(self.angle):g}° about {about}"
        if self.second_symbols:
            text += f", second grain {self.second_name or 'another crystal'}"
        return text


@register_step
@dataclass(frozen=True)
class SetCell(Step):
    """Set the cell to given lengths and angles (B12): a, b, c in Å, alpha, beta,
    gamma in degrees. The cell keeps its orientation in space. With ``scale_atoms``
    the atoms keep their fractional coordinates (the crystal is strained); without,
    they keep their places in space (a box changed round the same atoms)."""

    type_name: ClassVar[str] = "set_cell"
    lengths: tuple[float, float, float] = (1.0, 1.0, 1.0)
    angles: tuple[float, float, float] = (90.0, 90.0, 90.0)
    scale_atoms: bool = True

    def __post_init__(self):
        object.__setattr__(self, "lengths", tuple(float(v) for v in self.lengths))
        object.__setattr__(self, "angles", tuple(float(v) for v in self.angles))

    def new_cell(self, cell) -> np.ndarray:
        from ase.cell import Cell

        if min(self.lengths) <= 0:
            raise StepError("the three lengths must be positive")
        alpha, beta, gamma = self.angles
        if not all(0 < v < 180 for v in self.angles) or not (
            alpha + beta + gamma < 360
            and alpha < beta + gamma
            and beta < alpha + gamma
            and gamma < alpha + beta
        ):
            raise StepError("no cell has these three angles")
        old = np.asarray(cell, float).reshape(3, 3)
        new = np.asarray(Cell.fromcellpar([*self.lengths, *self.angles]), float)
        if abs(float(np.linalg.det(old))) < 1e-9:
            return new
        # the same orientation as the cell it replaces: old = standard(old) @ turn
        standard = np.asarray(Cell.fromcellpar(Cell(old).cellpar()), float)
        turn = np.linalg.solve(standard, old)
        return new @ turn

    def apply(self, data):
        s = _structure(data)
        atoms = s.to_ase()
        if not s.has_cell and self.scale_atoms:
            raise StepError("there is no cell to scale the atoms with: untick that box")
        atoms.set_cell(self.new_cell(atoms.cell), scale_atoms=bool(self.scale_atoms and s.has_cell))
        if not s.has_cell:
            atoms.pbc = True
        return _rebuild(data, atoms)

    def python(self):
        a, b, c = self.lengths
        al, be, ga = self.angles
        return [
            "from lumacryst.pipeline.steps import SetCell",
            f"atoms.set_cell(SetCell(({a!r}, {b!r}, {c!r}), ({al!r}, {be!r}, {ga!r})).new_cell("
            f"atoms.cell), scale_atoms={bool(self.scale_atoms)!r})",
        ]

    def describe(self):
        a, b, c = self.lengths
        al, be, ga = self.angles
        return f"Cell: {a:g} × {b:g} × {c:g} Å, {al:g}° {be:g}° {ga:g}°"


@register_step
@dataclass(frozen=True)
class Wrap(Step):
    """Move atoms back into the unit cell along periodic directions (B14)."""

    type_name: ClassVar[str] = "wrap"

    def apply(self, data):
        s = _structure(data)
        if not s.has_cell:
            raise StepError("wrapping needs a unit cell")
        atoms = s.to_ase()
        atoms.wrap()
        return _rebuild(data, atoms)

    def python(self):
        return ["atoms.wrap()"]

    def describe(self):
        return "Wrap atoms into cell"


@register_step
@dataclass(frozen=True)
class AddAdsorbate(Step):
    """Place an adsorbate above an adsorption site (D07).

    ``position`` is the site, ``normal`` the direction away from the surface;
    the binding atom ends up at ``position + height * normal``.
    """

    type_name: ClassVar[str] = "add_adsorbate"
    species: str = "CO"
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    height: float = 1.8
    rotation: float = 0.0
    site: str = ""

    def __post_init__(self):
        object.__setattr__(self, "position", tuple(float(x) for x in self.position))
        object.__setattr__(self, "normal", tuple(float(x) for x in self.normal))
        object.__setattr__(self, "height", float(self.height))
        object.__setattr__(self, "rotation", float(self.rotation))

    def apply(self, data):
        from lumacryst.builders.adsorption import SUBSURFACE_KINDS, SiteError, place_adsorbate

        s = _structure(data)
        in_void = self.site in SUBSURFACE_KINDS  # an atom in a subsurface void (R46)
        if not (0.3 <= self.height <= 6.0 or (in_void and 0.0 <= self.height <= 6.0)):
            raise StepError("adsorbate height must be between 0.3 and 6 Å")
        if np.linalg.norm(self.normal) < 1e-6:
            raise StepError("the site normal is zero")
        try:
            atoms = place_adsorbate(
                s.to_ase(), self.species, self.position, self.normal, self.height, self.rotation
            )
        except SiteError as e:
            raise StepError(str(e)) from e
        return _rebuild(data, atoms)

    def describe(self):
        where = f" at {self.site} site" if self.site else ""
        return f"Add {self.species}{where}"


def _with_fixed(atoms, mask) -> None:
    from ase.constraints import FixAtoms

    others = [c for c in atoms.constraints if not isinstance(c, FixAtoms)]
    idx = np.flatnonzero(mask)
    atoms.set_constraint([*others, FixAtoms(indices=idx)] if len(idx) else others)


@register_step
@dataclass(frozen=True)
class CleaveSlab(Step):
    """Cut a slab from the current bulk crystal (D01)."""

    type_name: ClassVar[str] = "cleave_slab"
    miller: tuple[int, int, int] = (1, 1, 1)
    thickness: float = 10.0
    vacuum: float = 15.0
    termination: int = 0
    repeat: tuple[int, int] = (1, 1)
    conventional: bool = True
    #: "centre" (vacuum split above and below) or "bottom" (all the vacuum on top).
    #: Last, so projects saved before it existed read back as centred.
    position: str = "centre"
    #: Make the gap exactly ``vacuum`` instead of the generator's "at least". Off by
    #: default so that older projects rebuild the cell they were saved with; the
    #: Cleave Slab dialog turns it on.
    exact_vacuum: bool = False

    def apply(self, data):
        from lumacryst.builders.crystals import BuildError, cleave

        s = _structure(data)
        if not s.has_cell:
            raise StepError("cleaving needs a bulk crystal with a unit cell")
        try:
            atoms = cleave(s.to_ase(), self.miller, self.thickness, self.vacuum,
                           self.termination, self.repeat, self.conventional,
                           self.position, self.exact_vacuum)  # fmt: skip
        except BuildError as e:
            raise StepError(str(e)) from e
        return _rebuild(data, atoms)

    def describe(self):
        h, k, l = self.miller  # noqa: E741
        return f"Cleave ({h}{k}{l}) slab"


@register_step
@dataclass(frozen=True)
class SetVacuum(Step):
    """Set the vacuum gap along c, and where the slab sits in it (B14)."""

    type_name: ClassVar[str] = "set_vacuum"
    vacuum: float = 15.0
    #: "centre" (the vacuum split above and below) or "bottom" (the lowest atom at
    #: height 0 and all the vacuum above). Last, with a default, so steps saved
    #: before it existed read back as they were.
    position: str = "centre"

    def apply(self, data):
        from lumacryst.builders.crystals import place_slab

        s = _structure(data)
        if not s.has_cell:
            raise StepError("vacuum needs a unit cell")
        if not 0 <= self.vacuum <= 200:
            raise StepError("vacuum must be between 0 and 200 Å")
        if self.position not in ("centre", "bottom"):
            raise StepError('the slab goes at the "centre" or the "bottom" of the cell')
        atoms = s.to_ase()
        atoms.center(vacuum=self.vacuum / 2, axis=2)
        if self.position == "bottom":
            atoms = place_slab(atoms, "bottom")
        return _rebuild(data, atoms)

    def python(self):  # the gap is split between the two sides, as in apply()
        if self.position != "centre":
            return None  # moving the slab to the bottom is the step's own code
        return [f"atoms.center(vacuum={float(self.vacuum) / 2!r}, axis=2)"]

    def describe(self):
        where = ", slab at the bottom" if self.position == "bottom" else ""
        return f"Set vacuum to {self.vacuum:g} Å{where}"


@register_step
@dataclass(frozen=True)
class FixLayers(Step):
    """Fix the bottom ``layers`` atomic layers; 0 releases all fixed atoms (B13)."""

    type_name: ClassVar[str] = "fix_layers"
    layers: int = 2
    tolerance: float = 0.5

    def apply(self, data):
        from lumacryst.builders.crystals import layer_index

        s = _structure(data)
        if self.layers < 0:
            raise StepError("number of layers cannot be negative")
        atoms = s.to_ase()
        layer = layer_index(atoms, self.tolerance)
        if self.layers > layer.max() + 1:
            raise StepError(f"the structure has only {layer.max() + 1} layers")
        _with_fixed(atoms, layer < self.layers)
        return _rebuild(data, atoms)

    def describe(self):
        return "Release fixed atoms" if self.layers == 0 else f"Fix bottom {self.layers} layers"


@register_step
@dataclass(frozen=True)
class FixAtoms(Step):
    """Fix (or release) specific atoms (B13)."""

    type_name: ClassVar[str] = "fix_atoms"
    indices: tuple[int, ...] = ()
    fixed: bool = True

    def apply(self, data):
        s = _structure(data)
        idx = _check_indices(self.indices, len(s))
        atoms = s.to_ase()
        mask = s.fixed.copy()
        mask[idx] = self.fixed
        _with_fixed(atoms, mask)
        return _rebuild(data, atoms)

    def describe(self):
        verb = "Fix" if self.fixed else "Release"
        return f"{verb} {_plural(len(set(self.indices)), 'atom')}"


@register_step
@dataclass(frozen=True)
class Constrain(Step):
    """Constrain atoms to a line or a plane, or tie two together with a spring (B13).

    These are ASE's ``FixedLine``, ``FixedPlane`` and ``Hookean``: a relaxation run
    from the app honours them, and they travel with the structure to ASE.
    ``kind``: "line" (move only along ``direction``), "plane" (move only in the
    plane whose normal is ``direction``), "spring" (two atoms; pulled back with
    ``spring`` eV/Å² once further apart than ``length`` Å, 0 meaning their present
    distance) or "clear" (remove these constraints from the atoms, or from all
    atoms when none are given). Fixed atoms are a separate step and are untouched.
    """

    type_name: ClassVar[str] = "constrain"
    kind: str = "line"
    indices: tuple[int, ...] = ()
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    spring: float = 5.0
    length: float = 0.0

    KINDS: ClassVar[tuple[str, ...]] = ("line", "plane", "spring", "clear")

    def apply(self, data):
        from ase.constraints import FixedLine, FixedPlane, Hookean

        if self.kind not in self.KINDS:
            raise StepError(f"constraint must be one of {', '.join(self.KINDS)}")
        s = _structure(data)
        idx = _check_indices(self.indices, len(s)) if self.indices else np.zeros(0, int)
        chosen = {int(i) for i in idx}
        atoms = s.to_ase()
        if self.kind == "clear" and not chosen:
            chosen = set(range(len(atoms)))
        elif not chosen:
            raise StepError("select the atoms to constrain first")
        kept = []
        for c in atoms.constraints:  # take the chosen atoms out of what they had before
            if isinstance(c, FixedLine | FixedPlane) and self.kind != "spring":
                rest = [int(i) for i in np.atleast_1d(c.index) if int(i) not in chosen]
                if rest:
                    kept.append(type(c)(rest, c.dir))
            elif isinstance(c, Hookean) and self.kind in ("spring", "clear"):
                if not chosen.issuperset(int(i) for i in c.indices):
                    kept.append(c)
            else:
                kept.append(c)
        if self.kind in ("line", "plane"):
            d = np.asarray(self.direction, float)
            if d.shape != (3,) or not np.all(np.isfinite(d)) or np.linalg.norm(d) < 1e-9:
                raise StepError("the direction needs three numbers that are not all zero")
            make = FixedLine if self.kind == "line" else FixedPlane
            kept.append(make(sorted(chosen), d / np.linalg.norm(d)))
        elif self.kind == "spring":
            if len(chosen) != 2:
                raise StepError("a spring joins exactly two atoms")
            if not 0 < self.spring <= 1000:
                raise StepError("the spring constant must be between 0 and 1000 eV/Å²")
            a, b = sorted(chosen)
            length = float(self.length) or float(atoms.get_distance(a, b, mic=atoms.cell.rank == 3))
            if length <= 0:
                raise StepError("the spring's length must be positive")
            kept.append(Hookean(a, b, float(self.spring), length))
        atoms.set_constraint(kept)
        return _rebuild(data, atoms)

    def describe(self):
        n = _plural(len(set(self.indices)), "atom")
        if self.kind == "clear":
            return f"Remove constraints from {n if self.indices else 'all atoms'}"
        if self.kind == "spring":
            return "Spring between 2 atoms"
        x, y, z = (f"{v:g}" for v in self.direction)
        what = "to a line along" if self.kind == "line" else "to the plane normal to"
        return f"Constrain {n} {what} [{x} {y} {z}]"


@register_step
@dataclass(frozen=True)
class DensityDifference(Step):
    """Add other volumetric files to the current grid with weights, e.g. AB − A − B
    (F03). The result becomes the first channel, named "difference"."""

    type_name: ClassVar[str] = "density_difference"
    files: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()  # one per file; empty = all −1
    channel: str = ""  # of the current grid; default its first

    def apply(self, data):
        from lumacryst.analysis.difference import GridMismatch, difference
        from lumacryst.core.data import VolumetricGrid
        from lumacryst.io.volumetric import VolumetricReadError, read_volumetric

        base = data.volumetric
        if base is None:
            raise StepError("there is no volumetric data to subtract from")
        if not self.files:
            raise StepError("no files to combine")
        grids = []
        for f in self.files:
            try:
                grids.append(read_volumetric(f)[1])
            except VolumetricReadError as e:
                raise StepError(str(e)) from e
        channel = self.channel or base.names[0]
        if channel not in base.channels:
            raise StepError(f"no channel {channel!r}")
        weights = self.weights or (-1.0,) * len(self.files)
        try:
            diff, report = difference(base, grids, channel, weights,
                                      [Path(f).name for f in self.files])  # fmt: skip
        except (GridMismatch, ValueError) as e:
            raise StepError(str(e)) from e
        channels = {"difference": diff, **{k: v for k, v in base.channels.items()
                                           if k != "difference"}}  # fmt: skip
        units = {"difference": base.units.get(channel, ""), **base.units}
        grid = VolumetricGrid(channels, base.cell, base.origin, kind=base.kind, units=units,
                              periodic=base.periodic)  # fmt: skip
        return data.replace(volumetric=grid,
                            metadata={**data.metadata, "difference": report.text})  # fmt: skip

    def file_paths(self):
        return tuple(self.files)

    def relocate(self, mapping):
        from dataclasses import replace

        return replace(self, files=tuple(mapping.get(f, f) for f in self.files))

    def describe(self):
        n = len(self.files)
        return f"Density difference ({n} file{'s' if n != 1 else ''})"


@register_step
@dataclass(frozen=True)
class StandardCell(Step):
    """Primitive or conventional cell of the crystal (B04), found by spglib with the
    given tolerances. The lattice keeps its orientation and the atoms their positions
    (no idealisation). Fixed-atom flags and moments do not carry over."""

    type_name: ClassVar[str] = "standard_cell"
    kind: str = "primitive"
    symprec: float = 0.01
    angle_tolerance: float = 5.0

    def apply(self, data):
        from lumacryst.analysis.symmetry import standard_cell

        s = _structure(data)
        if not s.has_cell or not all(s.pbc):
            raise StepError("primitive and conventional cells need a 3D periodic crystal")
        try:
            atoms = standard_cell(s, self.kind, self.symprec, self.angle_tolerance)
        except ValueError as e:
            raise StepError(str(e)) from e
        return _rebuild(data, atoms, magnetism=None)

    def describe(self):
        return f"{self.kind.capitalize()} cell"


@register_step
@dataclass(frozen=True)
class Symmetrize(Step):
    """Move atoms and cell onto the exact symmetry found at ``symprec`` (C03): the
    cell setting and the atom order stay, only small moves are made."""

    type_name: ClassVar[str] = "symmetrize"
    symprec: float = 0.01

    def apply(self, data):
        from lumacryst.analysis.symmetry import symmetrize

        s = _structure(data)
        if not s.has_cell or not all(s.pbc):
            raise StepError("symmetrizing needs a 3D periodic crystal")
        try:
            atoms, moved = symmetrize(s, self.symprec)
        except Exception as e:  # spglib/ASE failures: report, change nothing
            raise StepError(f"could not symmetrize: {e}") from e
        if moved > 0.5:
            raise StepError(f"symmetrizing would move an atom by {moved:.2f} Å; use a smaller "
                            "tolerance")  # fmt: skip
        if s.fixed.any():
            from ase.constraints import FixAtoms as AseFix

            atoms.set_constraint(AseFix(mask=s.fixed))
        out = _rebuild(data, atoms)
        return out.replace(metadata={**out.metadata, "symmetrize": f"largest move "
                                     f"{moved:.4f} Å"})  # fmt: skip

    def describe(self):
        return f"Symmetrize ({self.symprec:g} Å)"


@register_step
@dataclass(frozen=True)
class AddAtoms(Step):
    """Insert atoms (B05) at Cartesian positions (Å), or fractional ones."""

    type_name: ClassVar[str] = "add_atoms"
    symbols: tuple[str, ...] = ()
    positions: tuple[tuple[float, float, float], ...] = ()
    fractional: bool = False

    def __post_init__(self):
        object.__setattr__(self, "symbols", tuple(str(s) for s in self.symbols))
        object.__setattr__(self, "positions",
                           tuple(tuple(float(x) for x in p) for p in self.positions))  # fmt: skip

    def apply(self, data):
        from ase import Atom
        from ase.data import atomic_numbers

        s = _structure(data)
        if not self.symbols or len(self.symbols) != len(self.positions):
            raise StepError("give one position per new atom")
        for sym in self.symbols:
            if sym not in atomic_numbers or sym == "X":
                raise StepError(f"{sym!r} is not an element")
        if self.fractional and not s.has_cell:
            raise StepError("fractional coordinates need a unit cell")
        atoms = s.to_ase()
        pos = np.array(self.positions, float)
        if self.fractional:
            pos = pos @ s.cell
        for sym, p in zip(self.symbols, pos, strict=True):
            atoms.append(Atom(sym, p))
        return _rebuild(data, atoms, magnetism=None)  # the new atoms' moments are unknown

    def python(self):
        if self.fractional:
            return None  # the positions depend on the cell
        return ["from ase import Atoms",
                f"atoms += Atoms({list(self.symbols)!r}, positions="
                f"{[list(p) for p in self.positions]!r})"]  # fmt: skip

    def describe(self):
        if len(set(self.symbols)) == 1:
            return f"Add {_plural(len(self.symbols), self.symbols[0] + ' atom')}"
        return f"Add {_plural(len(self.symbols), 'atom')}"


@register_step
@dataclass(frozen=True)
class TransformAtoms(Step):
    """Move atoms (B05, B28): x' = R (x − centre) + centre + shift. R is a rotation or
    a reflection (orthogonal); ``label`` says which, for the history."""

    type_name: ClassVar[str] = "transform_atoms"
    indices: tuple[int, ...] = ()
    rotation: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # row-major
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    label: str = "Move"

    def __post_init__(self):
        for name in ("rotation", "centre", "shift"):
            object.__setattr__(self, name, tuple(float(x) for x in getattr(self, name)))
        object.__setattr__(self, "indices", tuple(int(i) for i in self.indices))

    @property
    def matrix(self) -> np.ndarray:
        return np.array(self.rotation, float).reshape(3, 3)

    def apply(self, data):
        s = _structure(data)
        idx = np.unique(_check_indices(self.indices, len(s)))
        r = self.matrix
        if len(self.rotation) != 9 or not np.allclose(r @ r.T, np.eye(3), atol=1e-6):
            raise StepError("the transformation must be a rotation or a reflection")
        atoms = s.to_ase()
        pos = atoms.positions
        c = np.array(self.centre)
        pos[idx] = (pos[idx] - c) @ r.T + c + np.array(self.shift)
        atoms.positions = pos
        mag = data.magnetism  # same atoms, same order: moments stay (directions too)
        return _rebuild(data, atoms, magnetism=mag)

    def describe(self):
        return f"{self.label} {_plural(len(set(self.indices)), 'atom')}"


def rotation_matrix(axis, angle_deg: float) -> np.ndarray:
    """Right-handed rotation about ``axis`` by ``angle_deg`` (Rodrigues)."""
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-12:
        raise ValueError("the rotation axis is zero")
    a = a / n
    t = np.radians(angle_deg)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def mirror_matrix(normal) -> np.ndarray:
    """Reflection through the plane with this normal (Householder)."""
    n = np.asarray(normal, float)
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        raise ValueError("the mirror normal is zero")
    n = n / norm
    return np.eye(3) - 2 * np.outer(n, n)


@register_step
@dataclass(frozen=True)
class PointDefect(Step):
    """A vacancy, substitution or interstitial (B11).

    Vacancies and substitutions act on ``indices``; interstitials add ``element``
    at the Cartesian ``positions``. ``site`` names the site for the history, e.g.
    "O (4f)" or "octahedral".
    """

    type_name: ClassVar[str] = "point_defect"
    kind: str = "vacancy"  # vacancy | substitution | interstitial
    indices: tuple[int, ...] = ()
    element: str = ""
    positions: tuple[tuple[float, float, float], ...] = ()
    site: str = ""

    KINDS: ClassVar[tuple[str, ...]] = ("vacancy", "substitution", "interstitial")
    MIN_DISTANCE: ClassVar[float] = 0.5  # Å, for interstitials

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(int(i) for i in self.indices))
        object.__setattr__(self, "positions",
                           tuple(tuple(float(x) for x in p) for p in self.positions))  # fmt: skip

    def apply(self, data):
        from ase.data import atomic_numbers

        if self.kind not in self.KINDS:
            raise StepError(f"unknown defect kind {self.kind!r}")
        if self.kind != "vacancy" and (self.element not in atomic_numbers or self.element == "X"):
            raise StepError(f"{self.element!r} is not an element")
        if self.kind == "vacancy":
            return DeleteAtoms(self.indices).apply(data)
        if self.kind == "substitution":
            s = _structure(data)
            idx = _check_indices(self.indices, len(s))
            symbols = s.symbols
            if all(symbols[i] == self.element for i in idx):
                raise StepError(f"these atoms are already {self.element}")
            return SetElement(tuple(idx), self.element).apply(data)
        s = _structure(data)
        if not self.positions:
            raise StepError("give a position for the interstitial")
        if len(s):
            from ase.geometry import get_distances

            pbc = s.pbc if s.has_cell else False
            cell = s.cell if s.has_cell else None
            _, d = get_distances(np.array(self.positions), s.positions, cell=cell, pbc=pbc)
            if d.min() < self.MIN_DISTANCE:
                raise StepError(f"an interstitial would be {d.min():.2f} Å from an atom")
        return AddAtoms((self.element,) * len(self.positions), self.positions).apply(data)

    def describe(self):
        n = len(self.positions) if self.kind == "interstitial" else len(set(self.indices))
        times = f" ×{n}" if n > 1 else ""
        at = f" ({self.site})" if self.site else ""
        if self.kind == "vacancy":
            return f"Vacancy{times}{at}"
        if self.kind == "substitution":
            return f"Substitute {self.element}{times}{at}"
        return f"{self.element} interstitial{times}{at}"


@register_step
@dataclass(frozen=True)
class BondRules(Step):
    """How bonds are found (E04): covalent factor, element pairs, hydrogen bonds.

    The rule is kept with the data, so later edits and other frames of a trajectory
    use it too, and it is saved in the project.
    """

    type_name: ClassVar[str] = "bond_rules"
    factor: float = 1.15
    min_distance: float = 0.4
    include_metal_metal: bool | None = None
    #: (element, element, shortest, longest) in Å; these override the covalent rule.
    pairs: tuple[tuple[str, str, float, float], ...] = ()
    hydrogen_bonds: bool = False
    hydrogen_max: float = 2.5
    hydrogen_angle: float = 120.0

    def __post_init__(self):
        object.__setattr__(
            self,
            "pairs",
            tuple((str(a), str(b), float(lo), float(hi)) for a, b, lo, hi in self.pairs),
        )

    def rule(self) -> BondRule:
        from lumacryst.analysis.bonding import PairRule

        if self.factor <= 0:
            raise StepError("the covalent factor must be positive")
        if not 0 <= self.hydrogen_angle <= 180:
            raise StepError("the hydrogen-bond angle must be between 0° and 180°")
        for a, b, lo, hi in self.pairs:
            if hi < lo:
                raise StepError(f"{a}–{b}: the longest distance is shorter than the shortest")
        return BondRule(
            factor=self.factor, min_distance=self.min_distance,
            include_metal_metal=self.include_metal_metal,
            pairs=tuple(PairRule(a, b, lo, hi) for a, b, lo, hi in self.pairs),
            hydrogen_bonds=self.hydrogen_bonds, hydrogen_max=self.hydrogen_max,
            hydrogen_angle=self.hydrogen_angle,
        )  # fmt: skip

    def apply(self, data):
        rule = self.rule()
        s = _structure(data)
        meta = dict(data.metadata)
        meta["bond_rule"] = rule.to_dict()
        # the user asked for these bonds, so the automatic size limit does not apply
        return data.replace(bonds=detect_bonds(s, rule, max_atoms=None), metadata=meta)

    def describe(self):
        bits = []
        if self.pairs:
            bits.append(_plural(len(self.pairs), "pair"))
        if self.hydrogen_bonds:
            bits.append("hydrogen bonds")
        if self.include_metal_metal:
            bits.append("metal–metal")
        return "Bond rules" + (f" ({', '.join(bits)})" if bits else f" (×{self.factor:g})")


@register_step
@dataclass(frozen=True)
class SetProperty(Step):
    """Give the atoms a per-atom property (A12): one value for the chosen atoms, or a
    whole column imported from a file."""

    type_name: ClassVar[str] = "set_property"
    name: str = ""
    values: tuple[float, ...] = ()
    indices: tuple[int, ...] = ()  # empty = every atom
    unit: str = ""

    RESERVED: ClassVar[tuple[str, ...]] = ("positions", "numbers", "momenta")
    MAX_ATOMS: ClassVar[int] = 200_000  # the values are stored in the project file

    def __post_init__(self):
        object.__setattr__(self, "values", tuple(float(v) for v in self.values))
        object.__setattr__(self, "indices", tuple(int(i) for i in self.indices))

    def apply(self, data):
        s = _structure(data)
        name = self.name.strip()
        if not name:
            raise StepError("give the property a name")
        if name in self.RESERVED:
            raise StepError(f"{name!r} is part of the structure itself; use another name")
        if not self.values:
            raise StepError("give at least one value")
        if len(s) > self.MAX_ATOMS:
            raise StepError(f"too many atoms for a stored property (over {self.MAX_ATOMS})")
        atoms = s.to_ase()
        current = atoms.arrays.get(name)
        column = (np.array(current, float).reshape(len(s), -1)[:, 0] if current is not None
                  else np.zeros(len(s)))  # fmt: skip
        values = np.array(self.values, float)
        if self.indices:
            idx = _check_indices(self.indices, len(s))
            if len(values) not in (1, len(idx)):
                raise StepError(f"give one value or {len(idx)} of them")
            column[idx] = values
        else:
            if len(values) != len(s):
                raise StepError(f"give one value per atom ({len(s)}), got {len(values)}")
            column = values
        atoms.set_array(name, column, float)
        return _rebuild(data, atoms)

    def describe(self):
        if self.indices:
            return f"Set {self.name} on {_plural(len(set(self.indices)), 'atom')}"
        return f"Property {self.name} for {_plural(len(self.values), 'atom')}"


@register_step
@dataclass(frozen=True)
class RemoveProperty(Step):
    """Drop a per-atom property (A12)."""

    type_name: ClassVar[str] = "remove_property"
    name: str = ""

    def apply(self, data):
        s = _structure(data)
        atoms = s.to_ase()
        if self.name not in atoms.arrays:
            raise StepError(f"this structure has no property {self.name!r}")
        del atoms.arrays[self.name]
        return _rebuild(data, atoms)

    def describe(self):
        return f"Remove {self.name}"


@register_step
@dataclass(frozen=True)
class Strain(Step):
    """Deform the cell (B12): ``cell' = cell (I + ε)``, with the atoms carried along.

    ``voigt`` is the strain tensor as fractions (not percent) in Voigt order
    (εxx, εyy, εzz, εyz, εxz, εxy); the shear components are engineering shears.
    """

    type_name: ClassVar[str] = "strain"
    voigt: tuple[float, float, float, float, float, float] = (0.0,) * 6
    scale_atoms: bool = True

    def __post_init__(self):
        object.__setattr__(self, "voigt", tuple(float(v) for v in self.voigt))

    def matrix(self) -> np.ndarray:
        if len(self.voigt) != 6:
            raise StepError("give six strain components")
        e = np.asarray(self.voigt, float)
        return np.array([[1 + e[0], e[5] / 2, e[4] / 2],
                         [e[5] / 2, 1 + e[1], e[3] / 2],
                         [e[4] / 2, e[3] / 2, 1 + e[2]]])  # fmt: skip

    def apply(self, data):
        s = _structure(data)
        if not s.has_cell:
            raise StepError("straining needs a unit cell")
        f = self.matrix()
        if np.linalg.det(f) <= 0:
            raise StepError("this strain would turn the cell inside out")
        atoms = s.to_ase()
        atoms.set_cell(np.asarray(atoms.cell) @ f, scale_atoms=self.scale_atoms)
        return _rebuild(data, atoms)

    def python(self):
        return ["import numpy as np",
                f"strain = np.array({self.matrix().round(10).tolist()})",
                f"atoms.set_cell(np.asarray(atoms.cell) @ strain, "
                f"scale_atoms={self.scale_atoms})"]  # fmt: skip

    def describe(self):
        e = np.asarray(self.voigt, float) * 100
        if np.allclose(e[:3], e[0]) and not np.any(e[3:]):
            return f"Strain {e[0]:+.3g} %"
        shown = ", ".join(f"{v:+.3g}" for v in e if v) or "0"
        return f"Strain ({shown} %)"


@register_step
@dataclass(frozen=True)
class SortAtoms(Step):
    """Put the atoms in order (B15): by element, or along an axis."""

    type_name: ClassVar[str] = "sort_atoms"
    key: str = "element"  # element | x | y | z | a | b | c
    reverse: bool = False

    KEYS: ClassVar[tuple[str, ...]] = ("element", "x", "y", "z", "a", "b", "c")

    def order(self, structure) -> np.ndarray:
        if self.key not in self.KEYS:
            raise StepError(f"unknown order {self.key!r}; choose from {', '.join(self.KEYS)}")
        if self.key == "element":
            keys = (np.asarray(structure.numbers), np.arange(len(structure)))
        elif self.key in "xyz":
            axis = "xyz".index(self.key)
            keys = (np.asarray(structure.positions)[:, axis], np.arange(len(structure)))
        else:
            if not structure.has_cell:
                raise StepError("sorting along a, b or c needs a unit cell")
            axis = "abc".index(self.key)
            frac = structure.to_ase().get_scaled_positions(wrap=False)
            keys = (frac[:, axis], np.arange(len(structure)))
        idx = np.lexsort(keys[::-1])
        return idx[::-1] if self.reverse else idx

    def apply(self, data):
        s = _structure(data)
        atoms = s.to_ase()[self.order(s).tolist()]
        return _rebuild(data, atoms)

    def python(self):
        if self.key != "element":
            return None  # the order depends on the positions; keep it ours
        return ["import numpy as np",
                f"atoms = atoms[np.argsort(atoms.numbers, kind='stable')"
                f"{'[::-1]' if self.reverse else ''}]"]  # fmt: skip

    def describe(self):
        return f"Sort by {self.key}" + (" (reversed)" if self.reverse else "")


@register_step
@dataclass(frozen=True)
class RemoveDuplicates(Step):
    """Drop atoms that sit on top of one another (B15), periodic images included.

    Of each group only the first atom is kept; with ``same_element`` only atoms of
    the same element count as duplicates.
    """

    type_name: ClassVar[str] = "remove_duplicates"
    tolerance: float = 0.1  # Å
    same_element: bool = True

    def duplicates(self, structure) -> np.ndarray:
        from lumacryst.core.neighbors import neighbor_list

        if self.tolerance <= 0:
            raise StepError("the tolerance must be positive")
        atoms = structure.to_ase()
        if not structure.has_cell:
            atoms.pbc = False
        if len(atoms) < 2:
            return np.zeros(0, dtype=np.int64)
        i, j = neighbor_list("ij", atoms, float(self.tolerance))
        numbers = np.asarray(structure.numbers)
        keep_pair = i < j
        if self.same_element:
            keep_pair &= numbers[i] == numbers[j]
        drop: set[int] = set()
        for a, b in zip(i[keep_pair], j[keep_pair], strict=True):
            if int(a) not in drop:
                drop.add(int(b))
        return np.array(sorted(drop), dtype=np.int64)

    def apply(self, data):
        s = _structure(data)
        drop = self.duplicates(s)
        if not len(drop):
            raise StepError(f"no atoms are within {self.tolerance:g} Å of one another")
        return DeleteAtoms(tuple(int(i) for i in drop)).apply(data)

    def describe(self):
        return f"Remove duplicates (within {self.tolerance:g} Å)"


@register_step
@dataclass(frozen=True)
class OrientCrystal(Step):
    """Cut a new cell whose vectors are the given lattice directions (B27).

    Each of ``a``, ``b``, ``c`` is a direction [u v w] in the current lattice; the
    new cell is built from the bulk, so the crystal is the same one seen along other
    axes. ``standard_orientation`` turns it so that a lies along x and b in the xy
    plane, which is what plane-wave codes expect.
    """

    type_name: ClassVar[str] = "orient"
    a: tuple[float, float, float] = (1.0, 0.0, 0.0)
    b: tuple[float, float, float] = (0.0, 1.0, 0.0)
    c: tuple[float, float, float] = (0.0, 0.0, 1.0)
    standard_orientation: bool = True
    tolerance: float = 0.01

    def apply(self, data):
        from lumacryst.builders.orient import recut

        s = _structure(data)
        if not s.has_cell:
            raise StepError("orienting needs a unit cell")
        vectors = np.array([self.a, self.b, self.c], float)
        if abs(np.linalg.det(vectors)) < 1e-9:
            raise StepError("the three directions must not lie in one plane")
        if np.linalg.det(vectors) < 0:
            raise StepError("the three directions are left-handed; swap two of them")
        try:
            atoms = recut(s.to_ase(), self.a, self.b, self.c, self.tolerance)
        except (ValueError, RuntimeError, IndexError) as e:
            raise StepError(f"cannot cut this cell: {e}") from None
        if not len(atoms):
            raise StepError("the new cell came out empty; check the directions")
        if self.standard_orientation:
            # a along x, b in the xy plane. The atoms turn with the cell (same
            # fractional coordinates): with scale_atoms=False only the cell turned,
            # so a slab whose a was not along x already (one from Cleave Slab) got
            # atoms folded onto each other by the wrap (25 Dec report).
            atoms.set_cell(atoms.cell.standard_form()[0], scale_atoms=True)
            atoms.wrap()
        return _rebuild(data, atoms)

    def python(self):
        vectors = np.array([self.a, self.b, self.c], float)
        if np.allclose(vectors, np.round(vectors)) and np.linalg.det(vectors) > 0:
            matrix = np.round(vectors).astype(int).tolist()
            lines = ["from ase.build import make_supercell",
                     f"atoms = make_supercell(atoms, {matrix}, wrap=True)"]  # fmt: skip
        else:
            lines = ["from ase.build import cut",
                     f"atoms = cut(atoms, a={self.a}, b={self.b}, c={self.c}, "
                     f"tolerance={self.tolerance!r})"]  # fmt: skip
        if self.standard_orientation:
            lines += [
                "atoms.set_cell(atoms.cell.standard_form()[0], scale_atoms=True)",
                "atoms.wrap()",
            ]
        return lines

    def describe(self):
        def text(v):
            return "[" + " ".join(f"{x:g}" for x in v) + "]"

        return f"Orient a {text(self.a)}, b {text(self.b)}, c {text(self.c)}"


@register_step
@dataclass(frozen=True)
class Passivate(Step):
    """Cap dangling bonds with hydrogen (B25).

    An atom is short of neighbours when it has fewer than the most any atom of that
    element has in this structure; a hydrogen goes where the missing neighbours
    would have been. Useful on a wire, a ribbon, a cluster or a slab that is about
    to be handed to a molecular code.
    """

    type_name: ClassVar[str] = "passivate"
    element: str = "H"
    bond: float = 0.0  # Å; 0 means the usual length for the element being capped
    slack: float = 0.45  # Å beyond the covalent radii that still counts as a bond

    def apply(self, data):
        from lumacryst.builders.lowdim import passivate

        s = _structure(data)
        if len(s) == 0:
            raise StepError("there are no atoms to cap")
        atoms = passivate(s.to_ase(), self.element, self.bond or None, self.slack)
        if len(atoms) == len(s):
            raise StepError("every atom already has as many neighbours as its element does")
        return _rebuild(data, atoms)

    def describe(self):
        return f"Cap dangling bonds with {self.element}"


@register_step
@dataclass(frozen=True)
class Reconstruct(Step):
    """Reconstruct the top layer of a slab (D24): remove every other row (the missing
    row of Au, Pt and Ir(110)), or pair the rows into dimers (Si and Ge(100))."""

    type_name: ClassVar[str] = "reconstruct"
    kind: str = "missing_row"
    across: int = -1  # in-plane axis the rows are counted across; −1 = chosen for you
    bond: float = 0.0  # Å, dimer bond; 0 = the shortest bond in the structure
    both_faces: bool = False

    def apply(self, data):
        from lumacryst.builders.reconstruct import ReconstructError, reconstruct

        s = _structure(data)
        if not s.has_cell:
            raise StepError("a reconstruction needs a slab in a cell")
        try:
            atoms, _count = reconstruct(s.to_ase(), self.kind, self.across, self.bond,
                                        self.both_faces)  # fmt: skip
        except ReconstructError as e:
            raise StepError(str(e)) from e
        return _rebuild(data, atoms)

    def describe(self):
        what = "Missing-row" if self.kind == "missing_row" else "Dimer-row"
        return f"{what} reconstruction" + (" (both faces)" if self.both_faces else "")


@register_step
@dataclass(frozen=True)
class SpinSpiral(Step):
    """A spin cycloid or helix: the supercell that carries it, with a moment on each
    magnetic atom (L05). See :mod:`lumacryst.builders.spin_spiral`."""

    type_name: ClassVar[str] = "spin_spiral"
    k: tuple[float, float, float] = (0.25, 0.0, 0.0)  # reciprocal-lattice units
    kind: str = "cycloid"  # "cycloid", "helix" or "plane"
    axis: tuple[int, int, int] = (0, 0, 1)  # [u v w]
    major: float = 1.0  # μB along e1
    minor: float | None = None  # μB along e2; None: the same (a circular spiral)
    phase: float = 0.0  # degrees
    elements: tuple[str, ...] = ()  # empty: the usual magnetic elements
    max_repeat: int = 8

    def build(self, data):
        from lumacryst.builders.spin_spiral import SpiralError, build_spiral

        try:
            return build_spiral(_structure(data), self.k, self.kind, self.axis, self.major,
                                self.minor, self.phase, self.elements or None,
                                self.max_repeat)  # fmt: skip
        except SpiralError as e:
            raise StepError(str(e)) from e

    def apply(self, data):
        result = self.build(data)
        return _rebuild(data, result.structure.to_ase(), magnetism=None)

    def describe(self):
        k = ", ".join(f"{x:g}" for x in self.k)
        return f"Spin {self.kind} k = ({k})"


@register_step
@dataclass(frozen=True)
class Rattle(Step):
    """Displace atoms at random (B31), e.g. to break a symmetry before a relaxation."""

    type_name: ClassVar[str] = "rattle"
    amplitude: float = 0.05  # Å, standard deviation
    seed: int = 0
    indices: tuple[int, ...] = ()  # empty = every atom

    def apply(self, data):
        s = _structure(data)
        if self.amplitude <= 0:
            raise StepError("the amplitude must be positive")
        atoms = s.to_ase()
        rng = np.random.default_rng(int(self.seed))
        shift = rng.normal(scale=float(self.amplitude), size=(len(atoms), 3))
        if self.indices:
            mask = np.zeros(len(atoms), bool)
            mask[_check_indices(self.indices, len(atoms))] = True
            shift[~mask] = 0.0
        atoms.positions = atoms.positions + shift
        return _rebuild(data, atoms)

    def python(self):
        if self.indices:
            return None  # ASE rattles every atom
        return [f"atoms.rattle(stdev={self.amplitude!r}, seed={int(self.seed)})"]

    def describe(self):
        what = _plural(len(set(self.indices)), "atom") if self.indices else "all atoms"
        return f"Rattle {what} by {self.amplitude:g} Å"


@register_step
@dataclass(frozen=True)
class Separate(Step):
    """Push apart atoms that are closer than ``min_distance`` (B31).

    Each pair that is too close is moved apart along the line between them, a few
    times over, which cleans up overlaps left by merging or pasting structures.
    """

    type_name: ClassVar[str] = "separate"
    min_distance: float = 0.8  # Å
    passes: int = 20

    def apply(self, data):
        from lumacryst.core.neighbors import neighbor_list

        s = _structure(data)
        if self.min_distance <= 0:
            raise StepError("the distance must be positive")
        atoms = s.to_ase()
        if not s.has_cell:
            atoms.pbc = False
        fixed = s.fixed
        moved = 0
        for _ in range(max(1, int(self.passes))):
            i, j, d, vec = neighbor_list("ijdD", atoms, float(self.min_distance))
            half = i < j
            i, j, d, vec = i[half], j[half], d[half], vec[half]
            if not len(i):
                break
            push = (float(self.min_distance) - d)[:, None] * 0.55
            direction = vec / np.maximum(d, 1e-9)[:, None]
            shift = np.zeros_like(atoms.positions)
            np.add.at(shift, i, -push * direction)
            np.add.at(shift, j, push * direction)
            shift[fixed] = 0.0
            atoms.positions = atoms.positions + shift
            moved = len(i)
        del moved  # the last pass may still leave pairs close in a crowded cell
        return _rebuild(data, atoms)

    def describe(self):
        return f"Separate atoms closer than {self.min_distance:g} Å"


@register_step
@dataclass(frozen=True)
class MergeStructures(Step):
    """Add another structure to this one (B30): stacked along an axis, or merged in.

    *stack* puts the second structure on top of the first along ``axis`` with a gap
    between them (ASE's ``stack``; the in-plane cells are averaged, so a small
    mismatch is strained away). *merge* keeps this cell and simply adds the other
    atoms, moved by ``offset``.
    """

    type_name: ClassVar[str] = "merge"
    path: str = ""
    mode: str = "stack"  # stack | merge
    axis: int = 2
    gap: float = 2.0  # Å between the two, when stacking
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)  # Å, when merging
    fractional_offset: bool = False
    max_strain: float = 0.5  # how much mismatch to strain away when stacking

    MODES: ClassVar[tuple[str, ...]] = ("stack", "merge")

    def file_paths(self):
        return (self.path,) if self.path else ()

    def relocate(self, mapping):
        return replace(self, path=mapping.get(self.path, self.path))

    def other(self):
        from lumacryst.io.readers import ReadError, read_structure

        if not self.path:
            raise StepError("choose a structure to add")
        try:
            return read_structure(self.path, bonds=False).structure.to_ase()
        except (ReadError, OSError, ValueError) as e:
            raise StepError(str(e)) from None

    def apply(self, data):
        s = _structure(data)
        if self.mode not in self.MODES:
            raise StepError(f"unknown mode {self.mode!r}")
        mine, other = s.to_ase(), self.other()
        if self.mode == "merge":
            shift = np.asarray(self.offset, float)
            if self.fractional_offset:
                if not s.has_cell:
                    raise StepError("a fractional offset needs a unit cell")
                shift = shift @ np.asarray(s.cell, float)
            other = other.copy()
            other.translate(shift)
            merged = mine + other
            merged.set_cell(mine.cell)
            merged.set_pbc(mine.pbc)
            return _rebuild(data, merged)

        import contextlib
        import io

        from ase.build import stack

        if not (s.has_cell and other.cell.rank == 3):
            raise StepError("stacking needs a unit cell in both structures")
        axis = int(self.axis)
        if axis not in (0, 1, 2):
            raise StepError("the axis must be a, b or c")
        try:  # ASE prints its optimiser's progress; keep it out of the log
            with contextlib.redirect_stdout(io.StringIO()):
                merged = stack(mine, other, axis=axis, distance=float(self.gap),
                               maxstrain=float(self.max_strain) or None)  # fmt: skip
        except (ValueError, RuntimeError) as e:
            raise StepError(f"cannot stack these cells: {e}") from None
        return _rebuild(data, merged)

    def python(self):
        read = f"other = read({self.path!r})"
        if self.mode == "merge":
            if self.fractional_offset:
                return None  # the offset depends on the cell
            return ["from ase.io import read", read,
                    f"other.translate({tuple(float(x) for x in self.offset)})",
                    "atoms = atoms + other"]  # fmt: skip
        return [
            "from ase.build import stack",
            "from ase.io import read",
            read,
            f"atoms = stack(atoms, other, axis={int(self.axis)}, "
            f"distance={float(self.gap)!r}, maxstrain={float(self.max_strain) or None!r})",
        ]

    def describe(self):
        name = Path(self.path).name if self.path else "a structure"
        if self.mode == "merge":
            return f"Merge {name}"
        return f"Stack {name} along {'abc'[int(self.axis) % 3]}"


@register_step
@dataclass(frozen=True)
class ResolveDisorder(Step):
    """Turn partly occupied or mixed sites into ordinary atoms (A02).

    *majority* keeps the commonest element of each site and every atom; *random*
    draws an element for each site with the occupancies as probabilities, so a site
    that is 25 % empty has a one-in-four chance of losing its atom — a quick random
    alloy. Either way the structure afterwards is ordered and can be written out for
    a calculation.
    """

    type_name: ClassVar[str] = "resolve_disorder"
    mode: str = "majority"  # majority | random
    seed: int = 0

    MODES: ClassVar[tuple[str, ...]] = ("majority", "random")

    def apply(self, data):
        from lumacryst.io.occupancy import sites_from

        if self.mode not in self.MODES:
            raise StepError(f"unknown way to resolve disorder: {self.mode!r}")
        s = _structure(data)
        sites = sites_from(data.metadata)
        if not sites:
            raise StepError("this structure has no partly occupied or mixed sites")
        atoms = s.to_ase()
        symbols = list(atoms.symbols)
        drop = []
        if self.mode == "random":
            rng = np.random.default_rng(int(self.seed))
            for i, site in sorted(sites.items()):
                if i >= len(atoms):
                    continue
                names = [sym for sym, _ in site.species] + ["vacancy"]
                weights = [frac for _, frac in site.species] + [max(0.0, 1 - site.total)]
                total = sum(weights)
                chosen = rng.choice(names, p=[w / total for w in weights])
                if chosen == "vacancy":
                    drop.append(i)
                else:
                    symbols[i] = chosen
        else:
            for i, site in sorted(sites.items()):
                if i < len(atoms):
                    symbols[i] = site.majority
        atoms.symbols = symbols
        if drop:
            del atoms[drop]
        meta = dict(data.metadata)
        meta.pop("occupancy", None)
        meta.pop("warning", None)
        return _rebuild(data.replace(metadata=meta), atoms)

    def describe(self):
        return ("Resolve disorder (majority)" if self.mode == "majority"
                else f"Resolve disorder (random, seed {self.seed})")  # fmt: skip


@register_step
@dataclass(frozen=True)
class SetStructure(Step):
    """Replace the structure with one given outright (O01): the console's edits.

    The console hands back plain ``ase.Atoms``, which no other step can express, so
    the atoms themselves are the step's parameters. That keeps a console edit on the
    same footing as every other edit: undoable, replayed on each frame of a
    trajectory, saved in a project and written out by the Python export.

    A snapshot of a very large structure would make a step heavier than the file it
    came from, so above ``LIMIT`` atoms the step refuses and the console says to work
    on a file instead.
    """

    type_name: ClassVar[str] = "set_structure"
    #: Atoms above which a snapshot is refused.
    LIMIT: ClassVar[int] = 200_000

    symbols: tuple[str, ...] = ()
    positions: tuple[tuple[float, float, float], ...] = ()
    cell: tuple[tuple[float, float, float], ...] = ()
    pbc: tuple[bool, bool, bool] = (False, False, False)
    #: What the user did, for the undo label.
    label: str = "Console edit"

    def __post_init__(self):
        object.__setattr__(self, "symbols", tuple(str(s) for s in self.symbols))
        object.__setattr__(self, "positions",
                           tuple(tuple(float(x) for x in p) for p in self.positions))  # fmt: skip
        object.__setattr__(self, "cell",
                           tuple(tuple(float(x) for x in row) for row in self.cell))  # fmt: skip
        object.__setattr__(self, "pbc", tuple(bool(p) for p in self.pbc))

    @classmethod
    def of(cls, atoms, label: str = "Console edit") -> SetStructure:
        """The step that reproduces ``atoms``."""
        if len(atoms) > cls.LIMIT:
            raise StepError(
                f"{len(atoms)} atoms is too many to keep in the history "
                f"(limit {cls.LIMIT}); save them to a file and open it instead"
            )
        return cls(
            symbols=tuple(str(s) for s in atoms.symbols),
            positions=tuple(tuple(float(x) for x in p) for p in atoms.positions),
            cell=tuple(tuple(float(x) for x in row) for row in np.asarray(atoms.cell)),
            pbc=tuple(bool(p) for p in atoms.pbc),
            label=str(label),
        )

    def apply(self, data):
        from ase import Atoms
        from ase.data import atomic_numbers

        if len(self.symbols) != len(self.positions):
            raise StepError("give one position per atom")
        for sym in set(self.symbols):
            if sym not in atomic_numbers or sym == "X":
                raise StepError(f"{sym!r} is not an element")
        atoms = Atoms(
            symbols=list(self.symbols),
            positions=np.array(self.positions, float).reshape(-1, 3),
            cell=np.array(self.cell, float).reshape(3, 3) if self.cell else None,
            pbc=self.pbc,
        )
        # the atoms are wholly new: no moments, grid or bands can be assumed to fit
        return _rebuild(data, atoms, magnetism=None)

    def python(self):
        return ["from ase import Atoms",
                f"atoms = Atoms(symbols={list(self.symbols)!r}, "
                f"positions={[list(p) for p in self.positions]!r}, "
                f"cell={[list(r) for r in self.cell]!r}, pbc={list(self.pbc)!r})"]  # fmt: skip

    def describe(self):
        return self.label or "Console edit"


@register_step
@dataclass(frozen=True)
class Center(Step):
    """Put the atoms in the middle of the cell, or of their own box (B14).

    Three things are called centring and they are not the same:

    * **in the cell** — the atoms are moved so that their centre sits at the middle of
      the cell that is already there. The cell does not change. This is what a user
      wants for a molecule that was written at the origin and now straddles a face.
    * **about the origin** — the centre of the atoms goes to (0, 0, 0), which is what
      a cluster wants before it is rotated.
    * **with vacuum** — a new cell is fitted around the atoms with a gap on every
      side, which is :class:`SetVacuum`'s job along c; here it is all three axes.

    ``axes`` says which directions to work on, so a slab can be centred in a and b
    while its c is left alone.
    """

    type_name: ClassVar[str] = "center"
    #: "cell", "origin" or "vacuum".
    about: str = "cell"
    #: Gap on each side when ``about`` is "vacuum", in Å.
    vacuum: float = 10.0
    axes: tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self):
        object.__setattr__(self, "about", str(self.about))
        object.__setattr__(self, "axes", tuple(bool(a) for a in self.axes))

    def _which(self) -> tuple[int, ...]:
        return tuple(k for k, on in enumerate(self.axes) if on)

    def apply(self, data):
        s = _structure(data)
        which = self._which()
        if not which:
            raise StepError("choose at least one direction to centre along")
        if self.about not in ("cell", "origin", "vacuum"):
            raise StepError(f"{self.about!r} is not a way to centre (cell, origin, vacuum)")
        if self.about in ("cell", "vacuum") and not s.has_cell and self.about == "cell":
            raise StepError("centring in the cell needs a unit cell")
        if self.about == "vacuum" and not 0 <= self.vacuum <= 200:
            raise StepError("vacuum must be between 0 and 200 Å")
        atoms = s.to_ase()
        if self.about == "origin":
            middle = atoms.get_positions().mean(axis=0)
            shift = np.zeros(3)
            shift[list(which)] = -middle[list(which)]
            atoms.translate(shift)
        else:
            axis = which[0] if len(which) == 1 else tuple(which)
            if self.about == "vacuum":
                atoms.center(vacuum=float(self.vacuum), axis=axis)
            else:
                atoms.center(axis=axis)
        return _rebuild(data, atoms)

    def python(self):
        which = self._which()
        axis = repr(which[0] if len(which) == 1 else which)
        if self.about == "origin":
            return ["import numpy as np",
                    f"_axes = list({which!r})",
                    "_shift = np.zeros(3)",
                    "_shift[_axes] = -atoms.get_positions().mean(axis=0)[_axes]",
                    "atoms.translate(_shift)"]  # fmt: skip
        if self.about == "vacuum":
            return [f"atoms.center(vacuum={float(self.vacuum)!r}, axis={axis})"]
        return [f"atoms.center(axis={axis})"]

    def describe(self):
        names = "".join("abc"[k] for k in self._which())
        where = {"cell": "in the cell", "origin": "on the origin",
                 "vacuum": f"with {self.vacuum:g} Å vacuum"}[self.about]  # fmt: skip
        return f"Centre {where}" + ("" if names == "abc" else f" along {names}")


@register_step
@dataclass(frozen=True)
class SwapAxes(Step):
    """Relabel the Cartesian axes (B28): new axis k is old axis ``order[k]``.

    (1, 0, 2) swaps x and y; (1, 2, 0) is the cyclic change x→z, y→x, z→y. The cell
    vectors are reordered the same way, so that a is still the vector mostly along x
    and the cell stays right-handed.

    A cyclic change is a rotation and leaves the structure as it was. **A swap of two
    axes is a mirror**: distances, angles and energies are unchanged, but a chiral
    structure becomes its other hand, and ``describe`` says so.
    """

    type_name: ClassVar[str] = "swap_axes"
    order: tuple[int, int, int] = (1, 0, 2)

    def __post_init__(self):
        object.__setattr__(self, "order", tuple(int(k) for k in self.order))

    @property
    def is_mirror(self) -> bool:
        return self.order in ((1, 0, 2), (0, 2, 1), (2, 1, 0))

    def apply(self, data):
        s = _structure(data)
        if sorted(self.order) != [0, 1, 2]:
            raise StepError("give the three axes 0, 1, 2 in their new order")
        if self.order == (0, 1, 2):
            raise StepError("that order changes nothing")
        order = list(self.order)
        atoms = s.to_ase()
        atoms.set_constraint()  # a line or plane constraint would point the old way
        atoms.positions = atoms.positions[:, order]
        if s.has_cell:
            atoms.set_cell(np.asarray(atoms.cell)[order][:, order], scale_atoms=False)
            atoms.pbc = np.asarray(atoms.pbc)[order]
        for name, values in list(atoms.arrays.items()):
            if name not in ("positions", "numbers") and values.ndim == 2 and values.shape[1] == 3:
                atoms.arrays[name] = values[:, order]  # forces, momenta, moments
        return _rebuild(data, atoms)

    def python(self):
        return ([], [f"order = {list(self.order)!r}",
                     "atoms.positions = atoms.positions[:, order]",
                     "atoms.set_cell(atoms.cell[order][:, order], scale_atoms=False)",
                     "atoms.pbc = atoms.pbc[order]"])  # fmt: skip

    def describe(self) -> str:
        names = "xyz"
        text = ", ".join(f"{names[k]} ← {names[old]}" for k, old in enumerate(self.order)
                         if k != old)  # fmt: skip
        return f"Swap axes ({text})" + (": a mirror image" if self.is_mirror else "")


@register_step
@dataclass(frozen=True)
class SetOccupancy(Step):
    """Say what the chosen sites hold (B05): ``species`` is (element, fraction) pairs.

    A fraction of 1 for one element makes the site an ordinary, fully occupied one.
    Fractions that add up to less than 1 leave the rest vacant. The atom drawn at a
    site, and written to formats that cannot hold a mixture, is its majority element;
    :class:`ResolveDisorder` turns the mixture into an ordered arrangement.
    """

    type_name: ClassVar[str] = "set_occupancy"
    indices: tuple[int, ...] = ()
    species: tuple[tuple[str, float], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(int(i) for i in self.indices))
        object.__setattr__(self, "species",
                           tuple((str(el), float(f)) for el, f in self.species))  # fmt: skip

    def apply(self, data):
        from ase.data import atomic_numbers

        from lumacryst.io.occupancy import Site, sites_from, to_metadata

        s = _structure(data)
        index = _check_indices(self.indices, len(s))
        if not len(index):
            raise StepError("select the sites whose occupancy to set")
        if not self.species:
            raise StepError("say what the site holds, for example Fe 0.6 Ni 0.4")
        merged: dict[str, float] = {}
        for element, fraction in self.species:
            if element not in atomic_numbers:
                raise StepError(f"{element!r} is not an element")
            if fraction <= 0:
                raise StepError(f"the fraction of {element} must be positive")
            merged[element] = merged.get(element, 0.0) + fraction
        total = sum(merged.values())
        if total > 1.0 + 1e-6:
            raise StepError(f"the fractions add up to {total:g}, more than one atom per site")
        site = Site(tuple(sorted(merged.items(), key=lambda kv: -kv[1])))
        sites = sites_from(data.metadata)
        for i in index:
            if site.is_mixed or site.is_partial:
                sites[int(i)] = site
            else:
                sites.pop(int(i), None)
        atoms = s.to_ase()
        symbols = atoms.get_chemical_symbols()
        for i in index:
            symbols[int(i)] = site.majority
        atoms.set_chemical_symbols(symbols)
        if "occupancy" in atoms.arrays:
            values = atoms.arrays["occupancy"].copy()
            values[index] = min(total, 1.0)
            atoms.set_array("occupancy", values)
        meta = dict(data.metadata)
        if sites:
            meta["occupancy"] = to_metadata(sites)
        else:
            meta.pop("occupancy", None)
        return _rebuild(data.replace(metadata=meta), atoms)

    def describe(self) -> str:
        what = ", ".join(f"{el} {f:g}" for el, f in self.species)
        n = len(self.indices)
        return f"Occupancy of {n} site{'s' if n != 1 else ''}: {what}"


#: Ångströms per unit, for reading coordinates written in something else (A13).
LENGTH_UNITS: dict[str, float] = {"angstrom": 1.0, "nm": 10.0, "pm": 0.01, "bohr": Bohr}


@register_step
@dataclass(frozen=True)
class ConvertUnits(Step):
    """Read this structure's coordinates as ``unit`` and convert them to Å (A13).

    Everything inside LumaCryst is in ångströms — radii, bond cut-offs, grids, every
    analysis — so this step does not change what the app works in. What it fixes is a
    file whose numbers were in something else and were read as ångströms anyway: a
    CP2K geometry in Bohr, a coordinate list in nanometres. After it, the structure is
    right, and a nanometre-wide cell no longer looks like a crystal of one atom.

    Going the other way (seeing or exporting the numbers in nanometres) is not an edit
    to the structure and belongs where the numbers are shown, not here.
    """

    type_name: ClassVar[str] = "convert_units"
    unit: str = "bohr"
    #: Scale the cell with the atoms. Off leaves a cell that was already in Å alone.
    cell: bool = True

    def __post_init__(self):
        object.__setattr__(self, "unit", str(self.unit).lower())

    def factor(self) -> float:
        if self.unit not in LENGTH_UNITS:
            raise StepError(
                f"{self.unit!r} is not a length unit ({', '.join(sorted(LENGTH_UNITS))})"
            )
        return float(LENGTH_UNITS[self.unit])

    def apply(self, data):
        s = _structure(data)
        factor = self.factor()
        atoms = s.to_ase()
        if factor == 1.0:
            return _rebuild(data, atoms)
        atoms.set_positions(atoms.get_positions() * factor)
        if self.cell and s.has_cell:
            atoms.set_cell(np.asarray(atoms.cell) * factor, scale_atoms=False)
        return _rebuild(data, atoms)

    def python(self):
        factor = LENGTH_UNITS.get(self.unit)
        if factor is None:
            return None
        lines = [f"atoms.set_positions(atoms.get_positions() * {factor!r})"]
        if self.cell:
            lines.append(f"atoms.set_cell(atoms.cell * {factor!r}, scale_atoms=False)")
        return lines

    def describe(self):
        return f"Read coordinates as {self.unit} → Å"


@register_step
@dataclass(frozen=True)
class RoundCoordinates(Step):
    """Round the coordinates to ``decimals`` places (A13).

    A relaxation leaves positions like 2.4999999873 where the symmetry wants 2.5, and
    a CIF written from one looks disordered to anything that compares coordinates.
    Rounding the *fractional* coordinates is usually what is meant — the special
    positions of a space group are simple fractions — so that is the default, and
    Cartesian rounding is there for structures with no cell.

    This is a blunt instrument: it moves atoms to whatever grid it is given, with no
    regard for symmetry. :class:`Symmetrize` is the one to reach for when the point is
    to recover a space group (C03); this one is for tidying a file.
    """

    type_name: ClassVar[str] = "round_coordinates"
    decimals: int = 4
    fractional: bool = True
    #: Round the cell lengths and angles too.
    cell: bool = False

    def apply(self, data):
        s = _structure(data)
        if not 0 <= int(self.decimals) <= 12:
            raise StepError("round to between 0 and 12 decimal places")
        if self.fractional and not s.has_cell:
            raise StepError("rounding fractional coordinates needs a unit cell")
        decimals = int(self.decimals)
        atoms = s.to_ase()
        if self.cell and s.has_cell:
            atoms.set_cell(np.round(np.asarray(atoms.cell), decimals), scale_atoms=False)
        if self.fractional:
            fractional = np.round(atoms.get_scaled_positions(wrap=False), decimals)
            atoms.set_scaled_positions(fractional)
        else:
            atoms.set_positions(np.round(atoms.get_positions(), decimals))
        return _rebuild(data, atoms)

    def python(self):
        decimals = int(self.decimals)
        lines = ["import numpy as np"]
        if self.cell:
            lines.append(f"atoms.set_cell(np.round(atoms.cell, {decimals}), scale_atoms=False)")
        if self.fractional:
            rounded = f"np.round(atoms.get_scaled_positions(wrap=False), {decimals})"
            lines.append(f"atoms.set_scaled_positions({rounded})")
        else:
            lines.append(f"atoms.set_positions(np.round(atoms.get_positions(), {decimals}))")
        return lines

    def describe(self):
        what = "fractional" if self.fractional else "Cartesian"
        return f"Round {what} coordinates to {int(self.decimals)} dp"


@register_step
@dataclass(frozen=True)
class AddAdlayer(Step):
    """Place a whole adlayer at once: one pattern from D09 or D10.

    The sites are carried in the step rather than found again when it replays,
    because the generators choose at random or enumerate: finding them again could
    give a different arrangement, and a step has to mean the same thing every time it
    runs -- on another frame, after an edit, or when a project is reopened.
    """

    type_name: ClassVar[str] = "add_adlayer"
    species: tuple[str, ...] = ()
    positions: tuple[tuple[float, float, float], ...] = ()
    normals: tuple[tuple[float, float, float], ...] = ()
    heights: tuple[float, ...] = ()
    label: str = ""
    #: Turn of every adsorbate about its site normal (degrees). After ``label`` so
    #: that projects saved before it existed read back unchanged.
    rotation: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "rotation", float(self.rotation))
        object.__setattr__(self, "species", tuple(str(s) for s in self.species))
        object.__setattr__(
            self, "positions", tuple(tuple(float(x) for x in p) for p in self.positions)
        )
        object.__setattr__(self, "normals", tuple(tuple(float(x) for x in n) for n in self.normals))
        object.__setattr__(self, "heights", tuple(float(h) for h in self.heights))

    def apply(self, data):
        from lumacryst.builders.adsorption import SiteError, place_adsorbates

        n = len(self.species)
        if not n:
            raise StepError("the adlayer is empty")
        if not len(self.positions) == len(self.normals) == len(self.heights) == n:
            raise StepError("the adlayer's species, sites, normals and heights disagree")
        if any(len(row) != 3 for row in self.positions + self.normals):
            raise StepError("the adlayer's sites and normals need three numbers each")
        if any(np.linalg.norm(v) < 1e-6 for v in self.normals):
            raise StepError("a site normal is zero")
        try:
            atoms = place_adsorbates(
                _structure(data).to_ase(),
                zip(self.species, self.positions, self.normals, self.heights, strict=True),
                self.rotation,
            )
        except SiteError as e:
            raise StepError(str(e)) from e
        return _rebuild(data, atoms)

    def describe(self):
        if self.label:
            return self.label
        counts: dict[str, int] = {}
        for name in self.species:
            counts[name] = counts.get(name, 0) + 1
        what = ", ".join(f"{v}x{k}" if v > 1 else k for k, v in sorted(counts.items()))
        return f"Adlayer ({what})"


@register_step
@dataclass(frozen=True)
class SetOrdering(Step):
    """Give chosen atoms chosen elements: one chemical ordering (D11).

    Like the adlayer, the assignment travels in the step: a random ordering that
    looked itself up again when it replayed would not be the same structure.
    """

    type_name: ClassVar[str] = "set_ordering"
    indices: tuple[int, ...] = ()
    elements: tuple[str, ...] = ()
    label: str = ""

    def __post_init__(self):
        object.__setattr__(self, "indices", tuple(int(i) for i in self.indices))
        object.__setattr__(self, "elements", tuple(str(e) for e in self.elements))

    def apply(self, data):
        if len(self.indices) != len(self.elements):
            raise StepError("the ordering has a different number of atoms and elements")
        if not self.indices:
            raise StepError("the ordering is empty")
        s = _structure(data)
        atoms = s.to_ase().copy()
        if max(self.indices) >= len(atoms):
            raise StepError(
                f"the ordering names atom {max(self.indices)}, and the structure has "
                f"{len(atoms)}: it was made for a different structure"
            )
        symbols = list(atoms.get_chemical_symbols())
        for index, element in zip(self.indices, self.elements, strict=True):
            symbols[index] = element
        atoms.set_chemical_symbols(symbols)
        return _rebuild(data, atoms)

    def describe(self):
        if self.label:
            return self.label
        counts: dict[str, int] = {}
        for element in self.elements:
            counts[element] = counts.get(element, 0) + 1
        what = " ".join(f"{k}{v}" for k, v in sorted(counts.items()))
        return f"Ordering ({what})"


@register_step
@dataclass(frozen=True)
class Relax(Step):
    """A geometry relaxation done in the app (I08).

    The relaxed positions travel in the step rather than being recomputed when it
    replays. Rerunning an optimisation on every evaluation would make opening a
    project slow, and with a different version of a machine-learned potential it
    could give a different structure from the one that was saved -- a step has to
    mean the same thing every time it runs. The settings are kept alongside so the
    history says what was done, not merely that something was.
    """

    type_name: ClassVar[str] = "relax"
    positions: tuple[tuple[float, float, float], ...] = ()
    cell: tuple[tuple[float, float, float], ...] | None = None
    calculator: str = "emt"
    optimiser: str = "bfgs"
    fmax: float = 0.05
    steps_taken: int = 0
    converged: bool = True
    energy_change: float = 0.0

    def __post_init__(self):
        object.__setattr__(
            self, "positions", tuple(tuple(float(x) for x in p) for p in self.positions)
        )
        if self.cell is not None:
            object.__setattr__(
                self, "cell", tuple(tuple(float(x) for x in row) for row in self.cell)
            )

    def apply(self, data):
        s = _structure(data)
        atoms = s.to_ase().copy()
        if len(self.positions) != len(atoms):
            raise StepError(
                f"this relaxation moved {len(self.positions)} atoms and the structure "
                f"has {len(atoms)}: it was made for a different structure"
            )
        atoms.set_positions(np.asarray(self.positions, float))
        if self.cell is not None:
            atoms.set_cell(np.asarray(self.cell, float))
        return _rebuild(data, atoms)

    def describe(self):
        how = "converged" if self.converged else "stopped early"
        return (
            f"Relax ({self.calculator}, {self.optimiser.upper()}, {self.steps_taken} steps, {how})"
        )


@register_step
@dataclass(frozen=True)
class IdentifyStructure(Step):
    """Name each atom's local crystal structure, as a per-atom property (N01-N07).

    Unlike :class:`SetProperty` this stores the *method*, not the values, and
    recomputes them every time it is applied. That is deliberate on three counts:
    a million stored values would dominate the project file, the answer stays
    right after a later edit changes the atoms, and on a trajectory the step
    replays per frame, so scrubbing the timeline reclassifies each frame rather
    than showing frame 0's labels over frame 900's atoms.
    """

    type_name: ClassVar[str] = "identify_structure"
    method: str = "cna"
    cutoff: float = 0.0  # 0 = let the method choose
    reference_file: str = ""  # Wigner-Seitz compares against a perfect lattice
    #: Template matching only: the structures to look for (empty: fcc, hcp, bcc),
    #: and whether each atom's RMSD is kept as the property ``ptm_rmsd``.
    kinds: tuple[str, ...] = ()
    keep_rmsd: bool = False

    def apply(self, data):
        from lumacryst.analysis import structure_id as sid

        s = _structure(data)
        reference = None
        if self.reference_file:
            from lumacryst.io.readers import read_structure

            try:
                reference = read_structure(self.reference_file).structure.to_ase()
            except Exception as e:
                raise StepError(
                    f"could not read the reference structure {self.reference_file}: {e}"
                ) from e
        try:
            report = sid.identify(
                s.to_ase(),
                self.method,
                reference=reference,
                cutoff=self.cutoff or None,
                kinds=tuple(self.kinds) or None,
            )
        except sid.StructureIdError as e:
            raise StepError(str(e)) from e

        atoms = s.to_ase()
        column = report.codes if report.codes is not None else report.values
        atoms.set_array(self.property_name(), np.asarray(column, float), float)
        if self.keep_rmsd and "rmsd" in report.extras:
            atoms.set_array(f"{self.property_name()}_rmsd",
                            np.asarray(report.extras["rmsd"], float), float)  # fmt: skip
        out = _rebuild(data, atoms)
        # The label names travel with the data so the colour bar and the legend
        # can say "fcc" rather than "2".
        named = dict(out.metadata.get("structure_id", {}))
        named[self.property_name()] = {
            "method": self.method,
            "labels": list(report.method.labels),
            "unit": report.method.unit,
            "counts": {k: int(v) for k, v in report.counts.items()},
            "notes": list(report.notes),
        }
        # a new dict: the metadata is shared with the step's input, and with every
        # other result in the evaluator's cache that came from it
        return out.replace(metadata={**out.metadata, "structure_id": named})

    def property_name(self) -> str:
        return self.method

    def file_paths(self):
        return (self.reference_file,) if self.reference_file else ()

    def relocate(self, mapping):
        if self.reference_file and self.reference_file in mapping:
            return replace(self, reference_file=mapping[self.reference_file])
        return self

    def describe(self):
        from lumacryst.analysis import structure_id as sid

        spec = sid.METHODS.get(self.method)
        return f"Identify: {spec.title}" if spec else f"Identify ({self.method})"


@register_step
@dataclass(frozen=True)
class CoreShell(Step):
    """Shells for a shell-model potential (B35). ``action``: "add" gives every atom
    of ``elements`` a shell (``charges``: (element, shell charge) pairs; the share
    ``mass_fraction`` of the mass goes to the shell), "remove" deletes shells and
    gives their charge and mass back, "bind" pairs shells with their cores again
    (within ``cutoff`` Å) and puts each beside its core."""

    type_name: ClassVar[str] = "core_shell"
    action: str = "add"
    elements: tuple[str, ...] = ()
    charges: tuple[tuple[str, float], ...] = ()
    mass_fraction: float = 0.1
    cutoff: float = 0.8

    def __post_init__(self):
        object.__setattr__(self, "elements", tuple(str(e) for e in self.elements))
        object.__setattr__(self, "charges",
                           tuple((str(e), float(q)) for e, q in self.charges))  # fmt: skip

    def run(self, atoms):
        from lumacryst.builders import coreshell

        if self.action == "add":
            return coreshell.add_shells(atoms, self.elements, dict(self.charges),
                                        float(self.mass_fraction))  # fmt: skip
        if self.action == "remove":
            return coreshell.remove_shells(atoms, self.elements or None)
        if self.action == "bind":
            return coreshell.bind_shells(atoms, float(self.cutoff))
        raise StepError("the action is add, remove or bind")

    def apply(self, data):
        from lumacryst.builders.coreshell import CoreShellError

        try:
            out, report = self.run(_structure(data).to_ase())
        except CoreShellError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "core_shell": report.summary()})

    def describe(self) -> str:
        what = {"add": "Add shells", "remove": "Remove shells", "bind": "Bind shells"}
        names = f" ({', '.join(self.elements)})" if self.elements else ""
        return what.get(self.action, "Shells") + names


@register_step
@dataclass(frozen=True)
class ChangeSetting(Step):
    """Describe the crystal in another space-group setting (C06): a tabulated one
    (``hall_number``, 1 to 530) or a change of basis typed as in International
    Tables (``transformation``, e.g. "c,a,b" or "a-b,a+b,c;0,0,1/4")."""

    type_name: ClassVar[str] = "change_setting"
    hall_number: int = 0
    transformation: str = ""
    symprec: float = 0.01

    def run(self, atoms):
        from lumacryst.builders import settings

        if self.transformation.strip():
            return settings.transform(atoms, self.transformation, float(self.symprec))
        if not self.hall_number:
            raise StepError("choose a setting or type a transformation")
        return settings.change_setting(atoms, int(self.hall_number), float(self.symprec))

    def apply(self, data):
        from lumacryst.builders.settings import SettingError

        try:
            out, report = self.run(_structure(data).to_ase())
        except SettingError as error:
            raise StepError(str(error)) from error
        built = _rebuild(data, out)
        return built.replace(metadata={**built.metadata, "setting": report.summary()})

    def describe(self) -> str:
        if self.transformation.strip():
            return f"Change of axes ({self.transformation.strip()})"
        return f"Change setting (Hall number {self.hall_number})"
