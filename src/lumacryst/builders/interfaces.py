"""Heterostructures and van der Waals stacks (B17, B24).

Two ways of putting one material on another, which differ in what the lattice is
allowed to do.

**A lattice-matched interface (B17).** Two crystals with different lattice constants
can only share a periodic cell if some superlattice of one nearly matches a
superlattice of the other. Finding those pairs is the Zur–McGill construction
(*J. Appl. Phys.* 55, 378 (1984)), which pymatgen implements as ``ZSLGenerator``, with
``CoherentInterfaceBuilder`` cutting the two slabs and stacking them. This module
wraps both and adds the number the match is actually judged by: **the strain** each
candidate puts on the film, as a percentage along each in-plane vector and in the
angle between them. A match with a small cell and 6% strain is usually worse than a
bigger cell at 0.5%, and without the strain a list of candidates cannot be read.

**A van der Waals stack (B24).** Layers of the same or nearly the same lattice are
stacked in a chosen registry — AA, AB (Bernal), ABC (rhombohedral) or an arbitrary
in-plane offset — at a given spacing. No superlattice search is involved: the layers
are assumed to share a lattice, and a small mismatch (graphene on hBN is 1.8%) is
taken up by straining the upper layers onto the first, which is reported rather than
hidden.
"""

from __future__ import annotations

import itertools
import logging
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms

log = logging.getLogger(__name__)

#: How large a matched cell may get, in Å².
MAX_AREA = 400.0
#: Zur–McGill tolerances: area ratio, vector length, angle.
AREA_TOLERANCE = 0.09
LENGTH_TOLERANCE = 0.06
ANGLE_TOLERANCE = 0.02
#: In-plane offsets for the usual stackings of a hexagonal layer, in cell fractions.
STACKINGS = {
    "AA": (0.0, 0.0),
    "AB": (1 / 3, 2 / 3),
    "AC": (2 / 3, 1 / 3),
    "AB'": (0.0, 0.5),
}
#: Beyond this the layers are not the same lattice and stacking them is meaningless.
MAX_STACK_MISMATCH = 0.10
#: How far into pymatgen's stream of in-plane registries ``offset`` may reach. The
#: stream is unbounded, so this is what stops a large number asking for all of them.
MAX_OFFSETS = 32


class InterfaceError(Exception):
    """Raised when an interface or a stack cannot be built, with the reason."""


# ------------------------------------------------------------------ the matches
@dataclass(frozen=True)
class Match:
    """One lattice match, and what it costs in strain."""

    area: float
    #: Strain the film takes along each in-plane vector, as a fraction.
    strain_a: float
    strain_b: float
    #: Change in the angle between the two in-plane vectors, in degrees.
    strain_angle: float
    film_cells: int
    substrate_cells: int

    @property
    def strain(self) -> float:
        """A single number to rank by: the largest in-plane strain, as a fraction."""
        return max(abs(self.strain_a), abs(self.strain_b))

    def describe(self) -> str:
        return (
            f"{self.area:.1f} Å² · {self.film_cells}×film on {self.substrate_cells}×substrate · "
            f"strain {100 * self.strain_a:+.2f}% / {100 * self.strain_b:+.2f}%"
            + (f", angle {self.strain_angle:+.2f}°" if abs(self.strain_angle) > 0.005 else "")
        )


@dataclass
class InterfaceReport:
    """What was built and what it cost."""

    film: str = ""
    substrate: str = ""
    film_miller: tuple[int, int, int] = (0, 0, 1)
    substrate_miller: tuple[int, int, int] = (0, 0, 1)
    atoms: int = 0
    area: float = 0.0
    strain_a: float = 0.0
    strain_b: float = 0.0
    gap: float = 0.0
    vacuum: float = 0.0
    termination: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def strain(self) -> float:
        """The largest in-plane strain on the film, as a fraction."""
        return max(abs(self.strain_a), abs(self.strain_b))

    def summary(self) -> str:
        fm = "".join(str(v) for v in self.film_miller)
        sm = "".join(str(v) for v in self.substrate_miller)
        text = (
            f"{self.film}({fm}) on {self.substrate}({sm}): {self.atoms} atoms, "
            f"{self.area:.1f} Å², strain {100 * self.strain_a:+.2f}% / "
            f"{100 * self.strain_b:+.2f}%, {self.gap:g} Å gap"
        )
        if self.vacuum:
            text += f", {self.vacuum:g} Å vacuum"
        return text


def _pymatgen(structure):
    if hasattr(structure, "to_pymatgen"):
        return structure.to_pymatgen()
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_structure(structure)


def _angle(vectors) -> float:
    first, second = np.asarray(vectors[0], float), np.asarray(vectors[1], float)
    cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _area(vectors) -> float:
    return float(np.linalg.norm(np.cross(np.asarray(vectors[0]), np.asarray(vectors[1]))))


def surface_vectors(structure, miller=(0, 0, 1), thickness: int = 1) -> np.ndarray:
    """The two in-plane lattice vectors of a surface, which is what gets matched."""
    from pymatgen.core.surface import SlabGenerator

    try:
        generator = SlabGenerator(
            _pymatgen(structure), tuple(int(v) for v in miller), thickness, 1,
            primitive=True, in_unit_planes=True,
        )  # fmt: skip
        return np.asarray(generator.get_slab().lattice.matrix[:2], float)
    except Exception as error:
        raise InterfaceError(f"could not cut the ({miller}) surface: {error}") from error


def _as_match(entry, film_area: float = 0.0, substrate_area: float = 0.0) -> Match:
    """One of pymatgen's ZSL solutions, with the strain it costs the film.

    The strain is measured against the film's own superlattice vectors, because that
    is the length the film would have if nothing were forcing it: a film squeezed from
    2.50 to 2.46 Å is strained by 2.46/2.50 − 1, not the other way round.
    """
    film_super = np.asarray(entry.film_sl_vectors, float)
    substrate_super = np.asarray(entry.substrate_sl_vectors, float)
    return Match(
        area=_area(substrate_super),
        strain_a=float(np.linalg.norm(substrate_super[0]) / np.linalg.norm(film_super[0]) - 1.0),
        strain_b=float(np.linalg.norm(substrate_super[1]) / np.linalg.norm(film_super[1]) - 1.0),
        strain_angle=_angle(substrate_super) - _angle(film_super),
        film_cells=round(_area(film_super) / film_area) if film_area else 0,
        substrate_cells=round(_area(substrate_super) / substrate_area) if substrate_area else 0,
    )


def matches(film, substrate, film_miller=(0, 0, 1), substrate_miller=(0, 0, 1),
            max_area: float = MAX_AREA, limit: int = 20) -> list[Match]:  # fmt: skip
    """Lattice matches between two surfaces, least strained first.

    Each entry carries the strain the film must take, which is the number to choose
    on: the smallest cell is rarely the best interface.
    """
    film_plane = surface_vectors(film, film_miller)
    substrate_plane = surface_vectors(substrate, substrate_miller)
    ranked = _search(film_plane, substrate_plane, max_area)
    return [match for _entry, match in ranked[: int(limit)]]


#: Lattice searches already done, newest last: (film plane, substrate plane, area).
_SEARCHES: OrderedDict = OrderedDict()
#: Builders already set up (see :func:`_builder`).
_BUILDERS: OrderedDict = OrderedDict()
CACHE_SIZE = 12


def _remember(cache: OrderedDict, key, value):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > CACHE_SIZE:
        cache.popitem(last=False)
    return value


def _search(film_plane, substrate_plane, max_area: float) -> list[tuple[object, Match]]:
    """Every distinct lattice match of two surface cells, least strained first.

    Each is ``(pymatgen's ZSL solution, Match)``. The search is pymatgen's; what is
    done here is what made it slow to use: thousands of solutions describe the same
    few dozen cells, and each was measured one at a time, several times over, by us
    and again by pymatgen's builder. They are measured once, together, and the
    result is kept, so the list of matches, the terminations and every rebuild of
    the same pair of surfaces share one search.
    """
    from pymatgen.analysis.interfaces.zsl import ZSLGenerator

    film_plane = np.asarray(film_plane, float)[:2]
    substrate_plane = np.asarray(substrate_plane, float)[:2]
    key = (film_plane.round(9).tobytes(), substrate_plane.round(9).tobytes(),
           round(float(max_area), 6))  # fmt: skip
    if key in _SEARCHES:
        _SEARCHES.move_to_end(key)
        return _SEARCHES[key]
    generator = ZSLGenerator(
        max_area_ratio_tol=AREA_TOLERANCE,
        max_area=float(max_area),
        max_length_tol=LENGTH_TOLERANCE,
        max_angle_tol=ANGLE_TOLERANCE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            raw = list(generator(film_plane, substrate_plane, lowest=False))
        except Exception as error:
            raise InterfaceError(f"no lattice match could be searched for: {error}") from error
    if not raw:
        return _remember(_SEARCHES, key, [])
    film = np.array([np.asarray(e.film_sl_vectors, float)[:2] for e in raw])
    under = np.array([np.asarray(e.substrate_sl_vectors, float)[:2] for e in raw])

    def lengths(v):
        return np.linalg.norm(v, axis=2)

    def areas(v):
        return np.linalg.norm(np.cross(v[:, 0], v[:, 1]), axis=1)

    def angles(v):
        cosine = np.einsum("ij,ij->i", v[:, 0], v[:, 1]) / np.prod(lengths(v), axis=1)
        return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    strain = lengths(under) / lengths(film) - 1.0
    area, film_area = areas(under), areas(film)
    turn = angles(under) - angles(film)
    film_cell, substrate_cell = _area(film_plane), _area(substrate_plane)
    # several ZSL solutions describe the same cell and the same strain: the first of each
    seen: dict[tuple, int] = {}
    for i in range(len(raw)):
        seen.setdefault((round(area[i], 3), round(strain[i, 0], 6), round(strain[i, 1], 6)), i)
    found = [
        (raw[i], Match(
            area=float(area[i]),
            strain_a=float(strain[i, 0]),
            strain_b=float(strain[i, 1]),
            strain_angle=float(turn[i]),
            film_cells=round(float(film_area[i]) / film_cell) if film_cell else 0,
            substrate_cells=round(float(area[i]) / substrate_cell) if substrate_cell else 0,
        ))
        for i in seen.values()
    ]  # fmt: skip
    found.sort(key=lambda item: (round(item[1].strain, 5), item[1].area))
    return _remember(_SEARCHES, key, found)


class _OneMatch:
    """Stands in for pymatgen's ZSL generator, handing its builder a single match.

    pymatgen's builder asks its generator for every solution and then works on each
    (a matrix decomposition apiece, and a slab apiece when interfaces are built):
    seconds for the thousands a search returns, when only one of them is going to be
    built. This gives it the one that was chosen from our ranked list.
    """

    def __init__(self, max_area: float, pick: int):
        self.max_area, self.pick = float(max_area), int(pick)
        self.ranked: list = []

    def __call__(self, film_vectors, substrate_vectors, lowest=False):
        self.ranked = _search(film_vectors, substrate_vectors, self.max_area)
        if not self.ranked:
            return iter(())
        return iter([self.ranked[min(self.pick, len(self.ranked) - 1)][0]])


def _fingerprint(structure) -> tuple:
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    return (
        np.asarray(atoms.numbers).tobytes(),
        np.asarray(atoms.positions, float).round(8).tobytes(),
        np.asarray(atoms.cell, float).round(8).tobytes(),
    )


def survey(film, substrate, film_miller=(0, 0, 1), substrate_miller=(0, 0, 1),
           max_area: float = MAX_AREA, limit: int = 20):  # fmt: skip
    """The lattice matches and the terminations of two surfaces, from one search.

    Returns ``(matches, terminations)``. ``matches[i]`` is what
    ``build_interface(..., match=i)`` builds.
    """
    builder = _builder(film, substrate, film_miller, substrate_miller, max_area, match=0)
    ranked = builder.zslgen.ranked
    return [m for _e, m in ranked[: int(limit)]], list(builder.terminations)


# ---------------------------------------------------------------- the interface
def terminations(film, substrate, film_miller=(0, 0, 1), substrate_miller=(0, 0, 1),
                 max_area: float = MAX_AREA) -> list[tuple[str, str]]:  # fmt: skip
    """The pairs of surface terminations the two slabs can be cut with."""
    return _builder(film, substrate, film_miller, substrate_miller, max_area).terminations


def _builder(film, substrate, film_miller, substrate_miller, max_area: float,
             match: int | None = None):  # fmt: skip
    """pymatgen's interface builder for two surfaces, set up once and kept.

    With ``match`` it is given only that one of our ranked matches (quick). Without,
    it runs pymatgen's own search over every solution in pymatgen's order, which is
    what interfaces built before 10 Dec 2026 were made with and so what a project
    saved then must get again; that is slow the first time and kept afterwards.
    """
    from pymatgen.analysis.interfaces.coherent_interfaces import CoherentInterfaceBuilder
    from pymatgen.analysis.interfaces.zsl import ZSLGenerator

    film_miller = tuple(int(v) for v in film_miller)
    substrate_miller = tuple(int(v) for v in substrate_miller)
    key = (_fingerprint(film), _fingerprint(substrate), film_miller, substrate_miller,
           round(float(max_area), 6), None if match is None else int(match))  # fmt: skip
    if key in _BUILDERS:
        _BUILDERS.move_to_end(key)
        return _BUILDERS[key]
    if match is None:
        generator = ZSLGenerator(
            max_area_ratio_tol=AREA_TOLERANCE,
            max_area=float(max_area),
            max_length_tol=LENGTH_TOLERANCE,
            max_angle_tol=ANGLE_TOLERANCE,
        )
    else:
        generator = _OneMatch(max_area, match)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return _remember(_BUILDERS, key, CoherentInterfaceBuilder(
                substrate_structure=_pymatgen(substrate),
                film_structure=_pymatgen(film),
                film_miller=film_miller,
                substrate_miller=substrate_miller,
                zslgen=generator,
            ))  # fmt: skip
        except Exception as error:
            raise InterfaceError(
                f"no interface could be set up between those surfaces: {error}"
            ) from error


def build_interface(film, substrate, film_miller=(0, 0, 1), substrate_miller=(0, 0, 1),
                    gap: float = 2.0, vacuum: float = 15.0, film_layers: int = 2,
                    substrate_layers: int = 2, termination: int = 0, offset: int = 0,
                    max_area: float = MAX_AREA, match: int | None = None):  # fmt: skip
    """Build a lattice-matched interface. Returns ``(ase.Atoms, InterfaceReport)``.

    ``gap`` is the distance between the last substrate layer and the first film layer.
    ``vacuum`` is the **total** empty space in the cell, which the slab is centred in —
    so it ends up split between above the film and below the substrate, which is what
    keeps the periodic images apart at both free surfaces. (pymatgen calls the same
    quantity ``vacuum_over_film``, but it is measured as the whole gap, not the part
    above the film.)

    ``match`` is the lattice match to build, as numbered by :func:`survey` (0 is the
    least strained). Without it, pymatgen's own list of solutions is used in its own
    order and ``offset`` picks among them: that is how interfaces were chosen before
    there was ``match``, kept so that a saved project rebuilds what it held.
    """
    from pymatgen.io.ase import AseAtomsAdaptor

    if gap <= 0:
        raise InterfaceError("the gap between the slabs must be positive")
    if not 0 <= vacuum <= 200:
        raise InterfaceError("vacuum must be between 0 and 200 Å")
    if min(int(film_layers), int(substrate_layers)) < 1:
        raise InterfaceError("each side needs at least one layer")

    builder = _builder(film, substrate, film_miller, substrate_miller, max_area, match=match)
    available = list(builder.terminations)
    if not available:
        raise InterfaceError(
            "those two surfaces have no lattice match within the area and strain limits"
        )
    chosen = available[int(termination) % len(available)]
    # get_interfaces is a generator with no bound on how many it will yield: for some
    # lattice matches it is thousands, each one a built slab. Draining it with list()
    # is what made a validation run take twenty minutes instead of two seconds, and it
    # would hang the dialog just as well, so only as many as are needed are taken.
    wanted = 0 if match is not None else int(offset) % MAX_OFFSETS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            found = itertools.islice(
                builder.get_interfaces(
                    termination=chosen,
                    gap=float(gap),
                    vacuum_over_film=float(vacuum),
                    film_thickness=int(film_layers),
                    substrate_thickness=int(substrate_layers),
                    in_layers=True,
                ),
                wanted + 1,
            )
            built = list(found)
        except Exception as error:
            raise InterfaceError(f"the interface could not be stacked: {error}") from error
    if not built:
        raise InterfaceError("the lattice match gave no stackable interface")
    interface = built[min(wanted, len(built) - 1)]
    atoms = AseAtomsAdaptor.get_atoms(interface)

    # the builder has already searched; searching again doubles the work, and in a
    # dialog that re-reads on every keystroke that is the difference between instant
    # and a minute
    area = _area(np.asarray(atoms.cell)[:2])
    if match is not None:
        ranked = builder.zslgen.ranked
        best = ranked[min(int(match), len(ranked) - 1)][1] if ranked else None
    else:
        if not hasattr(builder, "_lumacryst_matches"):  # thousands: measured once
            builder._lumacryst_matches = [_as_match(e) for e in builder.zsl_matches or []]
        candidates = builder._lumacryst_matches
        best = (min(candidates, key=lambda m: (abs(m.area - area), m.strain))
                if candidates else None)  # fmt: skip
    report = InterfaceReport(
        film=_formula(film),
        substrate=_formula(substrate),
        film_miller=tuple(int(v) for v in film_miller),
        substrate_miller=tuple(int(v) for v in substrate_miller),
        atoms=len(atoms),
        area=area,
        strain_a=best.strain_a if best else 0.0,
        strain_b=best.strain_b if best else 0.0,
        gap=float(gap),
        vacuum=float(vacuum),
        termination=" / ".join(str(part) for part in chosen),
    )
    _label_sides(atoms, interface)
    if report.strain > 0.05:
        report.warnings.append(
            "The film is strained by more than 5%, which is a lot to ask of a real "
            "interface. A larger cell may match better."
        )
    return atoms, report


def _formula(structure) -> str:
    try:
        return _pymatgen(structure).composition.reduced_formula
    except Exception:  # a structure pymatgen will not take
        return getattr(structure, "formula", "?")


def _label_sides(atoms, interface) -> None:
    """Mark each atom as film (1) or substrate (0), from pymatgen's own indices."""
    side = np.zeros(len(atoms), dtype=np.int32)
    try:
        film = set(int(i) for i in interface.film_indices)
    except Exception:
        # fall back on height: the film sits above the substrate by construction
        fractional = atoms.get_scaled_positions(wrap=True)[:, 2]
        film = set(int(i) for i in np.flatnonzero(fractional >= np.median(fractional)))
    for index in film:
        if 0 <= index < len(side):
            side[index] = 1
    atoms.set_array("side", side)


# ------------------------------------------------------------- van der Waals
@dataclass
class StackReport:
    """What was stacked, in what registry, and what it cost."""

    layers: tuple[str, ...] = ()
    stacking: str = "AA"
    spacing: float = 3.35
    vacuum: float = 15.0
    atoms: int = 0
    #: Largest in-plane strain any layer took to fit the first, as a fraction.
    strain: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        text = (
            f"{'/'.join(self.layers)} stacked {self.stacking} at {self.spacing:g} Å: "
            f"{self.atoms} atoms"
        )
        if self.strain > 1e-6:
            text += f", up to {100 * self.strain:.2f}% strain"
        if self.vacuum:
            text += f", {self.vacuum:g} Å vacuum"
        return text


def stack_layers(layers, stacking: str = "AB", spacing: float = 3.35, vacuum: float = 15.0,
                 offset=None):  # fmt: skip
    """Stack 2D layers in a registry. Returns ``(ase.Atoms, StackReport)``.

    The first layer sets the lattice; the others are strained onto it, which is
    reported. ``offset`` overrides ``stacking`` with an in-plane shift in fractions of
    the cell.
    """
    sheets = [layer.copy() if isinstance(layer, Atoms) else _as_ase(layer) for layer in layers]
    if len(sheets) < 2:
        raise InterfaceError("stacking needs at least two layers")
    if offset is None:
        if stacking not in STACKINGS:
            raise InterfaceError(
                f"unknown stacking {stacking!r}; try one of {', '.join(STACKINGS)}"
            )
        shift = np.asarray(STACKINGS[stacking], float)
    else:
        shift = np.asarray([float(v) for v in offset], float)
        stacking = f"offset ({shift[0]:.3f}, {shift[1]:.3f})"
    if spacing <= 0:
        raise InterfaceError("the interlayer spacing must be positive")
    if not 0 <= vacuum <= 200:
        raise InterfaceError("vacuum must be between 0 and 200 Å")

    plane = np.asarray(sheets[0].cell)[:2].copy()
    worst = 0.0
    for sheet in sheets[1:]:
        their = np.asarray(sheet.cell)[:2]
        for row in range(2):
            ours = np.linalg.norm(plane[row])
            theirs = np.linalg.norm(their[row])
            if theirs <= 0:
                raise InterfaceError("every layer needs two in-plane lattice vectors")
            worst = max(worst, abs(ours / theirs - 1.0))
    if worst > MAX_STACK_MISMATCH:
        raise InterfaceError(
            f"these layers differ by {100 * worst:.1f}% in plane, too much to strain into "
            "one stack. Build a lattice-matched interface or a moiré bilayer instead."
        )

    out = Atoms(cell=[plane[0], plane[1], [0.0, 0.0, 1.0]], pbc=True)
    height = 0.0
    for index, sheet in enumerate(sheets):
        # strain the layer onto the first layer's lattice, keeping fractional positions
        fractional = sheet.get_scaled_positions(wrap=False)
        thickness = _thickness(sheet)
        here = Atoms(
            sheet.get_chemical_symbols(),
            cell=[plane[0], plane[1], [0.0, 0.0, max(thickness, 1e-6)]],
            pbc=True,
        )
        placed = fractional.copy()
        placed[:, :2] = (placed[:, :2] + index * shift) % 1.0
        here.set_scaled_positions(placed)
        positions = here.get_positions()
        positions[:, 2] = _flatten(sheet) + height
        for symbol, position in zip(here.get_chemical_symbols(), positions, strict=True):
            out.append(Atoms(symbol, positions=[position])[0])
        height += thickness + spacing
    total = height - spacing + vacuum
    cell = np.asarray(out.cell, float)
    cell[2] = [0.0, 0.0, max(total, 1.0)]
    out.set_cell(cell)
    out.center(axis=2)
    report = StackReport(
        layers=tuple(sheet.get_chemical_formula() for sheet in sheets),
        stacking=stacking,
        spacing=float(spacing),
        vacuum=float(vacuum),
        atoms=len(out),
        strain=float(worst),
    )
    if worst > 1e-6:
        report.warnings.append(
            f"The upper layers were strained by up to {100 * worst:.2f}% to share the "
            "first layer's lattice. For a real mismatch, a moiré cell is the honest "
            "construction."
        )
    return out, report


def _as_ase(structure):
    if hasattr(structure, "to_ase"):
        return structure.to_ase()
    raise InterfaceError("a layer must be an ase.Atoms or a structure")


def _thickness(sheet) -> float:
    if not len(sheet):
        return 0.0
    heights = sheet.get_positions()[:, 2]
    return float(heights.max() - heights.min())


def _flatten(sheet) -> np.ndarray:
    """Heights within a layer, measured from its own bottom atom."""
    if not len(sheet):
        return np.zeros(0)
    heights = sheet.get_positions()[:, 2]
    return heights - heights.min()


def build_from_params(kind: str = "interface", **params):
    """Entry point for the builder registry."""
    if kind == "stack":
        from lumacryst.builders.moire import standard_layer

        names = params.pop("layers", ("graphene", "graphene"))
        sheets = [standard_layer(name) for name in names]
        atoms, _report = stack_layers(sheets, **params)
        return atoms
    raise InterfaceError(f"unknown interface builder {kind!r}")
