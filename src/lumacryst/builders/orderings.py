"""Chemical orderings of an alloy: random, and symmetric ones (D11).

Given a structure and two or more elements, these produce the ways the atoms can be
coloured. Three kinds, which answer different questions:

- **random** -- a composition, drawn at random, several times. For sampling a solid
  solution, or starting a search.
- **symmetric (shells)** -- one element per symmetry-distinct group of sites, so the
  ordering keeps the structure's own symmetry. On a slab the groups are the layers;
  on a particle they are the shells, counted outwards from the centre. This is how a
  core--shell or a skin-terminated particle is described, and the count is small
  enough to enumerate in full: two elements over *g* groups is 2^g.
- **symmetric (orbits)** -- the same idea with the groups taken from the crystal's
  spglib orbits rather than from geometry, for a slab whose layers are not the
  interesting division.

The groups are the point of it. Enumerating every colouring of 147 atoms is hopeless;
enumerating every colouring of its 5 shells is twelve possibilities, and those are the
ones with names.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.data import Structure

log = logging.getLogger(__name__)

#: How far apart two atoms may be along the surface normal and still be called the
#: same layer (Å).
LAYER_TOLERANCE = 0.5
#: How far apart two atoms may be in radius and still be called the same shell (Å).
SHELL_TOLERANCE = 0.8
#: Groups beyond which a full enumeration is refused (2**g colourings).
MAX_GROUPS = 20
#: Orderings returned by default.
DEFAULT_ORDERINGS = 10

KINDS = ("random", "shells", "orbits")


class OrderingError(ValueError):
    """The orderings asked for cannot be made."""


@dataclass
class OrderingReport:
    """What was produced, and how the sites were grouped."""

    kind: str = "random"
    elements: tuple[str, ...] = ()
    groups: tuple[tuple[int, ...], ...] = ()  # atom indices per group
    compositions: list[dict[str, int]] = field(default_factory=list)
    #: What one group is called here: "layer", "shell", "orbit" or "group".
    grouping: str = "group"
    complete: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.compositions)

    @property
    def group_sizes(self) -> tuple[int, ...]:
        return tuple(len(g) for g in self.groups)

    def text(self) -> str:
        lines = [f"{self.n} ordering(s), {self.kind}, of {', '.join(self.elements)}"]
        if self.groups:
            lines.append(
                f"{len(self.groups)} {self.grouping}(s) of "
                f"{', '.join(str(s) for s in self.group_sizes)} atom(s)"
            )
        if not self.complete:
            lines.append("stopped at the limit asked for; there are more")
        lines.extend(self.notes)
        return "\n".join(lines)


# --------------------------------------------------------------------------- grouping
def _elements(elements) -> tuple[str, ...]:
    from ase.data import atomic_numbers

    names = tuple(elements)
    if len(names) < 2:
        raise OrderingError("an ordering needs at least two elements")
    for name in names:
        if name not in atomic_numbers:
            raise OrderingError(f"{name!r} is not an element")
    if len(set(names)) != len(names):
        raise OrderingError("the elements must differ")
    return names


def _sites_of(structure: Structure, only) -> np.ndarray:
    """Which atoms may be coloured: all of them, or the ones chosen."""
    if only is None:
        return np.arange(len(structure.numbers))
    chosen = np.asarray(sorted(set(int(i) for i in only)), int)
    if chosen.size == 0:
        raise OrderingError("no atoms were chosen to order")
    if chosen.min() < 0 or chosen.max() >= len(structure.numbers):
        raise OrderingError("an atom index is outside the structure")
    return chosen


def layers(structure: Structure, indices=None, tolerance: float = LAYER_TOLERANCE):
    """Atoms grouped into layers along the surface normal, bottom first."""
    from lumacryst.builders.adsorption import surface_normal

    chosen = _sites_of(structure, indices)
    normal = surface_normal(structure)
    height = structure.positions[chosen] @ normal
    return _group_by(chosen, height, tolerance)


def shells(structure: Structure, indices=None, tolerance: float = SHELL_TOLERANCE):
    """Atoms grouped into shells by distance from the centre, innermost first.

    Atoms at different radii are different shells, so a Mackay icosahedron's second
    shell of 42 comes back as 30 edge atoms and 12 vertices rather than as one: they
    sit at different distances and have different coordination, which is the
    difference a skin or a decorated-vertex ordering is about. Widen ``tolerance``
    to put them together.
    """
    chosen = _sites_of(structure, indices)
    positions = structure.positions[chosen]
    centre = structure.positions.mean(axis=0)
    radius = np.linalg.norm(positions - centre, axis=1)
    return _group_by(chosen, radius, tolerance)


def _group_by(indices: np.ndarray, value: np.ndarray, tolerance: float):
    """Indices grouped where ``value`` differs by less than ``tolerance``."""
    order = np.argsort(value)
    groups: list[list[int]] = []
    start = None
    for position in order:
        if start is None or value[position] - start > tolerance:
            groups.append([])
            start = float(value[position])
        groups[-1].append(int(indices[position]))
    return tuple(tuple(sorted(g)) for g in groups)


def orbits(structure: Structure, indices=None, symprec: float = 1e-2):
    """Atoms grouped by the crystal's symmetry orbits (spglib)."""
    chosen = _sites_of(structure, indices)
    try:
        import spglib

        atoms = structure.to_ase()
        cell = (
            np.asarray(atoms.cell, float),
            np.asarray(atoms.get_scaled_positions(), float),
            np.asarray(atoms.numbers, int),
        )
        data = spglib.get_symmetry_dataset(cell, symprec=symprec)
        equivalent = np.asarray(
            data["equivalent_atoms"] if isinstance(data, dict) else data.equivalent_atoms
        )
    except Exception as e:
        raise OrderingError(
            f"the symmetry orbits of this structure could not be found ({e}); "
            "group by layers or shells instead"
        ) from e
    groups: dict[int, list[int]] = {}
    for index in chosen:
        groups.setdefault(int(equivalent[index]), []).append(int(index))
    return tuple(tuple(sorted(g)) for g in groups.values())


# --------------------------------------------------------------------------- building
def _coloured(structure: Structure, assignment: dict[int, str]):
    """A copy with the chosen atoms set to their element."""
    atoms = structure.to_ase().copy()
    symbols = list(atoms.get_chemical_symbols())
    for index, element in assignment.items():
        symbols[index] = element
    atoms.set_chemical_symbols(symbols)
    return atoms


def random_orderings(
    structure: Structure,
    elements,
    fractions=None,
    count: int = DEFAULT_ORDERINGS,
    indices=None,
    seed: int = 0,
) -> tuple[list, OrderingReport]:
    """A composition drawn at random, ``count`` times (D11).

    ``fractions`` are the proportions of the elements, defaulting to equal parts; the
    number of each is rounded so they add up to the atoms being coloured. Orderings
    that come out identical are returned once.
    """
    names = _elements(elements)
    chosen = _sites_of(structure, indices)
    share = (
        np.full(len(names), 1 / len(names)) if fractions is None else np.asarray(fractions, float)
    )
    if len(share) != len(names):
        raise OrderingError("one fraction per element, please")
    if (share < 0).any() or share.sum() <= 0:
        raise OrderingError("the fractions must be positive")
    share = share / share.sum()

    counts = _whole_numbers(share, len(chosen))
    rng = np.random.default_rng(seed)
    pool = np.concatenate([[k] * counts[k] for k in range(len(names))])
    seen: set[tuple] = set()
    built, compositions = [], []
    for _ in range(count * 20):
        if len(built) >= count:
            break
        shuffled = rng.permutation(pool)
        key = tuple(shuffled.tolist())
        if key in seen:
            continue
        seen.add(key)
        assignment = {int(i): names[k] for i, k in zip(chosen, shuffled, strict=True)}
        built.append(_coloured(structure, assignment))
        compositions.append({names[k]: int(counts[k]) for k in range(len(names))})

    report = OrderingReport(
        kind="random",
        elements=names,
        groups=(tuple(int(i) for i in chosen),),
        compositions=compositions,
        complete=len(built) >= count,
    )
    wanted = {names[k]: float(share[k]) for k in range(len(names))}
    got = {names[k]: counts[k] / len(chosen) for k in range(len(names))}
    if any(abs(wanted[n] - got[n]) > 1e-9 for n in names):
        report.notes.append(
            "a composition is a whole number of atoms: "
            + ", ".join(f"{n} {got[n]:.3f}" for n in names)
            + f" over {len(chosen)} atom(s)"
        )
    if not built:
        raise OrderingError("no ordering could be made with that composition")
    return built, report


def _whole_numbers(share: np.ndarray, total: int) -> list[int]:
    """Largest-remainder rounding, so the counts add up to ``total`` exactly."""
    exact = share * total
    counts = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - counts))[: total - int(counts.sum())]:
        counts[index] += 1
    return counts.tolist()


def symmetric_orderings(
    structure: Structure,
    elements,
    kind: str = "shells",
    indices=None,
    limit: int = 200,
    tolerance: float | None = None,
) -> tuple[list, OrderingReport]:
    """Every ordering that gives each symmetry-distinct group one element (D11).

    ``kind`` is ``"shells"`` -- layers on a slab, shells on a particle, chosen by what
    the structure is -- or ``"orbits"`` for the crystal's own symmetry orbits. A group
    takes one element, so the orderings are every assignment of the elements to the
    groups, which is where core--shell and skin terminations come from.
    """
    names = _elements(elements)
    if kind not in ("shells", "orbits"):
        raise OrderingError(f"unknown kind {kind!r}; use 'shells' or 'orbits'")
    if kind == "orbits":
        groups = orbits(structure, indices)
        grouping = "orbit"
    else:
        from lumacryst.builders.adsorption import is_particle

        if is_particle(structure):
            groups = shells(structure, indices, SHELL_TOLERANCE if tolerance is None else tolerance)
            grouping = "shell"
        else:
            groups = layers(structure, indices, LAYER_TOLERANCE if tolerance is None else tolerance)
            grouping = "layer"
    if not groups:
        raise OrderingError("no groups of atoms were found to order")
    if len(groups) > MAX_GROUPS:
        raise OrderingError(
            f"{len(groups)} groups would be {len(names) ** len(groups):.3g} orderings; "
            "widen the tolerance so fewer groups are found, or use random orderings"
        )

    built, compositions = [], []
    complete = True
    for colouring in itertools.product(names, repeat=len(groups)):
        if len(set(colouring)) < 2:
            continue  # every group the same element is not an alloy
        assignment = {
            int(index): element
            for element, group in zip(colouring, groups, strict=True)
            for index in group
        }
        built.append(_coloured(structure, assignment))
        tally: dict[str, int] = {}
        for element, group in zip(colouring, groups, strict=True):
            tally[element] = tally.get(element, 0) + len(group)
        compositions.append(tally)
        if len(built) >= limit:
            complete = False
            break

    report = OrderingReport(
        kind=kind,
        elements=names,
        groups=groups,
        grouping=grouping,
        compositions=compositions,
        complete=complete,
    )
    if not built:
        raise OrderingError("there is only one group, so there is no ordering to make")
    return built, report
