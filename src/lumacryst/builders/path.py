"""Images along a reaction path, and matching atoms between two structures (B16, A11).

**Interpolation (B16).** A nudged-elastic-band calculation starts from a guess at the
path between two end points, and the guess matters: a bad one costs tens of
optimisation steps or converges to the wrong saddle. Two guesses are offered.

*Linear* interpolation moves every atom in a straight line in Cartesian space. It is
the obvious choice and it is often a poor one: two atoms swapping places pass through
each other, and a rotating molecule gets squashed on the way round.

*IDPP* — image-dependent pair potential (Smidstrup, Pedersen, Hedegård & Jónsson,
*J. Chem. Phys.* 140, 214106 (2014)) — instead interpolates the *interatomic
distances* and relaxes each image towards them. It keeps bond lengths sensible, so the
path stays physical where linear interpolation does not. It is what should be used
unless there is a reason not to.

Both need the end points to correspond atom for atom, which is why A11 lives here too.

**Matching atoms (A11).** Two structures of the same system do not have to list their
atoms in the same order: a file written by another program, a relaxation that was
re-sorted, a supercell built a different way. Comparing them, interpolating between
them, or copying a per-atom property across requires knowing which atom is which.
Matching is by nearest position with the minimum image convention and by element, and
it is reported honestly: a match that is not one-to-one, or that moved an atom further
than a bond length, is flagged rather than quietly used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Interpolation methods.
METHODS = {
    "idpp": "IDPP — interpolate the interatomic distances (use this one)",
    "linear": "Linear — straight lines in Cartesian space",
}
#: Images between the end points, excluding them.
DEFAULT_IMAGES = 5
#: Above this distance a "match" is probably not the same atom.
FAR = 2.5


class PathError(Exception):
    """Raised when a path or a match cannot be made, with the reason in words."""


@dataclass
class PathReport:
    """What the interpolation produced, and whether it looks sane."""

    images: int = 0
    method: str = "idpp"
    #: Total length of the path in Å, summed over atoms' displacements.
    length: float = 0.0
    #: Largest distance any single atom moves between neighbouring images.
    largest_step: float = 0.0
    #: Shortest interatomic distance anywhere along the path.
    closest: float = 0.0
    #: And what it was at the end points, for comparison.
    closest_at_ends: float = 0.0
    #: Index in the chain of the structure the path was made to pass through, if any.
    middle: int | None = None
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        through = f", through image {self.middle:02d}" if self.middle is not None else ""
        text = (
            f"{self.images} images by {self.method}{through}: path {self.length:.2f} Å, "
            f"largest step {self.largest_step:.3f} Å, closest approach "
            f"{self.closest:.3f} Å"
        )
        if self.closest_at_ends:
            text += f" (ends: {self.closest_at_ends:.3f} Å)"
        return text


@dataclass
class Match:
    """Which atom of one structure is which atom of another (A11)."""

    #: ``order[i]`` is the index in the second structure matching atom ``i`` of the first.
    order: np.ndarray
    #: How far each matched pair is apart, in Å.
    distances: np.ndarray
    #: Atoms of the first structure with no acceptable partner.
    unmatched: tuple[int, ...] = ()
    one_to_one: bool = True
    warnings: list[str] = field(default_factory=list)

    @property
    def worst(self) -> float:
        finite = self.distances[np.isfinite(self.distances)]
        return float(finite.max()) if finite.size else 0.0

    def describe(self) -> str:
        text = f"{int(np.sum(self.order >= 0))} of {len(self.order)} atoms matched"
        if self.worst:
            text += f", furthest {self.worst:.3f} Å"
        if not self.one_to_one:
            text += "; not one-to-one"
        if self.unmatched:
            text += f"; {len(self.unmatched)} unmatched"
        return text


def _as_ase(structure):
    return structure.to_ase() if hasattr(structure, "to_ase") else structure


def _closest(atoms) -> float:
    if len(atoms) < 2:
        return 0.0
    if len(atoms) > 500:  # a table of all pairs would take gigabytes
        from lumacryst.core.neighbors import closest_distance

        return closest_distance(atoms, 12.0)
    distances = atoms.get_all_distances(mic=bool(np.any(atoms.pbc)))
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


def interpolate(start, end, images: int = DEFAULT_IMAGES, method: str = "idpp",
                mic: bool = True, steps: int = 100, middle=None,
                before: int | None = None):  # fmt: skip
    """Images along a path between two structures. Returns ``(list[Atoms], PathReport)``.

    The list includes both end points, so ``images=5`` gives seven structures.

    ``middle`` is a structure the path must pass through: a known or guessed saddle
    point, or an intermediate. It becomes one of the images, and the path is
    interpolated from the start to it and from it to the end, ``before`` images before
    it (half of the rest, by default) and the others after. The report gives its index
    (``report.middle``), which is the image to climb in a climbing-image NEB.
    """
    if middle is None:
        return _interpolate(start, end, images, method, mic)
    if images < 1:
        raise PathError("a path through a middle point needs at least one image: the middle")
    rest = int(images) - 1
    first_half = rest // 2 if before is None else int(before)
    if not 0 <= first_half <= rest:
        raise PathError(f"with {images} images, from 0 to {rest} can come before the middle")
    second_half = rest - first_half
    for label, other in (("the middle point", middle), ("the far end", end)):
        _check_pair(_as_ase(start), _as_ase(other), label)
    out, inn = _segment(start, middle, first_half, method, mic)
    back, _ = _segment(middle, end, second_half, method, mic)
    chain = out + back[1:]
    report = _measure(chain, method)
    report.middle = len(out) - 1
    report.warnings.extend(inn.warnings)
    return chain, report


def _segment(first, last, images: int, method: str, mic: bool):
    """One stretch of a path; ``images`` may be 0 (the two structures, side by side)."""
    if images == 0:
        a, b = _as_ase(first).copy(), _as_ase(last).copy()
        return [a, b], PathReport(images=2, method=method)
    return _interpolate(first, last, images, method, mic)


def _check_pair(first, last, label: str = "the end points") -> None:
    if len(first) != len(last):
        raise PathError(
            f"the start has {len(first)} atoms and {label} {len(last)}: a path needs them "
            "to correspond atom for atom"
        )
    if first.get_chemical_symbols() != last.get_chemical_symbols():
        raise PathError(
            f"the start and {label} list different elements in different places. Match "
            "the atoms first (Analyze → Compare Structures), then interpolate"
        )
    if np.linalg.matrix_rank(np.asarray(first.cell, float)) == 3 and not np.allclose(
        np.asarray(first.cell, float), np.asarray(last.cell, float), atol=1e-3
    ):
        raise PathError(
            f"the start and {label} have different cells. An NEB path needs one cell; "
            "relax them in the same cell first"
        )


def _interpolate(start, end, images: int, method: str, mic: bool):
    from ase.mep import NEB

    if method not in METHODS:
        raise PathError(f"unknown method {method!r}; try one of {', '.join(METHODS)}")
    if images < 1:
        raise PathError("a path needs at least one image between the end points")
    if images > 100:
        raise PathError("more than 100 images is almost certainly a mistake")
    first = _as_ase(start).copy()
    last = _as_ase(end).copy()
    _check_pair(first, last)

    chain = [first] + [first.copy() for _ in range(int(images))] + [last]
    # the force method is set explicitly only to silence ASE's warning about its
    # default: nothing here optimises the band, it is interpolated and handed back
    band = NEB(chain, method="improvedtangent")
    try:
        if method == "idpp":
            band.interpolate(method="idpp", mic=bool(mic))
        else:
            band.interpolate(mic=bool(mic))
    except Exception as error:
        raise PathError(f"the path could not be interpolated: {error}") from error

    # IDPP relaxes each image against interpolated interatomic distances, and when the
    # straight-line guess puts two atoms exactly on top of each other — two identical
    # atoms swapping places, say — its forces divide by zero and the positions come
    # back as NaN. Handing those out as a path would be worse than refusing.
    broken = [index for index, image in enumerate(chain)
              if not np.all(np.isfinite(image.get_positions()))]  # fmt: skip
    if broken:
        raise PathError(
            f"the interpolation produced no usable coordinates for image(s) "
            f"{', '.join(str(i) for i in broken)}"
            + (
                ". IDPP cannot start from a straight line that puts two atoms on the "
                "same point — which is what happens when identical atoms swap places. "
                "Use linear interpolation, or nudge one end point slightly first."
                if method == "idpp"
                else "."
            )
        )

    return chain, _measure(chain, method)


def _measure(chain, method: str) -> PathReport:
    """Length, largest step and closest approach of a path, with a warning when atoms
    come much closer along it than at its ends."""
    from itertools import pairwise

    first, last = chain[0], chain[-1]
    report = PathReport(images=len(chain), method=method)

    steps_between = [
        float(np.linalg.norm(b.get_positions() - a.get_positions(), axis=1).max())
        for a, b in pairwise(chain)
    ]
    report.largest_step = max(steps_between) if steps_between else 0.0
    report.length = float(
        sum(
            float(np.linalg.norm(b.get_positions() - a.get_positions(), axis=1).sum())
            for a, b in pairwise(chain)
        )
    )
    report.closest = min(_closest(image) for image in chain)
    report.closest_at_ends = min(_closest(first), _closest(last))
    if report.closest_at_ends and report.closest < 0.7 * report.closest_at_ends:
        report.warnings.append(
            f"Somewhere along the path two atoms come within {report.closest:.2f} Å, "
            f"against {report.closest_at_ends:.2f} Å at the end points. "
            + (
                "Linear interpolation does that when atoms pass each other; try IDPP."
                if method == "linear"
                else "Even IDPP cannot fix an end-point pair that corresponds wrongly."
            )
        )
    return report


def moved_copy(structure, indices, vector):
    """``structure`` with the atoms ``indices`` moved by ``vector`` (Cartesian, Å):
    the far end of a path in which a few atoms travel and the rest stay, such as an
    adsorbate hopping to the next site or a particle going down a nanotube.

    Positions are *not* wrapped back into the cell, so interpolating to the result
    (with the shortest-path option off) carries the atoms the whole way; a move of
    one lattice vector ends on a structure identical to the start.
    """
    atoms = _as_ase(structure).copy()
    chosen = sorted({int(i) for i in indices})
    if not chosen:
        raise PathError("select the atoms that move first")
    if chosen[0] < 0 or chosen[-1] >= len(atoms):
        raise PathError("the selection does not belong to this structure")
    shift = np.asarray(vector, float).reshape(-1)
    if shift.shape != (3,) or not np.all(np.isfinite(shift)):
        raise PathError("the move needs three numbers")
    if float(np.linalg.norm(shift)) < 1e-6:
        raise PathError("the move has no length")
    atoms.positions[chosen] += shift
    return atoms


def match_atoms(first, second, tolerance: float = FAR, by_element: bool = True) -> Match:
    """Which atom of ``second`` corresponds to each atom of ``first`` (A11).

    Nearest position wins, under the minimum image convention when the cell is
    periodic. ``by_element`` requires the elements to agree, which is almost always
    what is wanted — without it an oxygen can "match" a silicon.
    """
    a = _as_ase(first)
    b = _as_ase(second)
    if not len(a) or not len(b):
        raise PathError("both structures need atoms to match")
    cell = np.asarray(a.cell, float)
    periodic = np.linalg.matrix_rank(cell) == 3 and bool(np.any(a.pbc))
    positions_a = a.get_positions()
    positions_b = b.get_positions()
    symbols_a = np.array(a.get_chemical_symbols())
    symbols_b = np.array(b.get_chemical_symbols())

    if periodic:
        inverse = np.linalg.inv(cell)
        difference = positions_a[:, None, :] - positions_b[None, :, :]
        fractional = difference @ inverse
        fractional -= np.round(fractional)
        distances = np.linalg.norm(fractional @ cell, axis=2)
    else:
        distances = np.linalg.norm(positions_a[:, None, :] - positions_b[None, :, :], axis=2)
    if by_element:
        distances = np.where(symbols_a[:, None] == symbols_b[None, :], distances, np.inf)

    order = np.full(len(a), -1, dtype=np.int64)
    found = np.full(len(a), np.inf)
    # greedy nearest-first assignment: the closest pair anywhere is matched, then the
    # next closest among what is left. That is stable and cannot match one atom twice,
    # which a per-row argmin can.
    working = distances.copy()
    for _ in range(min(len(a), len(b))):
        flat = int(np.argmin(working))
        row, column = divmod(flat, working.shape[1])
        if not np.isfinite(working[row, column]):
            break
        order[row] = column
        found[row] = working[row, column]
        working[row, :] = np.inf
        working[:, column] = np.inf

    unmatched = tuple(int(i) for i in np.flatnonzero(order < 0))
    far = [int(i) for i in np.flatnonzero(np.isfinite(found) & (found > float(tolerance)))]
    picked = order[order >= 0].tolist()
    result = Match(order=order, distances=found, unmatched=unmatched,
                   one_to_one=len(set(picked)) == len(picked))  # fmt: skip
    if unmatched:
        result.warnings.append(
            f"{len(unmatched)} atom(s) of the first structure have no partner"
            + (" of the same element" if by_element else "")
            + ". The two structures may not be the same system."
        )
    if far:
        result.warnings.append(
            f"{len(far)} atom(s) matched to a partner more than {tolerance:g} Å away "
            f"(furthest {result.worst:.2f} Å), which is further than a bond: check that "
            "these really are the same atoms."
        )
    if len(a) != len(b):
        result.warnings.append(
            f"The structures have {len(a)} and {len(b)} atoms, so the match cannot be "
            "complete either way."
        )
    return result


def reorder(second, match: Match):
    """``second`` with its atoms in the first structure's order, for interpolating."""
    atoms = _as_ase(second)
    if np.any(match.order < 0):
        raise PathError("the match is incomplete, so the atoms cannot be put in a common order")
    return atoms[match.order.tolist()]


def copy_property(first, second, name: str, match: Match | None = None, fill=np.nan):
    """Carry a per-atom property from ``second`` onto ``first``'s atom order (A11).

    Returns the values in the first structure's order, with ``fill`` where there is no
    partner. This is how a charge, a force or a label computed on one listing of a
    structure is brought onto another.
    """
    source = _as_ase(second)
    values = source.arrays.get(name)
    if values is None:
        available = ", ".join(sorted(k for k in source.arrays if k != "positions"))
        raise PathError(f"the second structure has no {name!r} property. It has: {available}")
    match = match or match_atoms(first, second)
    values = np.asarray(values, float)
    shape = (len(_as_ase(first)), *values.shape[1:])
    out = np.full(shape, fill, dtype=float)
    picked = match.order >= 0
    out[picked] = values[match.order[picked]]
    return out
