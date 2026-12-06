"""Adlayer patterns: random coverages and symmetry-distinct configurations (D09, D10).

Both work on the sites our own finder returns (:mod:`lumacryst.builders.adsorption`),
so they need no facet name and work on any slab or particle, oxides included once the
surface says which elements are substrate (D13).

The two differ in what they are for. **Random patterns** (D09) are for sampling: a
coverage, a minimum distance between adsorbates, and as many different arrangements as
asked for, which is what feeds a set of DFT runs or a training set. **Unique patterns**
(D10) are for completeness: every arrangement of *n* adsorbates that the slab's own
symmetry cannot map onto another, which is the set worth computing when the question is
which arrangement is most stable.

Uniqueness is decided by the substrate's symmetry operations acting on the sites, not by
comparing built structures: an operation permutes the sites, so an arrangement is a set
of site indices and two arrangements are the same when some operation maps one set onto
the other. Canonicalising each set to the smallest of its images makes that one pass
with no pairwise comparison.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field

import numpy as np

from lumacryst.builders.adsorption import (
    ADSORBATES,
    Site,
    SiteError,
    find_sites,
    place_adsorbate,
)
from lumacryst.core.data import Structure

log = logging.getLogger(__name__)

#: How close two sites may be and still be called the same site (Å).
SAME_SITE = 0.3
#: Default shortest distance between two adsorbates (Å). Roughly a bond length and a
#: half: close enough to allow neighbouring hollows, far enough to refuse two molecules
#: on top of each other.
MIN_DISTANCE = 2.5
#: Arrangements enumerated before :func:`unique_patterns` gives up and says so. The
#: count grows as a binomial coefficient, so a cap is the honest way to stop.
MAX_COMBINATIONS = 2_000_000
#: Patterns returned by default.
DEFAULT_PATTERNS = 5


class PatternError(ValueError):
    """The adlayer asked for cannot be built."""


@dataclass(frozen=True)
class Pattern:
    """One arrangement: which sites are taken, by what."""

    occupied: tuple[int, ...]  # indices into the site list
    species: tuple[str, ...]  # one per occupied site, in the same order

    @property
    def count(self) -> int:
        return len(self.occupied)


@dataclass
class PatternReport:
    """What a generator produced, and what it had to leave out."""

    patterns: list[Pattern] = field(default_factory=list)
    sites: int = 0
    kinds: tuple[str, ...] = ()
    coverage: float = 0.0  # monolayers, adsorbates per on-top site
    min_distance: float = 0.0
    enumerated: int = 0  # arrangements looked at, for the unique search
    complete: bool = True  # False when a cap stopped the search
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.patterns)

    def text(self) -> str:
        lines = [
            f"{self.n} pattern(s) on {self.sites} sites",
            f"coverage {self.coverage:.3f} ML, adsorbates no closer than {self.min_distance:.2f} Å",
        ]
        if self.enumerated:
            seen = f"{self.enumerated} arrangement(s) examined"
            lines.append(seen if self.complete else seen + " (stopped at the cap)")
        lines.extend(self.notes)
        return "\n".join(lines)


# --------------------------------------------------------------------------- helpers
def _site_positions(sites: list[Site]) -> np.ndarray:
    return np.array([s.position for s in sites], float)


def _on_top_count(sites: list[Site]) -> int:
    """Monolayer reference: one adsorbate per on-top site, as in D08."""
    return max(1, sum(1 for s in sites if s.kind == "ontop"))


def _too_close(positions: np.ndarray, cell, pbc, taken: list[int], candidate: int,
               minimum: float) -> bool:  # fmt: skip
    """Whether a candidate site is within ``minimum`` of one already taken.

    Measured the short way round the periodic boundary, because two sites on opposite
    edges of the cell are neighbours in the structure that gets written out.
    """
    if not taken or minimum <= 0:
        return False
    delta = positions[taken] - positions[candidate]
    if cell is not None and np.any(pbc):
        inverse = np.linalg.pinv(np.asarray(cell, float))
        fractional = delta @ inverse
        fractional[:, np.asarray(pbc, bool)] -= np.round(fractional[:, np.asarray(pbc, bool)])
        delta = fractional @ np.asarray(cell, float)
    return bool((np.linalg.norm(delta, axis=1) < minimum).any())


def _build(structure: Structure, sites: list[Site], pattern: Pattern, height: float | None):
    """The slab with one adsorbate on each occupied site."""
    atoms = structure.to_ase().copy()
    for index, name in zip(pattern.occupied, pattern.species, strict=True):
        site = sites[index]
        atoms = place_adsorbate(
            atoms,
            name,
            np.array(site.position, float),
            np.array(site.normal, float),
            _height_for(name) if height is None else height,
        )
    return atoms


def _height_for(name: str) -> float:
    """Where an adsorbate sits above its site (Å): a bond length, near enough to start
    a relaxation from. Single atoms sit closer than molecules."""
    return 1.5 if len(ADSORBATES.get(name, (name, 0))[0]) <= 2 else 2.0


def _check_species(species) -> tuple[str, ...]:
    names = (species,) if isinstance(species, str) else tuple(species)
    if not names:
        raise PatternError("no adsorbate was given")
    unknown = [n for n in names if n not in ADSORBATES]
    if unknown:
        raise PatternError(
            f"unknown adsorbate(s) {', '.join(unknown)}; "
            f"the ones available are {', '.join(sorted(ADSORBATES))}"
        )
    return names


def _sites_of(structure: Structure, kinds, substrate) -> list[Site]:
    try:
        sites = find_sites(structure, substrate=substrate)
    except SiteError as e:
        raise PatternError(str(e)) from e
    if kinds:
        wanted = {kinds} if isinstance(kinds, str) else set(kinds)
        sites = [s for s in sites if s.kind in wanted]
    if not sites:
        raise PatternError("this structure has no adsorption sites of that kind")
    return sites


# ------------------------------------------------------------------ D09: random
def random_patterns(
    structure: Structure,
    species="CO",
    count: int | None = None,
    coverage: float | None = None,
    min_distance: float = MIN_DISTANCE,
    patterns: int = DEFAULT_PATTERNS,
    kinds=None,
    seed: int = 0,
    height: float | None = None,
    substrate=None,
) -> tuple[list, PatternReport]:
    """Random adlayers with a shortest distance between adsorbates (D09).

    Either ``count`` adsorbates or a ``coverage`` in monolayers; a monolayer is one
    adsorbate per on-top site, the same definition the coverage analysis uses (D08).
    Sites are filled in a random order and a site too close to one already taken is
    skipped, so the distance rule is kept by construction rather than by rejecting
    whole patterns -- which, near the greatest coverage the rule allows, would reject
    almost all of them.

    Returns the built structures and a report. Patterns that come out identical are
    returned once, so asking for more than the slab can arrange gives fewer.
    """
    names = _check_species(species)
    sites = _sites_of(structure, kinds, substrate)
    positions = _site_positions(sites)
    ase_atoms = structure.to_ase()
    cell, pbc = ase_atoms.cell, ase_atoms.pbc
    monolayer = _on_top_count(sites)

    asked = coverage
    if count is None:
        if coverage is None:
            raise PatternError("give either a number of adsorbates or a coverage")
        count = max(1, round(coverage * monolayer))
    if count <= 0:
        raise PatternError("a pattern needs at least one adsorbate")
    if count > len(sites):
        raise PatternError(
            f"{count} adsorbates asked for but only {len(sites)} sites are available"
        )

    rng = np.random.default_rng(seed)
    found: list[Pattern] = []
    seen: set[tuple] = set()
    short = 0
    for _ in range(patterns * 20):  # tries, not patterns: duplicates are dropped
        if len(found) >= patterns:
            break
        order = rng.permutation(len(sites))
        taken: list[int] = []
        for candidate in order:
            if len(taken) >= count:
                break
            if _too_close(positions, cell, pbc, taken, int(candidate), min_distance):
                continue
            taken.append(int(candidate))
        if len(taken) < count:
            short += 1
            continue
        chosen = tuple(sorted(taken))
        picked = tuple(names[rng.integers(len(names))] for _ in chosen)
        key = (chosen, picked)
        if key in seen:
            continue
        seen.add(key)
        found.append(Pattern(chosen, picked))

    report = PatternReport(
        patterns=found,
        sites=len(sites),
        kinds=tuple(sorted({s.kind for s in sites})),
        coverage=count / monolayer,
        min_distance=min_distance,
    )
    if not found:
        raise PatternError(
            f"{count} adsorbates cannot be placed {min_distance:.2f} Å apart on this "
            f"surface; lower the coverage or the distance"
        )
    if asked is not None and abs(report.coverage - asked) > 1e-9:
        # a coverage is a whole number of adsorbates on a whole number of sites, so
        # the one asked for is rarely the one the cell can hold
        report.notes.append(
            f"{asked:.3f} ML was asked for; {count} adsorbate(s) on {monolayer} "
            f"on-top site(s) is {report.coverage:.3f} ML"
        )
    if len(found) < patterns:
        report.notes.append(
            f"{len(found)} of the {patterns} asked for: the rest repeated an "
            "arrangement already found"
            + (f", and {short} attempt(s) could not fit them all" if short else "")
        )
    return [_build(structure, sites, p, height) for p in found], report


# ------------------------------------------------- D10: symmetry-distinct patterns
def unique_patterns(
    structure: Structure,
    species="CO",
    count: int = 1,
    min_distance: float = 0.0,
    kinds=None,
    max_patterns: int = 200,
    symprec: float = 1e-2,
    height: float | None = None,
    substrate=None,
) -> tuple[list, PatternReport]:
    """Every arrangement of ``count`` adsorbates the surface's symmetry keeps distinct.

    One species, so that an arrangement is a set of occupied sites. The substrate's
    symmetry operations are found with spglib and turned into permutations of the
    sites; an arrangement is then canonicalised to the smallest set among its images,
    and one representative of each is kept.

    ``min_distance`` applies here too, so arrangements that put two adsorbates on top
    of one another are left out before the symmetry work rather than after.
    """
    names = _check_species(species)
    if len(names) != 1:
        raise PatternError(
            "a unique enumeration takes one adsorbate; for several, place them in turn"
        )
    sites = _sites_of(structure, kinds, substrate)
    if count <= 0:
        raise PatternError("a pattern needs at least one adsorbate")
    if count > len(sites):
        raise PatternError(
            f"{count} adsorbates asked for but only {len(sites)} sites are available"
        )
    total = _combinations(len(sites), count)
    if total > MAX_COMBINATIONS:
        raise PatternError(
            f"{total:.3g} arrangements of {count} adsorbates on {len(sites)} sites is "
            "too many to enumerate; use fewer sites (choose a site kind) or the random "
            "patterns instead"
        )

    positions = _site_positions(sites)
    ase_atoms = structure.to_ase()
    cell, pbc = ase_atoms.cell, ase_atoms.pbc
    permutations = _site_permutations(structure, positions, symprec)

    seen: set[tuple[int, ...]] = set()
    found: list[Pattern] = []
    examined = 0
    complete = True
    for combination in itertools.combinations(range(len(sites)), count):
        examined += 1
        if min_distance > 0 and _any_too_close(positions, cell, pbc, combination, min_distance):
            continue
        key = _canonical(combination, permutations)
        if key in seen:
            continue
        seen.add(key)
        found.append(Pattern(tuple(combination), (names[0],) * count))
        if len(found) >= max_patterns:
            complete = False
            break

    report = PatternReport(
        patterns=found,
        sites=len(sites),
        kinds=tuple(sorted({s.kind for s in sites})),
        coverage=count / _on_top_count(sites),
        min_distance=min_distance,
        enumerated=examined,
        complete=complete,
    )
    report.notes.append(
        f"{len(permutations)} symmetry operation(s) of the substrate were used"
        if len(permutations) > 1
        else "the substrate has no symmetry beyond the identity, so every arrangement is distinct"
    )
    if not complete:
        report.notes.append(f"stopped at {max_patterns}; raise the limit to see the rest")
    if not found:
        raise PatternError("no arrangement keeps the adsorbates that far apart; lower the distance")
    return [_build(structure, sites, p, height) for p in found], report


def _combinations(n: int, k: int) -> float:
    from math import comb

    return float(comb(n, k))


def _any_too_close(positions, cell, pbc, combination, minimum: float) -> bool:
    chosen = list(combination)
    for i, index in enumerate(chosen):
        if _too_close(positions, cell, pbc, chosen[:i], index, minimum):
            return True
    return False


def _canonical(combination, permutations) -> tuple[int, ...]:
    """The smallest image of an arrangement under the substrate's symmetry."""
    best = tuple(sorted(combination))
    for permutation in permutations:
        image = tuple(sorted(int(permutation[i]) for i in combination))
        if image < best:
            best = image
    return best


def _site_permutations(structure: Structure, positions: np.ndarray, symprec: float):
    """Each symmetry operation of the substrate, as a permutation of the sites.

    An operation that does not map every site onto another site is dropped: it is a
    symmetry of the crystal but not of the set of sites, which happens when the slab
    has been cut so that the two faces differ.
    """
    identity = np.arange(len(positions))
    try:
        import spglib

        ase_atoms = structure.to_ase()
        cell = (
            np.asarray(ase_atoms.cell, float),
            np.asarray(ase_atoms.get_scaled_positions(), float),
            np.asarray(ase_atoms.numbers, int),
        )
        data = spglib.get_symmetry(cell, symprec=symprec)
    except Exception as e:  # a slab with no cell, or spglib refusing it
        log.debug("site symmetry unavailable (%s); every arrangement is distinct", e)
        return [identity]
    if data is None:
        return [identity]

    lattice = np.asarray(structure.cell, float)
    inverse = np.linalg.pinv(lattice)
    fractional = positions @ inverse
    permutations = [identity]
    for rotation, translation in zip(data["rotations"], data["translations"], strict=True):
        moved = fractional @ np.asarray(rotation, float).T + np.asarray(translation, float)
        mapping = _match(moved, fractional, lattice)
        if mapping is None:
            continue
        if not np.array_equal(mapping, identity):
            permutations.append(mapping)
    return permutations


def _match(moved: np.ndarray, original: np.ndarray, lattice: np.ndarray):
    """Index in ``original`` of every row of ``moved``, or None if any is not there."""
    delta = moved[:, None, :] - original[None, :, :]
    delta -= np.round(delta)
    distance = np.linalg.norm(delta @ lattice, axis=2)
    nearest = np.argmin(distance, axis=1)
    if (distance[np.arange(len(moved)), nearest] > SAME_SITE).any():
        return None
    if len(set(nearest.tolist())) != len(nearest):
        return None
    return nearest
