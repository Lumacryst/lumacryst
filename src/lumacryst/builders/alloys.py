"""Special quasirandom structures and ordering enumeration (B09, B10).

Both wrap `icet <https://icet.materialsmodeling.org>`_ (MPL-2.0, an optional extra
rather than a core dependency, so an install that never builds an alloy does not carry
it). icet is the right tool for both: it builds the cluster space once and either
anneals a supercell towards the random correlations (an SQS) or walks every distinct
decoration of a cell (the enumeration). Neither is reimplemented here.

What this module adds is the part a wrapper has to get right: saying what the result
*is*. An SQS is not "the random structure"; it is the arrangement in a cell of the
size you allowed whose short-range order comes closest to random, and how close that
is depends entirely on the cell being big enough. So :class:`SqsReport` carries the
cluster vector's distance from the random one, pair by pair, and says plainly when a
cell is too small for the concentration asked for.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.data import Structure

log = logging.getLogger(__name__)

#: Pair, triplet and quadruplet cutoffs (Å) when none are given. Pairs to 7 Å and
#: triplets to 5 Å is the usual starting point for a metallic fcc or bcc alloy: far
#: enough to carry the first few shells, short enough that the fit stays quick.
DEFAULT_CUTOFFS = (7.0, 5.0)
#: Monte Carlo steps when none are asked for. icet's own default scales with the
#: system; this is a floor so a small cell still gets a fair anneal.
DEFAULT_STEPS = 3000
#: Structures an enumeration will return before it stops and says there are more.
MAX_ENUMERATED = 500
#: Atoms past which an SQS anneal is refused: the cluster space is rebuilt on every
#: step and it stops being interactive long before this.
MAX_SQS_ATOMS = 2000


class AlloyError(ValueError):
    """The alloy structure asked for cannot be made."""


def _icet():
    try:
        import icet  # noqa: F401
    except ImportError as e:
        raise AlloyError(
            "special quasirandom structures and ordering enumeration need icet, "
            "which is not installed. Install it with `pip install icet` (or "
            "`pip install lumacryst[alloys]`); it is MPL-2.0."
        ) from e
    return True


@dataclass
class SqsReport:
    """What the anneal produced, and how random it actually is."""

    elements: tuple[str, ...] = ()
    concentrations: dict[str, float] = field(default_factory=dict)
    achieved: dict[str, float] = field(default_factory=dict)
    atoms: int = 0
    cutoffs: tuple[float, ...] = ()
    #: |cluster vector - random| per orbit, in icet's order (the first is the zerolet).
    deviations: tuple[float, ...] = ()
    steps: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def worst(self) -> float:
        """The orbit furthest from random.

        Read this next to :attr:`matched`, not on its own. A good SQS in a small cell
        typically matches almost every orbit exactly and misses one that the cell
        simply cannot satisfy, so the worst orbit alone makes an excellent structure
        look poor: on fcc Au-Pd at 16 atoms the SQS matches 13 of 14 orbits to zero
        and the fourteenth by 0.33, which beats a random decoration on the average
        over orbits while losing to it on the maximum.
        """
        return float(max(self.deviations)) if self.deviations else 0.0

    @property
    def mean(self) -> float:
        """Mean distance from random over the orbits: the figure of merit that
        actually tracks what the anneal optimises."""
        return float(np.mean(self.deviations)) if self.deviations else 0.0

    @property
    def matched(self) -> int:
        """Orbits whose correlation is the random one, to rounding."""
        return int(sum(1 for d in self.deviations if d < 1e-6))

    def text(self) -> str:
        wanted = ", ".join(f"{k} {v:.3f}" for k, v in sorted(self.concentrations.items()))
        got = ", ".join(f"{k} {v:.3f}" for k, v in sorted(self.achieved.items()))
        n = len(self.deviations)
        lines = [
            f"{self.atoms} atoms of {', '.join(self.elements)}",
            f"asked for {wanted}; the cell holds {got}",
            f"cutoffs {', '.join(f'{c:g} Å' for c in self.cutoffs)}, {self.steps} steps",
            f"{self.matched} of {n} orbits are random to rounding; "
            f"mean distance {self.mean:.4f}, furthest {self.worst:.4f}",
        ]
        lines.extend(self.notes)
        return "\n".join(lines)


def _as_fractions(concentrations, elements) -> dict[str, float]:
    if concentrations is None:
        return {e: 1 / len(elements) for e in elements}
    share = {str(k): float(v) for k, v in dict(concentrations).items()}
    missing = [e for e in elements if e not in share]
    if missing:
        raise AlloyError(f"no concentration given for {', '.join(missing)}")
    extra = [k for k in share if k not in elements]
    if extra:
        raise AlloyError(f"{', '.join(extra)} is not one of the elements")
    total = sum(share.values())
    if total <= 0:
        raise AlloyError("the concentrations must add up to something")
    return {k: v / total for k, v in share.items()}


def sqs(
    structure: Structure,
    elements,
    concentrations=None,
    max_size: int = 8,
    cutoffs=DEFAULT_CUTOFFS,
    steps: int | None = None,
    seed: int = 0,
) -> tuple[object, SqsReport]:
    """A special quasirandom structure on the lattice of ``structure`` (B09).

    ``max_size`` is how many primitive cells the supercell may hold; icet anneals
    towards the random cluster vector within that. The concentrations have to be ones
    the cell can actually hold -- a half-and-half alloy needs an even number of sites
    -- and icet says so when they are not, which is passed on rather than smoothed
    over.
    """
    _icet()
    from icet import ClusterSpace
    from icet.tools.structure_generation import generate_sqs

    names = tuple(str(e) for e in elements)
    if len(names) < 2:
        raise AlloyError("an alloy needs at least two elements")
    if len(set(names)) != len(names):
        raise AlloyError("the elements must differ")
    target = _as_fractions(concentrations, names)
    cuts = [float(c) for c in cutoffs]
    if not cuts:
        raise AlloyError("at least one cutoff is needed")

    primitive = structure.to_ase().copy()
    if len(primitive) * max_size > MAX_SQS_ATOMS:
        raise AlloyError(
            f"{len(primitive)} atoms over {max_size} cells is more than the "
            f"{MAX_SQS_ATOMS} this will anneal in reasonable time; use a smaller cell "
            "or fewer repeats"
        )
    try:
        space = ClusterSpace(primitive, cuts, [list(names)] * len(primitive))
    except Exception as e:
        raise AlloyError(f"the cluster space could not be built: {e}") from e

    n_steps = DEFAULT_STEPS if steps is None else int(steps)
    try:
        # icet's own seed, not numpy's: the anneal has its own stream, and seeding
        # numpy alone left the result different from one run to the next -- which the
        # validation caught by scoring 100 % one run and 68 % the next.
        atoms = generate_sqs(
            cluster_space=space,
            max_size=int(max_size),
            target_concentrations=target,
            n_steps=n_steps,
            random_seed=int(seed),
        )
    except Exception as e:
        raise AlloyError(f"no SQS could be made: {e}") from e

    symbols = atoms.get_chemical_symbols()
    achieved = {e: symbols.count(e) / len(symbols) for e in names}
    vector = np.asarray(space.get_cluster_vector(atoms), float)
    random_vector = np.zeros_like(vector)
    random_vector[0] = 1.0  # the zerolet is 1 for any structure; the rest are 0 at random
    deviations = np.abs(vector - random_vector)

    report = SqsReport(
        elements=names,
        concentrations=target,
        achieved=achieved,
        atoms=len(atoms),
        cutoffs=tuple(cuts),
        deviations=tuple(float(d) for d in deviations),
        steps=n_steps,
    )
    for element in names:
        if abs(achieved[element] - target[element]) > 1e-9:
            report.notes.append(
                "a concentration is a whole number of atoms: "
                f"{element} came out at {achieved[element]:.3f}, not "
                f"{target[element]:.3f}, in {len(atoms)} sites"
            )
    unmatched = len(report.deviations) - report.matched
    if unmatched > max(1, len(report.deviations) // 4):
        # one stubborn orbit is normal in a small cell; a quarter of them is a cell
        # too small to be called quasirandom at these cutoffs
        report.notes.append(
            f"{unmatched} of {len(report.deviations)} orbits are not random in this "
            "cell: allow more cells, or shorten the cutoffs"
        )
    return atoms, report


@dataclass
class EnumerationReport:
    """Every distinct decoration found, and whether that was all of them."""

    elements: tuple[str, ...] = ()
    sizes: tuple[int, ...] = ()
    found: int = 0
    complete: bool = True
    formulas: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = [
            f"{self.found} distinct structure(s) of {', '.join(self.elements)}",
            f"over {', '.join(str(s) for s in self.sizes)} primitive cell(s)",
        ]
        if not self.complete:
            lines.append(f"stopped at {MAX_ENUMERATED}; there are more")
        lines.extend(self.notes)
        return "\n".join(lines)


def orderings(
    structure: Structure,
    elements,
    sizes=(1, 2, 3, 4),
    concentration_restrictions=None,
    limit: int = MAX_ENUMERATED,
) -> tuple[list, EnumerationReport]:
    """Every symmetry-distinct decoration of the lattice, cell size by cell size (B10).

    This is the complete answer that :func:`sqs` approximates: for small cells every
    ordering can be written down, and the enumeration is what you want when the cells
    are small enough to compute all of them. ``concentration_restrictions`` is icet's,
    e.g. ``{"Au": (0.4, 0.6)}`` to keep only cells near equiatomic.
    """
    _icet()
    from icet.tools import enumerate_structures

    names = [str(e) for e in elements]
    if len(names) < 2:
        raise AlloyError("an enumeration needs at least two elements")
    wanted = [int(s) for s in sizes]
    if any(s < 1 for s in wanted):
        raise AlloyError("a cell size is a whole number of primitive cells")

    primitive = structure.to_ase().copy()
    found = []
    complete = True
    try:
        for atoms in enumerate_structures(
            primitive,
            sizes=wanted,
            chemical_symbols=names,
            concentration_restrictions=concentration_restrictions,
        ):
            found.append(atoms)
            if len(found) >= limit:
                complete = False
                break
    except Exception as e:
        raise AlloyError(f"the orderings could not be enumerated: {e}") from e

    report = EnumerationReport(
        elements=tuple(names),
        sizes=tuple(wanted),
        found=len(found),
        complete=complete,
        formulas=[a.get_chemical_formula() for a in found],
    )
    if not found:
        raise AlloyError(
            "no ordering satisfies that: check the cell sizes and any concentration restrictions"
        )
    return found, report
