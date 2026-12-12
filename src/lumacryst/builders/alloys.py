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
    from lumacryst.core import addons

    try:
        import icet  # noqa: F401
    except ImportError as e:
        raise AlloyError(
            "Special quasirandom structures and ordering enumeration need icet. "
            + addons.hint("icet")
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
    #: icet's measure of an SQS (Walle, Tiwary et al. 2013): the summed distance from
    #: the random correlations, less the pair radius out to which they are matched
    #: exactly. Lower is better; None where it could not be measured.
    score: float | None = None
    #: The pair distance (Å) out to which every pair correlation is the random one.
    pair_range: float = 0.0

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
        if self.score is not None:
            reach = (
                f"pair correlations are random out to {self.pair_range:.2f} Å"
                if self.pair_range > 0
                else "the nearest-neighbour pair correlation is not exactly random"
            )
            lines.append(f"{reach}; score {self.score:.4f} (lower is better)")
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


# ----------------------------------------------------------------- candidates
#: Seconds between two looks at the files mcsqs writes while it runs.
ENGINES = ("icet", "mcsqs")
MAX_CANDIDATE_ATOMS = 2000


@dataclass
class Candidate:
    """One quasirandom structure and how good it is."""

    atoms: object
    report: SqsReport
    #: mcsqs's own objective function (lower is better; None for icet, and
    #: -inf for ATAT's "Perfect_match").
    objective: float | None = None
    source: str = ""

    @property
    def merit(self) -> tuple:
        """What candidates are ranked by, best first: icet's score where it could be
        measured (what the built-in search minimises, and close to what mcsqs does:
        match the nearest shells exactly, then be near on the rest), else mcsqs's
        own objective."""
        if self.report.score is not None:
            return (0, self.report.score, self.report.mean)
        return (1, self.objective if self.objective is not None else 0.0, 0.0)


def parse_composition(text: str) -> dict[str, float]:
    """``Co Cr Fe Ni`` (equal parts), ``Co 1 Cr 1 Fe 2`` or ``Co0.2Cr0.2Fe0.6`` ->
    fractions that add up to one."""
    import re

    from ase.data import atomic_numbers

    found = re.findall(r"([A-Z][a-z]?)\s*[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)?", text)
    left = re.sub(r"([A-Z][a-z]?)\s*[:=]?\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)?", "", text)
    if left.strip(" ,;%\t\n"):
        raise AlloyError(
            f"could not read '{left.strip()}': write the elements with their shares, "
            "like Co 1 Cr 1 Fe 1 Ni 1, or just Co Cr Fe Ni for equal parts"
        )
    if len(found) < 2:
        raise AlloyError("an alloy needs at least two elements")
    share: dict[str, float] = {}
    for symbol, amount in found:
        if symbol not in atomic_numbers:
            raise AlloyError(f"{symbol} is not an element")
        if symbol in share:
            raise AlloyError(f"{symbol} is given twice")
        share[symbol] = float(amount) if amount else 1.0
    if min(share.values()) <= 0:
        raise AlloyError("every element needs a share above zero")
    total = sum(share.values())
    return {k: v / total for k, v in share.items()}


def mixing_sites(structure, sublattice: str | None = None) -> list[int]:
    """The sites of the open cell that get the mixture: all, or one element's."""
    symbols = list(structure.symbols)
    if not sublattice:
        return list(range(len(symbols)))
    sites = [i for i, s in enumerate(symbols) if s == sublattice]
    if not sites:
        raise AlloyError(f"the structure has no {sublattice} sites")
    return sites


def whole_counts(composition: dict[str, float], sites: int) -> dict[str, int]:
    """How many atoms of each element ``sites`` sites hold: the fractions rounded to
    whole atoms that add up exactly (largest remainders first)."""
    exact = {k: v * sites for k, v in composition.items()}
    counts = {k: int(np.floor(v + 1e-9)) for k, v in exact.items()}
    short = sites - sum(counts.values())
    for k in sorted(exact, key=lambda k: exact[k] - counts[k], reverse=True)[:short]:
        counts[k] += 1
    empty = [k for k, v in counts.items() if v == 0]
    if empty:
        raise AlloyError(
            f"{sites} sites are too few to hold any {', '.join(empty)} at these fractions: "
            "use a larger supercell"
        )
    return counts


def find_mcsqs(folder: str | None = None) -> str | None:
    """Where ATAT's ``mcsqs`` is: in ``folder`` if given, else on the PATH. pymatgen's
    wrapper also needs ``str2cif`` beside it."""
    import os
    import shutil

    path = None
    if folder:
        path = os.pathsep.join([str(folder), os.environ.get("PATH", "")])
    found = shutil.which("mcsqs", path=path)
    if found and shutil.which("str2cif", path=path):
        return found
    return None


def _cluster_space(primitive, names, sites, cutoffs):
    from icet import ClusterSpace

    allowed = [[s] for s in primitive.get_chemical_symbols()]
    for i in sites:
        allowed[i] = list(names)
    return ClusterSpace(primitive, [float(c) for c in cutoffs], allowed)


def _random_vector(space, fractions) -> np.ndarray | None:
    """The cluster vector of the infinite random alloy at these fractions (not zero
    unless the alloy is an equal binary one)."""
    try:
        from icet.tools.structure_generation import _get_sqs_cluster_vector

        return np.asarray(_get_sqs_cluster_vector(space, {"A": dict(fractions)}), float)
    except Exception:
        log.debug("icet's random cluster vector could not be had", exc_info=True)
        return None


def _score(space, target, atoms, names, sites_total, wanted, cutoffs, steps=0) -> SqsReport:
    symbols = atoms.get_chemical_symbols()
    mixed = sum(symbols.count(e) for e in names) or 1
    report = SqsReport(
        elements=tuple(names), concentrations=dict(wanted),
        achieved={e: symbols.count(e) / mixed for e in names}, atoms=len(atoms),
        cutoffs=tuple(float(c) for c in cutoffs), steps=int(steps),
    )  # fmt: skip
    if space is not None and target is not None:
        try:
            from mchammer.calculators.target_vector_calculator import compare_cluster_vectors

            vector = np.asarray(space.get_cluster_vector(atoms), float)
            difference = np.abs(vector - target)
            report.deviations = tuple(float(d) for d in difference)
            orbits = space.as_list
            report.score = float(compare_cluster_vectors(vector, target, orbits))
            for index, d in enumerate(difference):
                if orbits[index]["order"] != 2:
                    continue
                if d >= 1e-5:
                    break
                report.pair_range = 2.0 * float(orbits[index]["radius"])
        except Exception as e:
            report.notes.append(f"its correlations could not be measured here ({e})")
    for element in names:
        if abs(report.achieved[element] - wanted[element]) > 1e-9:
            report.notes.append(
                f"a fraction is a whole number of atoms: {element} is "
                f"{report.achieved[element]:.4f}, not {wanted[element]:.4f}, in {mixed} sites"
            )
    return report


def sqs_candidates(structure, composition, repeat=(2, 2, 2), cutoffs=DEFAULT_CUTOFFS,
                   engine: str = "icet", count: int = 3, steps: int | None = None,
                   seed: int = 0, minutes: float = 1.0, instances: int | None = None,
                   atat: str | None = None, sublattice: str | None = None, progress=None,
                   workdir=None) -> list[Candidate]:  # fmt: skip
    """Several special quasirandom structures of one alloy, best first (B09).

    The open cell, repeated ``repeat`` times, is the supercell; ``composition`` is
    element -> fraction for the mixing sites (all of them, or those of the element
    ``sublattice``). Fractions are rounded to whole atoms. Two engines:

    * ``"icet"``: simulated annealing from ``count`` different seeds.
    * ``"mcsqs"``: ATAT's program through pymatgen's wrapper, for ``minutes``, as
      ``instances`` runs side by side (at least ``count``), each giving a candidate.
      ATAT is not part of LumaCryst: it is found on the PATH or in ``atat``.

    Every candidate is scored the same way where icet is installed: the distance of
    its cluster correlations from those of the infinite random alloy, orbit by orbit.
    ``progress(done, total, text)`` is called as candidates arrive.
    """
    if engine not in ENGINES:
        raise AlloyError(f"the engine is one of {', '.join(ENGINES)}")
    names = tuple(composition)
    fractions = _as_fractions(composition, names)
    if len(names) < 2:
        raise AlloyError("an alloy needs at least two elements")
    repeat = tuple(int(n) for n in repeat)
    if len(repeat) != 3 or min(repeat) < 1:
        raise AlloyError("the supercell is three whole repeats of the open cell")
    primitive = structure.to_ase().copy()
    if not all(primitive.pbc):
        raise AlloyError("an SQS is made on a lattice that repeats in all three directions")
    sites = mixing_sites(structure, sublattice)
    cells = repeat[0] * repeat[1] * repeat[2]
    if len(primitive) * cells > MAX_CANDIDATE_ATOMS:
        raise AlloyError(
            f"{len(primitive) * cells} atoms is more than the {MAX_CANDIDATE_ATOMS} this "
            "is meant for: use fewer repeats"
        )
    counts = whole_counts(fractions, len(sites) * cells)
    mixed = sum(counts.values())
    wanted = {k: v / mixed for k, v in counts.items()}  # what the cell can hold
    cuts = [float(c) for c in cutoffs if float(c) > 0]
    if not cuts:
        raise AlloyError("at least the pair cutoff is needed")
    count = max(1, int(count))

    space = target = None
    try:
        _icet()
        space = _cluster_space(primitive, names, sites, cuts)
        target = _random_vector(space, wanted)
    except AlloyError:
        if engine == "icet":
            raise
    except Exception as e:
        if engine == "icet":
            raise AlloyError(f"the cluster space could not be built: {e}") from e

    found: list[Candidate] = []
    if engine == "icet":
        from icet.tools.structure_generation import generate_sqs_from_supercells

        n_steps = DEFAULT_STEPS if steps is None else int(steps)
        supercell = primitive.repeat(repeat)
        for k in range(count):
            if progress is not None:
                progress(k, count, f"annealing candidate {k + 1} of {count}")
            try:
                atoms = generate_sqs_from_supercells(
                    cluster_space=space, supercells=[supercell.copy()],
                    target_concentrations=wanted, n_steps=n_steps, random_seed=int(seed) + k,
                )  # fmt: skip
            except Exception as e:
                raise AlloyError(f"no SQS could be made: {e}") from e
            report = _score(space, target, atoms, names, mixed, fractions, cuts, n_steps)
            found.append(Candidate(atoms, report, None, f"icet, seed {int(seed) + k}"))
    else:
        found = _run_mcsqs(
            primitive, names, sites, wanted, fractions, repeat, cuts, count, minutes,
            instances, atat, space, target, progress, workdir,
        )  # fmt: skip
    found.sort(key=lambda c: c.merit)
    if progress is not None:
        progress(count, count, "done")
    return found


def _disordered(primitive, names, sites, wanted):
    """The open cell as a pymatgen structure with the mixture on its mixing sites."""
    from pymatgen.core import Lattice
    from pymatgen.core import Structure as PmgStructure

    species = [{s: 1.0} for s in primitive.get_chemical_symbols()]
    for i in sites:
        species[i] = {k: float(v) for k, v in wanted.items()}
    return PmgStructure(Lattice(np.asarray(primitive.cell)), species,
                        primitive.get_scaled_positions())  # fmt: skip


def collect_mcsqs(directory) -> list[tuple[object, float | None, str]]:
    """What mcsqs has written into ``directory`` so far: (atoms, objective, name) for
    every ``bestsqs*.out``, read without ATAT's own programs. Also what is left to
    show when a search is stopped before its time is up."""
    import warnings
    from pathlib import Path

    from pymatgen.core import Structure as PmgStructure
    from pymatgen.io.ase import AseAtomsAdaptor

    out = []
    directory = Path(directory)
    numbered = sorted(directory.glob("bestsqs[0-9]*.out"))
    for path in numbered or sorted(directory.glob("bestsqs.out")):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                atoms = AseAtomsAdaptor.get_atoms(PmgStructure.from_file(path))
        except Exception:
            log.debug("could not read %s", path, exc_info=True)
            continue
        objective = None
        corr = path.with_name(path.name.replace("bestsqs", "bestcorr"))
        try:
            last = corr.read_text(encoding="utf-8").strip().splitlines()[-1]
            value = last.split("=")[-1].strip()
            objective = float("-inf") if value == "Perfect_match" else float(value)
        except (OSError, ValueError, IndexError):
            pass
        atoms.pbc = True
        out.append((atoms, objective, path.stem))
    return out


def _run_mcsqs(primitive, names, sites, wanted, fractions, repeat, cuts, count,
               minutes, instances, atat, space, target, progress, workdir):  # fmt: skip
    import os
    import tempfile

    if find_mcsqs(atat) is None:
        raise AlloyError(
            "ATAT's mcsqs and str2cif were not found"
            + (f" in {atat}" if atat else " on the PATH")
            + ". ATAT is a separate program (https://www.brown.edu/Departments/Engineering/"
            "Labs/avdw/atat/); give its folder, or use the built-in method."
        )
    if atat:
        os.environ["PATH"] = os.pathsep.join([str(atat), os.environ.get("PATH", "")])
    import importlib

    from pymatgen.command_line import mcsqs_caller

    # pymatgen decides whether ATAT is there when its module is first imported, so
    # a folder given afterwards would never count: have it look again
    run_mcsqs = importlib.reload(mcsqs_caller).run_mcsqs
    clusters = {2 + k: c for k, c in enumerate(cuts)}
    runs = max(int(instances or 0), count, 1)
    directory = str(workdir or tempfile.mkdtemp(prefix="lumacryst-mcsqs-"))
    os.makedirs(directory, exist_ok=True)
    if progress is not None:
        progress(0, 1, f"mcsqs is searching for {float(minutes):g} min, {runs} runs side by side")
    problem = None
    try:
        run_mcsqs(_disordered(primitive, names, sites, wanted), clusters, scaling=list(repeat),
                  search_time=float(minutes), directory=directory, instances=runs)  # fmt: skip
    except Exception as e:  # it may still have written structures: look before giving up
        problem = e
    got = collect_mcsqs(directory)
    if not got:
        raise AlloyError(
            f"mcsqs gave no structure: {problem or 'it wrote none'}. A longer search time, "
            "shorter cutoffs or fewer runs side by side usually help."
        )
    found = []
    for atoms, objective, name in got:
        report = _score(space, target, atoms, names, 0, fractions, cuts)
        if problem is not None and not isinstance(problem, TimeoutError):
            report.notes.append(f"mcsqs ended early: {problem}")
        found.append(Candidate(atoms, report, objective, f"mcsqs, {name}"))
    return found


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
