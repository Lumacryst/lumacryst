"""Genetic search for the lowest-energy arrangement of adsorbates on a surface (D12).

The chemical-ordering search of :mod:`lumacryst.analysis.genetic` decides which
element sits on each atom; this one decides which of the surface's adsorption sites
are occupied. An individual is a set of ``count`` sites out of those the site finder
gives. Children take the sites on one side of a random line from one parent and the
rest from the other, are repaired to the right number, and may have one adsorbate
moved to a free site; arrangements with two adsorbates closer than ``minimum`` are
never made. Energies come from a built-in calculator (single points by default, or
a short relaxation of the adsorbates over a frozen slab) and are remembered, so no
arrangement is computed twice.

Ours rather than ACAT's operators, as decided for the catalysis tools on 2 Dec: the
core install needs nothing new. It finds low arrangements, not provably the lowest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.calculators import display_name
from lumacryst.analysis.genetic import GeneticCancelled, GeneticError, GeneticSettings

__all__ = ["AdlayerResult", "GeneticCancelled", "GeneticError", "adlayer_energy",
           "candidate_sites", "search"]  # fmt: skip


@dataclass
class AdlayerResult:
    species: str
    sites: list  # the candidate sites searched over
    best: tuple[int, ...]  # indices into ``sites``
    energy: float  # eV, of the best arrangement
    worst: float  # eV, the highest energy met
    first: float  # eV, the best of the starting population
    history: list[tuple[float, float]]
    evaluated: int
    heights: tuple[float, ...]
    settings: GeneticSettings
    calculator: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def start_energy(self) -> float:
        return self.first

    def placements(self):
        """(species, position, normal, height) of the best arrangement."""
        return [(self.species, self.sites[i].position, self.sites[i].normal, self.heights[i])
                for i in self.best]  # fmt: skip

    def kinds(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.best:
            out[self.sites[i].label] = out.get(self.sites[i].label, 0) + 1
        return out

    def summary(self) -> str:
        where = ", ".join(f"{n} × {k}" for k, n in sorted(self.kinds().items()))
        lines = [f"Best arrangement of {len(self.best)} {self.species} after "
                 f"{len(self.history)} generation(s): {self.energy:.4f} eV",
                 f"  on: {where}",
                 f"  {self.first - self.energy:.4f} eV below the best random start, "
                 f"{self.worst - self.energy:.4f} eV below the worst arrangement met",
                 f"  {self.evaluated} arrangements evaluated with "
                 f"{display_name(self.calculator)}"
                 + (" (adsorbates relaxed briefly)" if self.settings.relax
                    else " (single points)")]  # fmt: skip
        if len(self.history) > 5 and self.history[-1][0] < self.history[-6][0] - 1e-6:
            lines.append("  The best energy was still falling in the last five generations: "
                         "run more.")  # fmt: skip
        return "\n".join(lines + [f"  note: {n}" for n in self.notes])


def candidate_sites(structure, kinds=None, substrate=None) -> list:
    """The free adsorption sites of a slab or particle, of the given kinds (all when
    none are named)."""
    from lumacryst.builders.adsorption import SiteError, find_sites

    try:
        sites = find_sites(structure, substrate=substrate)
    except SiteError as error:
        raise GeneticError(str(error)) from error
    if kinds:
        sites = [s for s in sites if s.kind in set(kinds)]
    if not sites:
        raise GeneticError("no adsorption sites of those kinds were found on this surface")
    return sites


def _distances(sites, atoms) -> np.ndarray:
    from ase.geometry import get_distances

    positions = np.array([s.position for s in sites], float)
    cell = atoms.cell if atoms.cell.rank == 3 else None
    _vectors, d = get_distances(positions, cell=cell, pbc=atoms.pbc if cell is not None else None)
    return d


def _heights(sites, height) -> tuple[float, ...]:
    from lumacryst.builders.adsorption import DEFAULT_HEIGHTS

    if height is not None:
        return tuple(float(height) for _ in sites)
    return tuple(float(DEFAULT_HEIGHTS.get(s.kind, 1.5)) for s in sites)


def adlayer_energy(atoms, sites, chosen, species: str, calc, heights, relax: bool = False,
                   fmax: float = 0.1, steps: int = 30) -> float:  # fmt: skip
    """Energy (eV) of the slab with ``species`` on the chosen sites."""
    from lumacryst.builders.adsorption import place_adsorbates

    trial = place_adsorbates(atoms, [(species, sites[i].position, sites[i].normal, heights[i])
                                     for i in chosen])  # fmt: skip
    from lumacryst.analysis.calculators import plain_info

    plain_info(trial).calc = calc
    if relax:
        from ase.constraints import FixAtoms
        from ase.optimize import LBFGS

        trial.set_constraint(FixAtoms(indices=list(range(len(atoms)))))
        LBFGS(trial, logfile=None).run(fmax=fmax, steps=steps)
    return float(trial.get_potential_energy())


def _allowed(chosen, close) -> bool:
    index = np.fromiter(chosen, int)
    return not close[np.ix_(index, index)].any()


def _random(n_sites, count, close, rng, tries: int = 400):
    for _ in range(tries):
        order = rng.permutation(n_sites)
        picked: list[int] = []
        for site in order:
            if not close[site, picked].any():
                picked.append(int(site))
                if len(picked) == count:
                    return tuple(sorted(picked))
    return None


def _repair(child: set[int], count: int, n_sites: int, close, rng):
    child = set(child)
    for site in list(rng.permutation(sorted(child))):  # drop clashes
        others = [s for s in child if s != site]
        if others and close[int(site), others].any():
            child.discard(int(site))
    while len(child) > count:
        child.discard(int(rng.choice(sorted(child))))
    free = [int(s) for s in rng.permutation(n_sites) if int(s) not in child]
    for site in free:
        if len(child) == count:
            break
        if not close[site, sorted(child)].any():
            child.add(site)
    return tuple(sorted(child)) if len(child) == count else None


def search(atoms, sites, species: str, count: int, settings: GeneticSettings | None = None,
           minimum: float = 0.0, height: float | None = None, progress=None,
           cancelled=None) -> AdlayerResult:  # fmt: skip
    """Search the arrangements of ``count`` adsorbates of ``species`` over ``sites``."""
    from lumacryst.analysis import calculators
    from lumacryst.builders.adsorption import SiteError, make_adsorbate

    s = settings or GeneticSettings()
    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    sites = list(sites)
    n_sites = len(sites)
    if count < 1:
        raise GeneticError("place at least one adsorbate")
    if count >= n_sites:
        raise GeneticError(f"{count} adsorbates on {n_sites} sites leaves nothing to arrange")
    if s.population < 4 or s.generations < 1:
        raise GeneticError("use a population of at least 4 and at least one generation")
    try:
        molecule = make_adsorbate(species)
    except (SiteError, KeyError, ValueError) as error:
        raise GeneticError(f"{species!r} is not an adsorbate LumaCryst knows") from error
    try:
        calc = calculators.make(s.calculator, atoms + molecule)
    except calculators.CalculatorError as error:
        raise GeneticError(str(error)) from error
    rng = np.random.default_rng(int(s.seed))
    close = _distances(sites, atoms) < max(float(minimum), 1e-6)
    np.fill_diagonal(close, False)
    heights = _heights(sites, height)
    xy = np.array([site.position for site in sites], float)
    known: dict[tuple[int, ...], float] = {}

    def energy(individual) -> float:
        if individual not in known:
            known[individual] = adlayer_energy(atoms, sites, individual, species, calc, heights,
                                               s.relax, s.fmax, s.relax_steps)  # fmt: skip
        return known[individual]

    population: list[tuple[int, ...]] = []
    for _ in range(60 * s.population):
        if len(population) == s.population:
            break
        candidate = _random(n_sites, count, close, rng)
        if candidate is None:
            break
        if candidate not in population:
            population.append(candidate)
    if not population:
        raise GeneticError(
            f"{count} adsorbates do not fit on these sites {minimum:g} Å apart: use fewer, "
            "or a smaller distance"
        )
    history: list[tuple[float, float]] = []
    first = None

    def result() -> AdlayerResult:
        best = min(known, key=known.get)
        return AdlayerResult(species, sites, best, known[best], max(known.values()),
                             first if first is not None else known[best], list(history),
                             len(known), heights, s, s.calculator)  # fmt: skip

    def pick(scored):
        entrants = [scored[int(k)] for k in rng.integers(len(scored), size=s.tournament)]
        return min(entrants)[1]

    for generation in range(s.generations):
        scored = sorted((energy(p), p) for p in population)
        if first is None:
            first = scored[0][0]
        history.append((scored[0][0], float(np.mean([e for e, _ in scored]))))
        if progress is not None:
            progress(generation + 1, s.generations, f"best {scored[0][0]:.3f} eV")
        if cancelled is not None and cancelled():
            raise GeneticCancelled(result())
        if generation == s.generations - 1:
            break
        nxt = [p for _e, p in scored[: s.elite]]
        attempts = 0
        while len(nxt) < s.population and attempts < 200 * s.population:
            attempts += 1
            a, b = pick(scored), pick(scored)
            direction = rng.normal(size=3)
            side = (xy - xy[int(rng.integers(n_sites))]) @ direction > 0
            child = {i for i in a if side[i]} | {i for i in b if not side[i]}
            if rng.random() < s.mutation and child:
                child.discard(int(rng.choice(sorted(child))))
            fixed = _repair(child, count, n_sites, close, rng)
            if fixed is not None and fixed not in nxt:
                nxt.append(fixed)
        population = nxt
    out = result()
    if len(known) < 3:
        out.notes.append("hardly any different arrangements exist for this many adsorbates")
    return out
