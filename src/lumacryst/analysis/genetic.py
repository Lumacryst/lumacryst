"""Genetic-algorithm search for the best chemical ordering (D12).

Which atoms of an alloy particle or slab are which element: for N sites and two
elements there are N-choose-k orderings, far too many to try. A genetic algorithm
keeps a population of orderings, breeds the better ones and mutates the offspring;
it is the standard tool for nanoalloys (Johnston, *Dalton Trans.* 2003, 4193;
Lysgaard et al., *Top. Catal.* **57**, 33 (2014)). This is a small one, written here
on the in-app calculators:

* an individual is an assignment of the elements to the chosen sites, at the
  composition the structure already has;
* **crossover** cuts both parents with a random plane through the centre and joins
  one side of each, then repairs the composition;
* **mutation** swaps the elements of two unlike sites;
* **selection** is by tournament, and the best few survive unchanged (elitism);
* energies come from a single point, or from a short relaxation of each candidate.

It finds low-energy orderings, with no guarantee of the lowest: the validation
measures how often it finds the true minimum of a case small enough to enumerate.
The energies are only as good as the calculator: EMT ranks orderings of the few
metals it knows qualitatively; a machine-learned potential does better.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.calculators import display_name


class GeneticError(ValueError):
    """The search cannot run."""


class GeneticCancelled(GeneticError):
    """Stopped by the user; what was found so far is in ``result``."""

    def __init__(self, result):
        super().__init__("the search was stopped")
        self.result = result


@dataclass(frozen=True)
class GeneticSettings:
    population: int = 20
    generations: int = 30
    mutation: float = 0.3  # chance that a child is mutated
    elite: int = 2
    tournament: int = 3
    relax: bool = False
    relax_steps: int = 30
    fmax: float = 0.1
    calculator: str = "emt"
    seed: int = 0


@dataclass
class GeneticResult:
    indices: tuple[int, ...]  # the sites searched over
    best: tuple[str, ...]  # their elements in the best ordering found
    energy: float  # eV, of the best
    start_energy: float  # eV, of the ordering the structure came with
    history: list[tuple[float, float]]  # per generation: best, population mean
    evaluated: int
    settings: GeneticSettings
    calculator: str = ""
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        gain = self.start_energy - self.energy
        lines = [
            f"Best ordering after {len(self.history)} generation(s): "
            f"{self.energy:.4f} eV, {gain:.4f} eV below the starting one",
            f"{self.evaluated} orderings evaluated with {display_name(self.calculator)}"
            + (" (each relaxed briefly)" if self.settings.relax else " (single points)"),
        ]
        if len(self.history) > 5 and self.history[-1][0] < self.history[-6][0] - 1e-6:
            lines.append(
                "The best energy was still falling in the last five generations: run more."
            )
        return "\n".join(lines + self.notes)


def _repair(child: list[str], target: dict[str, int], rng) -> list[str]:
    """Bring a child's composition back to the target by changing surplus atoms."""
    counts: dict[str, int] = {}
    for el in child:
        counts[el] = counts.get(el, 0) + 1
    surplus = [el for el in target for _ in range(max(0, counts.get(el, 0) - target[el]))]
    deficit = [el for el in target for _ in range(max(0, target[el] - counts.get(el, 0)))]
    rng.shuffle(deficit)
    for el, new in zip(surplus, deficit, strict=True):
        places = [k for k, x in enumerate(child) if x == el]
        child[int(rng.choice(places))] = new
    return child


def crossover(a, b, positions: np.ndarray, target: dict[str, int], rng) -> tuple[str, ...]:
    normal = rng.normal(size=3)
    normal /= np.linalg.norm(normal)
    side = (positions - positions.mean(axis=0)) @ normal > 0
    child = [x if s else y for x, y, s in zip(a, b, side, strict=True)]
    return tuple(_repair(child, target, rng))


def mutate(individual, rng, swaps: int = 1) -> tuple[str, ...]:
    out = list(individual)
    for _ in range(swaps):
        i = int(rng.integers(len(out)))
        others = [k for k, x in enumerate(out) if x != out[i]]
        if not others:
            break
        j = int(rng.choice(others))
        out[i], out[j] = out[j], out[i]
    return tuple(out)


def search(
    atoms, indices=None, settings: GeneticSettings | None = None, progress=None, cancelled=None
) -> GeneticResult:
    """Search the orderings of the elements over ``indices`` (default: every atom)."""
    from lumacryst.analysis import calculators

    s = settings or GeneticSettings()
    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    sites = tuple(range(len(atoms))) if indices is None else tuple(int(i) for i in indices)
    if len(sites) < 2:
        raise GeneticError("an ordering needs at least two sites")
    start = tuple(atoms[i].symbol for i in sites)
    target: dict[str, int] = {}
    for el in start:
        target[el] = target.get(el, 0) + 1
    if len(target) < 2:
        raise GeneticError(
            "the chosen sites all hold the same element: there is nothing to reorder"
        )
    if s.population < 4 or s.generations < 1:
        raise GeneticError("use a population of at least 4 and at least one generation")
    try:
        calc = calculators.make(s.calculator, atoms)
    except calculators.CalculatorError as e:
        raise GeneticError(str(e)) from e
    rng = np.random.default_rng(int(s.seed))
    positions = atoms.positions[list(sites)]
    work = atoms.copy()
    known: dict[tuple[str, ...], float] = {}

    def energy(individual) -> float:
        if individual in known:
            return known[individual]
        trial = work.copy()
        symbols = trial.get_chemical_symbols()
        for i, el in zip(sites, individual, strict=True):
            symbols[i] = el
        trial.set_chemical_symbols(symbols)
        from lumacryst.analysis.calculators import plain_info

        plain_info(trial).calc = calc
        if s.relax:
            from ase.optimize import LBFGS

            LBFGS(trial, logfile=None).run(fmax=s.fmax, steps=s.relax_steps)
        known[individual] = float(trial.get_potential_energy())
        return known[individual]

    population = [start]
    tries = 0
    while len(population) < s.population and tries < 50 * s.population:
        tries += 1
        candidate = tuple(rng.permutation(start))
        if candidate not in population:
            population.append(candidate)
    history: list[tuple[float, float]] = []

    def result() -> GeneticResult:
        best = min(known, key=known.get)
        return GeneticResult(
            sites, best, known[best], known[start], list(history), len(known), s, s.calculator
        )

    def pick(scored):
        entrants = [scored[int(k)] for k in rng.integers(len(scored), size=s.tournament)]
        return min(entrants)[1]

    for generation in range(s.generations):
        scored = sorted((energy(p), p) for p in population)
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
            child = crossover(pick(scored), pick(scored), positions, target, rng)
            if rng.random() < s.mutation:
                child = mutate(child, rng)
            if child not in nxt:
                nxt.append(child)
        population = nxt
    return result()
