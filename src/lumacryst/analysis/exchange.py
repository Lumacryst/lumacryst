"""Heisenberg exchange constants from the energies of magnetic orders (L04).

The usual four-state style of mapping, generalised: the total energies of several
collinear arrangements of the same crystal are fitted to

    E = N·E0 − Σ_shells J_s Σ_pairs in shell s  e_i·e_j

with e_i = ±1 the direction of moment i and every pair of magnetic atoms counted
once (pairs between an atom and its own periodic images included). J > 0 favours
parallel moments. This J is the energy scale people quote as "J S²"; with a spin S
the constant of H = −Σ J S_i·S_j is J / S².

The arrangements may be in different cells (a ferromagnet in the primitive cell,
antiferromagnets in their own magnetic cells): energies and pair counts are both
taken per magnetic atom. Shells are matched between cells by distance.

The fit is least squares; with more arrangements than unknowns each is left out in
turn to see how far the constants move. Written here rather than waiting for
pymatgen's rewritten Heisenberg mapper (unreleased at the time of writing); the
method is the textbook one (e.g. Xiang et al., Dalton Trans. 42, 823 (2013)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.core.cancel import tracked

K_B = 8.617333262e-5  # eV/K
MOMENT_FLOOR = 0.3  # μB: smaller moments are not counted as magnetic atoms
SHELL_TOLERANCE = 0.03  # relative: distances within this are one shell


class ExchangeError(ValueError):
    """The arrangements cannot be fitted; the message says why."""


@dataclass
class Configuration:
    """One magnetic arrangement: atoms, the signed moment of each (μB), the energy."""

    atoms: object
    moments: np.ndarray
    energy: float
    label: str = ""

    def magnetic(self, floor: float = MOMENT_FLOOR) -> np.ndarray:
        return np.flatnonzero(np.abs(np.asarray(self.moments, float)) > floor)


@dataclass
class ExchangeResult:
    distances: list[float]  # Å, per shell
    neighbours: list[float]  # per magnetic atom, per shell
    constants: np.ndarray  # eV, per shell (J S²: for unit vectors)
    e0: float  # eV per magnetic atom
    labels: list[str]
    energies: np.ndarray  # eV per magnetic atom, as given
    fitted: np.ndarray  # eV per magnetic atom, from the fit
    correlations: np.ndarray  # (configurations, shells): Σ pairs e·e per magnetic atom
    spread: np.ndarray | None = None  # eV: how far each constant moved leaving one out
    spin: float = 0.0
    moment: float = 0.0  # mean |moment| of the magnetic atoms, μB
    notes: list[str] = field(default_factory=list)

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean((self.fitted - self.energies) ** 2)))

    def mean_field_temperature(self) -> float:
        """Ordering temperature of classical unit moments in mean field (K): the sum of
        z·J over the shells, divided by 3 k_B. An upper estimate."""
        return float(np.dot(self.neighbours, self.constants) / (3.0 * K_B))

    def summary(self) -> str:
        lines = [
            f"Exchange constants from {len(self.labels)} arrangement(s), "
            f"{len(self.distances)} shell(s); E = N·E0 − Σ J e_i·e_j, pairs counted once"
        ]
        lines.append("  shell  distance   neighbours        J"
                     + ("        J/S²" if self.spin else "") + "   reading")  # fmt: skip
        for k, (d, z, j) in enumerate(zip(self.distances, self.neighbours, self.constants,
                                          strict=True)):  # fmt: skip
            extra = f"  {1000 * j / self.spin**2:9.3f}" if self.spin else ""
            error = f" ± {1000 * self.spread[k]:.2f}" if self.spread is not None else ""
            kind = "ferromagnetic" if j > 0 else "antiferromagnetic"
            lines.append(f"  {k + 1:5d}  {d:7.3f} Å  {z:9.1f}  {1000 * j:9.3f}{error} meV"
                         f"{extra}   {kind}")  # fmt: skip
        if self.spin:
            lines.append(f"  (J/S² in meV, for S = {self.spin:g})")
        lines.append(f"  misfit of the energies: {1000 * self.rms:.3f} meV per magnetic atom (rms)")
        lines.append("  arrangement                    E (meV/atom, from the lowest)   fit")
        low = float(self.energies.min())
        for label, e, f in zip(self.labels, self.energies, self.fitted, strict=True):
            lines.append(f"  {label[:28]:<28s}  {1000 * (e - low):12.3f}  {1000 * (f - low):12.3f}")
        t = self.mean_field_temperature()
        if t > 0:
            lines.append(f"  mean-field ordering temperature of a ferromagnet: {t:.0f} K "
                         "(mean field overestimates, typically by a third or more)")  # fmt: skip
        lines.append(f"  mean moment of the magnetic atoms: {self.moment:.2f} μB")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def _pairs(config: Configuration, cutoff: float):
    """Distances and e_i·e_j of every ordered pair of magnetic atoms within cutoff."""
    from ase import Atoms

    from lumacryst.core.neighbors import neighbor_list

    atoms = config.atoms
    index = config.magnetic()
    sub = Atoms(numbers=atoms.numbers[index], positions=atoms.positions[index],
                cell=atoms.cell, pbc=atoms.pbc)  # fmt: skip
    i, j, d = neighbor_list("ijd", sub, cutoff)
    sign = np.sign(np.asarray(config.moments, float)[index])
    return d, sign[i] * sign[j], len(index)


def shell_distances(config: Configuration, shells: int, tolerance: float = SHELL_TOLERANCE):
    """The first ``shells`` distances between magnetic atoms."""
    if len(config.magnetic()) == 0:
        raise ExchangeError(f"{config.label or 'an arrangement'} has no magnetic atoms "
                            f"(no moment above {MOMENT_FLOOR} μB)")  # fmt: skip
    cutoff = 4.0
    while True:
        d, _s, _n = _pairs(config, cutoff)
        found: list[float] = []
        for value in np.sort(d):
            if not found or value > found[-1] * (1 + tolerance):
                found.append(float(value))
        # the last shell found may be cut by the cutoff: ask for one more than needed
        if len(found) > shells or cutoff > 40:
            break
        cutoff *= 1.4
    if len(found) < shells:
        raise ExchangeError(f"only {len(found)} shell(s) of magnetic neighbours were found")
    return found[:shells]


def correlations(config: Configuration, distances, tolerance: float = SHELL_TOLERANCE):
    """Per shell: (Σ over pairs of e_i·e_j, number of pairs), both per magnetic atom,
    every pair counted once."""
    d, product, n = _pairs(config, max(distances) * (1 + 2 * tolerance))
    sums, counts = [], []
    for r in distances:
        inside = np.abs(d - r) < tolerance * r
        sums.append(float(product[inside].sum()) / (2 * n))
        counts.append(float(inside.sum()) / (2 * n))
    return np.array(sums), np.array(counts)


def fit(configurations, shells: int = 2, spin: float = 0.0) -> ExchangeResult:
    """Fit ``shells`` exchange constants to the arrangements."""
    configs = list(configurations)
    if shells < 1:
        raise ExchangeError("fit at least one shell")
    if len(configs) < shells + 1:
        raise ExchangeError(
            f"{shells} constant(s) and the reference energy need at least {shells + 1} "
            f"arrangements with different order; {len(configs)} given"
        )
    distances = shell_distances(configs[0], shells)
    rows, energies, labels, moments = [], [], [], []
    reference = None
    for k, c in enumerate(configs):
        label = c.label or f"arrangement {k + 1}"
        if len(c.magnetic()) == 0:
            raise ExchangeError(f"{label} has no magnetic atoms (no moment above "
                                f"{MOMENT_FLOOR} μB)")  # fmt: skip
        sums, counts = correlations(c, distances)
        if reference is None:
            reference = counts
        elif not np.allclose(counts, reference, atol=1e-6):
            raise ExchangeError(
                f"{label} does not have the same neighbours as {labels[0]} "
                f"({', '.join(f'{x:g}' for x in 2 * counts)} against "
                f"{', '.join(f'{x:g}' for x in 2 * reference)} per atom): the arrangements "
                "must be of the same crystal, at the same lattice constants"
            )
        rows.append(sums)
        energies.append(float(c.energy) / len(c.magnetic()))
        labels.append(label)
        moments.append(np.abs(np.asarray(c.moments, float)[c.magnetic()]))
    c_matrix = np.array(rows)
    design = np.column_stack([np.ones(len(configs)), -c_matrix])
    if np.linalg.matrix_rank(design, tol=1e-8) < shells + 1:
        raise ExchangeError(
            "these arrangements cannot tell the constants apart: their numbers of parallel "
            "and antiparallel neighbours are combinations of each other. Add an "
            "arrangement of another kind, or fit fewer shells"
        )
    energy = np.array(energies)
    solution, *_ = np.linalg.lstsq(design, energy, rcond=None)
    result = ExchangeResult(
        distances,
        list(2 * reference),
        solution[1:],
        float(solution[0]),
        labels,
        energy,
        design @ solution,
        c_matrix,
        spin=float(spin),
    )
    all_moments = np.concatenate(moments)
    result.moment = float(all_moments.mean())
    per_config = np.array([m.mean() for m in moments])
    if per_config.max() > 1.15 * per_config.min():
        result.notes.append(
            f"the moments differ between the arrangements ({per_config.min():.2f} to "
            f"{per_config.max():.2f} μB): the model assumes moments of fixed length, so "
            "the constants are approximate"
        )
    if len(configs) > shells + 1:
        moved = []
        for leave in range(len(configs)):
            keep = [k for k in range(len(configs)) if k != leave]
            if np.linalg.matrix_rank(design[keep], tol=1e-8) < shells + 1:
                continue
            other, *_ = np.linalg.lstsq(design[keep], energy[keep], rcond=None)
            moved.append(other[1:] - solution[1:])
        if moved:
            result.spread = np.abs(np.array(moved)).max(axis=0)
    else:
        result.notes.append("as many arrangements as unknowns: the fit is exact and says "
                            "nothing about its own error. One more arrangement would")  # fmt: skip
    if result.rms > 5e-3:
        result.notes.append("the energies are not well described by this many shells: "
                            "try one more, or check that the runs are comparable")  # fmt: skip
    return result


def read_run(path) -> Configuration:
    """An arrangement from a VASP run: a folder, or its OUTCAR or vasprun.xml. Needs
    the site moments (LORBIT = 10 or 11) and the final energy."""
    from lumacryst.io.readers import read_structure

    path = Path(path)
    label = path.name
    if path.is_dir():
        found = next(
            (
                path / n
                for n in ("OUTCAR", "OUTCAR.gz", "vasprun.xml", "vasprun.xml.gz")
                if (path / n).is_file()
            ),
            None,
        )
        if found is None:
            raise ExchangeError(f"{label}: no OUTCAR or vasprun.xml in this folder")
        path = found
    else:
        label = path.parent.name or path.name
    try:
        data = read_structure(path, bonds=False)
    except Exception as error:
        raise ExchangeError(f"{label}: {error}") from error
    magnetism = getattr(data, "magnetism", None)
    if magnetism is None:
        raise ExchangeError(f"{label}: the run holds no site moments. Run VASP with "
                            "ISPIN = 2 and LORBIT = 10 or 11")  # fmt: skip
    if not magnetism.collinear:
        raise ExchangeError(f"{label}: a non-collinear run; this fit takes collinear "
                            "arrangements (moments up or down)")  # fmt: skip
    if magnetism.energy is None:
        raise ExchangeError(f"{label}: the final energy was not found")
    return Configuration(data.structure.to_ase(), magnetism.moments[:, 2].copy(),
                         float(magnetism.energy), label)  # fmt: skip


def read_runs(paths) -> list[Configuration]:
    return [read_run(p) for p in tracked(paths, lambda p: Path(p).name)]


def model_energy(config: Configuration, distances, constants, e0: float = 0.0) -> float:
    """Energy (eV, of the whole cell) the model gives an arrangement: for tests and
    for predicting an arrangement that was not computed."""
    sums, _counts = correlations(config, distances)
    n = len(config.magnetic())
    return n * (e0 - float(np.dot(constants, sums)))
