"""Fill a region of the cell with atoms or molecules (B37).

Water over a slab, a gas in the pore of a framework, a solvent box round a
cluster: copies of one species are dropped at random into a region of the cell,
each with a random orientation, and a copy is kept only if every one of its atoms
is at least ``min_distance`` from every atom already there, counted across the
periodic boundaries. It is random sequential insertion and makes a *starting
point* for a relaxation or an MD run, not an equilibrated liquid.

The region is a box in fractional coordinates, ``lo`` to ``hi`` along a, b and c,
so "the vacuum above the slab" is a range along c whatever shape the cell is.
Clean-room: the method is the textbook one and nothing here comes from another
program's source.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Avogadro's number times 1e-24: (g/cm³ · Å³) / (g/mol) -> molecules.
_PER_A3 = 0.602214076

MAX_COPIES = 20000
DEFAULT_MIN_DISTANCE = 2.0  # Å between a new atom and any atom already there
TRIES_PER_COPY = 200


class FillError(ValueError):
    """The region cannot be filled as asked."""


@dataclass
class FillReport:
    species: str
    asked: int
    placed: int
    volume: float  # of the region, Å³
    mass: float  # of one copy, g/mol
    warnings: list[str] = field(default_factory=list)

    @property
    def density(self) -> float:
        """Mass density of what was placed, over the whole region (g/cm³)."""
        return self.placed * self.mass / (self.volume * _PER_A3) if self.volume > 0 else 0.0

    def summary(self) -> str:
        text = (f"{self.placed} {self.species} placed in {self.volume:.0f} Å³ "
                f"({self.density:.3f} g/cm³ over the region)")  # fmt: skip
        if self.placed < self.asked:
            text += f"; {self.asked - self.placed} did not fit"
        return text + "."


def species_atoms(species: str):
    """The thing to copy: an element symbol gives one atom, anything else is looked
    up in the molecule library (H2O, CO2, "water", ...)."""
    from ase import Atoms
    from ase.data import atomic_numbers

    name = species.strip()
    if not name:
        raise FillError("say what to fill the region with: an element or a molecule")
    if name in atomic_numbers and name != "X":
        return Atoms(name, positions=[(0.0, 0.0, 0.0)])
    from lumacryst.builders.molecules import from_library

    try:
        mol = from_library(name)
    except Exception as error:
        raise FillError(f"{name!r} is not an element or a molecule in the library") from error
    mol = Atoms(mol.get_chemical_symbols(), positions=mol.get_positions())
    mol.positions -= mol.get_center_of_mass()
    return mol


def region_volume(cell, lo, hi) -> float:
    span = np.clip(np.asarray(hi, float) - np.asarray(lo, float), 0.0, None)
    return float(abs(np.linalg.det(np.asarray(cell, float))) * np.prod(span))


def count_for_density(species: str, cell, lo, hi, density: float) -> int:
    """How many copies give ``density`` g/cm³ in the region (water: 1.0)."""
    mass = float(species_atoms(species).get_masses().sum())
    return round(density * region_volume(cell, lo, hi) * _PER_A3 / mass)


def _random_rotations(rng, n: int) -> np.ndarray:
    """Uniform random rotation matrices, from unit quaternions (not Euler angles,
    which would favour the poles)."""
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1)[:, None]
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], axis=1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], axis=1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)  # fmt: skip


def fill_region(atoms, species: str, count: int, lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0),
                min_distance: float = DEFAULT_MIN_DISTANCE, seed: int = 0):  # fmt: skip
    """Return ``(atoms with the copies added, FillReport)``.

    ``count`` copies of ``species`` are tried; those that cannot be placed after
    ``TRIES_PER_COPY`` attempts each are left out and reported, never forced in.
    The same ``seed`` gives the same result.
    """
    cell = np.asarray(atoms.cell.array, float)
    if abs(np.linalg.det(cell)) < 1e-9:
        raise FillError("filling a region needs a unit cell")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if lo.shape != (3,) or hi.shape != (3,) or np.any(hi - lo <= 1e-9):
        raise FillError("the region is empty: each upper bound must be above its lower bound")
    if np.any(lo < -1e-9) or np.any(hi > 1 + 1e-9):
        raise FillError("the region must lie inside the cell (fractions between 0 and 1)")
    if not 0 < count <= MAX_COPIES:
        raise FillError(f"the number of copies must be between 1 and {MAX_COPIES}")
    if not 0.3 <= min_distance <= 20:
        raise FillError("the closest distance must be between 0.3 and 20 Å")
    mol = species_atoms(species)
    shape = mol.get_positions()
    size = len(mol)
    rng = np.random.default_rng(int(seed))
    inverse = np.linalg.inv(cell)
    pbc = np.asarray(atoms.pbc, bool)
    # Every atom so far, in one array that grows; distances by the minimum image.
    capacity = len(atoms) + count * size
    taken = np.empty((capacity, 3))
    taken[: len(atoms)] = atoms.get_positions()
    n_taken = len(atoms)
    limit = min_distance * min_distance
    placed: list[np.ndarray] = []
    for _ in range(count):
        centres = (lo + rng.random((TRIES_PER_COPY, 3)) * (hi - lo)) @ cell
        turns = _random_rotations(rng, TRIES_PER_COPY) if size > 1 else None
        for k in range(TRIES_PER_COPY):
            trial = (shape @ turns[k].T if size > 1 else shape) + centres[k]
            delta = taken[None, :n_taken, :] - trial[:, None, :]
            frac = delta @ inverse
            frac[..., pbc] -= np.round(frac[..., pbc])
            delta = frac @ cell
            if n_taken and (np.einsum("ijk,ijk->ij", delta, delta) < limit).any():
                continue
            taken[n_taken : n_taken + size] = trial
            n_taken += size
            placed.append(trial)
            break
    out = atoms.copy()
    report = FillReport(species.strip(), int(count), len(placed), region_volume(cell, lo, hi),
                        float(mol.get_masses().sum()))  # fmt: skip
    if placed:
        from ase import Atoms

        symbols = mol.get_chemical_symbols() * len(placed)
        out += Atoms(symbols, positions=np.concatenate(placed))
    if report.placed < report.asked:
        report.warnings.append(
            f"Only {report.placed} of {report.asked} fitted. Ask for fewer, allow them "
            "closer together, or enlarge the region."
        )
    return out, report
