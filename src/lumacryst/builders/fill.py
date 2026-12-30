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


#: Formula units of molten fluoride salts and of the impurities that matter in a
#: corrosion study, as small rigid units: (symbols, positions in Å). The bond
#: lengths are typical first-neighbour distances in the melt. They are a starting
#: geometry only: a fluoride melt is ionic, and the units come apart and
#: rearrange within picoseconds of molecular dynamics.
SALT_UNITS: dict[str, tuple[tuple[str, ...], tuple[tuple[float, float, float], ...]]] = {
    "LiF": (("Li", "F"), ((0, 0, 0), (1.85, 0, 0))),
    "NaF": (("Na", "F"), ((0, 0, 0), (2.30, 0, 0))),
    "KF": (("K", "F"), ((0, 0, 0), (2.65, 0, 0))),
    "BeF2": (("Be", "F", "F"), ((0, 0, 0), (1.55, 0, 0), (-1.55, 0, 0))),
    "ZrF4": (("Zr", "F", "F", "F", "F"), ((0, 0, 0), (1.21, 1.21, 1.21), (-1.21, -1.21, 1.21),
                                          (-1.21, 1.21, -1.21), (1.21, -1.21, -1.21))),
    "UF4": (("U", "F", "F", "F", "F"), ((0, 0, 0), (1.30, 1.30, 1.30), (-1.30, -1.30, 1.30),
                                        (-1.30, 1.30, -1.30), (1.30, -1.30, -1.30))),
    # corrosion products of structural alloys
    "CrF2": (("Cr", "F", "F"), ((0, 0, 0), (2.00, 0, 0), (-2.00, 0, 0))),
    "CrF3": (("Cr", "F", "F", "F"), ((0, 0, 0), (1.90, 0, 0), (-0.95, 1.645, 0),
                                     (-0.95, -1.645, 0))),
    "FeF2": (("Fe", "F", "F"), ((0, 0, 0), (2.00, 0, 0), (-2.00, 0, 0))),
    "NiF2": (("Ni", "F", "F"), ((0, 0, 0), (1.98, 0, 0), (-1.98, 0, 0))),
    "MoF3": (("Mo", "F", "F", "F"), ((0, 0, 0), (1.95, 0, 0), (-0.975, 1.689, 0),
                                     (-0.975, -1.689, 0))),
    # what drives the corrosion: moisture, its products, and tritium fluoride
    "HF": (("H", "F"), ((0, 0, 0), (0.92, 0, 0))),
    "TF": (("H", "F"), ((0, 0, 0), (0.92, 0, 0))),  # tritium fluoride: H with the mass of T
    "BeO": (("Be", "O"), ((0, 0, 0), (1.55, 0, 0))),
    "Li2O": (("Li", "O", "Li"), ((1.75, 0, 0), (0, 0, 0), (-1.75, 0, 0))),
}  # fmt: skip
_TRITIUM_MASS = 3.01605

#: Named melts: formula units in molar proportion, and a density at 700 °C (973 K).
#: FLiBe: 2.413 − 4.884e-4·T(K) g/cm³ (Cantor, ORNL-TM-4308, 1973) gives 1.94.
#: FLiNaK: 2.729 − 7.3e-4·T(K) g/cm³, one of the two correlations in common use,
#: gives 2.02 (the other, 2.555 − 6.0e-4·T, gives 1.97).
#: The last two are round figures that have NOT been checked against a source.
#: All four are only what the dialog starts from: set the density for your own
#: temperature and composition.
SALT_MIXTURES: dict[str, tuple[dict[str, float], float]] = {
    "FLiBe (2 LiF : 1 BeF2)": ({"LiF": 2, "BeF2": 1}, 1.94),
    "FLiNaK (46.5 LiF : 11.5 NaF : 42 KF)": ({"LiF": 46.5, "NaF": 11.5, "KF": 42}, 2.02),
    "NaF-BeF2 (57 : 43)": ({"NaF": 57, "BeF2": 43}, 2.01),
    "LiF-BeF2-ZrF4 (64.5 : 30.5 : 5)": ({"LiF": 64.5, "BeF2": 30.5, "ZrF4": 5}, 2.25),
}
#: Offered as impurities for a corrosion study, with what each stands for.
SALT_IMPURITIES: dict[str, str] = {
    "CrF2": "dissolved chromium, the main corrosion product of Ni and Fe alloys",
    "CrF3": "chromium in its oxidised state",
    "FeF2": "dissolved iron",
    "NiF2": "dissolved nickel; an oxidant towards Cr",
    "MoF3": "dissolved molybdenum",
    "HF": "from moisture; oxidises Cr",
    "TF": "tritium fluoride from Li transmutation; oxidises Cr",
    "H2O": "moisture",
    "BeO": "oxide from moisture",
    "Li2O": "oxide",
    "UF4": "fuel salt; the UF4/UF3 couple sets the redox potential",
    "Te": "fission product; embrittles grain boundaries of Ni alloys",
    "Cr": "a chromium atom, e.g. one leaving the alloy",
}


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
    if name in SALT_UNITS:
        symbols, positions = SALT_UNITS[name]
        unit = Atoms(list(symbols), positions=np.array(positions, float))
        if name == "TF":
            masses = unit.get_masses()
            masses[0] = _TRITIUM_MASS
            unit.set_masses(masses)
        unit.positions -= unit.get_center_of_mass()
        return unit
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


def mixture_counts(parts: dict[str, float], cell, lo, hi, density: float) -> dict[str, int]:
    """Whole numbers of each formula unit that give ``density`` g/cm³ in the region
    with the units in the molar proportion ``parts`` (largest-remainder rounding,
    so the proportions are as close as whole numbers allow)."""
    total = float(sum(parts.values()))
    if total <= 0 or any(v < 0 for v in parts.values()):
        raise FillError("the proportions of a mixture must be positive")
    masses = {name: float(species_atoms(name).get_masses().sum()) for name in parts}
    mean = sum(parts[name] * masses[name] for name in parts) / total
    units = density * region_volume(cell, lo, hi) * _PER_A3 / mean
    if all(float(v).is_integer() for v in parts.values()):
        # A stoichiometric salt (2 LiF : 1 BeF2): whole formulas, so the ratio is exact.
        formulas = max(1, round(units / total)) if units >= total / 2 else 0
        return {name: int(v) * formulas for name, v in parts.items() if int(v) * formulas > 0}
    exact = {name: units * parts[name] / total for name in parts}
    counts = {name: int(np.floor(x)) for name, x in exact.items()}
    short = round(units) - sum(counts.values())
    for name in sorted(exact, key=lambda k: exact[k] - counts[k], reverse=True)[: max(short, 0)]:
        counts[name] += 1
    return {name: n for name, n in counts.items() if n > 0}


def parse_components(text: str) -> list[tuple[str, int]]:
    """``"CrF2: 2, HF: 1, Te"`` -> [("CrF2", 2), ("HF", 1), ("Te", 1)]."""
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        name, _, number = part.partition(":")
        try:
            n = int(number) if number.strip() else 1
        except ValueError as error:
            raise FillError(f"{part!r}: write an impurity as Name: count") from error
        if n < 1:
            raise FillError(f"{part!r}: the count must be at least 1")
        species_atoms(name)  # refuses a name that is not known
        out.append((name.strip(), n))
    return out


def fill_mixture(atoms, components, lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0),
                 min_distance: float = DEFAULT_MIN_DISTANCE, seed: int = 0):  # fmt: skip
    """Fill a region with several species at once: ``components`` is a sequence of
    ``(species, count)``. Returns ``(atoms, [FillReport, ...])``, one report each.

    The species are placed largest first, because a big unit is the one that fails
    to find room once the small ones are in; within that order each species gets
    its own random stream from ``seed``, so the result is reproducible.
    """
    components = [(str(name), int(n)) for name, n in components if int(n) > 0]
    if not components:
        raise FillError("the mixture is empty")
    sizes = {name: len(species_atoms(name)) for name, _ in components}
    order = sorted(range(len(components)), key=lambda k: -sizes[components[k][0]])
    out, reports = atoms, [None] * len(components)
    for k in order:
        name, n = components[k]
        out, reports[k] = fill_region(out, name, n, lo, hi, min_distance, seed + 7919 * k)
    return out, reports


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
    from scipy.spatial import cKDTree

    from lumacryst.core.neighbors import with_images

    mol = species_atoms(species)
    shape = mol.get_positions()
    size = len(mol)
    rng = np.random.default_rng(int(seed))
    inverse = np.linalg.inv(cell)
    pbc = np.asarray(atoms.pbc, bool)
    # The atoms there already in a k-d tree with their images; the copies placed so far in
    # an array that grows, distances by the minimum image.
    tree = cKDTree(with_images(atoms, min_distance)) if len(atoms) else None
    taken = np.empty((count * size, 3))
    n_taken = 0
    limit = min_distance * min_distance
    placed: list[np.ndarray] = []
    for _ in range(count):
        centres = (lo + rng.random((TRIES_PER_COPY, 3)) * (hi - lo)) @ cell
        turns = _random_rotations(rng, TRIES_PER_COPY) if size > 1 else None
        for k in range(TRIES_PER_COPY):
            trial = (shape @ turns[k].T if size > 1 else shape) + centres[k]
            if tree is not None:
                here = trial @ inverse
                here[:, pbc] %= 1.0
                if (tree.query(here @ cell)[0] < min_distance).any():
                    continue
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
