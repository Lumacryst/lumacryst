"""Training data for machine-learned interatomic potentials (R01).

A potential is only as good as the structures it was fitted to: it has to have seen
the crystal compressed and stretched, sheared, with its atoms knocked about, with
defects and with surfaces, or it will extrapolate there. This module builds such a
set from the open crystal with the builders LumaCryst already has, writes DFT
inputs for every structure (one folder each), and collects the finished runs into
an extended-XYZ file that MACE and GPUMD read.

**The default recipe** (:class:`Recipe`), chosen here and stated so it can be
cited or changed:

==================  ====================================================================
family              what is made (config_type)
==================  ====================================================================
equilibrium         the supercell as it is, 1 structure
volume              isotropic strains of the cell, linear -4 % to +4 % in 9 steps
shear               6 cells with a random symmetric strain, each component within ±2 %
rattle              Gaussian displacements of sigma = 2 %, 5 % and 10 % of the
                    nearest-neighbour distance, 4 structures each
strain+rattle       6 cells with a random ±2 % strain and 5 % rattling
vacancy             one vacancy on each symmetry-distinct site; the cell as it is and
                    rattled twice (3 % of the nearest-neighbour distance)
surface             low-index surfaces ((100), (110), (111) of a cubic crystal; (001),
                    (100), (110) otherwise), each at least 8 Å thick with 12 Å of
                    vacuum, as cut and rattled once (3 %)
isolated atom       each element alone in a 15 Å box (config_type ``IsolatedAtom``,
                    which MACE reads as the reference energies E0 with ``--E0s``)
==================  ====================================================================

Optional families, off by default: **substitution** (swap a share of one element for
another, at the shares given), **grain boundary** (the Σ5 (310) tilt boundary of a
cubic crystal, which is large), and **md** (snapshots of a short run with a built-in
calculator at the temperatures given). The supercell is the smallest repeat of the
open cell at least ``min_length`` (8 Å) across, so atoms do not see their own
images within a typical 5-6 Å cutoff; structures above ``max_atoms`` (200) are left
out and named. Every structure carries its family as ``config_type`` and is
reproducible from the seed.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FAMILIES = ("equilibrium", "volume", "shear", "rattle", "strain+rattle", "vacancy",
            "surface", "isolated", "substitution", "grain boundary", "md")  # fmt: skip
DEFAULT_FAMILIES = ("equilibrium", "volume", "shear", "rattle", "strain+rattle", "vacancy",
                    "surface", "isolated")  # fmt: skip


class TrainingSetError(ValueError):
    """The set cannot be made as asked."""


@dataclass
class Recipe:
    families: tuple[str, ...] = DEFAULT_FAMILIES
    min_length: float = 8.0  # Å: the supercell's narrowest width at least this
    max_atoms: int = 200
    volume_strains: tuple[float, ...] = (-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03,
                                         0.04)  # fmt: skip
    shear_count: int = 6
    shear_max: float = 0.02
    rattle_fractions: tuple[float, ...] = (0.02, 0.05, 0.10)
    rattle_count: int = 4
    strain_rattle_count: int = 6
    vacancy_rattles: int = 2
    surfaces: tuple[tuple[int, int, int], ...] | None = None  # None: low-index by system
    surface_thickness: float = 8.0
    surface_vacuum: float = 12.0
    substitutions: tuple[tuple[str, str, float], ...] = ()  # (host, guest, share)
    md_temperatures: tuple[float, ...] = (600.0, 1200.0)
    md_frames: int = 5
    md_calculator: str = "emt"
    seed: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class TrainingSet:
    frames: list  # ase.Atoms, each with info["config_type"]
    supercell: tuple[int, int, int]
    notes: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.frames:
            out[f.info["config_type"]] = out.get(f.info["config_type"], 0) + 1
        return out

    def summary(self) -> str:
        sizes = [len(f) for f in self.frames]
        lines = [f"{len(self.frames)} structures, {min(sizes)}-{max(sizes)} atoms "
                 f"({sum(sizes)} atoms in all); supercell {self.supercell}"]  # fmt: skip
        lines += [f"  {k}: {v}" for k, v in self.counts().items()]
        return "\n".join(lines + self.notes)


def _nn(atoms) -> float:
    from ase.neighborlist import neighbor_list

    d = neighbor_list("d", atoms, 6.0)
    if not len(d):
        raise TrainingSetError("no two atoms within 6 Å: is this a crystal?")
    return float(d.min())


def _tag(atoms, family: str, **info):
    atoms = atoms.copy()
    atoms.calc = None
    atoms.info = {"config_type": family, **info}
    for key in list(atoms.arrays):
        if key not in ("numbers", "positions"):
            del atoms.arrays[key]
    atoms.set_constraint()
    atoms.pbc = True
    return atoms


def _strained(atoms, strain: np.ndarray):
    out = atoms.copy()
    out.set_cell(atoms.cell.array @ (np.eye(3) + strain), scale_atoms=True)
    return out


def _rattled(atoms, sigma: float, rng):
    out = atoms.copy()
    out.positions = out.positions + rng.normal(0.0, sigma, out.positions.shape)
    return out


def _random_strain(rng, largest: float) -> np.ndarray:
    e = rng.uniform(-largest, largest, (3, 3))
    return (e + e.T) / 2


def _low_index(atoms) -> list[tuple[int, int, int]]:
    from lumacryst.analysis.symmetry import analyze
    from lumacryst.core.data import Structure

    try:
        system = analyze(Structure.from_ase(atoms)).crystal_system
    except Exception:  # no symmetry found: treat as triclinic
        system = ""
    if system == "cubic":
        return [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
    return [(0, 0, 1), (1, 0, 0), (1, 1, 0)]


def generate(crystal, recipe: Recipe | None = None) -> TrainingSet:
    """The structures of the recipe, built from the bulk ``crystal`` (ase.Atoms)."""
    from lumacryst.builders.defects import site_orbits, supercell_for
    from lumacryst.core.data import Structure

    recipe = recipe or Recipe()
    unknown = [f for f in recipe.families if f not in FAMILIES]
    if unknown:
        raise TrainingSetError(f"unknown families: {', '.join(unknown)}")
    if not np.all(crystal.pbc) or crystal.cell.rank < 3:
        raise TrainingSetError("start from a bulk crystal, periodic in all three directions")
    rng = np.random.default_rng(recipe.seed)
    reps = supercell_for(Structure.from_ase(crystal), recipe.min_length)
    cell = crystal.repeat(reps)
    nn = _nn(cell)
    frames, notes = [], []
    fams = recipe.families

    def add(atoms, family, **info):
        if len(atoms) > recipe.max_atoms:
            notes.append(f"a {family} structure of {len(atoms)} atoms is above the "
                         f"{recipe.max_atoms}-atom limit and was left out")  # fmt: skip
            return
        frames.append(_tag(atoms, family, **info))

    if "equilibrium" in fams:
        add(cell, "equilibrium")
    if "volume" in fams:
        for s in recipe.volume_strains:
            if abs(s) > 1e-12 or "equilibrium" not in fams:
                add(_strained(cell, s * np.eye(3)), "volume", strain=float(s))
    if "shear" in fams:
        for _ in range(recipe.shear_count):
            add(_strained(cell, _random_strain(rng, recipe.shear_max)), "shear")
    if "rattle" in fams:
        for fraction in recipe.rattle_fractions:
            for _ in range(recipe.rattle_count):
                add(_rattled(cell, fraction * nn, rng), "rattle", sigma=round(fraction * nn, 4))
    if "strain+rattle" in fams:
        for _ in range(recipe.strain_rattle_count):
            strained = _strained(cell, _random_strain(rng, recipe.shear_max))
            add(_rattled(strained, 0.05 * nn, rng), "strain+rattle")
    if "vacancy" in fams:
        for orbit in site_orbits(Structure.from_ase(cell)):
            hole = cell.copy()
            del hole[orbit.representative]
            add(hole, "vacancy", site=orbit.label)
            for _ in range(recipe.vacancy_rattles):
                add(_rattled(hole, 0.03 * nn, rng), "vacancy", site=orbit.label)
    if "substitution" in fams:
        symbols = np.array(cell.get_chemical_symbols())
        for host, guest, share in recipe.substitutions:
            hosts = np.flatnonzero(symbols == host)
            if not len(hosts):
                notes.append(f"no {host} to replace with {guest}")
                continue
            n = max(1, round(share * len(hosts)))
            swapped = cell.copy()
            chosen = rng.choice(hosts, n, replace=False)
            new = symbols.copy()
            new[chosen] = guest
            swapped.set_chemical_symbols(list(new))
            add(swapped, "substitution", guest=f"{n} {guest} for {host}")
            add(_rattled(swapped, 0.03 * nn, rng), "substitution", guest=f"{n} {guest} for {host}")
    if "surface" in fams:
        from lumacryst.builders.crystals import BuildError, cleave

        for hkl in recipe.surfaces or _low_index(crystal):
            try:
                slab = cleave(crystal, hkl, recipe.surface_thickness, recipe.surface_vacuum,
                              exact_vacuum=True)  # fmt: skip
            except BuildError as error:
                notes.append(f"surface {hkl}: {error}")
                continue
            width = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])) ** 0.5
            grow = max(1, int(np.ceil(recipe.min_length / max(width, 1e-9))))
            slab = slab.repeat((grow, grow, 1))
            label = "".join(str(x) for x in hkl)
            add(slab, "surface", miller=label)
            add(_rattled(slab, 0.03 * nn, rng), "surface", miller=label)
    if "grain boundary" in fams:
        _grain_boundary(crystal, add, notes)
    if "md" in fams:
        _md_frames(cell, recipe, rng, add, notes)
    if "isolated" in fams:
        from ase import Atoms

        for element in sorted(set(crystal.get_chemical_symbols())):
            box = Atoms(element, positions=[[7.5, 7.5, 7.5]], cell=np.eye(3) * 15.0, pbc=True)
            add(box, "IsolatedAtom")
    if not frames:
        raise TrainingSetError("the recipe made no structures")
    return TrainingSet(frames, tuple(int(r) for r in reps), notes)


def _grain_boundary(crystal, add, notes) -> None:
    from lumacryst.analysis.symmetry import analyze
    from lumacryst.builders.polycrystal import bicrystal
    from lumacryst.core.data import Structure

    if analyze(Structure.from_ase(crystal)).crystal_system != "cubic":
        notes.append("grain boundary: only for cubic crystals here; left out")
        return
    try:
        built = bicrystal(Structure.from_ase(crystal), box=(12.0, 12.0, 24.0), normal="z",
                          axis="x", angle=36.8699, coincident=True)  # fmt: skip
    except Exception as error:  # the builder explains itself
        notes.append(f"grain boundary: {error}")
        return
    atoms = built[0] if isinstance(built, tuple) else built
    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    add(atoms, "grain boundary", sigma="5")


def _md_frames(cell, recipe: Recipe, rng, add, notes) -> None:
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    from lumacryst.analysis.calculators import CalculatorError, make, plain_info
    from lumacryst.core.data import Structure

    for temperature in recipe.md_temperatures:
        atoms = cell.copy()
        plain_info(atoms)
        try:
            atoms.calc = make(recipe.md_calculator, Structure.from_ase(atoms))
        except CalculatorError as error:
            notes.append(f"md: {error}")
            return
        seed = np.random.default_rng(int(rng.integers(1 << 30)))
        MaxwellBoltzmannDistribution(atoms, temperature_K=temperature, rng=seed)
        dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=temperature, friction=0.02,
                       rng=np.random.default_rng(int(rng.integers(1 << 30))))  # fmt: skip
        for _ in range(recipe.md_frames):
            dyn.run(50)
            add(atoms, "md", temperature=float(temperature))


# ---------------------------------------------------------------- DFT inputs and results
def write_dft(training: TrainingSet, folder, settings=None, library=None) -> list[Path]:
    """A VASP single-point folder per structure (``0000_volume`` and so on), all with
    the same settings so their energies can be compared, ``structures.extxyz`` with
    every structure, and ``recipe.json`` if given in ``training.notes``."""
    from ase.io import write

    from lumacryst.core.data import Structure
    from lumacryst.io import vasp_inputs as vi

    settings = settings or vi.VaspSettings(task="static", kspacing=0.25, dipole="off")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for k, atoms in enumerate(training.frames):
        name = f"{k:04d}_{atoms.info['config_type'].replace(' ', '_').replace('+', '_')}"
        files = vi.prepare(Structure.from_ase(atoms), settings, library)
        written += vi.write_inputs(files, folder / name, library)
    write(folder / "structures.extxyz", training.frames, format="extxyz")
    return written


def _result(folder: Path):
    """The last frame of a finished run in ``folder``, with energy and forces."""
    from ase.io import read

    for name in ("vasprun.xml", "OUTCAR"):
        if (folder / name).is_file():
            return read(folder / name, index=-1)
    for pattern in ("*.extxyz", "*.xyz", "*.traj"):
        for path in sorted(folder.glob(pattern)):
            return read(path, index=-1)
    return None


@dataclass
class Collected:
    frames: list
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        kinds: dict[str, int] = {}
        for f in self.frames:
            kinds[f.info.get("config_type", "Default")] = kinds.get(
                f.info.get("config_type", "Default"), 0) + 1  # fmt: skip
        lines = [f"{len(self.frames)} finished runs collected"]
        lines += [f"  {k}: {v}" for k, v in kinds.items()]
        return "\n".join(lines + self.notes)


def collect(folder, energy_key: str = "REF_energy", forces_key: str = "REF_forces",
            stress_key: str = "REF_stress") -> Collected:  # fmt: skip
    """Energies, forces and stresses of the finished runs in the folders
    :func:`write_dft` wrote, as frames with those keys (and ``config_type`` taken from
    the folder's name). Folders without a finished run are named and skipped."""
    folder = Path(folder)
    frames, notes = [], []
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        try:
            atoms = _result(sub)
        except Exception as error:  # a broken output file: say which
            notes.append(f"{sub.name}: {error}")
            continue
        if atoms is None or atoms.calc is None:
            notes.append(f"{sub.name}: no finished run")
            continue
        out = atoms.copy()
        out.calc = None
        out.info = {}
        family = sub.name.split("_", 1)[1] if "_" in sub.name else "Default"
        out.info["config_type"] = family.replace("_", " ") if family != "IsolatedAtom" else family
        if family.startswith("strain_rattle"):
            out.info["config_type"] = "strain+rattle"
        out.info[energy_key] = float(atoms.get_potential_energy())
        out.arrays[forces_key] = np.asarray(atoms.get_forces(), float)
        with contextlib.suppress(Exception):  # no stress in the output (ISIF = 0)
            out.info[stress_key] = np.asarray(atoms.get_stress(voigt=False), float).ravel()
        frames.append(out)
    if not frames:
        raise TrainingSetError("no finished runs in that folder")
    return Collected(frames, notes)


def split(frames, test_share: float = 0.1, seed: int = 0) -> tuple[list, list]:
    """Train and test sets, the share taken from each config_type (isolated atoms
    always train)."""
    rng = np.random.default_rng(seed)
    by_kind: dict[str, list[int]] = {}
    for k, f in enumerate(frames):
        by_kind.setdefault(f.info.get("config_type", "Default"), []).append(k)
    test = set()
    for kind, members in by_kind.items():
        if kind == "IsolatedAtom" or len(members) < 2:
            continue
        n = max(1, round(test_share * len(members)))
        test.update(int(i) for i in rng.choice(members, n, replace=False))
    train = [f for k, f in enumerate(frames) if k not in test]
    return train, [frames[k] for k in sorted(test)]
