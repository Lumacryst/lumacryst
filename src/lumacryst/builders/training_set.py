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
another, at the shares given), **random alloy** (see below), **grain boundary** (the
Σ5 (310) tilt boundary of a cubic crystal, which is large), **stacking fault** (see
below), and **md** (snapshots of a short run with a built-in calculator at the
temperatures given).

**Stacking faults** (R60, for potentials meant for dislocations). How far a dislocation
splits, how it cross-slips and whether the crystal twins are set by the energy of one
close-packed plane shifted over the next, which none of the other families contains.
For fcc: the intrinsic and extrinsic faults and a pair of twin boundaries (for hcp I1,
I2 and E), each as made and rattled twice, and seven frames along the slide of one half
of the crystal over the other from the perfect crystal to the intrinsic fault, the
generalised stacking-fault path with the unstable fault at its top, each as made and
rattled once. The frames as made are one atom to a plane (12 planes); the rattled ones
are repeated 2 × 2 in the plane so their atoms move independently (3 % of the
nearest-neighbour distance). With random alloys on, the same faults are also made at
``alloy_surface_cells`` compositions, taken in turn (``alloy stacking fault``), because
in a concentrated alloy the fault energy varies from place to place.

**Random alloys** (for high-entropy and other concentrated alloys). A potential for a
composition range is not trained on every composition in it: it learns local
environments, so the set has to cover the environments the range holds. Given a range
per element (``Nb 5-35 Mo 5-35 Ta 5-35 W 5-35``, in atomic per cent), the family makes
``alloy_cells`` supercells of the open lattice, each with its own composition drawn
inside the ranges and summing to 100 %; a third of them (at least one per element) are
pushed to the edges of the range, each element in turn at its largest share and another
at its smallest, because those environments are the ones an interpolating model sees
least. Atoms are placed at random. The lattice sites used are those of the open
crystal's elements that the ranges name, or every site if they name none (open bcc W for
a refractory alloy; the cation sites of a compound). Each cell's volume follows Vegard's
law on atomic volumes (from ASE's reference crystals), scaled from the open cell, so a
Nb-rich cell is not squeezed into tungsten's volume. Each composition gives four
structures: as made, rattled (5 %), strained (±2 %) and rattled, and with one vacancy
(the element taken in turn). With the surface family on, each surface is also made at
``alloy_surface_cells`` (6) of the compositions (``alloy surface``; it was 2, which
left a 300-composition set with 0.4 % of its atoms in alloy surfaces). Each element of
the ranges that the open crystal does not hold is also put on every alloy site of the
open lattice (``unary``: as made at its Vegard volume, ±2 and ±4 % volume, two rattles
and a vacancy), so every pure end is known, not only the open element's;
``unaries=False`` leaves them out.

**Vacancies in a disordered cell.** A random alloy has no symmetry, so "one vacancy
on each distinct site" would be one per atom (162 of 205 structures for a 54-atom
NbMoTaW cell). When a cell has more than ``vacancy_orbits_max`` (12) distinct sites,
``vacancies_per_element`` (2) random sites of each element are used instead.

The supercell is the smallest repeat of the open cell at least ``min_length`` (8 Å)
across, so atoms do not see their own images within a typical 5-6 Å cutoff;
structures above ``max_atoms`` (200) are left out and named. Every structure carries
its family as ``config_type`` and is reproducible from the seed.
"""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

FAMILIES = ("equilibrium", "volume", "shear", "rattle", "strain+rattle", "vacancy",
            "surface", "isolated", "substitution", "random alloy", "grain boundary",
            "stacking fault", "md")  # fmt: skip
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
    vacancy_orbits_max: int = 12  # more distinct sites than this: a disordered cell
    vacancies_per_element: int = 2  # ... which gets this many vacancies per element
    surfaces: tuple[tuple[int, int, int], ...] | None = None  # None: low-index by system
    surface_thickness: float = 8.0
    surface_vacuum: float = 12.0
    substitutions: tuple[tuple[str, str, float], ...] = ()  # (host, guest, share)
    alloy: tuple[tuple[str, float, float], ...] = ()  # (element, lowest %, highest %)
    alloy_cells: int = 30
    alloy_surface_cells: int = 6
    #: With random alloys: each other element of the ranges on every alloy site too
    #: (as made, ±2 and ±4 % volume, two rattles, a vacancy), so the pure ends are
    #: known for every element and not only for the open one.
    unaries: bool = True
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
    #: The unstrained bulk supercell the bulk structures were made from (ase.Atoms);
    #: their DFT inputs share its k-point mesh.
    reference: object | None = None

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
    from lumacryst.core.neighbors import neighbor_list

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


#: Every structure of a set is a DFT run: nothing larger than this is a unit cell.
LARGEST_CRYSTAL = 1000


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
    if len(crystal) > LARGEST_CRYSTAL:
        raise TrainingSetError(f"the open structure has {len(crystal)} atoms; a training set is "
                               "built from a crystal's unit cell or a small supercell, up to "
                               f"{LARGEST_CRYSTAL}")  # fmt: skip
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
        orbits = site_orbits(Structure.from_ase(cell))
        if len(orbits) > recipe.vacancy_orbits_max:  # disordered: no symmetry to use
            sites = _sites_per_element(cell, recipe.vacancies_per_element, rng)
            notes.append(f"vacancy: {len(orbits)} distinct sites (a disordered cell), so "
                         f"{recipe.vacancies_per_element} random sites per element "
                         "were used instead of one per site")  # fmt: skip
        else:
            sites = [(o.representative, o.label) for o in orbits]
        for index, label in sites:
            hole = cell.copy()
            del hole[index]
            add(hole, "vacancy", site=label)
            for _ in range(recipe.vacancy_rattles):
                add(_rattled(hole, 0.03 * nn, rng), "vacancy", site=label)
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
    alloys: list[tuple[np.ndarray, str]] = []  # (symbols on the sites, label)
    if "random alloy" in fams:
        if not recipe.alloy:
            notes.append("random alloy: no composition ranges given; left out")
        else:
            alloys = _alloy_decorations(cell, recipe, rng)
            for k, (symbols, label) in enumerate(alloys):
                made = _decorated(cell, symbols)
                add(made, "random alloy", composition=label)
                add(_rattled(made, 0.05 * nn, rng), "random alloy", composition=label)
                strained = _strained(made, _random_strain(rng, recipe.shear_max))
                add(_rattled(strained, 0.05 * nn, rng), "random alloy", composition=label)
                kinds = sorted(set(symbols))
                gone = kinds[k % len(kinds)]
                hole = made.copy()
                del hole[int(rng.choice(np.flatnonzero(np.array(symbols) == gone)))]
                add(_rattled(hole, 0.03 * nn, rng), "random alloy", composition=label,
                    vacancy=gone)  # fmt: skip
    if alloys and recipe.unaries:
        _unaries(cell, crystal, recipe, rng, add, notes)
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
            for composition in _spread(alloys, recipe.alloy_surface_cells):
                shares = _fractions(composition[0])
                fractions = np.array([shares.get(e, 0.0) for e, _lo, _hi in recipe.alloy])
                symbols = _draw(slab, recipe, fractions, rng)
                made = _decorated(slab, symbols, slab=True)
                add(_rattled(made, 0.03 * nn, rng), "alloy surface", miller=label,
                    composition=_label(symbols))  # fmt: skip
    if "grain boundary" in fams:
        _grain_boundary(crystal, add, notes)
    if "stacking fault" in fams:
        _stacking_faults(crystal, recipe, alloys, rng, add, notes)
    if "md" in fams:
        _md_frames(cell, recipe, rng, add, notes)
    if "isolated" in fams:
        from ase import Atoms

        elements = set(crystal.get_chemical_symbols())
        elements |= {guest for _host, guest, _share in recipe.substitutions}
        if "random alloy" in fams:
            elements |= {element for element, _lo, _hi in recipe.alloy}
        for element in sorted(elements):
            box = Atoms(element, positions=[[7.5, 7.5, 7.5]], cell=np.eye(3) * 15.0, pbc=True)
            add(box, "IsolatedAtom")
    if not frames:
        raise TrainingSetError("the recipe made no structures")
    return TrainingSet(frames, tuple(int(r) for r in reps), notes, reference=cell.copy())


def _sites_per_element(cell, per_element: int, rng) -> list[tuple[int, str]]:
    symbols = np.array(cell.get_chemical_symbols())
    out = []
    for element in sorted(set(symbols)):
        where = np.flatnonzero(symbols == element)
        for index in rng.choice(where, min(per_element, len(where)), replace=False):
            out.append((int(index), f"{element} (random site)"))
    return out


def parse_alloy(text: str) -> tuple[tuple[str, float, float], ...]:
    """``Nb 5-35 Mo 5-35 Ta 5-35 W 5-35`` (atomic per cent; a single number fixes
    that element's share) as ``(element, lowest, highest)`` triples."""
    from ase.data import chemical_symbols

    words = text.replace(",", " ").replace(";", " ").replace("%", " ").split()
    if len(words) % 2:
        raise TrainingSetError("give an element and a range for each: Nb 5-35 Mo 5-35 ...")
    out = []
    for element, span in zip(words[::2], words[1::2], strict=True):
        element = element.capitalize()
        if element not in chemical_symbols[1:]:
            raise TrainingSetError(f"{element!r} is not an element")
        try:
            lo, hi = (float(x) for x in span.split("-")) if "-" in span else (float(span),) * 2
        except ValueError:
            raise TrainingSetError(f"{span!r}: a range is two numbers, 5-35") from None
        if not 0 <= lo <= hi <= 100:
            raise TrainingSetError(f"{element} {span}: shares are between 0 and 100 %")
        out.append((element, lo, hi))
    if len({e for e, _, _ in out}) != len(out):
        raise TrainingSetError("an element is named twice")
    _check_box(out)
    return tuple(out)


def _check_box(ranges) -> None:
    lo = sum(r[1] for r in ranges)
    hi = sum(r[2] for r in ranges)
    if len(ranges) < 2:
        raise TrainingSetError("an alloy needs at least two elements")
    if lo > 100 + 1e-9 or hi < 100 - 1e-9:
        raise TrainingSetError(
            f"no composition fits: the lowest shares add to {lo:g} % and the highest to "
            f"{hi:g} %, and a composition adds to 100 %"
        )


def _compositions(ranges, count: int, rng) -> list[np.ndarray]:
    """``count`` compositions (fractions in the order of ``ranges``) inside the box,
    the first third at its edges."""
    _check_box(ranges)
    lo = np.array([r[1] for r in ranges]) / 100.0
    hi = np.array([r[2] for r in ranges]) / 100.0
    n = len(ranges)
    out = []
    edges = max(count // 3, n) if n > 2 and count >= n else 0
    for k in range(count):
        if k < edges:  # element k % n at its largest, the next ones in turn at smallest
            top = k % n
            bottom = (top + 1 + (k // n) % (n - 1)) % n
        for _ in range(100000):
            x = rng.uniform(lo, hi)
            order = rng.permutation(n)
            if k < edges:
                rest = [i for i in order if i not in (top, bottom)]
                order = np.array([top, bottom, *rest])
                x[top], x[bottom] = hi[top], lo[bottom]
            last = order[-1]
            x[last] = 1.0 - (x.sum() - x[last])
            if lo[last] - 1e-12 <= x[last] <= hi[last] + 1e-12:
                out.append(x)
                break
        else:
            raise TrainingSetError("could not draw compositions inside those ranges")
    return out


def _counts(fractions: np.ndarray, n: int) -> np.ndarray:
    """Whole atom numbers adding to ``n``, closest to the fractions (largest remainder)."""
    raw = fractions * n
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: n - counts.sum()]:
        counts[i] += 1
    return counts


def _alloy_sites(atoms, recipe: Recipe) -> np.ndarray:
    named = {e for e, _lo, _hi in recipe.alloy}
    symbols = np.array(atoms.get_chemical_symbols())
    sites = np.flatnonzero(np.isin(symbols, list(named)))
    return sites if len(sites) else np.arange(len(atoms))


def _draw(atoms, recipe: Recipe, fractions: np.ndarray, rng) -> np.ndarray:
    """The symbols of ``atoms`` with its alloy sites decorated at random."""
    symbols = np.array(atoms.get_chemical_symbols(), dtype=object)
    sites = _alloy_sites(atoms, recipe)
    names = [e for e, _lo, _hi in recipe.alloy]
    pool = np.repeat(names, _counts(fractions, len(sites)))
    symbols[sites] = rng.permutation(pool)
    return symbols


def _alloy_decorations(cell, recipe: Recipe, rng) -> list[tuple[np.ndarray, str]]:
    return [
        (symbols, _label(symbols))
        for symbols in (
            _draw(cell, recipe, x, rng)
            for x in _compositions(recipe.alloy, recipe.alloy_cells, rng)
        )
    ]


def _fractions(symbols) -> dict[str, float]:
    kinds, counts = np.unique(np.asarray(symbols, dtype=str), return_counts=True)
    return dict(zip(kinds.tolist(), (counts / counts.sum()).tolist(), strict=True))


def _label(symbols) -> str:
    shares = _fractions(symbols)
    return " ".join(f"{e}{100 * x:.1f}" for e, x in sorted(shares.items()))


def _spread(items: list, count: int) -> list:
    """``count`` of ``items`` spread over the list (the edge ones and the middle ones)."""
    if not items or count <= 0:
        return []
    picks = np.unique(np.linspace(0, len(items) - 1, min(count, len(items))).round().astype(int))
    return [items[i] for i in picks]


_VOLUMES: dict[str, float | None] = {}


def atomic_volume(element: str) -> float | None:
    """Volume per atom of the element's reference crystal (ASE), or None."""
    if element not in _VOLUMES:
        from ase.build import bulk

        try:
            atoms = bulk(element)
            _VOLUMES[element] = float(atoms.get_volume() / len(atoms))
        except Exception:  # no reference crystal (F, O, a noble gas ...)
            _VOLUMES[element] = None
    return _VOLUMES[element]


def _decorated(atoms, symbols, slab: bool = False):
    """``atoms`` with new symbols, scaled by Vegard's law on atomic volumes: the
    volume (or, for a slab, the in-plane area and the atoms' spacing) changes by the
    ratio of the reference volumes of the new and the old atoms."""
    out = atoms.copy()
    old = out.get_chemical_symbols()
    out.set_chemical_symbols(list(symbols))
    v_old = [atomic_volume(e) for e in old]
    v_new = [atomic_volume(e) for e in symbols]
    if any(v is None for v in v_old + v_new):
        return out  # an element without a reference crystal: keep the volume
    ratio = (sum(v_new) / sum(v_old)) ** (1.0 / 3.0)
    if not slab:
        out.set_cell(out.cell.array * ratio, scale_atoms=True)
        return out
    # a and b (in the surface) follow the lattice; heights along the normal are
    # stretched about the slab's middle; the cell's c, and so the vacuum, stays
    frac = out.get_scaled_positions(wrap=False)
    cell = out.cell.array.copy()
    cell[:2] *= ratio
    out.set_cell(cell, scale_atoms=False)
    out.positions = frac @ cell
    normal = np.cross(cell[0], cell[1])
    normal /= np.linalg.norm(normal)
    height = out.positions @ normal
    middle = 0.5 * (height.min() + height.max())
    out.positions += np.outer((height - middle) * (ratio - 1.0), normal)
    return out


#: The volume strains of each pure end of an alloy's ranges.
UNARY_STRAINS = (-0.04, -0.02, 0.02, 0.04)


def _unaries(cell, crystal, recipe: Recipe, rng, add, notes) -> None:
    """Each element of the ranges that the open crystal does not hold, on every alloy
    site of the open lattice (config_type ``unary``): as made at its Vegard volume,
    ±2 and ±4 % volume, two rattles and a vacancy. Without them only the open
    crystal's element has strained, rattled and vacancy cells, and a model of NbMoTaW
    started from Nb would know pure Nb and not pure W. On the alloy's own lattice
    because those are the environments the alloy has (bcc W for a bcc alloy); for a
    compound only its alloy sublattice changes ((Na,K)Cl gives KCl, not metallic K)."""
    own = set(crystal.get_chemical_symbols())
    sites = _alloy_sites(cell, recipe)
    for element, _low, _high in recipe.alloy:
        if element in own:
            continue
        symbols = np.array(cell.get_chemical_symbols(), dtype=object)
        symbols[sites] = element
        pure = _decorated(cell, symbols)
        nn = _nn(pure)
        add(pure, "unary", element=element)
        for strain in UNARY_STRAINS:
            add(_strained(pure, strain * np.eye(3)), "unary", element=element,
                strain=float(strain))  # fmt: skip
        for _ in range(2):
            add(_rattled(pure, 0.05 * nn, rng), "unary", element=element)
        hole = pure.copy()
        del hole[int(rng.choice(sites))]
        add(_rattled(hole, 0.03 * nn, rng), "unary", element=element, vacancy=element)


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


#: How far along the slide each frame of the stacking-fault path is, in Shockley partials.
SLIDES = tuple(k / 8 for k in range(1, 8))
FAULT_PLANES = 12


def _stacking_faults(crystal, recipe: Recipe, alloys, rng, add, notes) -> None:
    from lumacryst.builders.planar_fault import FCC_KINDS, HCP_KINDS, insert_fault, slide_path
    from lumacryst.builders.stacking_fault import FaultError

    try:
        path, end = slide_path(crystal, SLIDES, FAULT_PLANES)
        kinds = [k for k in FCC_KINDS if k != "hcp"] if end == "intrinsic" else HCP_KINDS
        faults = [(kind, insert_fault(crystal, kind, layers=FAULT_PLANES)[0]) for kind in kinds]
    except FaultError as error:
        notes.append(f"stacking fault: left out; {error}")
        return
    slides = [(f"slide {fraction:.3f}", atoms)
              for fraction, atoms in zip(SLIDES, path, strict=True)]  # fmt: skip
    sigma = 0.03 * _nn(crystal.repeat(2))
    for items, copies in ((faults, 2), (slides, 1)):
        for label, atoms in items:
            add(atoms, "stacking fault", fault=label)
            for _ in range(copies):
                add(_rattled(atoms.repeat((2, 2, 1)), sigma, rng), "stacking fault", fault=label)
    shapes = [*faults, slides[len(slides) // 2]]
    for k, composition in enumerate(_spread(alloys, recipe.alloy_surface_cells)):
        label, atoms = shapes[k % len(shapes)]
        atoms = atoms.repeat((2, 2, 1))
        shares = _fractions(composition[0])
        fractions = np.array([shares.get(e, 0.0) for e, _lo, _hi in recipe.alloy])
        symbols = _draw(atoms, recipe, fractions, rng)
        made = _decorated(atoms, symbols)
        add(_rattled(made, 0.03 * _nn(made), rng), "alloy stacking fault", fault=label,
            composition=_label(symbols))  # fmt: skip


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
def default_settings():
    """The VASP settings a training set is written with unless others are chosen:
    single points, k-spacing 0.25 Å⁻¹, the dipole correction on the surfaces only,
    LREAL = .FALSE. in every structure (VASP Inputs' Auto above 20 atoms would give the
    isolated atom a different setting from the supercells). One set of settings for
    every structure, so their energies can be compared."""
    from lumacryst.io import vasp_inputs as vi

    return vi.VaspSettings(task="static", kspacing=0.25, dipole="auto", lreal=False)


@dataclass
class Parallel:
    """How the DFT runs of a set share out the cores. Speed only: NCORE and KPAR do not
    change the results, so the "same settings for every structure" rule still holds.

    ``scale``: each job's MPI tasks grow with its structure (:func:`tasks_for`), so a lone
    atom does not hold a whole node; False gives every job ``nodes`` × ``tasks_per_node``.
    ``ncore``: "auto" (:func:`ncore_for`, from each job's own tasks), "off" (not written,
    VASP's default) or a number. ``kpar``: k-point groups, for structures with more than
    one k-point. ``nodes`` and ``tasks_per_node`` are the largest job; with a job script
    they are the script's."""

    scale: bool = True
    ncore: str | int = "auto"
    kpar: int = 1
    nodes: int = 1
    tasks_per_node: int = 32


@dataclass
class Allocation:
    """One structure's share: its job's size and the INCAR's NCORE and KPAR (None: left
    out)."""

    tasks: int
    nodes: int
    tasks_per_node: int
    ncore: int | None
    kpar: int | None


def tasks_for(natoms: int, largest: int) -> int:
    """MPI tasks for a structure of ``natoms``: the power of two at or above a quarter of
    its atoms, at least 4 and at most ``largest``. A lone atom gets 4, 32 atoms 8, a
    108-atom supercell 32: about four atoms per task, where VASP's band and plane-wave
    parallelisation still pays."""
    want = 1 << max(0, math.ceil(math.log2(max(natoms, 1) / 4)))
    return max(1, min(max(4, want), int(largest)))


def _divisor_at_most(n: int, limit: int) -> int:
    return max(d for d in range(1, max(1, min(n, limit)) + 1) if n % d == 0)


def ncore_for(tasks: int, kpar: int = 1) -> int:
    """NCORE for ``tasks`` MPI tasks in ``kpar`` k-point groups: the largest divisor of
    the tasks in a group that is not above its square root, a common starting point
    (32 tasks: 4; 64: 8). 1 for four tasks or fewer, where band groups do not pay."""
    group = max(1, int(tasks) // max(1, int(kpar)))
    if group <= 4:
        return 1
    return _divisor_at_most(group, math.isqrt(group))


def allocate(natoms: int, kpoints: int, parallel: Parallel) -> Allocation:
    """The job size, NCORE and KPAR for a structure of ``natoms`` atoms with ``kpoints``
    points in its mesh. KPAR is used only with more than one k-point and only if it
    divides the tasks; a fixed NCORE is lowered to a divisor of the tasks per group."""
    largest = max(1, parallel.nodes * parallel.tasks_per_node)
    tasks = tasks_for(natoms, largest) if parallel.scale else largest
    per_node = max(1, int(parallel.tasks_per_node))
    nodes = max(1, math.ceil(tasks / per_node))
    if nodes > 1:  # more than a node: whole nodes, which the job is given anyway
        tasks = nodes * per_node
    else:
        per_node = tasks
    kpar = int(parallel.kpar or 1)
    if kpar < 2 or kpoints < 2 or tasks % kpar:
        kpar = 1
    if parallel.ncore == "off":
        ncore = None
    elif parallel.ncore == "auto":
        ncore = ncore_for(tasks, kpar)
    else:
        ncore = _divisor_at_most(tasks // kpar, int(parallel.ncore))
    return Allocation(tasks, nodes, per_node, ncore, kpar if kpar > 1 else None)


def plan(training: TrainingSet, parallel: Parallel, kspacing: float) -> str:
    """How :func:`write_dft` shares out the cores, one line per job size, e.g.
    "32 tasks on 1 node, NCORE 4: 42 structures (72-108 atoms)"."""
    from lumacryst.core.data import Structure
    from lumacryst.io import vasp_inputs as vi

    reference = getattr(training, "reference", None)
    mesh = None
    if reference is not None:
        mesh = vi.kpoint_mesh(Structure.from_ase(reference), kspacing)
    groups: dict[tuple, list[int]] = {}
    for atoms in training.frames:
        kmesh = (
            mesh
            if mesh is not None and same_supercell(atoms, reference)
            else vi.kpoint_mesh(Structure.from_ase(atoms), kspacing)
        )
        share = allocate(len(atoms), math.prod(kmesh), parallel)
        key = (share.tasks, share.nodes, share.ncore, share.kpar)
        groups.setdefault(key, []).append(len(atoms))
    lines = []
    for (tasks, nodes, ncore, kpar), sizes in sorted(groups.items()):
        where = f"{tasks} tasks on {nodes} node{'s' if nodes > 1 else ''}"
        tags = [f"NCORE {ncore}"] if ncore else []
        tags += [f"KPAR {kpar}"] if kpar else []
        span = f"{min(sizes)}" if min(sizes) == max(sizes) else f"{min(sizes)}-{max(sizes)}"
        unit = "atom" if max(sizes) == 1 else "atoms"
        count = f"{len(sizes)} structure{'s' if len(sizes) > 1 else ''} ({span} {unit})"
        lines.append(f"{where}{', ' + ', '.join(tags) if tags else ''}: {count}")
    return "\n".join(lines)


def same_supercell(atoms, reference, tolerance: float = 0.2) -> bool:
    """Whether ``atoms`` is the ``reference`` supercell strained (volume, shear, rattle,
    vacancy, alloy decoration, MD frame), not another cell such as a slab: the matrix
    taking the reference cell to its cell is within ``tolerance`` of the identity."""
    if reference is None or not np.all(atoms.pbc) or atoms.cell.rank < 3:
        return False
    m = np.linalg.solve(np.asarray(reference.cell, float), np.asarray(atoms.cell, float))
    return bool(np.abs(m - np.eye(3)).max() <= tolerance)


def write_dft(training: TrainingSet, folder, settings=None, library=None,
              job=None, parallel: Parallel | None = None,
              report=None) -> list[Path]:  # fmt: skip
    """A VASP single-point folder per structure (``0000_volume`` and so on), all with
    the same settings so their energies can be compared, ``structures.extxyz`` with
    every structure, and ``recipe.json`` if given in ``training.notes``.

    ``settings``: a :class:`VaspSettings` (default :func:`default_settings`). With
    ``dipole="auto"`` the surface structures get the dipole correction along their
    normal and the others none; with ``spin="auto"`` the isolated atoms are spin
    polarised whatever the element. Every strained copy of the bulk supercell gets the
    unstrained supercell's k-point mesh (see :func:`same_supercell`); slabs and other
    cells get their own from the spacing. ``job``: a :class:`jobscripts.JobSpec`; each folder
    then gets a ``job.sh`` (the VASP build chosen from its own INCAR and KPOINTS: a
    Γ-only isolated atom runs vasp_gam) and the top folder ``submit_all.sh``, which
    submits every folder that has no finished run yet. ``parallel``: a :class:`Parallel`;
    each folder's job then gets its own size and its INCAR the matching NCORE and KPAR
    (see :func:`plan`). Without it every job is ``job``'s size and no NCORE is written.

    ``report(done, total, what)`` is called before each folder; raising from it (the
    window's Stop) ends the writing there, before ``structures.extxyz`` and
    ``submit_all.sh``. Nothing written is read back, and each POTCAR combination is
    read from the library once: on network storage every file operation is a round
    trip."""
    from ase.io import write

    from lumacryst.core.data import Structure
    from lumacryst.io import jobscripts
    from lumacryst.io import vasp_inputs as vi

    settings = settings or default_settings()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    names = []
    reference = getattr(training, "reference", None)
    mesh = None
    if reference is not None and settings.kmesh is None:
        # one mesh for every strained copy of the supercell: at a spacing near a rounding
        # threshold, ceil(|b|/spacing) would give the -4 % volume cell 4x4x4 and its
        # neighbours 3x3x3, and that step in k-sampling would show in the energies
        mesh = vi.kpoint_mesh(Structure.from_ase(reference), settings.kspacing)
    if parallel is not None and job is not None:
        parallel = replace(parallel, nodes=job.nodes, tasks_per_node=job.tasks_per_node)
    potcars: dict = {}
    total = len(training.frames) + 1
    for k, atoms in enumerate(training.frames):
        name = f"{k:04d}_{atoms.info['config_type'].replace(' ', '_').replace('+', '_')}"
        if report is not None:
            report(k, total, name)
        chosen = settings
        if mesh is not None and same_supercell(atoms, reference):
            chosen = replace(chosen, kmesh=mesh)
        share = None
        if parallel is not None:
            kmesh = chosen.kmesh or vi.kpoint_mesh(Structure.from_ase(atoms), chosen.kspacing)
            share = allocate(len(atoms), math.prod(kmesh), parallel)
            chosen = replace(chosen, ncore=share.ncore, kpar=share.kpar)
        if atoms.info.get("config_type") == "IsolatedAtom" and settings.spin == "auto":
            # a free atom keeps its unpaired electrons (Hund's rule), so its reference
            # energy (the E0 a model is fitted against) is a spin-polarised one
            chosen = replace(chosen, spin="on")
        files = vi.prepare(Structure.from_ase(atoms), chosen, library)
        written += vi.write_inputs(files, folder / name, library, potcar_cache=potcars)
        if job is not None:
            sized = replace(job, name=f"ts{k:04d}")
            if share is not None:
                sized = replace(sized, nodes=share.nodes, tasks_per_node=share.tasks_per_node)
            if sized.code == "vasp" and not sized.command.strip():
                # the build from the texts just written, not read back from the share
                binary, _why = jobscripts.vasp_binary_for(files[0].incar, files[0].kpoints)
                sized = replace(sized, command=binary)
            written.append(jobscripts.write(sized, folder / name / "job.sh"))
        names.append(name)
    if report is not None:
        report(total - 1, total, "structures.extxyz")
    write(folder / "structures.extxyz", training.frames, format="extxyz")
    if job is not None:
        written.append(_submit_all(folder, names, jobscripts.submit_command(job)))
    return written


def _submit_all(folder: Path, names: list[str], submit: str) -> Path:
    """A script that submits each folder's job.sh, skipping finished runs."""
    lines = [
        "#!/bin/bash",
        "# Submit every structure of the training set (written by LumaCryst).",
        "# A folder whose OUTCAR already ends with timing information is skipped,",
        "# so running this again only resubmits what did not finish.",
        'cd "$(dirname "$0")"',
        "for d in " + " ".join(names) + "; do",
        '  if [ -f "$d/OUTCAR" ] && grep -q "General timing" "$d/OUTCAR"; then',
        '    echo "$d: finished, skipped"; continue',
        "  fi",
        f'  (cd "$d" && {submit})',
        "done",
        "",
    ]
    path = folder / "submit_all.sh"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    with contextlib.suppress(OSError):
        path.chmod(path.stat().st_mode | 0o111)
    return path


def _result(folder: Path):
    """The last frame of a finished run in ``folder``, with energy and forces."""
    frames = _results(folder)
    return frames[-1] if frames else None


def _results(folder: Path, every: int = 0, skip: int = 0) -> list:
    """Frames of the run in ``folder``: the last one (``every`` = 0), or every
    ``every``-th after the first ``skip`` (an MD run). vasprun.xml is read first and
    OUTCAR if vasprun.xml is cut short (a run stopped by the queue)."""
    from ase.io import read

    index = -1 if every <= 0 else slice(max(0, skip), None, every)
    candidates = [folder / "vasprun.xml", folder / "OUTCAR"]
    for pattern in ("*.extxyz", "*.xyz", "*.traj"):
        candidates += sorted(folder.glob(pattern))
    error = None
    for path in candidates:
        if not path.is_file():
            continue
        try:
            got = read(path, index=index)
        except Exception as e:  # cut short: try the next file
            error = e
            continue
        frames = got if isinstance(got, list) else [got]
        if frames:
            return frames
    if error is not None:
        raise error
    return []


def _family(name: str) -> str:
    """config_type from a folder's name: ``0012_strain_rattle`` (written here) or the
    whole name of a folder of the user's own (``flinak_1000K``)."""
    import re

    match = re.match(r"^\d+_(.+)$", name)
    if not match:
        return name
    family = match.group(1)
    if family == "IsolatedAtom":
        return family
    if family.startswith("strain_rattle"):
        return "strain+rattle"
    return family.replace("_", " ")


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


def collect(
    folder,
    energy_key: str = "REF_energy",
    forces_key: str = "REF_forces",
    stress_key: str = "REF_stress",
    every: int = 0,
    skip: int = 0,
    report=None,
) -> Collected:
    """Energies, forces and stresses of the finished runs in the folders of
    ``folder`` (those :func:`write_dft` wrote, or any of your own, such as ab initio MD
    runs), as frames with those keys. ``config_type`` is the family of a folder
    written here and the folder's own name otherwise; ``run`` is the folder's name, so
    :func:`split` can keep the frames of one run together. With ``every`` > 0 every
    ``every``-th frame of each run is taken, after the first ``skip`` (equilibration);
    with 0, the last frame only. A folder that is itself a run is read as one.
    Folders without a finished run are named and skipped. ``report(done, total, what)``
    is called before each folder is read; raising from it stops the reading."""
    folder = Path(folder)
    frames, notes = [], []
    subs = sorted(p for p in folder.iterdir() if p.is_dir())
    if _has_run(folder):
        subs = [folder, *subs]
    for k, sub in enumerate(subs):
        if report is not None:
            report(k, len(subs), sub.name)
        try:
            got = _results(sub, every, skip)
        except Exception as error:  # a broken output file: say which
            notes.append(f"{sub.name}: {error}")
            continue
        got = [a for a in got if a.calc is not None]
        if not got:
            notes.append(f"{sub.name}: no finished run")
            continue
        family = _family(sub.name)
        for step, atoms in enumerate(got):
            out = atoms.copy()
            out.calc = None
            out.info = {"config_type": family, "run": sub.name}
            if every > 0:
                out.info["frame"] = max(0, skip) + step * every
            out.info[energy_key] = float(atoms.get_potential_energy())
            out.arrays[forces_key] = np.asarray(atoms.get_forces(), float)
            with contextlib.suppress(Exception):  # no stress in the output (ISIF = 0)
                out.info[stress_key] = np.asarray(atoms.get_stress(voigt=False), float).ravel()
            frames.append(out)
        if every > 0 and len(got) > 1:
            notes.append(f"{sub.name}: {len(got)} frames")
    if not frames:
        raise TrainingSetError("no finished runs in that folder")
    return Collected(frames, notes)


def _has_run(folder: Path) -> bool:
    if any((folder / n).is_file() for n in ("vasprun.xml", "OUTCAR")):
        return True
    # a trajectory file only counts when there are no run folders inside
    has_subfolders = any(p.is_dir() for p in folder.iterdir())
    return not has_subfolders and any(
        any(folder.glob(pattern)) for pattern in ("*.extxyz", "*.xyz", "*.traj")
    )


def split(frames, test_share: float = 0.1, seed: int = 0) -> tuple[list, list]:
    """Train and test sets, the share taken from each config_type (isolated atoms
    always train).

    Frames of one MD run are nearly copies of their neighbours, so a test frame
    picked at random from a run tests little. Frames carrying the same ``run`` are
    kept together: with several runs of a kind, whole runs go to the test set (never
    all of them); with a single run, its last frames do, the ones furthest in time
    from the training frames."""
    rng = np.random.default_rng(seed)
    by_kind: dict[str, list[int]] = {}
    for k, f in enumerate(frames):
        by_kind.setdefault(f.info.get("config_type", "Default"), []).append(k)
    test: set[int] = set()
    for kind, members in by_kind.items():
        if kind == "IsolatedAtom" or len(members) < 2:
            continue
        n = max(1, round(test_share * len(members)))
        runs: dict[object, list[int]] = {}
        for k in members:
            runs.setdefault(frames[k].info.get("run", ("frame", k)), []).append(k)
        if all(len(v) == 1 for v in runs.values()):  # single structures: at random
            test.update(int(i) for i in rng.choice(members, n, replace=False))
        elif len(runs) == 1:  # one run: its end
            test.update(members[-n:])
        else:  # whole runs
            keys = list(runs)
            taken = 0
            for i in rng.permutation(len(keys))[:-1]:
                if taken >= n:
                    break
                test.update(runs[keys[int(i)]])
                taken += len(runs[keys[int(i)]])
    train = [f for k, f in enumerate(frames) if k not in test]
    return train, [frames[k] for k in sorted(test)]
