"""Adatom paths over a step edge, for the Ehrlich-Schwoebel barrier (R25).

An adatom on a terrace that reaches a descending step can go down it, but usually
not as easily as it hops on the terrace: the extra barrier at the edge, the
Ehrlich-Schwoebel barrier, decides whether a growing film stays flat or roughens.
It is the difference between two nudged-elastic-band barriers,

    Delta E_ES = E_a(descent) - E_a(terrace hop),

and the descent can go two ways, so three paths are set up on a stepped slab:

* **terrace hop**: between two neighbouring hollows in the middle of the terrace;
* **descent by a hop**: from the hollow at the top of the step edge, over the edge,
  to the hollow at the foot of the step below;
* **descent by exchange**: the adatom takes the place of an edge atom, which is
  pushed out to the foot of the step.

Sites come from the slab's own hollows (Surface → Adsorption Sites), told apart by
the coordination of the atoms that make them: the step edge has the least
coordinated atoms, the foot of the step the most coordinated of the surface. Each
adatom is put where its distance to the atoms of its site is a nearest-neighbour
distance. Nothing is relaxed here: relax both end points of each path (bottom of the
slab fixed), then run the band.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.core.cancel import tracked

PATHS = ("terrace_hop", "descent_hop", "descent_exchange")
LABELS = {
    "terrace_hop": "hop on the terrace",
    "descent_hop": "descent over the edge (hop)",
    "descent_exchange": "descent by exchange with an edge atom",
}


class StepPathError(ValueError):
    """The paths cannot be set up on this slab."""


@dataclass
class StepSites:
    edge_site: int  # index into ``sites``: the hollow at the top of the step edge
    foot_site: int  # the hollow at the foot of the step, below it
    terrace: tuple[int, int]  # two neighbouring hollows in the middle of the terrace
    edge_atom: int  # the edge atom pushed out in the exchange
    exchange_foot: int  # the hollow it goes to
    sites: list
    coordination: np.ndarray
    step_height: float  # Å from the edge site down to the foot site, terrace normal
    notes: list[str] = field(default_factory=list)


def _coordination(atoms) -> tuple[np.ndarray, float]:
    from lumacryst.core.neighbors import neighbor_list

    first = float(neighbor_list("d", atoms, 6.0).min())
    i = neighbor_list("i", atoms, 1.2 * first)
    return np.bincount(i, minlength=len(atoms)), first


def _adatom(atoms, site, distance: float) -> np.ndarray:
    """The point along the site's normal whose nearest atom of the slab is ``distance``
    away (minimum image), so no contact is shorter than a bond. Measured against every
    atom, not only the site's own, so that a site whose atoms are periodic images of
    one another is placed right."""
    from ase.geometry import find_mic

    centre = np.asarray(site.position, float)
    normal = np.asarray(site.normal, float)
    vectors, _ = find_mic(atoms.positions - centre, atoms.cell, atoms.pbc)

    def gap(t: float) -> float:
        return float(np.min(np.linalg.norm(vectors - t * normal, axis=1))) - distance

    lo, hi = 0.0, 2.0 * distance
    if gap(lo) > 0:
        return centre  # the site is already that far from every atom
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
    return centre + (lo + hi) / 2 * normal


def _mic_distance(atoms, a, b) -> float:
    from ase.geometry import find_mic

    _, d = find_mic(np.asarray(b, float) - np.asarray(a, float), atoms.cell, atoms.pbc)
    return float(d)


def find_step_sites(slab) -> StepSites:
    """The hollows the three paths run between, on the top face of a stepped slab."""
    from lumacryst.builders.adsorption import SiteError, find_sites, surface_normal
    from lumacryst.core.data import Structure

    structure = Structure.from_ase(slab)
    try:
        sites = find_sites(structure)
    except SiteError as error:
        raise StepPathError(str(error)) from error
    n = surface_normal(structure)
    cn, first = _coordination(slab)
    top = slab.positions @ n > (slab.positions @ n).mean()
    surface = top & (cn < cn.max())
    if not surface.any():
        raise StepPathError("the slab has no under-coordinated top atoms")
    edge_cn = int(cn[surface].min())
    foot_cn = int(cn[surface].max())
    if edge_cn == foot_cn:
        raise StepPathError("the top face has one kind of atom only: open a stepped surface "
                            "(Surface → Stepped Surface)")  # fmt: skip
    hollows = [k for k, s in enumerate(sites) if s.kind in ("fcc", "hcp", "3fold", "4fold")]
    if len(hollows) < 4:
        raise StepPathError("too few hollow sites on the top face for the paths")
    position = {k: _adatom(slab, sites[k], first) for k in hollows}
    height = {k: float(position[k] @ n) for k in hollows}

    def count(k, value):
        return sum(int(cn[a] == value) for a in sites[k].atoms)

    # the terrace: hollows made of terrace atoms only
    terrace_cn = [c for c in np.unique(cn[surface]) if c not in (edge_cn, foot_cn)]
    plain = [k for k in hollows if all(cn[a] in terrace_cn or not surface[a]
                                       for a in sites[k].atoms)]  # fmt: skip
    if plain:
        terrace_normal = np.median([sites[k].normal for k in plain], axis=0)
    else:
        terrace_normal = np.asarray(n, float)
    terrace_normal = terrace_normal / np.linalg.norm(terrace_normal)

    def flat(k: int) -> bool:  # a hollow of a terrace, not one on the step's riser
        return float(np.asarray(sites[k].normal) @ terrace_normal) > 0.95

    edge_sites = [k for k in hollows
                  if count(k, edge_cn) >= 2 and count(k, foot_cn) == 0 and flat(k)]  # fmt: skip
    if not edge_sites:
        raise StepPathError("no hollow at the top of the step edge was found: the "
                            "terraces need four rows or more")  # fmt: skip
    edge = max(edge_sites, key=lambda k: height[k])
    # the foot site: the nearest terrace hollow below the edge site at a foot atom
    below = [k for k in hollows if count(k, foot_cn) >= 1 and count(k, edge_cn) == 0
             and flat(k) and height[k] < height[edge] - 0.5]  # fmt: skip
    if not below:
        raise StepPathError("no hollow at the foot of the step below the edge was found")
    foot = min(below, key=lambda k: _mic_distance(slab, position[edge], position[k]))
    plain = [k for k in plain if abs(height[k] - np.median([height[j] for j in plain])) < 1.0]
    notes = []
    if len(plain) < 2:
        notes.append("the terrace is too narrow for a hop clear of the step: the terrace "
                     "hop runs next to it")  # fmt: skip
        plain = [k for k in hollows if k not in (edge, foot) and flat(k)]

    def clearance(k: int) -> float:
        return min(_mic_distance(slab, position[k], position[edge]),
                   _mic_distance(slab, position[k], position[foot]))  # fmt: skip

    start = max(plain, key=clearance)
    partner = min((k for k in plain if k != start),
                  key=lambda k: _mic_distance(slab, position[start], position[k]))  # fmt: skip
    # the exchange: the edge atom of the edge site nearest the foot goes to a foot site
    edge_atoms = [a for a in sites[edge].atoms if cn[a] == edge_cn]
    pushed = min(edge_atoms, key=lambda a: _mic_distance(slab, slab.positions[a], position[foot]))
    out = min(below, key=lambda k: _mic_distance(slab, slab.positions[pushed], position[k]))
    # the step height along the terrace's own normal, not the vicinal surface's
    from ase.geometry import find_mic

    drop, _ = find_mic(position[edge] - position[foot], slab.cell, slab.pbc)
    step = float(drop @ terrace_normal)
    hop = _mic_distance(slab, position[start], position[partner])
    period = min(np.linalg.norm(slab.cell[0]), np.linalg.norm(slab.cell[1]))
    if period < 3 * first:
        notes.append(f"the adatom is only {period:.2f} Å from its own periodic image: "
                     "repeat the slab along the step (at least three atoms)")  # fmt: skip
    if hop > 1.5 * first:
        notes.append(f"the two terrace hollows are {hop:.2f} Å apart, more than one hop")
    return StepSites(edge, foot, (start, partner), int(pushed), out, sites, cn, float(step),
                     notes)  # fmt: skip


@dataclass
class StepPaths:
    """End points and interpolated images of the three paths (each list includes the
    end points)."""

    images: dict[str, list]
    sites: StepSites
    element: str
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{self.element} adatom; from the edge site to the foot site it drops "
                 f"{self.sites.step_height:.2f} Å along the terrace normal"]  # fmt: skip
        for name in PATHS:
            if name in self.images:
                lines.append(f"{LABELS[name]}: {len(self.images[name])} images")
        return "\n".join(lines + self.sites.notes + self.notes)


def end_points(slab, element: str | None = None) -> tuple[dict[str, tuple], StepSites]:
    """The initial and final structure of each path, the adatom last."""
    from ase import Atom
    from ase.data import atomic_numbers

    host = max(set(slab.get_chemical_symbols()), key=slab.get_chemical_symbols().count)
    element = (element or host).strip()
    if element not in atomic_numbers:
        raise StepPathError(f"{element!r} is not an element")
    found = find_step_sites(slab)
    sites = found.sites
    _cn, first = _coordination(slab)

    def with_adatom(site_index: int):
        atoms = slab.copy()
        atoms.append(Atom(element, _adatom(slab, sites[site_index], first)))
        return atoms

    a, b = found.terrace
    pairs = {
        "terrace_hop": (with_adatom(a), with_adatom(b)),
        "descent_hop": (with_adatom(found.edge_site), with_adatom(found.foot_site)),
    }
    start = with_adatom(found.edge_site)
    end = start.copy()
    pushed = found.edge_atom
    positions = end.get_positions()
    positions[-1] = slab.positions[pushed]  # the adatom takes the edge atom's place
    positions[pushed] = _adatom(slab, sites[found.exchange_foot], first)
    end.set_positions(positions)
    pairs["descent_exchange"] = (start, end)  # for a foreign adatom too: each keeps its element
    return pairs, found


def build_paths(slab, element: str | None = None, images: int = 5,
                method: str = "idpp") -> StepPaths:  # fmt: skip
    """The three paths, interpolated with ``builders.path.interpolate``."""
    from lumacryst.builders.path import PathError, interpolate

    pairs, found = end_points(slab, element)
    out: dict[str, list] = {}
    notes: list[str] = []
    for name, (start, end) in pairs.items():
        try:
            chain, report = interpolate(start, end, images=images, method=method)
        except PathError as error:
            notes.append(f"{LABELS[name]}: {error}")
            continue
        out[name] = chain
        if report.closest < 0.6 * _coordination(slab)[1]:
            notes.append(f"{LABELS[name]}: two atoms come within {report.closest:.2f} Å on "
                         "the way; relax the end points before the band")  # fmt: skip
    symbol = pairs["terrace_hop"][0].get_chemical_symbols()[-1]
    return StepPaths(out, found, symbol, notes)


def write_paths(paths: StepPaths, folder, fixed_below: float | None = None) -> list[Path]:
    """One folder per path, with VASP NEB image folders 00, 01, ... each holding a
    POSCAR (and the whole path as ``path.extxyz``). With ``fixed_below`` (Å along
    the slab normal) the atoms lower than that are fixed in every image."""
    from ase.constraints import FixAtoms
    from ase.io import write

    folder = Path(folder)
    written = []
    for name, chain in tracked(paths.images.items(), lambda item: LABELS[item[0]]):
        where = folder / name
        where.mkdir(parents=True, exist_ok=True)
        for k, image in tracked(enumerate(chain)):
            image = image.copy()
            if fixed_below is not None:
                normal = np.cross(image.cell[0], image.cell[1])
                normal /= np.linalg.norm(normal)
                image.set_constraint(FixAtoms(mask=image.positions @ normal < fixed_below))
            (where / f"{k:02d}").mkdir(exist_ok=True)
            write(where / f"{k:02d}" / "POSCAR", image, format="vasp", direct=True)
        write(where / "path.extxyz", chain, format="extxyz")
        written.append(where)
    return written


@dataclass
class Barriers:
    barriers: dict[str, float]  # eV, highest image above the first
    profiles: dict[str, np.ndarray]
    notes: list[str] = field(default_factory=list)

    @property
    def schwoebel(self) -> float | None:
        """The extra barrier at the step: the easier descent minus the terrace hop."""
        hop = self.barriers.get("terrace_hop")
        down = [self.barriers[k] for k in ("descent_hop", "descent_exchange") if k in self.barriers]
        if hop is None or not down:
            return None
        return min(down) - hop

    def summary(self) -> str:
        lines = [f"{LABELS[k]}: barrier {v:.3f} eV" for k, v in self.barriers.items()]
        es = self.schwoebel
        if es is not None:
            way = min((k for k in ("descent_hop", "descent_exchange") if k in self.barriers),
                      key=self.barriers.get)  # fmt: skip
            lines.append(f"Ehrlich-Schwoebel barrier {es:+.3f} eV (descent by "
                         f"{'exchange' if way == 'descent_exchange' else 'a hop'})")  # fmt: skip
        return "\n".join(lines + self.notes)


def barriers(profiles: dict[str, list[float]], notes=()) -> Barriers:
    out, arrays = {}, {}
    for name, energies in profiles.items():
        e = np.asarray(energies, float)
        if len(e) >= 2:
            arrays[name] = e - e[0]
            out[name] = float((e - e[0]).max())
    return Barriers(out, arrays, list(notes))


def read_runs(folder) -> Barriers:
    """Barriers from finished band runs in the folders :func:`write_paths` wrote: each
    image folder's final energy (VASP's 00 and last folders need an OUTCAR copied in
    from the relaxed end points, as is usual)."""
    from lumacryst.io.run_energy import RunEnergyError, final_energy

    profiles: dict[str, list[float]] = {}
    notes = []
    for name in tracked(PATHS, LABELS.get):
        where = Path(folder) / name
        if not where.is_dir():
            continue
        energies = []
        images = sorted(p for p in where.iterdir() if p.is_dir() and p.name.isdigit())
        for image in tracked(images):
            try:
                energies.append(final_energy(image).energy)
            except RunEnergyError as error:
                notes.append(str(error))
                energies = []
                break
        if energies:
            profiles[name] = energies
        else:
            notes.append(f"{LABELS[name]}: not every image has finished")
    if not profiles:
        raise StepPathError("no finished band runs were found in that folder")
    return barriers(profiles, notes)


def estimate(paths: StepPaths, calculator: str = "emt", fixed_share: float = 0.5,
             fmax: float = 0.1, steps: int = 300) -> Barriers:  # fmt: skip
    """A quick climbing-image band for each path with a built-in calculator: the end
    points relaxed first, the lower part of the slab fixed (``fixed_share`` of its
    height). For a first look; the numbers to report come from the real runs."""
    from ase.constraints import FixAtoms
    from ase.mep import NEB
    from ase.optimize import FIRE

    from lumacryst.analysis.calculators import make, plain_info
    from lumacryst.builders.path import interpolate
    from lumacryst.core.data import Structure

    profiles: dict[str, list[float]] = {}
    notes = []
    for name, chain in paths.images.items():
        first, last = chain[0].copy(), chain[-1].copy()
        normal = np.cross(first.cell[0], first.cell[1])
        normal /= np.linalg.norm(normal)
        h = first.positions[:-1] @ normal
        cut = h.min() + fixed_share * (h.max() - h.min())
        mask = np.append(h < cut, False)
        for end in (first, last):
            plain_info(end)
            end.set_constraint(FixAtoms(mask=mask))
            end.calc = make(calculator, Structure.from_ase(end))
            FIRE(end, logfile=None).run(fmax=fmax, steps=steps)
        band, _report = interpolate(first, last, images=len(chain) - 2)
        for image in band:
            plain_info(image)
            image.set_constraint(FixAtoms(mask=mask))
            image.calc = make(calculator, Structure.from_ase(image))
        neb = NEB(band, climb=True, method="improvedtangent")
        converged = FIRE(neb, logfile=None).run(fmax=fmax, steps=steps)
        if not converged:
            notes.append(f"{LABELS[name]}: the band did not converge in {steps} steps")
        profiles[name] = [float(image.get_potential_energy()) for image in band]
    return barriers(profiles, notes)
