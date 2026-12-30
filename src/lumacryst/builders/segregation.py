"""Segregation scans: a solute on every distinct site of a grain boundary and of the
surface it breaks into (R61).

Whether an impurity goes to a grain boundary, and whether it weakens it there, are two
differences of energies between runs of the same size:

* the **segregation energy** of a site, E_seg = [E(site) − E(clean)] − [E(bulk site) −
  E(clean)]: negative when the solute prefers the site to the inside of the grain. The host
  atom a substitutional solute replaces cancels, so no chemical potential enters, and the
  same formula holds for an interstitial;
* the same for the **free surface** the boundary leaves when it is pulled apart. Rice and
  Wang (Mater. Sci. Eng. A 107, 23 (1989)): a solute that gains more on the surface than at
  the boundary lowers the work of separation, and embrittles.

This module makes the structures. From an open grain-boundary cell (B18, B26, R36 or any
file) it finds the boundary, the atoms near it that symmetry does not make equal, the
plane it comes apart most easily on, and a site inside the grain; the energies are read
back in :mod:`lumacryst.analysis.segregation`.

**The boundary** is found from the atoms' surroundings: each atom's sorted distances to its
14 nearest neighbours are compared with the median atom's, and the boundary is where the
difference, smoothed over 1 Å along the normal, is largest (away from any vacuum). In a
periodic cell with two boundaries the one nearer the middle is taken. **The surface** is
the same cell opened there (R24), so the solute sits on the same atom in both and nothing
else differs. It opens on the plane within 3 Å of the boundary that cuts the fewest bonds.
**The bulk site** is the atom farthest from every boundary and surface; in a small cell
that is not far, which is said.

**Distinct sites** come from the cell's own symmetry operations (spglib), so relax the
clean boundary first and give the tolerance room for what the relaxation left. A symmetric
boundary can sit on a saddle point: a relaxation never leaves it, until a solute breaks the
symmetry, and then the boundary's own gain is counted as segregation (0.7 eV of it in a
Σ5 (210) copper cell with EMT). So every run starts with the same random nudge of its atoms
(``nudge``, 0.02 Å), the clean ones too, and the reader says when a boundary has still
changed away from the solute. A **pair**
of solutes is put on every distinct pair of neighbouring sites with at least one near the
boundary, and each solute alone as well, so that their interaction can be told from the
segregation of each.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MANIFEST = "segregation.json"
AXES = "abc"
#: Vacuum along the normal at least this wide (Å) is a surface, not a boundary.
VACUUM = 5.0


class SegregationError(ValueError):
    """The scan cannot be made as asked."""


@dataclass
class Site:
    """A place for a solute near the boundary."""

    label: str
    atom: int | None  # the host atom replaced; None for an interstitial
    position: np.ndarray  # Å
    distance: float  # Å from the boundary along the normal
    multiplicity: int  # equivalent sites at this boundary, per cell
    note: str = ""


@dataclass
class Run:
    name: str
    atoms: object  # ase.Atoms
    role: str  # "clean", "bulk", "gb", "surface"
    solute: str = ""  # "Te", or "Te+Cr" for a pair
    site: str = ""


@dataclass
class Scan:
    runs: list[Run]
    sites: list[Site]
    pairs: list[tuple[str, str, str, float, int]]  # label, site 1, site 2, distance, multiplicity
    #: solute → site label → the surface run that stands for it (sites that the opened
    #: cell makes equal share one)
    surface: dict[str, dict[str, str]]
    boundary: float  # Å along the normal
    cut: float
    area: float  # Å²
    bulk_distance: float  # Å from the bulk site to the nearest boundary or surface
    axis: int
    kind: str
    solutes: tuple[str, ...]
    host: str
    gap: float
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        what = "interstitial" if self.kind == "interstitial" else f"{self.host}"
        lines = [
            f"Boundary at {self.boundary:.2f} Å along {AXES[self.axis]}, {self.area:.2f} Å²; "
            f"it opens at {self.cut:.2f} Å.",
            f"{len(self.sites)} distinct {what} sites near it: "
            + ", ".join(f"{s.label} ({s.distance:.2f} Å)" for s in self.sites),
        ]
        if self.pairs:
            lines.append(f"{len(self.pairs)} distinct neighbouring pairs")
        if self.bulk_distance:
            lines.append(f"The bulk site is {self.bulk_distance:.1f} Å from the nearest "
                         "boundary.")  # fmt: skip
        sizes = sorted({len(r.atoms) for r in self.runs})
        lines.append(f"{len(self.runs)} runs of {sizes[0]} to {sizes[-1]} atoms.")
        return "\n".join([*lines, *self.notes])

    def manifest(self) -> dict:
        return {
            "written_by": "LumaCryst R61", "kind": self.kind, "solutes": list(self.solutes),
            "host": self.host, "area_A2": self.area, "axis": AXES[self.axis],
            "boundary_A": self.boundary, "cut_A": self.cut, "gap_A": self.gap,
            "bulk_distance_A": self.bulk_distance,
            "sites": [{"label": s.label, "atom": s.atom, "distance_A": round(s.distance, 4),
                       "multiplicity": s.multiplicity,
                       "position_A": [round(float(x), 5) for x in s.position]}
                      for s in self.sites],
            "pairs": [{"label": label, "sites": [one, two], "distance_A": round(d, 4),
                       "multiplicity": m} for label, one, two, d, m in self.pairs],
            "surface": self.surface,
            "runs": [{"name": r.name, "role": r.role, "solute": r.solute, "site": r.site}
                     for r in self.runs],
            "notes": self.notes,
        }  # fmt: skip


# ------------------------------------------------------------------ finding the boundary
def _along(atoms, axis: int):
    """The cell with ``axis`` as its third vector, the same crystal unturned."""
    out = atoms.copy()
    order = [(axis + 1) % 3, (axis + 2) % 3, axis]
    out.set_cell(atoms.cell.array[order], scale_atoms=False)
    out.pbc = np.asarray(atoms.pbc)[order]
    return out


def _gaps(h: np.ndarray, height: float) -> list[tuple[float, float]]:
    """(start, width) of each vacuum gap along the normal, the periodic one included."""
    levels = np.sort(h)
    widths = np.diff(np.append(levels, levels[0] + height))
    return [(float(levels[k]), float(w)) for k, w in enumerate(widths) if w >= VACUUM]


def _apart(h, at: float, height: float) -> np.ndarray:
    """Distance along the normal, across the periodic boundary (signed)."""
    d = np.asarray(h, float) - at
    return d - height * np.round(d / height)


def disorder(atoms, neighbours: int = 14) -> np.ndarray:
    """How far each atom's surroundings are from the median atom's (Å)."""
    from lumacryst.core.neighbors import neighbor_list

    volume = atoms.get_volume() / max(len(atoms), 1)
    reach = 2.2 * volume ** (1 / 3)
    i, d = neighbor_list("id", atoms, reach)
    near = np.full((len(atoms), neighbours), reach)
    for k in range(len(atoms)):
        own = np.sort(d[i == k])[:neighbours]
        near[k, : len(own)] = own
    return np.abs(near - np.median(near, axis=0)).mean(axis=1)


def find_boundary(atoms, axis: int = 2) -> tuple[float, list[float]]:
    """Height of the grain boundary along the normal of ``axis``'s face, and of every one
    in the cell."""
    from lumacryst.builders.cleave import heights, normal

    turned = _along(atoms, axis)
    h = heights(turned)
    height = float(turned.cell.array[2] @ normal(turned.cell.array))
    score = disorder(turned)
    grid = np.arange(0.0, height, 0.1)
    distance = grid[:, None] - h[None, :]
    distance -= height * np.round(distance / height)
    weight = np.exp(-0.5 * distance**2)
    profile = (weight * score).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-3)
    for start, width in _gaps(h, height):  # a surface is disordered too
        middle = start + width / 2
        profile[np.abs(_apart(grid, middle, height)) < width / 2 + 4.0] = 0.0
    if profile.max() < 0.02:
        raise SegregationError("no grain boundary was found: every atom has the same "
                               "surroundings. Check which axis it is normal to")  # fmt: skip
    peaks = [k for k in range(len(grid))
             if profile[k] >= profile[k - 1] and profile[k] > profile[(k + 1) % len(grid)]
             and profile[k] >= 0.6 * profile.max()]  # fmt: skip
    found: list[float] = []
    for k in sorted(peaks, key=lambda k: -profile[k]):
        if all(abs(float(_apart(grid[k], f, height))) > 4.0 for f in found):
            found.append(float(grid[k]))
    middle = min(found, key=lambda f: abs(f - height / 2))
    return middle, sorted(found)


def weakest_plane(atoms, boundary: float, reach: float = 3.0) -> float:
    """The height near ``boundary`` where a cut severs the fewest bonds; the nearest of
    equals. ``atoms`` with the boundary normal to the third cell vector."""
    from lumacryst.builders.cleave import cleavage_planes, heights, normal
    from lumacryst.core.neighbors import neighbor_list

    planes = cleavage_planes(atoms)
    near = [p for p in planes if abs(p - boundary) <= reach]
    if not near:
        raise SegregationError("no plane between layers near the boundary to open it on")
    n = normal(atoms.cell.array)
    h = heights(atoms)
    dist = neighbor_list("d", atoms, 6.0)
    i, vector = neighbor_list("iD", atoms, 1.25 * float(np.median(np.sort(dist)[: 6 * len(atoms)])))
    step = vector @ n
    cuts = [(int(((h[i] < p) & (h[i] + step > p)).sum()), round(abs(p - boundary), 3), p)
            for p in near]  # fmt: skip
    return min(cuts)[2]


# --------------------------------------------------------------------------- symmetry
def permutations(atoms, symprec: float = 0.05) -> tuple[np.ndarray, list]:
    """What each symmetry operation of the cell does to the atoms: (operations × atoms),
    and the operations as (rotation, translation) in fractional coordinates."""
    import warnings

    import spglib

    cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        found = spglib.get_symmetry(cell, symprec=symprec)
    n = len(atoms)
    if found is None:
        return np.arange(n)[None], [(np.eye(3), np.zeros(3))]
    frac = atoms.get_scaled_positions()
    rows, kept = [], []
    for rotation, shift in zip(found["rotations"], found["translations"], strict=True):
        moved = frac @ rotation.T + shift
        delta = moved[:, None, :] - frac[None, :, :]
        delta -= np.round(delta)
        d = np.linalg.norm(delta @ atoms.cell.array, axis=2)
        to = d.argmin(axis=1)
        if len(set(to.tolist())) == n and d[np.arange(n), to].max() < 4 * symprec + 1e-6:
            rows.append(to)
            kept.append((rotation, shift))
    return np.array(rows), kept


def _orbits(rows: np.ndarray) -> np.ndarray:
    """The lowest-numbered equivalent of each atom."""
    return rows.min(axis=0) if len(rows) else np.array([], int)


# ------------------------------------------------------------------------- the scan
def plan(atoms, solutes, axis: int | None = None, boundary: float | None = None,
         width: float = 3.5, kind: str = "substitutional", host: str = "",
         pair_distance: float | None = None, gap: float = 12.0, cut: float | None = None,
         bulk=None, surface: bool = True, symprec: float = 0.05,
         nudge: float = 0.02) -> Scan:  # fmt: skip
    """Every structure of a segregation scan.

    ``solutes``: one element, or two for pairs on neighbouring sites (``pair_distance`` Å
    apart at most; default 1.2 × the shortest bond). ``axis``: the cell vector the boundary
    is normal to (0, 1, 2; default the longest). ``boundary``: its height along the normal
    in Å (default: found). ``width``: sites this near it (Å). ``host``: the element
    replaced (default the commonest). ``bulk``: a separate bulk crystal (ase.Atoms, large
    enough for one solute) as the reference in place of a site inside the grain.
    ``surface=False`` leaves the free-surface runs out. ``nudge``: see the module's text."""
    from ase.data import atomic_numbers

    from lumacryst.builders.cleave import cleave, heights, normal

    solutes = tuple(s.strip().capitalize() for s in ([solutes] if isinstance(solutes, str)
                                                     else solutes) if s.strip())  # fmt: skip
    if not 1 <= len(solutes) <= 2:
        raise SegregationError("give one solute, or two for a pair")
    for s in solutes:
        if atomic_numbers.get(s, 0) < 1:
            raise SegregationError(f"{s} is not an element")
    if kind not in ("substitutional", "interstitial"):
        raise SegregationError("the solute is substitutional or interstitial")
    if kind == "interstitial" and len(solutes) > 1:
        raise SegregationError("pairs are made of substitutional solutes only")
    if atoms.cell.rank < 3:
        raise SegregationError("open a grain-boundary cell first")
    if axis is None:
        axis = int(np.argmax(atoms.cell.lengths()))
    base = _along(atoms, axis)
    base.calc = None
    base.set_constraint()
    base.pbc = True
    base.wrap()
    h = heights(base)
    n = normal(base.cell.array)
    height = float(base.cell.array[2] @ n)
    area = float(np.linalg.norm(np.cross(base.cell.array[0], base.cell.array[1])))
    symbols = np.array(base.get_chemical_symbols())
    host = host.strip().capitalize() or max(sorted(set(symbols)), key=list(symbols).count)
    if host not in symbols:
        raise SegregationError(f"there is no {host} in this cell")
    notes: list[str] = []
    try:
        found, every = find_boundary(atoms, axis)
    except SegregationError:
        if boundary is None:
            raise
        found, every = float(boundary), [float(boundary)]
    if boundary is None:
        boundary = found
    elif all(abs(float(_apart(boundary, f, height))) > 1.0 for f in every):
        every = [*every, float(boundary)]
    # room for the cut: keep the boundary off the cell's edge
    if not 4.0 < boundary < height - 4.0:
        move = height / 2 - boundary
        base.positions += move * n
        base.wrap()
        h = heights(base)
        every = [float((f + move) % height) for f in every]
        boundary = height / 2
    if len(every) == 1 and not _gaps(h, height):
        notes.append("Only one boundary was found in a periodic cell, which must hold two: "
                     "check the structure")  # fmt: skip
    edges = [s + w / 2 for s, w in _gaps(h, height)]
    walls = [np.abs(_apart(h, f, height)) for f in every]
    walls += [np.maximum(np.abs(_apart(h, e, height)) - w / 2, 0)
              for e, (_s, w) in zip(edges, _gaps(h, height), strict=True)]  # fmt: skip
    inside = np.min(walls, axis=0)
    cut = weakest_plane(base, boundary) if cut is None else float(cut)
    opened, _report = cleave(base, cut, gap)
    rows, operations = permutations(base, symprec)
    rows_open, _ = permutations(opened, symprec)

    runs = [Run("clean_gb", base, "clean", site="gb")]
    if surface:
        runs.append(Run("clean_surface", opened, "clean", site="surface"))
    sites: list[Site] = []
    pairs: list[tuple[str, str, str, float, int]] = []
    stand_in: dict[str, dict[str, str]] = {}
    away = _apart(h, boundary, height)

    if kind == "substitutional":
        near = [k for k in np.argsort(np.abs(away), kind="stable")
                if abs(away[k]) <= width and symbols[k] == host]  # fmt: skip
        if not near:
            raise SegregationError(f"no {host} atom within {width:g} Å of the boundary")
        orbit = _orbits(rows)
        members: dict[int, list[int]] = {}
        for k in near:
            members.setdefault(int(orbit[k]), []).append(int(k))
        for group in members.values():
            k = group[0]
            sites.append(Site(f"{len(sites) + 1}", k, base.positions[k].copy(),
                              abs(float(away[k])), len(group)))  # fmt: skip
        reference = _bulk_atom(inside, symbols, host)
        bulk_distance = float(inside[reference])
        for solute in solutes:
            _bulk_run(runs, base, bulk, solute, host, reference)
            for site in sites:
                runs.append(Run(f"{solute}_gb_{site.label}", _swap(base, {site.atom: solute}),
                                "gb", solute, site.label))  # fmt: skip
            if surface:
                same = _orbits(rows_open)
                first: dict[int, str] = {}
                stand_in[solute] = {}
                for site in sites:
                    key = int(same[site.atom])
                    if key not in first:
                        first[key] = f"{solute}_surface_{site.label}"
                        runs.append(Run(first[key], _swap(opened, {site.atom: solute}), "surface",
                                        solute, site.label))  # fmt: skip
                    stand_in[solute][site.label] = first[key]
        if len(solutes) == 2:
            pairs = _pairs(base, opened, h, cut, near, host, solutes, rows, rows_open, sites,
                           pair_distance, orbit, runs, stand_in if surface else None,
                           notes)  # fmt: skip
    else:
        bulk_distance = _interstitials(base, opened, solutes[0], boundary, width, cut, gap, height,
                                       every, bulk, operations, sites, runs,
                                       stand_in if surface else None)  # fmt: skip
    if bulk is not None:
        bulk_distance = 0.0
        notes.append("The reference is the separate bulk crystal: use the same settings and a "
                     "k-point mesh as dense")  # fmt: skip
    elif bulk_distance < 5.0:
        notes.append(f"The bulk site is only {bulk_distance:.1f} Å from a boundary: a longer "
                     "cell, or a separate bulk crystal, makes a better reference")  # fmt: skip
    notes.append(f"One solute in the cell covers {1 / area:.3f} per Å² of the boundary "
                 f"({EV_PER_CELL / area:.2f} J/m² for each eV)")  # fmt: skip
    if nudge > 0:
        push = np.random.default_rng(0).normal(0.0, nudge, (len(base) + 1, 3))
        for run in runs:
            if run.name != "clean_bulk" and (bulk is None or run.role != "bulk"):
                run.atoms = run.atoms.copy()
                run.atoms.positions += push[: len(run.atoms)]
    return Scan(runs, sites, pairs, stand_in, float(boundary), float(cut), area, bulk_distance,
                axis, kind, solutes, host, float(gap), notes)  # fmt: skip


EV_PER_CELL = 16.021766208  # eV/Å² to J/m²


def _swap(atoms, changes: dict[int, str]):
    out = atoms.copy()
    symbols = out.get_chemical_symbols()
    for k, element in changes.items():
        symbols[k] = element
    out.set_chemical_symbols(symbols)
    if out.has("initial_magmoms"):  # the host's moment is not the solute's
        moments = out.get_initial_magnetic_moments()
        moments[list(changes)] = 0.0
        out.set_initial_magnetic_moments(moments)
    return out


def _bulk_atom(inside: np.ndarray, symbols: np.ndarray, host: str) -> int:
    hosts = np.flatnonzero(symbols == host)
    return int(hosts[np.argmax(np.round(inside[hosts], 3))])


def _bulk_run(runs, base, bulk, solute, host, reference) -> None:
    if bulk is None:
        runs.append(Run(f"{solute}_bulk", _swap(base, {reference: solute}), "bulk", solute, "bulk"))
        return
    crystal = bulk.copy()
    hosts = [k for k, s in enumerate(crystal.get_chemical_symbols()) if s == host]
    if not hosts:
        raise SegregationError(f"there is no {host} in the bulk crystal")
    if not any(r.name == "clean_bulk" for r in runs):
        runs.append(Run("clean_bulk", crystal, "clean", site="bulk"))
    runs.append(Run(f"{solute}_bulk", _swap(crystal, {hosts[0]: solute}), "bulk", solute, "bulk"))


def _pairs(base, opened, h, cut, near, host, solutes, rows, rows_open, sites, reach, orbit, runs,
           stand_in, notes):  # fmt: skip
    """Each distinct pair of neighbouring hosts, one of them near the boundary."""
    from lumacryst.core.neighbors import neighbor_list

    symbols = np.array(base.get_chemical_symbols())
    if reach is None:
        reach = 1.2 * float(neighbor_list("d", base, 6.0).min())
    i, j, d = neighbor_list("ijd", base, float(reach))
    known = {int(orbit[s.atom]): s.label for s in sites}
    window = set(near)
    one, two = solutes
    same = one == two
    seen: dict[tuple, int] = {}
    out: list[tuple] = []
    name = f"{one}+{two}"
    for a, b, length in sorted(zip(i.tolist(), j.tolist(), d.tolist(), strict=True),
                               key=lambda p: (round(p[2], 3), p[0], p[1])):  # fmt: skip
        if a not in window or symbols[b] != host or a == b:
            continue
        if b not in window:
            continue  # both are scanned sites, so that each one's own energy is known
        images = {(int(r[a]), int(r[b])) for r in rows}
        key = min(tuple(sorted(p)) for p in images) if same else min(images)
        if key in seen:
            seen[key] += 1
            continue
        seen[key] = 1
        out.append((key, a, b, length))
    pairs, broken = [], 0
    first: dict[tuple, str] = {}
    if stand_in is not None:
        stand_in[name] = {}
    for key, a, b, length in out:
        label = f"p{len(pairs) + 1}"
        count = max(1, seen[key] // (2 if same else 1))
        pairs.append((label, known[int(orbit[a])], known[int(orbit[b])], float(length), count))
        runs.append(Run(f"{one}_{two}_gb_{label}", _swap(base, {a: one, b: two}), "gb", name,
                        label))  # fmt: skip
        if stand_in is None:
            continue
        if (h[a] > cut) != (h[b] > cut):
            broken += 1  # the crack would take them apart
            continue
        images = {(int(r[a]), int(r[b])) for r in rows_open}
        open_key = min(tuple(sorted(p)) for p in images) if same else min(images)
        if open_key not in first:
            first[open_key] = f"{one}_{two}_surface_{label}"
            runs.append(Run(first[open_key], _swap(opened, {a: one, b: two}), "surface", name,
                            label))  # fmt: skip
        stand_in[name][label] = first[open_key]
    if broken:
        notes.append(f"{broken} pair(s) lie across the plane that opens and have no surface run")
    if not pairs:
        notes.append(f"No two {host} sites near the boundary are within {reach:.2f} Å: no pairs")
    return pairs


def _interstitials(base, opened, solute, boundary, width, cut, gap, height, every, bulk,
                   operations, sites, runs, stand_in) -> float:  # fmt: skip
    from lumacryst.builders.cleave import normal
    from lumacryst.builders.defects import DefectError, every_interstitial_site
    from lumacryst.core.data import Structure

    try:
        places = every_interstitial_site(Structure.from_ase(base), merge=0.8)
    except DefectError as error:
        raise SegregationError(str(error)) from error
    # the middle of a bond is a candidate of the search, never a place an atom stays
    places = [p for p in places if p.kind != "linear"]
    if not places:
        raise SegregationError("no interstitial site was found in this cell")
    n = normal(base.cell.array)
    cell = base.cell.array
    frac = np.array([p.frac for p in places]).reshape(-1, 3)
    level = (frac % 1.0)[:, 2] * height
    away = _apart(level, boundary, height)

    def together(k: int, among) -> list[int]:
        """The places the cell's symmetry makes equal to ``k``."""
        images = np.array([frac[k] @ r.T + t for r, t in operations])
        delta = images[:, None, :] - frac[None, among, :]
        delta -= np.round(delta)
        hit = (np.linalg.norm(delta @ cell, axis=2) < 0.4).any(axis=0)
        return [among[m] for m in np.flatnonzero(hit)]

    def put(atoms, position):
        from ase import Atoms

        out = atoms.copy()
        extra = Atoms(solute, positions=[position])
        if out.has("initial_magmoms"):
            extra.set_initial_magnetic_moments([0.0])
        out.extend(extra)
        return out

    left = [k for k in np.argsort(np.abs(away), kind="stable").tolist() if abs(away[k]) <= width]
    if not left:
        raise SegregationError(f"no interstitial site within {width:g} Å of the boundary")
    if stand_in is not None:
        stand_in[solute] = {}
    while left:
        k = left[0]
        group = together(k, left) or [k]
        left = [m for m in left if m not in group and m != k]
        label, position = f"{len(sites) + 1}", (frac[k] % 1.0) @ cell
        sites.append(Site(label, None, position, abs(float(away[k])), len(group),
                          places[k].label))  # fmt: skip
        runs.append(Run(f"{solute}_gb_{label}", put(base, position), "gb", solute, label))
        if stand_in is not None:
            there = position + (gap * n if level[k] > cut else 0.0)
            name = f"{solute}_surface_{label}"
            runs.append(Run(name, put(opened, there), "surface", solute, label))
            stand_in[solute][label] = name
    if bulk is not None:
        crystal = bulk.copy()
        runs.append(Run("clean_bulk", crystal, "clean", site="bulk"))
        from lumacryst.builders.defects import interstitial_sites

        for k, place in enumerate(interstitial_sites(Structure.from_ase(crystal)), 1):
            runs.append(Run(f"{solute}_bulk_{k}", put(crystal, place.position), "bulk", solute,
                            f"bulk {k}"))  # fmt: skip
        return 0.0
    # inside the grain: one of each kind of site, the farthest from every boundary; the
    # lowest of their energies is the reference
    inside = np.min([np.abs(_apart(level, f, height)) for f in every], axis=0)
    kinds: dict[tuple, int] = {}
    for k in np.argsort(-np.round(inside, 2), kind="stable").tolist():
        if inside[k] < 0.6 * inside.max():
            break
        kinds.setdefault((places[k].kind, places[k].coordination), k)
    for m, k in enumerate(kinds.values(), 1):
        runs.append(Run(f"{solute}_bulk_{m}", put(base, (frac[k] % 1.0) @ cell), "bulk", solute,
                        f"bulk {m}"))  # fmt: skip
    return float(min(inside[k] for k in kinds.values()))


# ------------------------------------------------------------------------------ files
def write(scan: Scan, folder, settings=None, library=None, job=None, parallel=None) -> list[Path]:
    """A DFT folder per run (atoms relaxed at a fixed cell), ``segregation.json`` with what
    each one is, and ``structures.extxyz`` with all of them to look through."""
    from ase.io import write as write_file

    from lumacryst.io.run_folders import write_runs

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # first, so that a stopped write can still be read back as far as it got
    (folder / MANIFEST).write_text(json.dumps(scan.manifest(), indent=1), encoding="utf-8")
    written = write_runs([(r.name, r.atoms) for r in scan.runs], folder, settings, library, job,
                         parallel)  # fmt: skip
    frames = []
    for run in scan.runs:
        frame = run.atoms.copy()
        frame.info = {"run": run.name}
        for key in list(frame.arrays):
            if key not in ("numbers", "positions"):
                del frame.arrays[key]
        frames.append(frame)
    write_file(folder / "structures.extxyz", frames, format="extxyz")
    return written
