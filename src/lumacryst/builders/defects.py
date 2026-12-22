"""Point defects (B11): inequivalent sites, interstitial voids and supercell size.

The defects themselves are made by the ``PointDefect`` pipeline step; this
module finds *where* they can go:

* **Vacancies and substitutions** need one atom per symmetry orbit (the
  Wyckoff positions of the host, from spglib through ``analysis.symmetry``).
* **Interstitials** are searched in the empty space of the host: the vertices of
  its Voronoi tessellation (the points farthest from the atoms around them) and
  the midpoints of pairs of atoms that share a Voronoi face (which adds, for
  example, the octahedral sites of bcc metals). Candidates closer to an atom
  than a fraction of the host's shortest bond are dropped, near-duplicates are
  merged and the rest grouped by the host's symmetry, so each kind of site is
  offered once with its multiplicity, distance to the nearest atom and
  coordination (tetrahedral, octahedral ...).
* **Supercells** are chosen so that a defect is at least a given distance from
  its own periodic images (the perpendicular widths of the cell).

Written from the textbook geometry (and checked on fcc, bcc, diamond and rutile
in ``validation/editing.py``), not from any other program's code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Structure

COORDINATION_NAMES = {2: "linear", 3: "trigonal", 4: "tetrahedral", 6: "octahedral",
                      8: "cubic", 12: "cuboctahedral"}  # fmt: skip
PLANAR_NAMES = {3: "trigonal planar", 4: "square planar", 6: "hexagonal ring"}
MAX_ATOMS = 400  # the Voronoi search tiles the cell 27 times


class DefectError(ValueError):
    pass


@dataclass(frozen=True)
class SiteOrbit:
    """Symmetry-equivalent atoms of the host: a vacancy or substitution on any of
    them gives the same defect."""

    element: str
    wyckoff: str  # e.g. "4a"; "" when the structure has no symmetry analysis
    atoms: tuple[int, ...]

    @property
    def representative(self) -> int:
        return self.atoms[0]

    @property
    def label(self) -> str:
        w = f" ({self.wyckoff})" if self.wyckoff else ""
        return f"{self.element}{w}"


def site_orbits(s: Structure, symprec: float = 1e-3) -> list[SiteOrbit]:
    """One entry per symmetry orbit of atoms (per element if there is no cell)."""
    from lumacryst.analysis.symmetry import analyze

    if len(s) == 0:
        raise DefectError("there are no atoms")
    try:
        info = analyze(s, symprec) if s.has_cell else None
    except ValueError:
        info = None
    if info is not None and info.sites and info.periodic:
        return [SiteOrbit(w.element, w.label, tuple(w.atoms)) for w in info.sites]
    out: dict[str, list[int]] = {}
    for i, el in enumerate(s.symbols):
        out.setdefault(el, []).append(i)
    return [SiteOrbit(el, "", tuple(ix)) for el, ix in out.items()]


@dataclass(frozen=True)
class InterstitialSite:
    position: tuple[float, float, float]  # Cartesian, Å (a representative inside the cell)
    frac: tuple[float, float, float]
    multiplicity: int  # equivalent sites in this cell
    distance: float  # to the nearest atom, Å
    coordination: int  # atoms within 10 % of that distance
    neighbours: tuple[str, ...]  # their elements, sorted
    kind: str = ""  # tetrahedral, octahedral, hexagonal ring ...

    @property
    def label(self) -> str:
        env = "".join(f"{el}{self.neighbours.count(el)}" for el in sorted(set(self.neighbours)))
        return f"{self.kind} ({env}), {self.distance:.2f} Å"


def _shortest_distance(atoms) -> float:
    from lumacryst.core.neighbors import neighbor_list

    cut = 1.0
    while cut < 8.0:
        d = neighbor_list("d", atoms, cut, self_interaction=False)
        if len(d):
            return float(d.min())
        cut *= 1.6
    return float(min(atoms.cell.lengths()))


def interstitial_sites(s: Structure, min_fraction: float = 0.55, merge: float = 0.4,
                       symprec: float = 1e-3) -> list[InterstitialSite]:  # fmt: skip
    """Symmetry-distinct interstitial sites, the roomiest first.

    ``min_fraction`` × the shortest bond of the host is the closest an interstitial
    may come to an atom; candidates within ``merge`` Å of a roomier one are merged.
    """
    from scipy.spatial import KDTree, Voronoi

    if not s.has_cell or not all(s.pbc):
        raise DefectError("interstitials need a periodic crystal (3D cell)")
    if len(s) > MAX_ATOMS:
        raise DefectError(f"search the unit cell instead ({len(s)} atoms; at most {MAX_ATOMS})")
    atoms = s.to_ase()
    cell = np.array(atoms.cell[:])
    inv = np.linalg.inv(cell)
    frac0 = atoms.get_scaled_positions(wrap=True)
    shifts = np.array([(i, j, k) for i in (0, -1, 1) for j in (0, -1, 1) for k in (0, -1, 1)])
    tiled = (frac0[None, :, :] + shifts[:, None, :]).reshape(-1, 3) @ cell
    n = len(atoms)
    vor = Voronoi(tiled)
    rp = vor.ridge_points
    own = (rp < n).any(axis=1)
    mids = 0.5 * (tiled[rp[own, 0]] + tiled[rp[own, 1]])
    cand = np.vstack([vor.vertices, mids])
    f = cand @ inv
    keep = np.all((f > -0.02) & (f < 1.02), axis=1)
    f = np.mod(f[keep], 1.0)
    cart = f @ cell

    tree = KDTree(tiled)
    dist, _ = tree.query(cart)
    floor = min_fraction * _shortest_distance(atoms)
    good = dist >= floor
    f, cart, dist = f[good], cart[good], dist[good]
    if len(f) == 0:
        return []

    # merge near-duplicates (periodically), keeping the roomiest
    order = np.argsort(-dist, kind="stable")
    accepted: list[int] = []
    for i in order:
        if accepted:
            df = f[accepted] - f[i]
            df -= np.round(df)
            if np.min(np.linalg.norm(df @ cell, axis=1)) < merge:
                continue
        accepted.append(int(i))
    f, cart, dist = f[accepted], cart[accepted], dist[accepted]

    # group by the host's symmetry
    from lumacryst.analysis.symmetry import dataset

    ds = dataset(s, symprec)
    rots = np.array(ds.rotations) if ds is not None else np.eye(3, dtype=int)[None]
    trans = np.array(ds.translations) if ds is not None else np.zeros((1, 3))
    tol = max(0.1, merge / 2)
    group = -np.ones(len(f), dtype=int)
    sites: list[InterstitialSite] = []
    symbols = atoms.get_chemical_symbols()
    for i in range(len(f)):  # already sorted roomiest first
        if group[i] >= 0:
            continue
        images = _unique(np.mod(f[i] @ rots.transpose(0, 2, 1) + trans, 1.0), cell)
        df = f[None, :, :] - images[:, None, :]
        df -= np.round(df)
        group[(np.linalg.norm(df @ cell, axis=2) < tol).any(axis=0)] = len(sites)
        group[i] = len(sites)
        near = tree.query_ball_point(cart[i], dist[i] * 1.1 + 0.05)
        if len(near) < 2:  # a midpoint that is not on its Voronoi face: not a void centre
            continue
        outer = tree.query_ball_point(cart[i], dist[i] * 1.45)
        kind = _kind(tiled[near] - cart[i], len(outer))
        elements = tuple(sorted(symbols[k % n] for k in near))
        sites.append(InterstitialSite(
            tuple(float(x) for x in cart[i]), tuple(float(x) for x in f[i]), len(images),
            float(dist[i]), len(near), elements, kind))  # fmt: skip
    return sites


#: Largest structure whose individual interstitial sites are listed (B11).
MAX_ATOMS_EVERY_SITE = 20000
#: How far beyond the cell atoms are copied for the search (Å). A void is found
#: correctly as long as its nearest atoms are within this of it.
PADDING = 8.0


def _padded(frac: np.ndarray, cell: np.ndarray, pbc, margin: float):
    """Atoms of the cell (first, in order) followed by the periodic images that lie
    within ``margin`` Å of it. Returns Cartesian positions and each one's atom index."""
    reach = margin / widths(cell)
    spans = [range(-int(np.ceil(r)), int(np.ceil(r)) + 1) if on else (0,)
             for r, on in zip(reach, pbc, strict=True)]  # fmt: skip
    points, owners = [frac @ cell], [np.arange(len(frac))]
    for i in spans[0]:
        for j in spans[1]:
            for k in spans[2]:
                if (i, j, k) == (0, 0, 0):
                    continue
                f = frac + np.array((i, j, k), float)
                near = np.all((f > -reach) & (f < 1 + reach), axis=1)
                if near.any():
                    points.append(f[near] @ cell)
                    owners.append(np.flatnonzero(near))
    return np.concatenate(points), np.concatenate(owners)


def every_interstitial_site(s: Structure, min_fraction: float = 0.55,
                            merge: float = 0.4) -> list[InterstitialSite]:  # fmt: skip
    """Every interstitial site in the cell, one entry each, in a stable order
    (by kind, then along c, b, a).

    :func:`interstitial_sites` answers "which *kinds* of site does this crystal
    have" and needs the symmetry for it, which limits it to small cells. This
    answers "where can I put an atom in the structure in front of me", which is
    what placing by hand needs, and it uses nothing but each site's surroundings:
    it works on a supercell that already holds a defect, and its cost grows with
    the number of atoms rather than with its square. The candidates are the same
    (Voronoi vertices, and midpoints of atom pairs that share a Voronoi face),
    with the same rules for how close a site may be to an atom.
    """
    from scipy.spatial import KDTree, Voronoi

    if not s.has_cell or not all(s.pbc):
        raise DefectError("interstitials need a periodic crystal (3D cell)")
    if len(s) < 1:
        raise DefectError("there are no atoms to put an interstitial between")
    if len(s) > MAX_ATOMS_EVERY_SITE:
        raise DefectError(f"too many atoms to list every site ({len(s)}; at most "
                          f"{MAX_ATOMS_EVERY_SITE}). Give coordinates instead.")  # fmt: skip
    atoms = s.to_ase()
    cell = np.array(atoms.cell[:])
    inv = np.linalg.inv(cell)
    frac0 = atoms.get_scaled_positions(wrap=True)
    n = len(atoms)
    points, owners = _padded(frac0, cell, (True, True, True), PADDING)
    if len(points) < 5:
        return []
    vor = Voronoi(points)
    rp = vor.ridge_points
    own = (rp < n).any(axis=1)
    mids = 0.5 * (points[rp[own, 0]] + points[rp[own, 1]])
    cand = np.vstack([vor.vertices, mids])
    f = cand @ inv
    keep = np.all((f > -1e-6) & (f < 1 - 1e-6), axis=1)
    f = f[keep]
    cart = f @ cell
    tree = KDTree(points)
    dist, _ = tree.query(cart)
    good = dist >= min_fraction * _shortest_distance(atoms)
    f, cart, dist = f[good], cart[good], dist[good]
    if len(f) == 0:
        return []

    # Merge near-duplicates, the roomiest winning, across the periodic boundary too.
    all_points, all_owner = _padded(f, cell, (True, True, True), merge * 1.01)
    close = KDTree(all_points).query_ball_point(cart, merge)
    alive = np.ones(len(f), bool)
    accepted = []
    for i in np.argsort(-dist, kind="stable"):
        if not alive[i]:
            continue
        accepted.append(int(i))
        alive[all_owner[close[i]]] = False
    symbols = atoms.get_chemical_symbols()
    sites: list[InterstitialSite] = []
    for i in accepted:
        near = tree.query_ball_point(cart[i], dist[i] * 1.1 + 0.05)
        if len(near) < 2:  # a midpoint that is not on its Voronoi face: not a void centre
            continue
        outer = tree.query_ball_point(cart[i], dist[i] * 1.45)
        kind = _kind(points[near] - cart[i], len(outer))
        elements = tuple(sorted(symbols[owners[k]] for k in near))
        sites.append(InterstitialSite(
            tuple(float(x) for x in cart[i]), tuple(float(x) for x in f[i]), 1,
            float(dist[i]), len(near), elements, kind))  # fmt: skip
    sites.sort(key=lambda t: (t.kind, t.neighbours, *(round(x, 4) for x in t.frac[::-1])))
    return sites


def _unique(frac: np.ndarray, cell: np.ndarray, tol: float = 0.05) -> np.ndarray:
    out: list[np.ndarray] = []
    for p in frac:
        if all(np.linalg.norm(((p - q) - np.round(p - q)) @ cell) > tol for q in out):
            out.append(p)
    return np.array(out)


def _kind(vectors: np.ndarray, n_outer: int) -> str:
    """Name of a void from the vectors to its nearest atoms."""
    n = len(vectors)
    if n >= 3:
        sv = np.linalg.svd(vectors, compute_uv=False)  # about the site itself
        if sv[-1] < 0.35 * sv[0] and n in PLANAR_NAMES:
            return PLANAR_NAMES[n]
    if n < 6 and n_outer == 6:  # e.g. bcc: 2 atoms close, 4 a little farther
        return "octahedral (distorted)"
    return COORDINATION_NAMES.get(n, f"{n}-fold")


def equivalent_positions(s: Structure, site: InterstitialSite, symprec: float = 1e-3):
    """Cartesian positions of every site equivalent to ``site`` in the cell."""
    from lumacryst.analysis.symmetry import dataset

    ds = dataset(s, symprec)
    cell = np.array(s.cell)
    if ds is None:
        return np.array([site.position])
    images = np.mod(np.array(site.frac) @ np.array(ds.rotations).transpose(0, 2, 1)
                    + np.array(ds.translations), 1.0)  # fmt: skip
    return _unique(images, cell) @ cell


def widths(cell) -> np.ndarray:
    """Perpendicular widths of a cell (distances between opposite faces)."""
    cell = np.asarray(cell, dtype=float)
    vol = abs(np.linalg.det(cell))
    return np.array([vol / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3]))
                     for i in range(3)])  # fmt: skip


def supercell_for(s: Structure, min_size: float = 10.0) -> tuple[int, int, int]:
    """Smallest diagonal repeats whose cell is at least ``min_size`` Å across in every
    periodic direction, so a defect is that far from its images. Non-periodic
    directions (vacuum) are not repeated."""
    if not s.has_cell:
        raise DefectError("this structure has no cell")
    w = widths(s.cell)
    return tuple(int(max(1, np.ceil(min_size / w[i] - 1e-9))) if s.pbc[i] else 1
                 for i in range(3))  # type: ignore[return-value]  # fmt: skip
