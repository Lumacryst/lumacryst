"""Adsorption sites (D04, D06) and adsorbate placement (D07).

Two engines:

``"lumacryst"`` (default)
    Works on any slab, without knowing the facet and without asap3. Exposed
    substrate atoms are triangulated in the surface plane (with periodic
    images); edges and triangles of near-neighbour length give bridge and
    3-fold sites, pairs of triangles forming squares give 4-fold sites, and a
    3-fold hollow is *hcp* when a substrate atom lies directly beneath it,
    otherwise *fcc*. Step and terrace sites are told apart by coordination.

``"acat"``
    ACAT's ``SlabAdsorptionSites`` for a named facet (fcc111, fcc211, ...). Not
    used by the application; kept as the reference that
    ``validation/adsorption_sites.py`` compares against (ACAT is optional).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Structure

SITE_KINDS = ("ontop", "bridge", "fcc", "hcp", "3fold", "4fold", "octahedral", "tetrahedral")
#: Kinds of site below the surface, between its first and second layers (R46).
SUBSURFACE_KINDS = ("octahedral", "tetrahedral")
FACES = ("top", "bottom")
#: How a subsurface site names the surface site above it.
UNDER = {
    "ontop": "a top atom",
    "bridge": "a bridge site",
    "fcc": "an fcc hollow",
    "hcp": "an hcp hollow",
    "3fold": "a 3-fold hollow",
    "4fold": "a 4-fold hollow",
}
DEPTHS = ("surface", "subsurface")
SITE_LABELS = {
    "ontop": "On-top",
    "bridge": "Bridge",
    "fcc": "fcc hollow",
    "hcp": "hcp hollow",
    "3fold": "3-fold hollow",
    "4fold": "4-fold hollow",
    "octahedral": "Octahedral, subsurface",
    "tetrahedral": "Tetrahedral, subsurface",
}
SITE_COLORS = {  # sRGB, distinguishable for common colour-vision deficiencies
    "ontop": (0.12, 0.47, 0.71),
    "bridge": (0.17, 0.63, 0.17),
    "fcc": (1.00, 0.50, 0.05),
    "hcp": (0.58, 0.40, 0.74),
    "3fold": (0.50, 0.50, 0.50),
    "4fold": (0.09, 0.75, 0.81),
    "octahedral": (0.84, 0.15, 0.16),
    "tetrahedral": (0.74, 0.74, 0.13),
}
#: Default adsorbate height above each site (Å), as used by ACAT.
DEFAULT_HEIGHTS = {
    "ontop": 1.8,
    "bridge": 1.5,
    "fcc": 1.3,
    "hcp": 1.3,
    "3fold": 1.3,
    "4fold": 1.3,
    "octahedral": 0.0,
    "tetrahedral": 0.0,
}  # a subsurface atom sits in its void

ACAT_SURFACES = (
    "fcc100", "fcc110", "fcc111", "fcc211", "fcc221", "fcc311", "fcc322", "fcc331", "fcc332",
    "bcc100", "bcc110", "bcc111", "bcc210", "bcc211", "bcc310",
    "hcp0001", "hcp10m10t", "hcp10m10h", "hcp10m11", "hcp10m12",
)  # fmt: skip

_METALLOID_AND_NONMETAL = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54}


class SiteError(ValueError):
    """Sites cannot be determined for this structure."""


@dataclass(frozen=True)
class Site:
    kind: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    atoms: tuple[int, ...]  # substrate atoms forming the site
    morphology: str = "terrace"

    @property
    def label(self) -> str:
        m = "" if self.morphology == "terrace" else f" ({self.morphology})"
        return SITE_LABELS.get(self.kind, self.kind) + m


# ------------------------------------------------------------------------- substrate
def substrate_mask(structure: Structure, normal: np.ndarray | None = None,
                   substrate=None) -> np.ndarray:  # fmt: skip
    """True for substrate atoms. On slabs, non-metal atoms more than 0.5 Å above the
    highest metal atom are adsorbates; on particles, all non-metal atoms are; structures
    without metals are all substrate.

    ``substrate`` names the elements the surface is made of, for a surface the metal
    rule gets wrong (D13). On an oxide the rule counts the topmost oxygens as
    adsorbates, because they are non-metal atoms above the highest metal -- on TiO2
    they are the surface. Giving ``["Ti", "O"]`` says so, and anything else on the
    slab is then the adsorbate.
    """
    numbers = np.asarray(structure.numbers)
    if substrate:
        from ase.data import atomic_numbers

        names = [substrate] if isinstance(substrate, str) else list(substrate)
        wanted = set()
        for name in names:
            if name not in atomic_numbers:
                raise SiteError(f"{name!r} is not an element")
            wanted.add(atomic_numbers[name])
        mask = np.isin(numbers, sorted(wanted))
        if not mask.any():
            raise SiteError(
                "none of the elements given are in this structure: "
                f"it holds {', '.join(sorted(set(structure.symbols)))}"
            )
        return mask
    metal = ~np.isin(numbers, list(_METALLOID_AND_NONMETAL))
    if not metal.any():
        return np.ones(len(numbers), bool)
    if normal is None and is_particle(structure):
        return metal  # a particle: everything that is not metal is adsorbate
    n = normal if normal is not None else surface_normal(structure)
    h = structure.positions @ n
    return metal | (h <= h[metal].max() + 0.5)


def surface_normal(structure: Structure) -> np.ndarray:
    """Unit normal of the a×b plane, pointing towards the c direction."""
    if not structure.has_cell:
        raise SiteError("adsorption sites need a periodic slab with a unit cell")
    a, b, c = structure.cell
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    return n if n @ c > 0 else -n


# ------------------------------------------------------------------------- generic engine
def find_sites(
    structure: Structure,
    engine: str = "lumacryst",
    surface: str | None = None,
    bond_factor: float = 1.3,
    substrate=None,
    face: str = "top",
    depth: str = "surface",
) -> list[Site]:
    """Adsorption sites of a slab: on its top or bottom ``face``, and at the surface
    or, with ``depth`` "subsurface", in the voids between its first and second layers
    (R46).

    ``substrate`` names the elements the surface itself is made of, for surfaces the
    metal rule does not fit -- oxides and mixed oxides (D13). See
    :func:`substrate_mask`.
    """
    if face not in FACES:
        raise SiteError(f"a face is top or bottom, not {face!r}")
    if depth not in DEPTHS:
        raise SiteError(f"sites are at the surface or subsurface, not {depth!r}")
    if face == "bottom" or depth == "subsurface":
        if engine != "lumacryst":
            raise SiteError("the bottom face and subsurface sites are found by LumaCryst's "
                            "own engine")  # fmt: skip
        if is_particle(structure):
            raise SiteError("a particle has no top or bottom face, and no layers to find "
                            "subsurface sites between")  # fmt: skip
        turned = _turned_over(structure) if face == "bottom" else None
        source = turned[0] if turned is not None else structure
        found = (_find_subsurface_sites(source, bond_factor, substrate)
                 if depth == "subsurface"
                 else _find_sites_generic(source, bond_factor, substrate=substrate))  # fmt: skip
        if turned is None:
            return found
        return [_turn_site(site, *turned[1:]) for site in found]
    if engine == "acat":
        if not surface:
            raise SiteError("the ACAT engine needs the facet, e.g. 'fcc111'")
        if substrate:
            raise SiteError("a custom surface is ours to find; it has no ACAT facet")
        return _find_sites_acat(structure, surface)
    if engine != "lumacryst":
        raise ValueError(f"unknown engine {engine!r}")
    if is_particle(structure):
        return find_cluster_sites(structure, bond_factor, substrate=substrate)
    return _find_sites_generic(structure, bond_factor, substrate=substrate)


def is_particle(structure: Structure) -> bool:
    """A nanoparticle or cluster: no periodic direction, or vacuum on every side."""
    from lumacryst.analysis.dimensionality import classify

    return classify(structure)[0] in ("cluster", "molecule")


# ------------------------------------------------------------------------- particles (D05)
def find_cluster_sites(structure: Structure, bond_factor: float = 1.3,
                       substrate=None) -> list[Site]:  # fmt: skip
    """Sites on a nanoparticle (D05). Surface atoms are those within 0.6 Å of a plane of
    the convex hull; they are triangulated through their directions from the centre
    (so the particle must be star-shaped, as faceted particles are). Edges and triangles
    of near-neighbour length give bridge and 3-fold sites (hcp when an atom of the next
    layer lies below, else fcc), pairs of triangles making a square give 4-fold sites.
    Morphology: an atom on three or more facet planes is a vertex, on two an edge, on
    one a facet atom; a site takes the most exposed of its atoms (vertex > edge > facet).
    Normals point outwards (the mean of the surrounding triangles)."""
    from scipy.spatial import ConvexHull, QhullError

    from lumacryst.analysis.thermo import whole_molecule

    atoms = whole_molecule(structure.to_ase())
    #: A custom surface (D13) says which elements the particle itself is made of, so
    #: the hull is of those atoms and the indices still refer to the whole structure.
    keep = np.flatnonzero(substrate_mask(structure, None, substrate)) if substrate else None
    if keep is not None:
        atoms = atoms[keep]
    p = atoms.positions
    n = len(p)
    if n < 4:
        raise SiteError("too few atoms for a particle")
    centre = p.mean(axis=0)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    d0 = float(d.min())
    cut = bond_factor * d0
    try:
        hull = ConvexHull(p)
    except QhullError as e:
        raise SiteError("the particle is flat: no 3D surface") from e
    planes = _merge_planes(hull.equations)
    depth = -(p @ planes[:, :3].T + planes[:, 3])  # distance inside each facet plane
    on_plane = depth < 0.6
    surface = np.flatnonzero(on_plane.any(axis=1))
    n_planes = on_plane.sum(axis=1)
    morph_rank = np.where(n_planes >= 3, 0, np.where(n_planes == 2, 1, 2))
    names = ("vertex", "edge", "facet")

    directions = p[surface] - centre
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    try:
        tri = ConvexHull(directions).simplices
    except QhullError as e:
        raise SiteError("could not triangulate the particle surface") from e
    tri = surface[tri]  # atom indices

    def outward(a, b, c):
        v = np.cross(p[b] - p[a], p[c] - p[a])
        v /= np.linalg.norm(v)
        return v if v @ (p[[a, b, c]].mean(axis=0) - centre) > 0 else -v

    atom_normals = np.zeros((n, 3))
    tri_normals = []
    for a, b, c in tri:
        v = outward(a, b, c)
        tri_normals.append(v)
        atom_normals[[a, b, c]] += v
    norm = np.linalg.norm(atom_normals, axis=1)
    atom_normals[norm > 0] /= norm[norm > 0, None]

    def morph(ids) -> str:
        return names[min(int(morph_rank[i]) for i in ids)]

    def unit(v):
        return tuple(float(x) for x in v / np.linalg.norm(v))

    sites = [Site("ontop", tuple(p[i]), unit(atom_normals[i]), (int(i),), morph([i]))
             for i in surface]  # fmt: skip
    edges_seen: set[tuple[int, int]] = set()
    long_edges: dict[tuple[int, int], list] = {}
    for (a, b, c), tn in zip(tri, tri_normals, strict=True):
        edges = [(a, b), (b, c), (c, a)]
        lens = [float(np.linalg.norm(p[u] - p[v])) for u, v in edges]
        short = [cut > L for L in lens]
        for (u, v), ok in zip(edges, short, strict=True):
            key = (min(u, v), max(u, v))
            if ok and key not in edges_seen:
                edges_seen.add(key)
                normal = atom_normals[u] + atom_normals[v]
                sites.append(Site("bridge", tuple((p[u] + p[v]) / 2), unit(normal),
                                  (int(key[0]), int(key[1])), morph(key)))  # fmt: skip
        if all(short):
            ids = (int(a), int(b), int(c))
            centre3 = p[list(ids)].mean(axis=0)
            if max(lens) - min(lens) > 0.1 * d0:
                kind = "3fold"
            else:
                rel = p - centre3
                h = rel @ tn
                below = (h < -0.3) & (h > -3.0)
                below[list(ids)] = False
                lateral = np.linalg.norm(rel[below] - np.outer(h[below], tn), axis=1)
                kind = "hcp" if len(lateral) and lateral.min() < 0.35 * d0 else "fcc"
            sites.append(Site(kind, tuple(centre3), unit(tn), ids, morph(ids)))
        elif sum(short) == 2:
            k = short.index(False)
            side = np.mean([L for L, ok in zip(lens, short, strict=True) if ok])
            if abs(lens[k] / (np.sqrt(2) * side) - 1) < 0.1:
                u, v = edges[k]
                long_edges.setdefault((min(u, v), max(u, v)), []).append(((a, b, c), tn))
    for (u, v), tris in long_edges.items():
        corners = sorted({int(x) for t, _ in tris for x in t})
        if len(tris) != 2 or len(corners) != 4:
            continue
        normal = tris[0][1] + tris[1][1]
        sites.append(Site("4fold", tuple((p[u] + p[v]) / 2), unit(normal), tuple(corners),
                          morph(corners)))  # fmt: skip
    order = {k: i for i, k in enumerate(SITE_KINDS)}
    sites.sort(key=lambda s: (order.get(s.kind, 99), names.index(s.morphology)))
    # positions back in the structure's frame (whole_molecule may have shifted images)
    shift = (structure.positions[keep] if keep is not None else structure.positions) - p
    if np.abs(shift).max() > 1e-9:
        sites = [_shift_site(s, shift) for s in sites]
    if keep is not None:
        # the hull was of the substrate alone, so the atom numbers in each site are
        # into that subset; put them back into the whole structure
        sites = [
            Site(
                t.kind,
                t.position,
                t.normal,
                tuple(int(keep[i]) for i in t.atoms),
                t.morphology,
            )
            for t in sites
        ]
    return sites


def _shift_site(site: Site, shift: np.ndarray) -> Site:
    """Move a site with its first atom from the unwrapped particle to the structure."""
    delta = shift[site.atoms[0]]
    return Site(site.kind, tuple(np.asarray(site.position) + delta), site.normal, site.atoms,
                site.morphology)  # fmt: skip


def _merge_planes(equations: np.ndarray, tol: float = 0.05) -> np.ndarray:
    """Distinct facet planes from the hull's triangles (unit normal, offset)."""
    planes: list[np.ndarray] = []
    for e in equations:
        if not any(np.abs(e[:3] - q[:3]).max() < tol and abs(e[3] - q[3]) < 0.3
                   for q in planes):  # fmt: skip
            planes.append(e)
    return np.array(planes)


def _turned_over(structure: Structure):
    """The slab turned upside down (half a turn about an in-plane axis, through the
    middle of the slab), so that its bottom face is on top; with the rotation and the
    point it turned about, to turn the sites found back."""
    n = surface_normal(structure)
    a = np.asarray(structure.cell[0], float)
    e1 = a - (a @ n) * n
    e1 /= np.linalg.norm(e1)
    rotation = 2 * np.outer(e1, e1) - np.eye(3)  # half a turn about e1
    centre = structure.positions.mean(axis=0)
    positions = (structure.positions - centre) @ rotation.T + centre
    # turn a and b with the atoms, and keep c as it was so that its direction still
    # picks the normal that now points at the old bottom face
    cell = np.asarray(structure.cell, float).copy()
    cell[0], cell[1] = cell[0] @ rotation.T, cell[1] @ rotation.T
    if np.cross(cell[0], cell[1]) @ cell[2] < 0:
        cell[1] = -cell[1]
    atoms = structure.to_ase()
    atoms.set_cell(cell, scale_atoms=False)
    atoms.set_positions(positions)
    return Structure.from_ase(atoms), rotation, centre


def _turn_site(site: Site, rotation: np.ndarray, centre: np.ndarray) -> Site:
    position = (np.asarray(site.position) - centre) @ rotation.T + centre
    normal = np.asarray(site.normal) @ rotation.T
    return Site(site.kind, tuple(float(x) for x in position), tuple(float(x) for x in normal),
                site.atoms, site.morphology)  # fmt: skip


def _find_subsurface_sites(structure: Structure, bond_factor: float = 1.3,
                           substrate=None) -> list[Site]:  # fmt: skip
    """The voids below the top surface: between its first and second layers, and in
    the plane of the second layer itself where that plane has voids, as on the open
    faces (the octahedral void under each top atom of fcc(100); on fcc(110) every void
    lies in an atomic plane) (R46).

    The substrate atoms of the top three layers, with their images in the plane, are
    joined by a Delaunay triangulation. The centres of its empty spheres (tetrahedral
    voids, and fcc's octahedral ones) and the midpoints of second neighbours (bcc's
    octahedral voids, two atoms near and four farther) in that depth are the
    candidates; each is named as the interstitial finder (B11) names a void, and kept
    when it is octahedral or tetrahedral.
    Each is named by the surface site it lies under (on fcc(111): octahedral under the
    fcc hollow, tetrahedral under the hcp hollow and under each top atom)."""
    from scipy.spatial import Delaunay

    n = surface_normal(structure)
    mask = substrate_mask(structure, n, substrate)
    numbers = np.asarray(structure.numbers)
    metal = ~np.isin(numbers, list(_METALLOID_AND_NONMETAL))
    if substrate is None and metal.any():
        mask &= metal  # an atom already in a void is not part of the host
    sub = np.flatnonzero(mask)
    if len(sub) < 4:
        raise SiteError("too few substrate atoms to find subsurface sites")
    pos = structure.positions[sub]
    h = pos @ n
    levels = np.sort(h)[::-1]
    tops = [levels[0]]
    for value in levels[1:]:
        if tops[-1] - value > 0.4:
            tops.append(value)
        if len(tops) == 3:
            break
    if len(tops) < 3:
        raise SiteError("subsurface sites need a slab of at least three layers")
    deep = h > tops[2] - 0.2
    cell = structure.cell
    span = (-2, -1, 0, 1, 2)
    shifts = np.array([i * cell[0] + j * cell[1] for i in span for j in span])
    ext = (pos[deep][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    ext_id = np.tile(sub[deep], len(shifts))
    d0 = _nearest_neighbour_distance(ext, int(deep.sum()), [s for s in shifts])
    try:
        tri = Delaunay(ext)
    except Exception as error:  # a flat or degenerate set of points
        raise SiteError(f"could not triangulate the top layers: {error}") from error
    corners = ext[tri.simplices]  # (T, 4, 3)
    a0 = corners[:, 0]
    rows = corners[:, 1:] - a0[:, None, :]
    rhs = 0.5 * np.einsum("tij,tij->ti", rows, rows)
    good = np.abs(np.linalg.det(rows)) > 1e-6
    centres = a0[good] + np.linalg.solve(rows[good], rhs[good][:, :, None])[:, :, 0]
    # the centres of empty spheres (tetrahedral and fcc octahedral voids), and the
    # midpoints of second neighbours (bcc's octahedral voids, where two atoms are
    # nearer than the other four and the void is no sphere's centre)
    from scipy.spatial import cKDTree

    tree = cKDTree(ext)
    pairs = np.array(sorted(tree.query_pairs(1.25 * d0)))
    if len(pairs):
        lengths = np.linalg.norm(ext[pairs[:, 0]] - ext[pairs[:, 1]], axis=1)
        second = pairs[lengths > 1.05 * d0]
        centres = np.vstack([centres, 0.5 * (ext[second[:, 0]] + ext[second[:, 1]])])
    room, _ = tree.query(centres)
    height = centres @ n
    keep = (room >= 0.55 * d0) & (room < 0.8 * d0)
    keep &= (height < tops[0] - 0.1) & (height > tops[1] - 0.1)
    plane = np.asarray(cell, float)[:2]
    flat_c = centres - np.outer(centres @ n, n)
    frac = np.linalg.lstsq(plane.T, flat_c.T, rcond=None)[0].T
    keep &= np.all((frac > -1e-6) & (frac < 1 - 1e-6), axis=1)
    candidates, radii = centres[keep], room[keep]
    from lumacryst.builders.defects import _kind

    surface = _find_sites_generic(structure, bond_factor, substrate=substrate)
    flat = np.array([np.asarray(t.position) - (np.asarray(t.position) @ n) * n for t in surface])
    sites: list[Site] = []
    taken: list[np.ndarray] = []
    for point, r in sorted(zip(candidates, radii, strict=True), key=lambda pr: -pr[1]):
        if any(np.linalg.norm(point - q) < 0.3 for q in taken):
            continue  # one octahedron is four tetrahedra with one centre
        near = tree.query_ball_point(point, r * 1.1 + 0.05)
        outer = tree.query_ball_point(point, r * 1.45)
        name = _kind(ext[near] - point, len(outer))
        kind = ("octahedral" if name.startswith("octahedral")
                else "tetrahedral" if name == "tetrahedral" else None)  # fmt: skip
        if kind is None:
            continue
        taken.append(point)
        under = ""
        if len(flat):
            p_flat = point - (point @ n) * n
            gaps = np.linalg.norm(flat[None, :, :] + shifts[:, None, :] - p_flat, axis=2)
            by_kind: dict[str, float] = {}
            for k, gap in enumerate(gaps.min(axis=0)):
                kind_k = surface[k].kind
                by_kind[kind_k] = min(by_kind.get(kind_k, np.inf), float(gap))
            ranked = sorted(by_kind.items(), key=lambda item: item[1])
            if ranked and ranked[0][1] < 0.35 * d0:
                if len(ranked) > 1 and ranked[1][1] - ranked[0][1] < 0.1:
                    first, second = sorted((ranked[0][0], ranked[1][0]), key=SITE_KINDS.index)
                    under = f"between {UNDER[first]} and {UNDER[second]}"
                else:
                    under = f"under {UNDER[ranked[0][0]]}"
        atoms = tuple(sorted({int(ext_id[j]) for j in near}))
        sites.append(Site(kind, tuple(float(x) for x in point), tuple(float(x) for x in n),
                          atoms, under or "terrace"))  # fmt: skip
    if not sites:
        raise SiteError("no voids were found between the first and second layers")
    return sites


def _find_sites_generic(structure: Structure, bond_factor: float,
                        substrate=None) -> list[Site]:  # fmt: skip
    from scipy.spatial import Delaunay

    n = surface_normal(structure)
    sub = np.flatnonzero(substrate_mask(structure, n, substrate))
    if len(sub) < 3:
        raise SiteError("too few substrate atoms to find sites")
    cell = structure.cell
    pos = structure.positions[sub]
    h = pos @ n

    # In-plane basis and periodic images (3×3 in a, b).
    e1 = cell[0] - (cell[0] @ n) * n
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    shifts = [i * cell[0] + j * cell[1] for i in (-1, 0, 1) for j in (-1, 0, 1)]
    ext = np.concatenate([pos + s for s in shifts])
    ext_id = np.tile(np.arange(len(sub)), len(shifts))
    ext_h = np.tile(h, len(shifts))
    ext_2d = np.stack([ext @ e1, ext @ e2], axis=1)

    d0 = _nearest_neighbour_distance(ext, len(sub), shifts)
    cut = bond_factor * d0

    # Exposed atoms: not covered from above. An atom is covered when one atom sits
    # nearly on top of it (lateral offset < 0.7 d0, e.g. the 2nd layer of fcc(111))
    # or when three or more atoms surround it from above within 0.85 d0 (2nd layer
    # of bcc(100)). Step-corner atoms of fcc(211) have only one or two atoms above
    # them on one side and stay exposed, as do fcc(110) trough atoms (0.87 d0).
    home = slice(4 * len(sub), 5 * len(sub))  # shift (0, 0) is the 5th of the 3×3 images
    home_2d = ext_2d[home]
    exposed = np.ones(len(sub), bool)
    for i in range(len(sub)):
        above = ext_h > h[i] + 0.5
        lateral = np.linalg.norm(ext_2d[above] - home_2d[i], axis=1)
        exposed[i] = not (np.any(lateral < 0.7 * d0) or np.sum(lateral < 0.85 * d0) >= 3)
    coordination = _coordination(ext, len(sub), shifts, cut)
    bulk_cn = coordination.max()
    # The foot of a step on a wide terrace sits under the upper terrace when seen along
    # the slab's normal, yet faces the vacuum through the riser: an atom missing a
    # nearest neighbour (first shell only, so a bcc(100) second layer is not one), with
    # the missing ones above it, is exposed too (R25).
    # d0 is the shortest distance, which a relaxed or noisy slab pulls low: the first
    # shell is measured from the typical bond instead
    first_cut = 1.1 * _typical_bond(ext, len(sub), cut)
    first_shell = _coordination(ext, len(sub), shifts, first_cut)
    for i in np.flatnonzero(~exposed & (first_shell < first_shell.max())):
        p = ext[4 * len(sub) + i]
        d = np.linalg.norm(ext - p, axis=1)
        missing = -(ext[(d > 1e-6) & (d < first_cut)] - p).sum(axis=0)
        if missing @ n < 0.5 * d0:
            continue
        # the neighbour's place must really be empty, not a bond stretched past 1.1 d0
        probe = p + missing / np.linalg.norm(missing) * d0
        exposed[i] = np.linalg.norm(ext - probe, axis=1).min() > 0.6 * d0

    surf_ext = np.isin(ext_id, np.flatnonzero(exposed))
    pts_idx = np.flatnonzero(surf_ext)
    if len(pts_idx) < 3:
        raise SiteError("could not identify the surface layer")

    def morph(ids) -> str:
        # Step-edge atoms miss about 5 or more of the bulk neighbours (fcc: CN ≤ 7).
        return "step" if min(coordination[list(ids)]) <= bulk_cn - 5 else "terrace"

    def in_home(p3) -> bool:
        f = np.linalg.solve(cell.T, p3)
        return bool(np.all((f[:2] >= -1e-6) & (f[:2] < 1 - 1e-6)))

    sites: list[Site] = []
    to_orig = sub  # substrate index -> original atom index

    # On-top sites: exposed atoms in the home cell.
    for i in np.flatnonzero(exposed):
        sites.append(Site("ontop", tuple(pos[i]), tuple(n), (int(to_orig[i]),), morph([i])))

    tri = Delaunay(ext_2d[pts_idx])
    simplices = pts_idx[tri.simplices]  # indices into ext arrays

    def length(a, b):
        return float(np.linalg.norm(ext[a] - ext[b]))

    seen_edges: set[tuple] = set()
    long_edges: dict[tuple, list] = {}
    for t in simplices:
        a, b, c = (int(x) for x in t)
        edges = [(a, b), (b, c), (c, a)]
        lens = [length(*e) for e in edges]
        short = [cut > L for L in lens]
        for (p, q), ok in zip(edges, short, strict=True):
            key = tuple(sorted((p, q)))
            if ok and key not in seen_edges:
                seen_edges.add(key)
                mid = (ext[p] + ext[q]) / 2
                if in_home(mid):
                    ids = (int(ext_id[p]), int(ext_id[q]))
                    sites.append(
                        Site("bridge", tuple(mid), tuple(n), tuple(to_orig[list(ids)]), morph(ids))
                    )
        if all(short):
            centre = ext[[a, b, c]].mean(axis=0)
            if in_home(centre):
                tn = np.cross(ext[b] - ext[a], ext[c] - ext[a])
                tn = tn / np.linalg.norm(tn)
                tn = tn if tn @ n > 0 else -tn
                ids = tuple(int(ext_id[x]) for x in (a, b, c))
                if max(lens) - min(lens) > 0.1 * d0:
                    # not a close-packed hollow (bcc(110): 0.155 d0); relaxed and rattled
                    # close-packed hollows stay well below 0.1 d0
                    kind = "3fold"
                else:
                    kind = _fcc_or_hcp(centre, tn, ext, ext_id, exposed, d0)
                sites.append(Site(kind, tuple(centre), tuple(tn), tuple(to_orig[list(ids)]),
                                  morph(ids)))  # fmt: skip
        elif sum(short) == 2:
            k = short.index(False)
            p, q = edges[k]
            side = np.mean([L for L, ok in zip(lens, short, strict=True) if ok])
            if abs(lens[k] / (np.sqrt(2) * side) - 1) < 0.1:  # square diagonal ≈ √2 × side
                long_edges.setdefault(tuple(sorted((p, q))), []).append((a, b, c))

    # 4-fold sites: two triangles sharing a square diagonal.
    for (p, q), tris in long_edges.items():
        if len(tris) != 2:
            continue
        corners = sorted({int(x) for t in tris for x in t})
        if len(corners) != 4:
            continue
        centre = (ext[p] + ext[q]) / 2
        if in_home(centre):
            ids = tuple(int(ext_id[x]) for x in corners)
            sites.append(Site("4fold", tuple(centre), tuple(n), tuple(to_orig[list(ids)]),
                              morph(ids)))  # fmt: skip

    order = {k: i for i, k in enumerate(SITE_KINDS)}
    sites.sort(key=lambda s: (order.get(s.kind, 99), -float(np.asarray(s.position) @ n)))
    return sites


def _nearest_neighbour_distance(ext, n_home, shifts) -> float:
    home = ext[4 * n_home : 5 * n_home]
    best = np.inf
    for i, p in enumerate(home):
        d = np.linalg.norm(ext - p, axis=1)
        d[4 * n_home + i] = np.inf
        best = min(best, float(d.min()))
    if not np.isfinite(best) or best < 0.5:
        raise SiteError("could not determine the nearest-neighbour distance")
    return best


def _typical_bond(ext, n_home, cut) -> float:
    """The median of the distances shorter than ``cut`` from the home atoms."""
    home = ext[4 * n_home : 5 * n_home]
    found = []
    for p in home:
        d = np.linalg.norm(ext - p, axis=1)
        found.append(d[(d > 1e-6) & (d < cut)])
    found = np.concatenate(found)
    return float(np.median(found)) if len(found) else cut / 1.3


def _coordination(ext, n_home, shifts, cut) -> np.ndarray:
    home = ext[4 * n_home : 5 * n_home]
    cn = np.zeros(n_home, int)
    for i, p in enumerate(home):
        d = np.linalg.norm(ext - p, axis=1)
        cn[i] = int(np.sum((d > 1e-6) & (d < cut)))
    return cn


def _fcc_or_hcp(centre, local_normal, ext, ext_id, exposed, d0) -> str:
    """hcp if a non-exposed substrate atom lies (almost) directly below the hollow,
    measured along the hollow's own normal (terraces of stepped surfaces are tilted)."""
    rel = ext - centre
    depth = rel @ local_normal
    below = (~exposed[ext_id]) & (depth < -0.3) & (depth > -3.0)
    if not below.any():
        return "fcc"
    lateral = np.linalg.norm(rel[below] - np.outer(depth[below], local_normal), axis=1)
    return "hcp" if lateral.min() < 0.35 * d0 else "fcc"


# ------------------------------------------------------------------------- ACAT engine
def _acat_module():
    """Import ACAT, adding a shim for np.in1d (removed in NumPy 2.4; ACAT 2.0.3 uses it)."""
    if not hasattr(np, "in1d"):  # pragma: no branch
        np.in1d = lambda a, b, *args, **kw: np.isin(a, b, *args, **kw).ravel()
    try:
        from acat import adsorption_sites
    except ImportError as e:
        raise SiteError("the ACAT engine needs ACAT: pip install 'lumacryst[catalysis]'") from e
    return adsorption_sites


def _find_sites_acat(structure: Structure, surface: str) -> list[Site]:
    if surface not in ACAT_SURFACES:
        raise SiteError(f"ACAT does not know the facet {surface!r}")
    mod = _acat_module()
    atoms = structure.to_ase()
    mask = substrate_mask(structure)
    if not mask.all():
        raise SiteError("remove adsorbates before using the ACAT engine")
    sas = mod.SlabAdsorptionSites(
        atoms, surface=surface, allow_6fold=False, composition_effect=False, label_sites=False
    )
    kind_map = {"longbridge": "bridge", "shortbridge": "bridge"}
    out = []
    for s in sas.get_sites():
        kind = kind_map.get(s["site"], s["site"])
        out.append(
            Site(kind, tuple(map(float, s["position"])), tuple(map(float, s["normal"])),
                 tuple(int(i) for i in s["indices"]), str(s.get("morphology", "terrace")))
        )  # fmt: skip
    return out


# ------------------------------------------------------------------------- adsorbates
_SINGLE_ATOMS = {"H", "O", "C", "N", "S"}

#: name -> (ASE g2 molecule name or element symbol, index of the binding atom in
#: that molecule). Atom orders were checked: ASE's CO is ['O', 'C'], HCO is
#: ['C', 'O', 'H'], CH3O is ['C', 'O', 'H', 'H', 'H'], CO2 is ['C', 'O', 'O'].
ADSORBATES: dict[str, tuple[str, int]] = {
    "H": ("H", 0), "O": ("O", 0), "C": ("C", 0), "N": ("N", 0), "S": ("S", 0),
    "CO": ("CO", 1), "NO": ("NO", 0), "OH": ("OH", 0), "CN": ("CN", 0),
    "H2O": ("H2O", 0), "NH3": ("NH3", 0), "NH2": ("NH2", 0), "NH": ("NH", 0),
    "CH3": ("*CH3", 0), "CH2": ("CH2_s3B1d", 0), "CH": ("CH", 0),
    "OCH3": ("CH3O", 1), "CHO": ("HCO", 0), "CO2": ("CO2", 1),
}  # fmt: skip


def _pyramidal_ch3():
    """Adsorbed methyl: sp3-like, H atoms tilted away from the surface (ASE's CH3 is flat)."""
    from ase import Atoms

    r, z = 1.03, 0.36  # C–H 1.09 Å, H–C–H ≈ 109.5°
    ang = np.deg2rad([0, 120, 240])
    hs = [(r * np.cos(a), r * np.sin(a), z) for a in ang]
    return Atoms("CH3", positions=[(0, 0, 0), *hs])


def make_adsorbate(name: str):
    """ASE Atoms with the binding atom at the origin and the rest pointing along +z."""
    from ase import Atoms
    from ase.build import molecule

    if name not in ADSORBATES:
        raise SiteError(f"unknown adsorbate {name!r}")
    src, bind = ADSORBATES[name]
    if src == "*CH3":
        mol = _pyramidal_ch3()
    else:
        mol = Atoms(src) if src in _SINGLE_ATOMS else molecule(src)
    # Put the binding atom first, at the origin.
    order = [bind] + [i for i in range(len(mol)) if i != bind]
    mol = mol[order]
    mol.positions -= mol.positions[0]
    if len(mol) > 1:
        v = mol.positions[1:].mean(axis=0)
        mol.rotate(v, (0, 0, 1))
    return mol


def place_adsorbate(atoms, name: str, position, normal, height: float, rotation: float = 0.0):
    """Return a copy of ``atoms`` with the adsorbate added above ``position``."""
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    mol = make_adsorbate(name)
    if rotation:
        mol.rotate(rotation, (0, 0, 1))
    if not np.allclose(n, (0, 0, 1)):
        mol.rotate((0, 0, 1), n)
    mol.positions += np.asarray(position, float) + height * n
    out = atoms.copy()
    out += mol
    return out


def place_adsorbates(atoms, placements, rotation: float = 0.0):
    """Return a copy of ``atoms`` with an adsorbate at each placement, in order.

    ``placements`` is a sequence of ``(name, position, normal, height)``. This is
    :func:`place_adsorbate` for many sites at once: each molecule is built once and
    the slab copied once, so filling a few thousand sites stays quick. The atoms
    come out in the same order as placing them one by one would give.
    """
    out = atoms.copy()
    made: dict[str, object] = {}
    added = None
    for name, position, normal, height in placements:
        if name not in made:
            mol = make_adsorbate(name)
            if rotation:
                mol.rotate(rotation, (0, 0, 1))
            made[name] = mol
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        mol = made[name].copy()
        if not np.allclose(n, (0, 0, 1)):
            mol.rotate((0, 0, 1), n)
        mol.positions += np.asarray(position, float) + float(height) * n
        added = mol if added is None else added + mol
    if added is not None:
        out += added
    return out


def spaced_sites(sites, candidates, *, minimum: float = 0.0, cell=None, pbc=(False, False, False),
                 taken=(), start: int = 0) -> list[int]:  # fmt: skip
    """Choose from ``candidates`` (indices into ``sites``) so that no two chosen
    sites, and no chosen site and one in ``taken``, are closer than ``minimum`` Å.

    Greedy, in the order of ``candidates`` beginning at position ``start`` and
    wrapping round, so a different start gives the same spacing in a different
    registry. Distances go the short way round the periodic directions. With
    ``minimum`` 0 every candidate is chosen.
    """
    candidates = list(candidates)
    if not candidates:
        return []
    start %= len(candidates)
    order = candidates[start:] + candidates[:start]
    if minimum <= 0:
        return order
    points = np.array([sites[i].position for i in order], float)
    kept = [np.asarray(sites[i].position, float) for i in taken]
    periodic = np.asarray(pbc, bool)
    wrap = cell is not None and bool(periodic.any())
    if wrap:
        lattice = np.asarray(cell, float)
        inverse = np.linalg.pinv(lattice)
    chosen: list[int] = []
    for index, point in zip(order, points, strict=True):
        if kept:
            delta = np.asarray(kept) - point
            if wrap:
                fractional = delta @ inverse
                fractional[:, periodic] -= np.round(fractional[:, periodic])
                delta = fractional @ lattice
            if (np.einsum("ij,ij->i", delta, delta) < minimum * minimum).any():
                continue
        kept.append(point)
        chosen.append(index)
    return chosen
