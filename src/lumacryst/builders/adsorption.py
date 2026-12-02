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

SITE_KINDS = ("ontop", "bridge", "fcc", "hcp", "3fold", "4fold")
SITE_LABELS = {
    "ontop": "On-top",
    "bridge": "Bridge",
    "fcc": "fcc hollow",
    "hcp": "hcp hollow",
    "3fold": "3-fold hollow",
    "4fold": "4-fold hollow",
}
SITE_COLORS = {  # sRGB, distinguishable for common colour-vision deficiencies
    "ontop": (0.12, 0.47, 0.71),
    "bridge": (0.17, 0.63, 0.17),
    "fcc": (1.00, 0.50, 0.05),
    "hcp": (0.58, 0.40, 0.74),
    "3fold": (0.50, 0.50, 0.50),
    "4fold": (0.09, 0.75, 0.81),
}
#: Default adsorbate height above each site (Å), as used by ACAT.
DEFAULT_HEIGHTS = {"ontop": 1.8, "bridge": 1.5, "fcc": 1.3, "hcp": 1.3, "3fold": 1.3, "4fold": 1.3}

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
def substrate_mask(structure: Structure, normal: np.ndarray | None = None) -> np.ndarray:
    """True for substrate atoms. Non-metal atoms more than 0.5 Å above the highest
    metal atom are treated as adsorbates; slabs without metals are all substrate."""
    numbers = np.asarray(structure.numbers)
    n = normal if normal is not None else surface_normal(structure)
    h = structure.positions @ n
    metal = ~np.isin(numbers, list(_METALLOID_AND_NONMETAL))
    if not metal.any():
        return np.ones(len(numbers), bool)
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
) -> list[Site]:
    """Adsorption sites on the top side of a slab."""
    if engine == "acat":
        if not surface:
            raise SiteError("the ACAT engine needs the facet, e.g. 'fcc111'")
        return _find_sites_acat(structure, surface)
    if engine != "lumacryst":
        raise ValueError(f"unknown engine {engine!r}")
    return _find_sites_generic(structure, bond_factor)


def _find_sites_generic(structure: Structure, bond_factor: float) -> list[Site]:
    from scipy.spatial import Delaunay

    n = surface_normal(structure)
    sub = np.flatnonzero(substrate_mask(structure, n))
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
    surf_ext = np.isin(ext_id, np.flatnonzero(exposed))
    pts_idx = np.flatnonzero(surf_ext)
    if len(pts_idx) < 3:
        raise SiteError("could not identify the surface layer")

    coordination = _coordination(ext, len(sub), shifts, cut)
    bulk_cn = coordination.max()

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
                if max(lens) - min(lens) > 0.05 * d0:
                    kind = "3fold"  # not a close-packed hollow (e.g. bcc(110))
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
