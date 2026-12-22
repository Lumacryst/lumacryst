"""The surface of a structure as a mesh, with its area and the volume it encloses (E16).

This is the alpha-shape construction (Edelsbrunner & Mücke, ACM Trans. Graph. 13,
43 (1994)), the same idea as OVITO's "construct surface mesh" (Stukowski, JOM 66,
399 (2014)), written from those papers. The atoms are joined into tetrahedra by a
Delaunay triangulation. A tetrahedron is **solid** when a probe sphere of the
chosen radius cannot fit between its four atoms, that is when its circumsphere is
smaller than the probe; otherwise it is **empty** space. The surface is the set of
triangles with solid on one side and empty on the other, each wound so its normal
points out of the solid.

From that come the numbers people want: the surface area, the solid volume (the
sum of the solid tetrahedra), and from the cell volume the empty fraction -- the
porosity of a framework, the free volume round a nanoparticle, the size of a void.
The empty space is also split into connected regions, so a closed void inside a
crystal is reported with its own volume, apart from the vacuum outside a slab.

The probe radius is the one real choice. It should be larger than half the
nearest-neighbour distance, or the crystal itself is full of holes, and smaller
than the feature to be resolved. The default is 0.9 x the nearest-neighbour
distance, which treats a dense crystal as solid and opens at a single vacancy only
when asked to with a smaller value.

Periodic cells are handled by triangulating the atoms together with their images
in a shell round the cell, and keeping each tetrahedron once: the copy whose
centroid lies in the cell. The area and volume are then those of one cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class SurfaceMeshError(ValueError):
    """The surface cannot be built."""


@dataclass
class SurfaceMesh:
    vertices: np.ndarray  # (V, 3) Å
    faces: np.ndarray  # (F, 3) into vertices, wound outwards from the solid
    area: float  # Å^2
    solid_volume: float  # Å^3
    cell_volume: float  # Å^3; 0 without a periodic cell
    probe: float
    surface_atoms: np.ndarray  # indices of atoms on the surface
    voids: list[float] = field(default_factory=list)  # volume of each closed empty region
    notes: list[str] = field(default_factory=list)

    @property
    def empty_fraction(self) -> float:
        if self.cell_volume <= 0:
            return 0.0
        return max(0.0, 1.0 - self.solid_volume / self.cell_volume)

    def summary(self) -> str:
        lines = [
            f"probe radius {self.probe:.2f} Å: surface area {self.area:.1f} Å², "
            f"solid volume {self.solid_volume:.1f} Å³",
            f"{len(self.surface_atoms)} atoms on the surface",
        ]
        if self.cell_volume > 0:
            lines.append(f"cell {self.cell_volume:.1f} Å³, of which "
                         f"{self.empty_fraction * 100:.1f} % is empty")  # fmt: skip
            if self.area > 0:
                lines.append(f"surface per solid volume {self.area / self.solid_volume:.4f} 1/Å")
        if self.voids:
            biggest = max(self.voids)
            lines.append(f"{len(self.voids)} closed void(s), {sum(self.voids):.1f} Å³ in all, "
                         f"the largest {biggest:.1f} Å³ (a sphere of radius "
                         f"{(3 * biggest / (4 * np.pi)) ** (1 / 3):.2f} Å)")  # fmt: skip
        return "\n".join(lines + self.notes)


def default_probe(atoms) -> float:
    from lumacryst.core.neighbors import neighbor_list

    d = neighbor_list("d", atoms, 6.0)
    return float(0.9 * d.min()) if len(d) else 2.5


def _circumradius(p: np.ndarray) -> np.ndarray:
    """Circumradius of tetrahedra given as (T, 4, 3); inf for flat ones."""
    a = p[:, 1] - p[:, 0]
    b = p[:, 2] - p[:, 0]
    c = p[:, 3] - p[:, 0]
    cross_bc = np.cross(b, c)
    denom = 2.0 * np.einsum("ij,ij->i", a, cross_bc)
    num = (np.einsum("ij,ij->i", a, a)[:, None] * cross_bc
           + np.einsum("ij,ij->i", b, b)[:, None] * np.cross(c, a)
           + np.einsum("ij,ij->i", c, c)[:, None] * np.cross(a, b))  # fmt: skip
    with np.errstate(divide="ignore", invalid="ignore"):
        centre = num / denom[:, None]
        r = np.linalg.norm(centre, axis=1)
    r[~np.isfinite(r)] = np.inf
    return r


def periodic_delaunay(atoms, reach: float):
    """Delaunay triangulation of the atoms and of their images within ``reach`` Å of
    the cell, so that it repeats with the cell.

    Returns ``(points, owner, triangulation, inverse cell or None)``: ``owner[k]`` is
    the atom that point ``k`` is (an image of). An atom and its images get the same
    tiny nudge, which makes a perfect lattice (degenerate for Delaunay) triangulate
    the same way in every image.
    """
    from scipy.spatial import Delaunay

    n = len(atoms)
    pos = np.asarray(atoms.get_positions(wrap=True), float)
    cell = np.asarray(atoms.cell.array, float)
    pbc = np.asarray(atoms.pbc, bool)
    periodic = bool(pbc.any()) and abs(np.linalg.det(cell)) > 1e-9
    owner = np.arange(n)
    points = pos
    inv = None
    if periodic:
        inv = np.linalg.inv(cell)
        frac = pos @ inv
        heights = 1.0 / np.linalg.norm(inv, axis=0)  # distance between opposite faces
        margin = np.where(pbc, np.minimum(1.0, reach / heights), 0.0)
        all_pts, all_own = [pos], [owner]
        for s in np.ndindex(3, 3, 3):
            s = np.array(s) - 1
            if not s.any() or np.any((s != 0) & ~pbc):
                continue
            moved = frac + s
            keep = np.all((moved > -margin) & (moved < 1.0 + margin), axis=1)
            if keep.any():
                all_pts.append(moved[keep] @ cell)
                all_own.append(owner[keep])
        points = np.vstack(all_pts)
        owner = np.concatenate(all_own)
    rng = np.random.default_rng(0)
    jittered = points + rng.normal(scale=1e-4, size=(n, 3))[owner]
    try:
        tri = Delaunay(jittered)
    except Exception as e:
        raise SurfaceMeshError(f"the triangulation failed ({e}); are the atoms in a plane?") from e
    return points, owner, tri, inv


def home_tetrahedra(points, tets, inv, pbc) -> np.ndarray:
    """Which tetrahedra to count: for each one and its periodic copies, the copy whose
    centroid is in the cell. All of them without a periodic cell."""
    if inv is None:
        return np.ones(len(tets), bool)
    # A centroid exactly on a cell face (common in a perfect lattice) can round to
    # outside in both of its copies and be lost, so the box is nudged off the
    # lattice planes: each tetrahedron then has exactly one copy inside.
    cf = points[tets].mean(axis=1) @ inv - np.array([3.7e-7, 6.1e-7, 8.3e-7])
    return np.all((cf >= 0) | ~pbc, axis=1) & np.all((cf < 1) | ~pbc, axis=1)


def surface_mesh(atoms, probe: float | None = None, max_atoms: int = 400_000) -> SurfaceMesh:
    """Build the surface of ``atoms`` (an ASE Atoms or LumaCryst Structure)."""
    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    n = len(atoms)
    if n < 4:
        raise SurfaceMeshError("a surface needs at least four atoms")
    if n > max_atoms:
        raise SurfaceMeshError(f"{n} atoms is past the {max_atoms} this builds in reasonable time")
    probe = float(probe) if probe else default_probe(atoms)
    if probe <= 0:
        raise SurfaceMeshError("the probe radius must be positive")
    notes: list[str] = []
    points, owner, tri, inv = periodic_delaunay(atoms, 4.0 * probe + 2.0)
    cell = np.asarray(atoms.cell.array, float)
    pbc = np.asarray(atoms.pbc, bool)
    periodic = inv is not None
    tets = tri.simplices
    p = points[tets]
    radius = _circumradius(p)
    volume = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                              np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6.0  # fmt: skip
    # A flat tetrahedron (four atoms of one lattice plane) has no meaningful
    # circumsphere: any radius fits. It is judged by the circle through its atoms.
    flat = volume < 1e-3
    if flat.any():
        q = p[flat]
        worst = np.zeros(len(q))
        for trio in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            a, b, c = (q[:, m] for m in trio)
            la, lb, lc = (np.linalg.norm(x, axis=1) for x in (b - c, c - a, a - b))
            twice_area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = la * lb * lc / (2.0 * twice_area)
            # a degenerate triangle (three atoms in a line): half its longest side
            r = np.where(twice_area > 1e-6, r, np.maximum(np.maximum(la, lb), lc) / 2.0)
            worst = np.maximum(worst, r)
        radius[flat] = worst
    solid = radius <= probe
    centroid = p.mean(axis=1)
    home = home_tetrahedra(points, tets, inv, pbc)
    solid_volume = float(volume[solid & home].sum())

    # surface: faces of solid tets whose neighbour across the face is not solid
    nb = tri.neighbors  # (T, 4): the tet opposite vertex k, -1 on the hull
    faces, face_tets = [], []
    for k in range(4):
        other = nb[:, k]
        other_solid = np.where(other >= 0, solid[np.clip(other, 0, None)], False)
        on = solid & home & ~other_solid
        if not on.any():
            continue
        idx = [m for m in range(4) if m != k]
        tri_pts = tets[on][:, idx]
        # wind so the normal points away from the tet's fourth vertex (out of the solid)
        a, b, c = (points[tri_pts[:, m]] for m in range(3))
        normal = np.cross(b - a, c - a)
        inward = points[tets[on][:, k]] - a
        flip = np.einsum("ij,ij->i", normal, inward) > 0
        tri_pts[flip] = tri_pts[flip][:, [0, 2, 1]]
        faces.append(tri_pts)
        face_tets.append(np.flatnonzero(on))
    if faces:
        faces_arr = np.vstack(faces)
        a, b, c = (points[faces_arr[:, m]] for m in range(3))
        area = float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
        used, inverse = np.unique(faces_arr, return_inverse=True)
        vertices = points[used]
        mesh_faces = inverse.reshape(-1, 3)
        surface_atoms = np.unique(owner[used])
    else:
        vertices, mesh_faces, area = np.zeros((0, 3)), np.zeros((0, 3), int), 0.0
        surface_atoms = np.zeros(0, int)
        notes.append("no surface at this probe radius: everything is solid"
                     if solid[home].all() else "nothing is solid at this probe radius: it is "
                     "smaller than the spacing of the atoms")  # fmt: skip

    voids = _closed_voids(tri, solid, home, volume, periodic, centroid, inv, pbc)
    # A pocket smaller than half an atom's volume is a gap between surface atoms the
    # probe happened to fit, not a void anyone would count: it stays in the empty
    # fraction and out of the list.
    smallest = 0.5 * solid_volume / max(n, 1)
    crumbs = [v for v in voids if v < smallest]
    voids = [v for v in voids if v >= smallest]
    if crumbs:
        notes.append(f"{len(crumbs)} pocket(s) smaller than half an atomic volume "
                     f"({sum(crumbs):.1f} Å³ in all) are not listed as voids")  # fmt: skip
    cell_volume = float(abs(np.linalg.det(cell))) if periodic and pbc.all() else 0.0
    if periodic and not pbc.all():
        notes.append("the cell is not periodic in every direction, so there is no cell volume "
                     "to compare the solid with")  # fmt: skip
    return SurfaceMesh(vertices, mesh_faces, area, solid_volume, cell_volume, probe,
                       surface_atoms, voids, notes)  # fmt: skip


def _closed_voids(tri, solid, home, volume, periodic, centroid, inv, pbc) -> list[float]:
    """Volumes of empty regions that are closed off: not joined to the outside of a
    finite structure, and not running through a periodic cell from face to face."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    empty = ~solid
    count = len(solid)
    nb = tri.neighbors
    rows, cols = [], []
    outside = np.zeros(count, bool)
    for k in range(4):
        other = nb[:, k]
        hull = other < 0
        outside |= empty & hull
        both = empty & ~hull & empty[np.clip(other, 0, None)]
        rows.append(np.flatnonzero(both))
        cols.append(other[both])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(count, count))
    _n, label = connected_components(graph, directed=False)
    out = []
    labels_empty = np.unique(label[empty])
    touches_hull = set(np.unique(label[outside]).tolist())
    for lab in labels_empty:
        if lab in touches_hull:
            continue  # joined to the outside (or to the padding beyond a periodic cell)
        members = (label == lab) & empty
        if periodic and not home[members].any():
            continue  # an image of a void counted in its own cell
        if periodic:
            # a region found whole inside the padded triangulation, counted once
            cf = centroid[members] @ inv
            centre = cf.mean(axis=0)
            if np.any(((centre < 0) | (centre >= 1)) & pbc):
                continue
        out.append(float(volume[members].sum()))
    return sorted(out, reverse=True)
