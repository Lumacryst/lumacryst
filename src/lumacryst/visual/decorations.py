"""Coordination polyhedra (E05), lattice planes (E06) and atom labels (E10).

Polyhedra are the convex hulls of the bonded neighbours of the chosen central atoms,
drawn around every displayed copy of those atoms (periodic images included). Faces
that lie in one plane are merged, so a cube has no diagonals on its faces. The
automatic choice of centres follows the usual habit: an element is a centre when its
atoms are bonded only to more electronegative elements (cations among anions), with 3
to 8 neighbours (so SrTiO3 shows TiO6 octahedra, not SrO12).

A lattice plane (h k l) at distance d (in units of d_hkl from the origin) is the
polygon where the plane meets the displayed cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Bonds, Structure
from lumacryst.visual.scene import LineSegments, MeshBatch

POLY_EDGE_COLOR = (0.2, 0.2, 0.22, 1.0)
#: Large cations (Sr in SrTiO3, 12 neighbours) are not centres unless asked for.
MAX_AUTO_CN = 8
PLANE_COLORS = ((0.85, 0.37, 0.0, 0.5), (0.0, 0.45, 0.70, 0.5), (0.0, 0.62, 0.45, 0.5),
                (0.80, 0.47, 0.65, 0.5), (0.94, 0.89, 0.26, 0.5))  # fmt: skip


@dataclass(frozen=True)
class LatticePlane:
    hkl: tuple[int, int, int]
    distance: float = 0.0  # from the origin, in units of d_hkl
    color: tuple[float, float, float, float] | None = None  # None: from the palette


# --------------------------------------------------------------------------- polyhedra
def _electronegativity(symbol: str) -> float:
    from pymatgen.core.periodic_table import Element

    x = Element(symbol).X
    return float(x) if x == x else 0.0  # noble gases have none (nan)


def neighbour_vectors(structure: Structure, bonds: Bonds) -> list[np.ndarray]:
    """For each atom, the vectors to its bonded neighbours (periodic images included)."""
    pos = structure.positions
    cell = structure.cell if structure.has_cell else np.zeros((3, 3))
    out: list[list[np.ndarray]] = [[] for _ in range(len(structure))]
    if bonds is None or len(bonds) == 0:
        return [np.zeros((0, 3)) for _ in out]
    i, j = bonds.pairs[:, 0], bonds.pairs[:, 1]
    vec = pos[j] + bonds.offsets @ cell - pos[i]
    for a, b, v in zip(i, j, vec, strict=True):
        out[a].append(v)
        out[b].append(-v)
    return [np.array(v).reshape(-1, 3) for v in out]


def auto_centers(structure: Structure, bonds: Bonds) -> tuple[str, ...]:
    """Elements whose atoms are bonded only to more electronegative elements, with
    at least three neighbours (for most of their atoms)."""
    if bonds is None or len(bonds) == 0:
        return ()
    symbols = structure.symbols
    neighbours: list[list[int]] = [[] for _ in symbols]
    for a, b in bonds.pairs:
        neighbours[a].append(int(b))
        neighbours[b].append(int(a))
    x = {s: _electronegativity(s) for s in set(symbols)}
    out = []
    for element in sorted(set(symbols)):
        atoms = [k for k, s in enumerate(symbols) if s == element]
        good = sum(1 for k in atoms if 3 <= len(neighbours[k]) <= MAX_AUTO_CN and
                   all(x[symbols[n]] > x[element] for n in neighbours[k]))  # fmt: skip
        if good * 2 > len(atoms):
            out.append(element)
    return tuple(out)


def hull(points: np.ndarray, tol: float = 1e-6):
    """(vertices, triangles, outward normals per triangle, edges) of the convex hull of
    ``points``, or None if they are fewer than 3 or all on a line. Coplanar points give
    one flat polygon (both sides drawn by the renderers)."""
    from scipy.spatial import ConvexHull, QhullError

    p = np.asarray(points, float)
    if len(p) < 3:
        return None
    centroid = p.mean(axis=0)
    try:
        h = ConvexHull(p)
    except QhullError:
        return _flat_polygon(p, centroid, tol)
    tris = h.simplices.copy()
    normals = h.equations[:, :3].copy()
    # orient each triangle so that its winding matches the outward normal
    for k, (a, b, c) in enumerate(tris):
        if np.dot(np.cross(p[b] - p[a], p[c] - p[a]), normals[k]) < 0:
            tris[k] = (a, c, b)
    # edges between triangles of different planes (no diagonals across flat faces)
    edge_planes: dict[tuple[int, int], list[int]] = {}
    for k, t in enumerate(tris):
        for u, v in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            edge_planes.setdefault((min(u, v), max(u, v)), []).append(k)
    edges = []
    for e, faces in edge_planes.items():
        if len(faces) == 2 and np.allclose(h.equations[faces[0]], h.equations[faces[1]],
                                           atol=1e-4):  # fmt: skip
            continue
        edges.append(e)
    return p, tris, normals, np.array(edges, int).reshape(-1, 2)


def _flat_polygon(p: np.ndarray, centroid: np.ndarray, tol: float):
    q = p - centroid
    _u, s, vt = np.linalg.svd(q)
    if s[1] < tol * max(s[0], 1.0):
        return None  # on a line
    e1, e2, normal = vt[0], vt[1], vt[2]
    order = np.argsort(np.arctan2(q @ e2, q @ e1))
    ring = p[order]
    tris = np.array([[0, k, k + 1] for k in range(1, len(ring) - 1)])
    normals = np.tile(normal, (len(tris), 1))
    edges = np.array([[k, (k + 1) % len(ring)] for k in range(len(ring))])
    return ring, tris, normals, edges


def polyhedra(structure: Structure, bonds: Bonds, display_atom: np.ndarray,
              display_positions: np.ndarray, colors: np.ndarray, centers=(),
              opacity: float = 0.55, edges: bool = True):  # fmt: skip
    """(meshes, edge lines) for the polyhedra around the displayed central atoms.
    ``colors``: per-atom sRGBA of the structure's atoms."""
    centers = tuple(centers) or auto_centers(structure, bonds)
    if not centers:
        return [], None
    vectors = neighbour_vectors(structure, bonds)
    symbols = np.array(structure.symbols)
    is_center = np.isin(symbols, centers)
    by_color: dict[tuple, list] = {}
    edge_pts = []
    shapes: dict[int, object] = {}  # the hull of each central atom, computed once
    for k, a in enumerate(display_atom):
        if not is_center[a] or len(vectors[a]) < 3:
            continue
        if a not in shapes:
            shapes[a] = hull(vectors[a])
        shape = shapes[a]
        if shape is None:
            continue
        verts, tris, normals, edge_idx = shape
        verts = verts + display_positions[k]
        rgba = (*(float(c) for c in colors[a][:3]), float(opacity))
        by_color.setdefault(rgba, []).append((verts, tris, normals))
        if edges and len(edge_idx):
            edge_pts.append(verts[edge_idx].reshape(-1, 3))
    meshes = []
    for rgba, parts in by_color.items():
        # flat shading: each triangle gets its own three vertices and its face normal
        v = np.concatenate([verts[tris].reshape(-1, 3) for verts, tris, _ in parts])
        n = np.concatenate([np.repeat(normals, 3, axis=0) for _, _, normals in parts])
        faces = np.arange(len(v)).reshape(-1, 3)
        meshes.append(MeshBatch(v, faces, n, rgba, role="polyhedron"))
    lines = (
        LineSegments(np.concatenate(edge_pts), color=POLY_EDGE_COLOR, width=1.2)
        if edge_pts
        else None
    )
    return meshes, lines


# --------------------------------------------------------------------------- planes
def plane_polygon(cell: np.ndarray, plane: LatticePlane, repeat=(1, 1, 1)) -> np.ndarray:
    """Corners (Cartesian, in order) of the plane h·f = d inside the displayed cells
    [0, ra] × [0, rb] × [0, rc] (fractional f); empty if it misses them."""
    h = np.asarray(plane.hkl, float)
    if not h.any():
        raise ValueError("(0 0 0) is not a plane")
    r = np.asarray([max(1, int(x)) for x in repeat], float)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) * r
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8)
             if np.sum(np.abs(corners[a] - corners[b]) > 0) == 1]  # fmt: skip
    # Every corner the plane passes through, then every edge it crosses strictly
    # between its ends. The corners used to be tested only as the first end of an
    # edge, and the last corner (1 1 1) is the first end of none: a plane through
    # two opposite edges of the cell was drawn as a triangle missing that corner.
    side = corners @ h - plane.distance
    side[np.abs(side) < 1e-9] = 0.0
    pts = [corners[a] for a in range(8) if side[a] == 0.0]
    for a, b in edges:
        if side[a] * side[b] < 0:
            t = side[a] / (side[a] - side[b])
            pts.append(corners[a] + t * (corners[b] - corners[a]))
    if len(pts) < 3:
        return np.zeros((0, 3))
    frac = np.unique(np.round(np.array(pts), 12), axis=0)
    xyz = frac @ cell
    if len(xyz) < 3:
        return np.zeros((0, 3))
    normal = np.linalg.solve(cell, h)  # reciprocal vector direction (without 2π)
    normal /= np.linalg.norm(normal)
    c = xyz.mean(axis=0)
    e1 = xyz[0] - c
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    order = np.argsort(np.arctan2((xyz - c) @ e2, (xyz - c) @ e1))
    return xyz[order]


def plane_meshes(cell, planes, repeat=(1, 1, 1)) -> tuple[list[MeshBatch], LineSegments | None]:
    meshes, outline = [], []
    for k, plane in enumerate(planes):
        poly = plane_polygon(cell, plane, repeat)
        if len(poly) < 3:
            continue
        normal = np.cross(poly[1] - poly[0], poly[2] - poly[0])
        normal /= np.linalg.norm(normal)
        faces = np.array([[0, i, i + 1] for i in range(1, len(poly) - 1)])
        color = plane.color or PLANE_COLORS[k % len(PLANE_COLORS)]
        meshes.append(MeshBatch(poly, faces, np.tile(normal, (len(poly), 1)), color,
                                role="lattice-plane"))  # fmt: skip
        outline.append(np.stack([poly, np.roll(poly, -1, axis=0)], axis=1).reshape(-1, 3))
    lines = (
        LineSegments(np.concatenate(outline), color=(0.25, 0.25, 0.25, 1.0), width=1.0)
        if outline
        else None
    )
    return meshes, lines


def d_spacing(cell: np.ndarray, hkl) -> float:
    """Interplanar distance of (h k l) in Å."""
    g = np.linalg.solve(cell, np.asarray(hkl, float))  # h·(reciprocal basis), no 2π
    return float(1.0 / np.linalg.norm(g))


# --------------------------------------------------------------------------- labels
def atom_labels(structure: Structure, display_atom: np.ndarray, kind: np.ndarray,
                mode: str = "element+number") -> tuple[np.ndarray, list[str]]:  # fmt: skip
    """(display indices, texts) of the labels: one per atom in the home cell (images
    are not labelled, as in VESTA)."""
    from lumacryst.visual.periodic import HOME

    show = np.flatnonzero(kind == HOME)
    symbols = structure.symbols
    texts = []
    for d in show:
        a = int(display_atom[d])
        texts.append(
            {"element": symbols[a], "number": str(a + 1)}.get(mode, f"{symbols[a]}{a + 1}")
        )
    return show, texts
