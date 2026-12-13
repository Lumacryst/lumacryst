"""2D sections of volumetric data (F02).

A slice is the lattice plane {x : h·x₁ + k·x₂ + l·x₃ = s} (x fractional), i.e. the
plane perpendicular to G = h b₁ + k b₂ + l b₃ at distance s·d_hkl from the origin
(d_hkl = 2π/|G|). Shifting s by 1 gives a translationally equivalent plane, so
s ∈ [0, 1) covers every plane of the family.

On a lattice plane, periodic data repeat with the plane's own 2D lattice: the lattice
vectors lying in the plane. We find a reduced basis (U, V) of that 2D lattice and
sample a rectangle covering ``repeat`` copies of the 2D cell with cubic interpolation
of the periodic grid (scipy.ndimage, wrap-around), so slices have no blank corners.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from lumacryst.core.data import Structure, VolumetricGrid


@dataclass(frozen=True)
class SlicePlane:
    hkl: tuple[int, int, int] = (0, 0, 1)
    position: float = 0.0  # s: fraction of d_hkl from the origin (0 ≤ s < 1)


@dataclass
class Slice:
    values: np.ndarray  # (ny, nx), row 0 at the bottom (matplotlib origin="lower")
    extent: tuple[float, float, float, float]  # x0, x1, y0, y1 in Å (in-plane coordinates)
    origin: np.ndarray  # Cartesian point of in-plane coordinate (0, 0), on the plane
    e1: np.ndarray  # in-plane unit vectors (x and y axes of the image)
    e2: np.ndarray
    normal: np.ndarray  # unit normal (along G)
    u: np.ndarray  # 2D cell vectors (Cartesian, lattice vectors in the plane)
    v: np.ndarray
    d_spacing: float  # d_hkl (Å)
    plane: SlicePlane
    channel: str
    unit: str

    def to_plane(self, r: np.ndarray) -> np.ndarray:
        """In-plane coordinates (x, y) in Å of Cartesian points (..., 3)."""
        d = np.asarray(r, float) - self.origin
        return np.stack([d @ self.e1, d @ self.e2], axis=-1)

    def to_space(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, float)
        return self.origin + xy[..., :1] * self.e1 + xy[..., 1:2] * self.e2

    def cell_outline(self, repeat=(1, 1)) -> np.ndarray:
        """Corners of the 2D cell(s) in plane coordinates, closed polygon (5, 2)."""
        ru, rv = repeat
        corners = [np.zeros(3), ru * self.u, ru * self.u + rv * self.v, rv * self.v, np.zeros(3)]
        return self.to_plane(self.origin + np.array(corners))


# --------------------------------------------------------------------------- geometry
def reciprocal(cell: np.ndarray) -> np.ndarray:
    return 2 * np.pi * np.linalg.inv(np.asarray(cell, float)).T


def d_spacing(cell: np.ndarray, hkl) -> float:
    g = np.asarray(hkl, float) @ reciprocal(cell)
    return float(2 * np.pi / np.linalg.norm(g))


def plane_lattice(cell: np.ndarray, hkl, search: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Reduced basis (U, V) of the lattice vectors lying in the (hkl) planes."""
    h = np.asarray(hkl, int)
    if not h.any():
        raise ValueError("(000) is not a plane")
    cell = np.asarray(cell, float)
    cands = []
    for n in product(range(-search, search + 1), repeat=3):
        n = np.asarray(n)
        if n.any() and int(h @ n) == 0:
            cands.append(n @ cell)
    cands.sort(key=lambda v: float(np.linalg.norm(v)))
    u = cands[0]
    v = next(c for c in cands[1:] if np.linalg.norm(np.cross(u, c)) > 1e-6 * np.linalg.norm(c))
    # Gauss reduction, then a right-handed, acute pair.
    for _ in range(50):
        if np.dot(v, v) < np.dot(u, u):
            u, v = v, u
        m = round(float(np.dot(u, v) / np.dot(u, u)))
        if m == 0:
            break
        v = v - m * u
    if np.dot(u, v) < 0:
        v = -v
    g = h @ reciprocal(cell)
    if np.dot(np.cross(u, v), g) < 0:
        u, v = v, u
    return u, v


def plane_frame(cell, plane: SlicePlane):
    """(origin on the plane, e1, e2, normal, U, V, d_hkl). The plane is
    hkl·x = s + m in fractional coordinates, m the integer nearest the cell's middle."""
    cell = np.asarray(cell, float)
    g = np.asarray(plane.hkl, float) @ reciprocal(cell)
    gn = float(np.linalg.norm(g))
    normal = g / gn
    d = 2 * np.pi / gn
    u, v = plane_lattice(cell, plane.hkl)
    # Planes s and s + m (m integer) are lattice translations of each other: use the
    # one through the cell's middle, and place the 2D cell over the cell (its corner
    # snapped to a translate of the plane's lattice) so 2D map and 3D view agree.
    centre = 0.5 * cell.sum(axis=0)
    m = round(float(np.dot(plane.hkl, (0.5, 0.5, 0.5))) - plane.position)
    base = (plane.position + m) * d * normal
    target = centre - np.dot(centre - base, normal) * normal - 0.5 * (u + v)
    ab, *_ = np.linalg.lstsq(np.stack([u, v], axis=1), target - base, rcond=None)
    origin = base + round(float(ab[0])) * u + round(float(ab[1])) * v
    e1 = u / np.linalg.norm(u)
    e2 = np.cross(normal, e1)
    return origin, e1, e2, normal, u, v, d


# --------------------------------------------------------------------------- sampling
def sample(grid: VolumetricGrid, channel: str, points: np.ndarray, order: int = 3) -> np.ndarray:
    """Values of ``channel`` at Cartesian ``points`` (..., 3): cubic interpolation,
    periodic for periodic grids, NaN outside non-periodic ones."""
    from scipy.ndimage import map_coordinates

    data = np.asarray(grid[channel], np.float64)
    shape = points.shape[:-1]
    idx = (points.reshape(-1, 3) - grid.origin) @ np.linalg.inv(grid.step_matrix)
    if grid.periodic:
        vals = map_coordinates(data, idx.T, order=order, mode="grid-wrap", prefilter=True)
    else:
        vals = map_coordinates(data, idx.T, order=order, mode="nearest", prefilter=True)
        outside = np.any((idx < -1e-9) | (idx > np.asarray(data.shape) - 1 + 1e-9), axis=1)
        vals[outside] = np.nan
    return vals.reshape(shape)


def compute_slice(grid: VolumetricGrid, channel: str, plane: SlicePlane,
                  repeat=(1, 1), pixel: float = 0.05, max_pixels: int = 1600) -> Slice:  # fmt: skip
    """Sample ``channel`` on ``plane`` over ``repeat`` copies of the 2D cell."""
    if channel not in grid.channels:
        raise ValueError(f"no channel {channel!r}")
    origin, e1, e2, normal, u, v, d = plane_frame(grid.cell, plane)
    ru, rv = repeat
    corners = np.array([[0, 0], [ru, 0], [ru, rv], [0, rv]], float)
    corners_xy = np.array([[c[0] * (u @ e1) + c[1] * (v @ e1),
                            c[0] * (u @ e2) + c[1] * (v @ e2)] for c in corners])  # fmt: skip
    x0, y0 = corners_xy.min(axis=0)
    x1, y1 = corners_xy.max(axis=0)
    step = max(pixel, max(x1 - x0, y1 - y0) / max_pixels)
    nx = max(2, math.ceil((x1 - x0) / step) + 1)
    ny = max(2, math.ceil((y1 - y0) / step) + 1)
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    xx, yy = np.meshgrid(xs, ys)
    pts = origin + xx[..., None] * e1 + yy[..., None] * e2
    values = sample(grid, channel, pts)
    return Slice(values=values, extent=(float(x0), float(x1), float(y0), float(y1)),
                 origin=origin, e1=e1, e2=e2, normal=normal, u=u, v=v, d_spacing=d,
                 plane=plane, channel=channel, unit=grid.units.get(channel, ""))  # fmt: skip


def atoms_on_plane(structure: Structure, sl: Slice, tolerance: float = 0.5):
    """[(symbol, (x, y), distance)] for atoms (and periodic images) within
    ``tolerance`` Å of the plane and inside the sampled rectangle."""
    pos = structure.positions
    cell = structure.cell
    x0, x1, y0, y1 = sl.extent
    shortest = max(float(min(np.linalg.norm(cell, axis=1))), 1e-6)
    reach = math.ceil(max(x1 - x0, y1 - y0) / shortest) + 1
    out = []
    symbols = structure.symbols
    for n in product(range(-reach, reach + 1), repeat=3):
        shifted = pos + np.asarray(n) @ cell
        dist = (shifted - sl.origin) @ sl.normal
        near = np.abs(dist) <= tolerance
        if not near.any():
            continue
        xy = sl.to_plane(shifted[near])
        inside = ((xy[:, 0] >= x0 - 1e-6) & (xy[:, 0] <= x1 + 1e-6)
                  & (xy[:, 1] >= y0 - 1e-6) & (xy[:, 1] <= y1 + 1e-6))  # fmt: skip
        for i, p, dd in zip(np.flatnonzero(near)[inside], xy[inside], dist[near][inside],
                            strict=True):  # fmt: skip
            out.append((symbols[i], (float(p[0]), float(p[1])), float(dd)))
    # an atom exactly on a rectangle edge appears once per image: keep unique positions
    seen, unique = set(), []
    for sym, p, dd in out:
        key = (sym, round(p[0], 4), round(p[1], 4))
        if key not in seen:
            seen.add(key)
            unique.append((sym, p, dd))
    return unique


def plane_quad(cell: np.ndarray, plane: SlicePlane, repeat=(1, 1)) -> np.ndarray:
    """Cartesian corners (4, 3) of the 2D cell(s), for drawing the plane in 3D."""
    origin, _e1, _e2, _n, u, v, _d = plane_frame(cell, plane)
    ru, rv = repeat
    return origin + np.array([np.zeros(3), ru * u, ru * u + rv * v, rv * v])


@dataclass(frozen=True)
class FittedPlane:
    """The lattice plane closest to the best plane through some atoms."""

    plane: SlicePlane
    angle: float  # degrees between the lattice plane and the best-fit plane
    farthest: float  # Å: the atom furthest from the lattice plane that was chosen
    spread: float  # Å: the atom furthest from the best-fit plane (0 for three atoms)
    #: h·f averaged over the points as they were given (not folded into 0..1): the
    #: distance, in units of d_hkl, of the plane through those very points.
    level: float = 0.0

    @property
    def text(self) -> str:
        h, k, l_ = self.plane.hkl
        note = f"({h} {k} {l_}) at {self.plane.position:.3f} d"
        if self.angle > 0.05:
            note += f", {self.angle:.1f}° from the plane through the atoms"
        return note + f"; the farthest of them is {self.farthest:.2f} Å from it"


def plane_through(structure: Structure, indices, max_index: int = 9, points=None) -> FittedPlane:
    """The lattice plane that best passes through the chosen atoms (three or more).

    ``points`` gives the positions to fit instead of the atoms' own: the periodic
    images that were clicked. Two corners of the cell are one atom, so which corner
    was meant cannot be worked out from the atom alone; with only indices every atom
    is taken at the image nearest the first, which collapses such a choice.

    A slice is a lattice plane, (h k l) at a position, so that the picture is periodic.
    The plane of best fit through the atoms (least squares) has some normal n; the
    Miller indices whose plane is closest to it are the integers nearest in direction
    to (n·a, n·b, n·c), and of those within a quarter of a degree of the best, the
    smallest are taken, so four atoms of a (1 1 0) plane give (1 1 0) and not
    (9 9 0). Atoms are taken at the periodic images nearest the first one.
    """
    from ase.geometry import find_mic

    if not structure.has_cell:
        raise ValueError("a slice needs a unit cell")
    cell = np.asarray(structure.cell, float)
    if points is not None:
        points = np.asarray(points, float).reshape(-1, 3)
        distinct = np.unique(np.round(points, 3), axis=0)
        if len(distinct) < 3:
            raise ValueError("select three or more atoms: two only fix a line")
        points = distinct
    else:
        chosen = [int(i) for i in indices]
        if len(set(chosen)) < 3:
            raise ValueError("select three or more atoms: two only fix a line")
        positions = np.asarray(structure.positions, float)[chosen]
        steps, _ = find_mic(positions - positions[0], cell, pbc=True)
        points = positions[0] + steps
    centre = points.mean(axis=0)
    _u, weights, vt = np.linalg.svd(points - centre)
    if weights[1] < 1e-6 * max(weights[0], 1e-12):
        raise ValueError("the selected atoms lie on one line, which fixes no plane")
    normal = vt[2]
    spread = float(np.abs((points - centre) @ normal).max())
    reciprocal = np.linalg.inv(cell).T  # rows a*, b*, c* (without 2 pi)
    span = range(-max_index, max_index + 1)
    hkls = np.array([(h, k, l_) for h in span for k in span for l_ in span
                     if (h, k, l_) != (0, 0, 0)])  # fmt: skip
    g = hkls @ reciprocal
    cosines = np.abs(g @ normal) / np.linalg.norm(g, axis=1)
    angles = np.degrees(np.arccos(np.clip(cosines, 0.0, 1.0)))
    near = np.flatnonzero(angles <= angles.min() + 0.25)
    size = np.abs(hkls[near]).sum(axis=1)
    best = hkls[near[np.argmin(size + 1e-3 * angles[near])]]
    lead = best[np.flatnonzero(best)[0]]
    if lead < 0:  # (h k l) and (-h -k -l) are the same plane: show the positive one
        best = -best
    fractional = points @ np.linalg.inv(cell)
    levels = fractional @ best  # h·f for every atom: equal when they share the plane
    level = float(levels.mean())
    d_hkl = 1.0 / float(np.linalg.norm(best @ reciprocal))
    return FittedPlane(
        SlicePlane(tuple(int(x) for x in best), round(level % 1.0, 4) % 1.0),
        float(angles[np.all(hkls == best, axis=1) | np.all(hkls == -best, axis=1)].min()),
        float(np.abs(levels - level).max() * d_hkl),
        spread,
        level,
    )
