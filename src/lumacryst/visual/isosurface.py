"""Isosurfaces of volumetric data (F01, F04, F09). Headless: marching cubes via
scikit-image, returning triangle meshes in Cartesian coordinates (Å).

Periodic grids are padded by one wrapped plane along each axis, so surfaces close
across cell faces instead of stopping one grid step short. Large grids are sampled
with a coarser step (``max_points``) to keep the viewport responsive; the path tracer
can ask for the full grid.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import VolumetricGrid

#: VESTA-like colours: yellow for positive, cyan for negative lobes.
POSITIVE_COLOR = (0.98, 0.82, 0.12)
NEGATIVE_COLOR = (0.12, 0.72, 0.98)


@dataclass(frozen=True)
class IsoSettings:
    """What to draw. ``None`` fields are chosen from the data (see :func:`resolve`)."""

    channel: str | None = None
    level: float | None = None
    signed: bool | None = None  # also draw the -level surface
    opacity: float = 0.6
    positive_color: tuple[float, float, float] = POSITIVE_COLOR
    negative_color: tuple[float, float, float] = NEGATIVE_COLOR
    max_points: int = 3_000_000  # grid points used for the viewport (0 = full grid)
    #: F06: paint the surface with the value of another channel of the same grid --
    #: the potential on a density surface, say. None keeps the flat colour.
    color_by: str | None = None
    color_map: str = "viridis"
    color_low: float | None = None
    color_high: float | None = None


@dataclass
class IsoMesh:
    vertices: np.ndarray  # (N, 3) float32, Å
    faces: np.ndarray  # (M, 3) int32
    normals: np.ndarray  # (N, 3) float32, unit, pointing out of the enclosed region

    def __len__(self) -> int:
        return len(self.faces)

    @classmethod
    def empty(cls) -> IsoMesh:
        return cls(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32),
                   np.zeros((0, 3), np.float32))  # fmt: skip

    def area(self) -> float:
        v = self.vertices.astype(np.float64)[self.faces]
        return float(
            0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum()
        )


def default_channel(grid: VolumetricGrid) -> str:
    return grid.names[0]


def is_signed(values: np.ndarray) -> bool:
    """True when the data has substantial positive *and* negative parts (spin density,
    density differences)."""
    hi, lo = float(np.max(values)), float(np.min(values))
    scale = max(abs(hi), abs(lo))
    return scale > 0 and hi > 0.05 * scale and lo < -0.05 * scale


def default_level(grid: VolumetricGrid, channel: str) -> float:
    """A reasonable first level; users refine it with the slider."""
    values = grid[channel]
    if grid.kind == "elf":
        return 0.75  # the customary ELF value for bonds and lone pairs
    if is_signed(values):
        return 0.15 * float(np.max(np.abs(values)))
    if grid.kind == "potential":
        return float(np.mean(values))
    # Densities: enclose roughly the densest 15 % of the cell.
    return float(np.percentile(values, 85))


def resolve(grid: VolumetricGrid, settings: IsoSettings) -> tuple[str, float, bool]:
    """(channel, level, signed) with defaults filled in."""
    channel = settings.channel if settings.channel in grid.channels else default_channel(grid)
    level = settings.level if settings.level is not None else default_level(grid, channel)
    signed = settings.signed if settings.signed is not None else is_signed(grid[channel])
    return channel, float(level), bool(signed)


def level_range(grid: VolumetricGrid, channel: str) -> tuple[float, float]:
    """Useful slider range for a channel: from the smallest to the largest |value|."""
    values = grid[channel]
    if is_signed(values):
        return 0.0, float(np.max(np.abs(values)))
    return float(np.min(values)), float(np.max(values))


def sampling_step(shape: tuple[int, int, int], max_points: int) -> int:
    if max_points <= 0:
        return 1
    n = int(np.prod(shape))
    return max(1, int(np.ceil((n / max_points) ** (1 / 3))))


class IsosurfaceUnavailable(RuntimeError):
    """scikit-image cannot be used in this installation (see :func:`_marching_cubes`)."""


_HELP = (
    "Isosurfaces need scikit-image, and the copy installed here cannot run with this "
    "version of NumPy (it was built against another one). Everything else works.\n\n"
    "To fix it, in the environment that runs LumaCryst:\n"
    "    pip install --force-reinstall --no-cache-dir scikit-image\n"
    "or, if you installed with conda:\n"
    "    conda install -c conda-forge scikit-image numpy"
)


def _marching_cubes():
    """skimage's marching cubes, or a clear message about how to fix the install.

    Mixing conda and pip often leaves a scikit-image compiled against a different
    NumPy, which fails with "numpy.dtype size changed" the first time it is imported.
    That is not a bug in the structure or the file, so it must not look like one.
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError as e:
        raise IsosurfaceUnavailable(
            "Isosurfaces need scikit-image, which is not installed here:\n\n"
            "    pip install scikit-image"
        ) from e
    except ValueError as e:  # the NumPy ABI mismatch above
        raise IsosurfaceUnavailable(_HELP) from e
    return marching_cubes


def available() -> bool:
    """True when isosurfaces can be built in this installation."""
    try:
        _marching_cubes()
    except IsosurfaceUnavailable:
        return False
    return True


def isosurface(grid: VolumetricGrid, channel: str, level: float, step: int = 1) -> IsoMesh:
    """Triangle mesh of ``channel == level``. Normals point towards lower values for a
    positive level and towards higher values for a negative one, i.e. out of the lobe."""
    marching_cubes = _marching_cubes()

    data = np.asarray(grid[channel], np.float32)
    n = np.asarray(data.shape)
    if step > 1:
        data = data[::step, ::step, ::step]
    m = np.asarray(data.shape)  # sampled points per axis
    if grid.periodic:
        data = np.pad(data, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    if not (data.min() < level < data.max()):
        return IsoMesh.empty()
    import warnings

    with warnings.catch_warnings():  # skimage 0.26 sets array.shape (deprecated in NumPy 2.5)
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            verts, faces, normals, _ = marching_cubes(data, level=level,
                                                      allow_degenerate=False)  # fmt: skip
        except ValueError as e:
            if "dtype size changed" in str(e) or "binary incompatibility" in str(e):
                raise IsosurfaceUnavailable(_HELP) from e
            raise

    # Sampled index -> original grid index. With a step that does not divide the grid,
    # the last (wrapped) interval is shorter; map it piecewise so the surface still
    # meets its periodic image exactly.
    idx = verts.astype(np.float64)
    if step > 1:
        last = m - 1
        full = n if grid.periodic else (n - 1)
        tail = (full - last * step).astype(float)
        idx = np.where(idx <= last, idx * step, last * step + (idx - last) * tail)
    pos = grid.to_cartesian(idx)

    # Normals: marching cubes gives gradient-descent directions in index space.
    lin = grid.step_matrix * (step if step > 1 else 1)
    nrm = normals.astype(np.float64) @ np.linalg.inv(lin).T
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    if level < 0:  # the lobe is the region below the level: point out of it
        nrm = -nrm
    # Wind every triangle counter-clockwise around its outward normal, so renderers
    # treat the outside as the front face (skimage's winding depends on conventions).
    v = pos[faces]
    face_n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    flip = np.einsum("ij,ij->i", face_n, nrm[faces].sum(axis=1)) < 0
    faces = faces.astype(np.int32)
    faces[flip] = faces[flip][:, ::-1]
    return IsoMesh(pos.astype(np.float32), faces, nrm.astype(np.float32))


def isosurfaces(grid: VolumetricGrid, settings: IsoSettings, full: bool = False):
    """``[(IsoMesh, rgba), ...]`` for the settings: the +level surface and, for signed
    data, the -level surface."""
    channel, level, signed = resolve(grid, settings)
    step = 1 if full else sampling_step(grid.shape, settings.max_points)
    out = []
    levels = (
        [(abs(level), settings.positive_color)] if signed else [(level, settings.positive_color)]
    )
    if signed and level != 0:
        levels.append((-abs(level), settings.negative_color))
    for lv, rgb in levels:
        mesh = isosurface(grid, channel, lv, step)
        if len(mesh):
            out.append((mesh, (*rgb, float(settings.opacity))))
    return out


_cache: OrderedDict = OrderedDict()
_CACHE_SIZE = 8


def cached_isosurfaces(grid: VolumetricGrid, settings: IsoSettings, full: bool = False):
    """:func:`isosurfaces`, memoised: scenes are rebuilt on every selection or style
    change, but surfaces only change with the grid or the iso settings."""
    key = (id(grid), settings, full)
    hit = _cache.get(key)
    if hit is not None and hit[0] is grid:
        _cache.move_to_end(key)
        return hit[1]
    result = isosurfaces(grid, settings, full)
    _cache[key] = (grid, result)
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return result


# ---------------------------------------------------- F06: painted by a second field
def sample_field(grid: VolumetricGrid, channel: str, points: np.ndarray) -> np.ndarray:
    """A grid channel read at arbitrary Cartesian points, wrapping periodically.

    Trilinear, in fractional coordinates, so it works in any cell and not only an
    orthogonal one. This is how an isosurface of one field gets the value of
    another at each of its vertices (F06): the electrostatic potential on a density
    surface, or the ELF on a charge surface.
    """
    if channel not in grid.channels:
        raise KeyError(f"this grid has no channel {channel!r}; it has {', '.join(grid.names)}")
    values = np.asarray(grid.channels[channel], float)
    shape = np.array(values.shape, float)
    cell = np.asarray(grid.cell, float)
    origin = np.asarray(grid.origin, float)

    fractional = (np.atleast_2d(np.asarray(points, float)) - origin) @ np.linalg.pinv(cell)
    if grid.periodic:
        fractional = fractional - np.floor(fractional)
    else:
        fractional = np.clip(fractional, 0.0, 1.0 - 1e-9)
    coordinate = fractional * shape

    low = np.floor(coordinate).astype(int)
    frac = coordinate - low
    out = np.zeros(len(coordinate))
    for corner in range(8):
        offsets = np.array([(corner >> k) & 1 for k in range(3)])
        index = low + offsets
        index %= np.array(values.shape, int)  # wrap: the grid repeats
        weight = np.prod(np.where(offsets == 1, frac, 1.0 - frac), axis=1)
        out += weight * values[index[:, 0], index[:, 1], index[:, 2]]
    return out


def paint(
    mesh: IsoMesh,
    grid: VolumetricGrid,
    channel: str,
    colormap: str = "viridis",
    low: float | None = None,
    high: float | None = None,
    opacity: float = 1.0,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Per-vertex colours for ``mesh`` from another channel of the same grid (F06).

    Returns ``(colors, (low, high))``: the range is given back because a colour bar
    without one is decoration, and because the caller usually wants to keep it fixed
    while the level is changed.
    """
    from lumacryst.visual.colormaps import colors_for, limits

    values = sample_field(grid, channel, mesh.vertices)
    if len(values) == 0:
        return np.zeros((0, 4), np.float32), (0.0, 0.0)
    given = None if (low is None or high is None) else (float(low), float(high))
    lo, hi = limits(values, colormap, given)
    colors = np.asarray(colors_for(values, colormap, (lo, hi)), np.float32).copy()
    colors[:, 3] = float(opacity)  # the surface keeps the transparency it was given
    return colors, (float(lo), float(hi))
