"""A field drawn as a cloud (F07): direct volume rendering. Headless: this module
chooses the range, builds the transfer function and samples the grid; a backend
(:mod:`lumacryst.render.realtime.volume`) casts the rays.

**The transfer function.** A value ``v`` is scaled to ``t`` in 0…1 over the chosen
range. Its colour comes from a colour map. Its weight is ``w = t`` for a field of one
sign and ``w = |2t − 1|`` for a signed one (spin density, a density difference), whose
zero is then transparent and whose two signs get the two ends of a diverging map.
The absorption coefficient is

    sigma(v) = density · w^gamma / L

with L the mean edge of the box, so a ray crossing the whole box through the top of
the range has the optical depth ``density`` and comes out with opacity
``1 − exp(−density)``. gamma above 1 keeps the faint parts faint. The table stores the
opacity of one voxel-long step, ``1 − exp(−sigma·h)``.

**The range.** Charge densities have enormous values at the nuclei that would leave
everything else invisible, so the default top of the range is the 99.5th percentile
(of the magnitude, for signed data), not the maximum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import VolumetricGrid
from lumacryst.visual.scene import VolumeCloud

MAPS = ("inferno", "viridis", "magma", "plasma", "cividis", "Blues", "Greys")
SIGNED_MAPS = ("RdBu_r", "coolwarm", "PuOr", "seismic")
TABLE_SIZE = 256


class CloudError(ValueError):
    pass


@dataclass(frozen=True)
class CloudSettings:
    """What to draw; ``None`` (or an empty map) is chosen from the data."""

    channel: str | None = None
    colormap: str = ""
    low: float | None = None
    high: float | None = None
    #: Optical depth of a ray crossing the box where the field is at the top.
    density: float = 4.0
    gamma: float = 1.5
    max_points: int = 2_000_000


def resolve(grid: VolumetricGrid, settings: CloudSettings):
    """(channel, low, high, signed, colour map) with the defaults filled in."""
    from lumacryst.visual.isosurface import is_signed

    channel = settings.channel if settings.channel in grid.names else grid.names[0]
    values = np.asarray(grid[channel])
    signed = is_signed(values)
    low, high = settings.low, settings.high
    if signed:
        top = float(np.percentile(np.abs(values), 99.5)) or float(np.abs(values).max())
        if high is None:
            high = top
        low = -abs(high)  # symmetric, so that zero is the transparent middle
        high = abs(high)
    else:
        if low is None:
            low = float(values.min())
        if high is None:
            high = float(np.percentile(values, 99.5))
            if high <= low:
                high = float(values.max())
    if not high > low:
        raise CloudError(f"'{channel}' has the same value everywhere: there is no cloud to draw")
    choices = SIGNED_MAPS if signed else MAPS
    # a map of one sign on signed data would hide which sign is which, and the reverse
    colormap = settings.colormap if settings.colormap in choices else choices[0]
    return channel, float(low), float(high), signed, colormap


def weights(signed: bool, size: int = TABLE_SIZE) -> np.ndarray:
    t = np.linspace(0.0, 1.0, size)
    return np.abs(2 * t - 1) if signed else t


def transfer_table(colormap: str, signed: bool, density: float, gamma: float,
                   voxel: float, length: float) -> np.ndarray:  # fmt: skip
    """256 sRGBA rows: colour, and opacity over a step of ``voxel`` Å in a box of mean
    edge ``length`` Å."""
    from lumacryst.visual.colormaps import gradient

    if density < 0 or gamma <= 0 or voxel <= 0 or length <= 0:
        raise CloudError(
            "the density cannot be negative, and the contrast and the lengths must be positive"
        )
    table = np.array(gradient(colormap, TABLE_SIZE), dtype=np.float32)
    sigma = density * weights(signed) ** gamma / length
    table[:, 3] = 1.0 - np.exp(-sigma * voxel)
    return table


def opacity_through(table: np.ndarray, t: float, steps: float) -> float:
    """Opacity of a ray passing ``steps`` voxel lengths of the scaled value ``t``:
    what the ray caster must give for a uniform field (used by the validation)."""
    a = float(np.interp(t * (len(table) - 1), np.arange(len(table)), table[:, 3]))
    return 1.0 - (1.0 - a) ** steps


def sample(grid: VolumetricGrid, channel: str, max_points: int) -> np.ndarray:
    """The channel on a grid that includes both faces of the box, coarsened to at
    most about ``max_points`` points (0 = as it is)."""
    values = np.asarray(grid[channel], dtype=np.float32)
    if grid.periodic:
        values = np.pad(values, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    if not max_points or values.size <= max_points:
        return values
    from scipy.ndimage import map_coordinates

    factor = (values.size / max_points) ** (1 / 3)
    m = np.maximum(2, np.ceil(np.array(values.shape) / factor).astype(int))
    axes = [np.linspace(0, values.shape[k] - 1, m[k]) for k in range(3)]
    coords = np.meshgrid(*axes, indexing="ij")
    return map_coordinates(values, coords, order=1, mode="nearest").astype(np.float32)


def cloud_of(grid: VolumetricGrid, settings: CloudSettings | None = None,
             repeat=(1, 1, 1)) -> VolumeCloud:  # fmt: skip
    settings = settings or CloudSettings()
    channel, low, high, signed, colormap = resolve(grid, settings)
    values = sample(grid, channel, settings.max_points)
    scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
    cell = np.asarray(grid.cell, float)
    edges = np.linalg.norm(cell, axis=1)
    voxel = float(np.mean(edges / (np.array(values.shape) - 1)))
    table = transfer_table(colormap, signed, settings.density, settings.gamma, voxel,
                           float(edges.mean()))  # fmt: skip
    shifts = np.zeros((1, 3))
    if grid.periodic:
        ra, rb, rc = (max(1, int(r)) for r in repeat)
        shifts = np.array([np.array([i, j, k], float) @ cell
                           for i in range(ra) for j in range(rb) for k in range(rc)])  # fmt: skip
    return VolumeCloud(scaled, cell, np.asarray(grid.origin, float), table, shifts)


def describe(grid: VolumetricGrid, settings: CloudSettings) -> str:
    channel, low, high, signed, colormap = resolve(grid, settings)
    unit = grid.units.get(channel, "")
    through = 100 * (1 - np.exp(-settings.density))
    text = (f"Cloud of {channel}: {low:.4g} … {high:.4g} {unit}".rstrip()
            + f", colour map {colormap}. A ray through the whole box at the top of the "
            f"range is {through:.0f} % opaque.")  # fmt: skip
    if signed:
        text += " Zero is transparent; the two signs have the two ends of the map."
    return text
