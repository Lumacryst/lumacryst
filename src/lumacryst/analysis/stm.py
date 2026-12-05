"""Simulated STM images in the Tersoff–Hamann approximation (H08).

A scanning tunnelling microscope does not image atoms; it images the local density of
states at the tip. Tersoff and Hamann (*Phys. Rev. B* 31, 805 (1985)) showed that for
an s-wave tip the tunnelling current is proportional to the sample's local density of
states at the tip position, integrated over the bias window. In practice that integral
is what a DFT code writes out as a partial charge density — VASP's PARCHG over an
energy window, or the equivalent cube file — so an STM image is a projection of that
grid, taken in one of the two ways a real microscope is operated:

* **constant height.** The tip is held at a fixed height and the current is recorded:
  the image is the density on a plane. Quick, and what most published simulated images
  are, but it diverges from experiment over tall features.
* **constant current.** The feedback loop holds the current fixed and records the
  height: the image is the surface on which the density equals a chosen value, found
  here by interpolating
  along the surface normal between grid planes. This is how a microscope is actually
  operated, and it is the mode to compare with a measurement.

Heights are measured from the topmost atom of the slab rather than from the cell
origin, because that is the number an experimentalist means by tip height, and because
a slab's position in its cell is arbitrary.

What this cannot do: an s-wave tip is an approximation (a d-wave tip changes the
corrugation), the bias window is whatever the charge density was written with, and
nothing here knows about tip-sample interaction or the real tip's shape. The image is
a projection of a density, which is a useful thing and not a micrograph.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

#: How the tip is driven.
MODES = {
    "current": "Constant current — the height at which the density reaches a value",
    "height": "Constant height — the density on a plane",
}
#: Default tip height above the topmost atom, in Å.
DEFAULT_HEIGHT = 2.5
#: Default density contour for constant-current mode, in e/Å³.
DEFAULT_DENSITY = 1e-4


class STMError(Exception):
    """Raised when an image cannot be formed, with the reason in words."""


@dataclass
class Image:
    """A simulated STM image: a 2D array over the surface, and what made it."""

    values: np.ndarray
    mode: str = "current"
    #: The in-plane lattice vectors the image spans, so it can be drawn to scale.
    plane: np.ndarray = None  # type: ignore[assignment]
    height: float = 0.0
    density: float = 0.0
    channel: str = ""
    units: str = ""

    def __post_init__(self):
        self.values = np.asarray(self.values, float)
        if self.plane is None:
            self.plane = np.eye(2, 3)
        self.plane = np.asarray(self.plane, float).reshape(2, 3)

    @property
    def corrugation(self) -> float:
        """Peak-to-trough of the image: the Å of height, or the range of density."""
        finite = self.values[np.isfinite(self.values)]
        return float(finite.max() - finite.min()) if finite.size else 0.0

    def describe(self) -> str:
        if self.mode == "current":
            return (
                f"Constant current at {self.density:.3g} e/Å³: corrugation {self.corrugation:.3f} Å"
            )
        return (
            f"Constant height {self.height:.2f} Å above the surface: density "
            f"{np.nanmin(self.values):.3g} to {np.nanmax(self.values):.3g} {self.units or 'e/Å³'}"
        )


def _surface_height(grid, structure) -> float:
    """The height of the topmost atom, measured along the grid's c axis."""
    if structure is None or not len(structure):
        return 0.0
    normal = np.asarray(grid.cell, float)[2]
    length = float(np.linalg.norm(normal))
    if length <= 0:
        raise STMError("the grid has no third axis to scan along")
    unit = normal / length
    positions = np.asarray(
        structure.positions if hasattr(structure, "positions") else structure.get_positions(),
        float,
    )
    return float((positions @ unit).max())


def _column_heights(grid) -> np.ndarray:
    """The height of each grid plane along c, measured from the grid origin."""
    shape = grid.shape
    normal = np.asarray(grid.cell, float)[2]
    length = float(np.linalg.norm(normal))
    count = shape[2]
    divisor = count if grid.periodic else max(count - 1, 1)
    return np.arange(count, dtype=float) * (length / divisor)


def image(grid, structure=None, mode: str = "current", channel: str | None = None,
          height: float = DEFAULT_HEIGHT, density: float = DEFAULT_DENSITY) -> Image:  # fmt: skip
    """Form an STM image from a charge-density grid (H08).

    ``height`` is measured above the topmost atom; ``density`` is the contour the
    constant-current mode follows.
    """
    if mode not in MODES:
        raise STMError(f"unknown mode {mode!r}; use current or height")
    if grid is None:
        raise STMError(
            "a simulated STM image is a projection of a partial charge density: open a "
            "PARCHG (or a cube file of the charge in the bias window) first"
        )
    name = channel or grid.names[0]
    if name not in grid.channels:
        raise STMError(f"this grid has no channel called {name!r}")
    field = np.asarray(grid[name], float)
    if field.ndim != 3:
        raise STMError("the grid is not three-dimensional")
    plane = np.asarray(grid.cell, float)[:2]
    heights = _column_heights(grid)
    surface = _surface_height(grid, structure)
    origin = float(
        np.dot(
            np.asarray(grid.origin, float),
            np.asarray(grid.cell, float)[2]
            / max(float(np.linalg.norm(np.asarray(grid.cell, float)[2])), 1e-12),
        )
    )

    if mode == "height":
        wanted = surface + float(height) - origin
        values = _interpolate_plane(field, heights, wanted, grid.periodic)
        return Image(values=values, mode="height", plane=plane, height=float(height),
                     channel=name, units=grid.units.get(name, ""))  # fmt: skip

    if density <= 0:
        raise STMError("the density contour must be positive")
    values = _contour_heights(field, heights, float(density))
    # report the height above the topmost atom, which is what a tip height means
    values = values + origin - surface
    return Image(values=values, mode="current", plane=plane, density=float(density),
                 channel=name, units="Å")  # fmt: skip


def _interpolate_plane(field: np.ndarray, heights: np.ndarray, wanted: float,
                       periodic: bool) -> np.ndarray:  # fmt: skip
    """The field on a plane at ``wanted``, interpolated between grid planes."""
    span = heights[-1] - heights[0]
    step = heights[1] - heights[0] if len(heights) > 1 else 1.0
    if periodic:
        wanted = float(wanted % (span + step))
    elif not heights[0] - 1e-9 <= wanted <= heights[-1] + 1e-9:
        raise STMError(
            f"a plane at {wanted:.2f} Å is outside the grid "
            f"({heights[0]:.2f} to {heights[-1]:.2f} Å). Ask for a smaller tip height, "
            "or use a charge density with more vacuum above the slab."
        )
    below = int(np.searchsorted(heights, wanted, side="right") - 1)
    below = max(0, min(below, len(heights) - 1))
    above = (below + 1) % len(heights) if periodic else min(below + 1, len(heights) - 1)
    lower, upper = heights[below], heights[below] + step
    weight = 0.0 if upper <= lower else float((wanted - lower) / (upper - lower))
    return (1.0 - weight) * field[:, :, below] + weight * field[:, :, above]


def _contour_heights(field: np.ndarray, heights: np.ndarray, density: float) -> np.ndarray:
    """For each column, the highest place where the field falls through ``density``.

    Scanning from the top down finds the outermost surface, which is the one a tip
    meets; linear interpolation between the two straddling planes gives sub-grid
    heights, so the corrugation is not quantised to the grid spacing.
    """
    nx, ny, nz = field.shape
    out = np.full((nx, ny), np.nan)
    step = heights[1] - heights[0] if len(heights) > 1 else 1.0
    for k in range(nz - 2, -1, -1):
        here, above = field[:, :, k], field[:, :, k + 1]
        crossing = (here >= density) & (above < density) & np.isnan(out)
        if not crossing.any():
            continue
        gap = here - above
        fraction = np.where(np.abs(gap) > 0, (here - density) / np.where(gap == 0, 1.0, gap), 0.0)
        out = np.where(crossing, heights[k] + np.clip(fraction, 0.0, 1.0) * step, out)
    if np.isnan(out).all():
        raise STMError(
            f"the density never falls through {density:.3g} e/Å³ anywhere above the "
            "surface. Try a larger contour value."
        )
    if np.isnan(out).any():
        # columns over a hole: fill with the lowest height found, so the image is whole
        out = np.where(np.isnan(out), np.nanmin(out), out)
    return out
