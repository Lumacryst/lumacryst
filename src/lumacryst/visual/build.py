"""Build a RenderScene from data and a style (E01, E03, E09)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import DataCollection
from lumacryst.visual.elements import DEFAULT_SCHEME, covalent_radius, element_colors, vdw_radius
from lumacryst.visual.scene import (
    CameraSpec,
    CylinderBatch,
    LineSegments,
    RenderScene,
    SphereBatch,
)

STYLES = ("ball-and-stick", "space-filling", "stick")

#: Selected atoms are tinted towards this colour and drawn slightly larger.
SELECTION_COLOR = np.array([1.0, 0.62, 0.05], dtype=np.float32)
SELECTION_MIX = 0.55
SELECTION_SCALE = 1.08
#: Fixed atoms (selective dynamics) are drawn muted towards this grey.
FIXED_COLOR = np.array([0.42, 0.44, 0.48], dtype=np.float32)
FIXED_MIX = 0.45


@dataclass(frozen=True)
class Style:
    mode: str = "ball-and-stick"
    color_scheme: str = DEFAULT_SCHEME
    atom_scale: float = 0.45  # ball radius = atom_scale × covalent radius + 0.12 Å
    bond_radius: float = 0.14  # Å
    show_bonds: bool = True
    show_cell: bool = True
    show_fixed: bool = True  # draw fixed atoms muted
    cell_color: tuple[float, float, float, float] = (0.2, 0.2, 0.2, 1.0)
    background: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    projection: str = "perspective"

    def __post_init__(self):
        if self.mode not in STYLES:
            raise ValueError(f"unknown style {self.mode!r}; choose from {STYLES}")


def atom_radii(numbers: np.ndarray, style: Style) -> np.ndarray:
    if style.mode == "space-filling":
        return vdw_radius(numbers)
    if style.mode == "stick":
        return np.full(len(numbers), style.bond_radius, dtype=np.float32)
    return style.atom_scale * covalent_radius(numbers) + 0.12


def cell_edges(cell: np.ndarray) -> np.ndarray:
    """(24, 3) endpoints of the 12 unit-cell edges."""
    a, b, c = cell
    corners = {(i, j, k): i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    segs = []
    for (i, j, k), p in corners.items():
        for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            q = (i + d[0], j + d[1], k + d[2])
            if q in corners:
                segs += [p, corners[q]]
    return np.array(segs, dtype=np.float32)


def build_scene(
    data: DataCollection, style: Style | None = None, selection=None, markers=None
) -> RenderScene:
    """Build the scene.

    ``selection``: atom indices to highlight. ``markers``: an extra SphereBatch
    (role "site") such as adsorption-site markers, drawn with the atoms.
    """
    style = style or Style()
    scene = RenderScene(background=style.background)
    s = data.structure
    if s is None or len(s) == 0:
        return scene

    pos = np.asarray(s.positions, dtype=np.float32)
    numbers = np.asarray(s.numbers)
    colors = element_colors(numbers, style.color_scheme)
    radii = atom_radii(numbers, style)
    fixed = s.fixed
    if style.show_fixed and fixed.any():
        colors[fixed, :3] = (1 - FIXED_MIX) * colors[fixed, :3] + FIXED_MIX * FIXED_COLOR
    bond_colors = colors
    if selection:
        sel = np.fromiter((i for i in selection if 0 <= i < len(s)), dtype=np.int64)
        colors = colors.copy()
        colors[sel, :3] = (1 - SELECTION_MIX) * colors[sel, :3] + SELECTION_MIX * SELECTION_COLOR
        radii = radii.copy()
        radii[sel] *= SELECTION_SCALE
    scene.spheres.append(SphereBatch(pos, radii, colors, np.arange(len(s))))
    if markers is not None and len(markers):
        scene.spheres.append(markers)

    if style.show_bonds and style.mode != "space-filling" and data.bonds and len(data.bonds):
        scene.cylinders.append(_bond_cylinders(data, pos, bond_colors, style))

    if style.show_cell and s.has_cell:
        scene.lines.append(LineSegments(cell_edges(s.cell), color=style.cell_color))

    lo, hi = scene.bounds()
    center = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
    scene.camera = CameraSpec(
        center=tuple(float(x) for x in center), radius=radius, projection=style.projection
    )
    return scene


def _bond_cylinders(data, pos, colors, style) -> CylinderBatch:
    """Two-colour bonds. Bonds across a periodic boundary become two half-bonds,
    one sticking out of each atom towards the other's periodic image."""
    b = data.bonds
    i, j = b.pairs[:, 0], b.pairs[:, 1]
    shift = (b.offsets @ data.structure.cell).astype(np.float32)
    periodic = b.periodic

    # Internal bonds: one cylinder each, split in the middle.
    ii, jj = i[~periodic], j[~periodic]
    p0 = [pos[ii]]
    p1 = [pos[jj]]
    c0 = [colors[ii]]
    c1 = [colors[jj]]

    # Periodic bonds: half-bond from i towards image of j, and from j back towards i.
    ip, jp, sp = i[periodic], j[periodic], shift[periodic]
    mid_i = (pos[ip] + pos[jp] + sp) / 2
    mid_j = (pos[ip] - sp + pos[jp]) / 2
    p0 += [pos[ip], pos[jp]]
    p1 += [mid_i, mid_j]
    c0 += [colors[ip], colors[jp]]
    c1 += [colors[ip], colors[jp]]

    p0a, p1a = np.concatenate(p0), np.concatenate(p1)
    r = np.full(len(p0a), style.bond_radius, dtype=np.float32)
    return CylinderBatch(p0a, p1a, r, np.concatenate(c0), np.concatenate(c1))
