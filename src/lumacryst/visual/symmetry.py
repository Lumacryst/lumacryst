"""Symmetry elements as things to draw (C04).

Axes are lines through the cell, coloured by their order (2 blue, 3 green, 4
orange, 6 red; screw axes dashed in the colour of their order, rotoinversion axes
purple). Mirror planes are translucent blue sheets and glide planes translucent
amber ones. Inversion centres are small dark spheres. The colours are the ones a
reader of International Tables diagrams would guess at, and :data:`LEGEND` holds
them for the window that explains the picture.

Finding the elements is a few hundred milliseconds for a cubic group, so the result
is kept per structure and tolerance; turning the camera or changing a colour does
not search again.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

from lumacryst.visual.scene import LineSegments, MeshBatch, SphereBatch

AXIS_COLORS = {
    2: (0.15, 0.40, 0.90, 1.0),
    3: (0.15, 0.65, 0.30, 1.0),
    4: (0.95, 0.55, 0.10, 1.0),
    6: (0.85, 0.15, 0.20, 1.0),
}
ROTOINVERSION_COLOR = (0.55, 0.25, 0.75, 1.0)
MIRROR_COLOR = (0.30, 0.55, 0.95, 0.22)
GLIDE_COLOR = (0.95, 0.70, 0.15, 0.22)
INVERSION_COLOR = (0.12, 0.12, 0.12, 1.0)
LEGEND = {
    "2": AXIS_COLORS[2], "3": AXIS_COLORS[3], "4": AXIS_COLORS[4], "6": AXIS_COLORS[6],
    "screw": (0.4, 0.4, 0.4, 1.0), "rotoinversion": ROTOINVERSION_COLOR,
    "mirror": (*MIRROR_COLOR[:3], 1.0), "glide": (*GLIDE_COLOR[:3], 1.0),
    "inversion": INVERSION_COLOR,
}  # fmt: skip

_CACHE: OrderedDict = OrderedDict()


def _found(structure, tol: float):
    from lumacryst.analysis.symmetry_elements import elements

    atoms = structure.to_ase()
    key = (atoms.cell.array.round(6).tobytes(), atoms.positions.round(5).tobytes(),
           atoms.numbers.tobytes(), round(float(tol), 8))  # fmt: skip
    if key not in _CACHE:
        _CACHE[key] = elements(atoms, symprec=tol)
        while len(_CACHE) > 8:
            _CACHE.popitem(last=False)
    _CACHE.move_to_end(key)
    return _CACHE[key]


def symmetry_scene(structure, kinds, tol: float = 1e-3):
    """(lines, meshes, spheres, warning) for the chosen kinds of element."""
    from lumacryst.analysis.symmetry_elements import (
        SymmetryElementError,
        axis_segment,
        inside_cell,
        plane_patch,
    )

    kinds = set(kinds)
    lines: list[LineSegments] = []
    meshes: list[MeshBatch] = []
    spheres: list[SphereBatch] = []
    try:
        found = _found(structure, tol)
    except SymmetryElementError as e:
        return lines, meshes, spheres, str(e)
    cell = np.asarray(structure.cell, float)
    size = float(np.cbrt(abs(np.linalg.det(cell)))) or 1.0
    by_style: dict[tuple, list] = {}
    points = []
    for e in found:
        if e.group not in kinds:
            continue
        if e.kind == "inversion":
            if inside_cell(cell, e.point):
                points.append(e.point)
            continue
        if e.kind in ("mirror", "glide"):
            poly = plane_patch(cell, e)
            if len(poly) < 3:
                continue
            normal = np.cross(poly[1] - poly[0], poly[2] - poly[0])
            normal /= np.linalg.norm(normal) or 1.0
            faces = np.array([[0, i, i + 1] for i in range(1, len(poly) - 1)])
            color = MIRROR_COLOR if e.kind == "mirror" else GLIDE_COLOR
            meshes.append(MeshBatch(poly, faces, np.tile(normal, (len(poly), 1)), color,
                                    role="symmetry-plane"))  # fmt: skip
            continue
        seg = axis_segment(cell, e)
        if seg is None:
            continue
        if e.kind == "rotoinversion":
            style = (ROTOINVERSION_COLOR, False)
        else:
            style = (AXIS_COLORS.get(e.order, AXIS_COLORS[2]), e.kind == "screw")
        by_style.setdefault(style, []).extend(seg)
    for (color, dashed), pts in by_style.items():
        lines.append(LineSegments(np.asarray(pts), color=color, width=3.0, dashed=dashed))
    if points:
        pts = np.unique(np.round(np.asarray(points), 6), axis=0)
        r = 0.035 * size
        spheres.append(SphereBatch(pts, np.full(len(pts), r), np.tile(INVERSION_COLOR,
                                   (len(pts), 1)), np.arange(len(pts)), role="marker"))  # fmt: skip
    return lines, meshes, spheres, ""
