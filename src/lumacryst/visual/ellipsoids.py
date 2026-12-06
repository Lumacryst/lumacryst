"""Thermal ellipsoids as drawable meshes (E08).

An anisotropic displacement tensor is drawn as the surface enclosing a chosen share
of the atom's displacement distribution: a unit sphere scaled by the square roots of
the tensor's eigenvalues and turned onto its eigenvectors. Flattened means loose in
a plane, cigar-shaped means loose along one direction, and enormous usually means
the site assignment is wrong.

They are meshes rather than a new primitive, so the path tracer and every export
draw them with no idea they are anything but geometry -- the same choice the pie
spheres of E14 made, and for the same reason.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

#: Subdivision of the sphere each ellipsoid is made from. Two is 320 triangles,
#: which is smooth enough at the size an ellipsoid is drawn and cheap enough for a
#: few hundred atoms.
DETAIL = 2
#: Atoms past which ellipsoids are not drawn: the mesh is per atom, and a refined
#: structure with displacement parameters is never this large anyway.
MAX_ELLIPSOIDS = 2000


def meshes(structure, adps, probability: float = 0.5, detail: int = DETAIL,
           scheme: str = "jmol", opacity: float = 1.0):  # fmt: skip
    """One :class:`MeshBatch` per element, holding that element's ellipsoids (E08).

    Batched per element rather than per atom so a structure with a few hundred sites
    is a handful of meshes rather than a few hundred, which is what keeps it drawing
    at speed.
    """
    from lumacryst.analysis.adp import AdpError, ellipsoid_axes
    from lumacryst.render.export.mesh3d import icosphere
    from lumacryst.visual.elements import element_colors
    from lumacryst.visual.scene import MeshBatch

    numbers = np.asarray(structure.numbers, int)
    positions = np.asarray(structure.positions, float)
    tensors = np.asarray(adps.tensors, float)
    count = min(len(numbers), len(tensors))
    if count == 0:
        return []
    if count > MAX_ELLIPSOIDS:
        raise ValueError(
            f"{count} ellipsoids is more than this draws ({MAX_ELLIPSOIDS}); a "
            "refined structure with displacement parameters is rarely so large"
        )

    unit, faces = icosphere(detail)
    colors = np.asarray(element_colors(numbers, scheme), float)
    if colors.shape[1] == 3:
        colors = np.hstack([colors, np.ones((len(colors), 1))])

    per_element: dict[int, list] = {}
    skipped = 0
    for index in range(count):
        try:
            radii, rotation = ellipsoid_axes(tensors[index], probability)
        except AdpError:
            skipped += 1  # a site with no real ellipsoid is left out, not faked
            continue
        vertices = (unit * radii) @ rotation.T + positions[index]
        # the normal of a scaled sphere is not the scaled normal: it transforms with
        # the inverse transpose, or a flattened ellipsoid lights as if it were round
        normals = (unit / radii) @ rotation.T
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        per_element.setdefault(int(numbers[index]), []).append(
            (vertices, normals, faces, colors[index])
        )

    out = []
    for number, pieces in per_element.items():
        vertices = np.concatenate([p[0] for p in pieces])
        normals = np.concatenate([p[1] for p in pieces])
        n = len(pieces[0][0])
        all_faces = np.concatenate([pieces[i][2] + n * i for i in range(len(pieces))])
        rgba = pieces[0][3]
        out.append(
            MeshBatch(
                vertices,
                all_faces,
                normals,
                (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(opacity)),
                role="ellipsoid",
            )
        )
        log.debug("element %d: %d ellipsoids", number, len(pieces))
    if skipped:
        log.info("%d site(s) had no real ellipsoid and were left out", skipped)
    return out
