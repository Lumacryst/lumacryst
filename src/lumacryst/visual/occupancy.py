"""Drawing partly occupied and mixed sites as pie spheres (E14).

A site shared by two elements, or one that is partly empty, is drawn as a sphere
cut into wedges around the vertical axis, one per element, with the empty fraction
left pale — the way VESTA shows disorder. The wedges are ordinary meshes, so no
shader work is needed and the path tracer draws them too.
"""

from __future__ import annotations

import numpy as np

from lumacryst.visual.scene import MeshBatch

#: The unoccupied fraction of a site.
VACANCY_COLOR = (0.82, 0.82, 0.84, 1.0)
#: Beyond this many wedges the sites are drawn as plain spheres instead.
MAX_WEDGES = 4000
SEGMENTS = 10  # steps around the wedge
RINGS = 12  # steps from pole to pole


def wedge(center, radius: float, phi0: float, phi1: float, segments: int = SEGMENTS,
          rings: int = RINGS):  # fmt: skip
    """Vertices, faces and normals of one slice of a sphere between two angles."""
    phis = np.linspace(phi0, phi1, max(2, segments))
    thetas = np.linspace(0.0, np.pi, max(3, rings))
    sin_t, cos_t = np.sin(thetas), np.cos(thetas)
    # curved surface
    x = np.outer(np.cos(phis), sin_t)
    y = np.outer(np.sin(phis), sin_t)
    z = np.broadcast_to(cos_t, x.shape)
    shell = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    faces = []
    n_t = len(thetas)
    for i in range(len(phis) - 1):
        for j in range(n_t - 1):
            a = i * n_t + j
            b = a + n_t
            faces += [[a, b, a + 1], [b, b + 1, a + 1]]
    vertices = [shell]
    normals = [shell.copy()]
    offset = len(shell)
    # the two flat sides, each a half-disc through the poles
    for phi, sign in ((phi0, -1.0), (phi1, 1.0)):
        rim = np.stack([np.cos(phi) * sin_t, np.sin(phi) * sin_t, cos_t], axis=-1)
        centre = np.zeros((1, 3))
        side = np.concatenate([centre, rim])
        normal = np.array([-np.sin(phi), np.cos(phi), 0.0]) * sign
        for j in range(len(rim) - 1):
            a, b = offset + 1 + j, offset + 2 + j
            faces.append([offset, a, b] if sign > 0 else [offset, b, a])
        vertices.append(side)
        normals.append(np.broadcast_to(normal, side.shape).copy())
        offset += len(side)
    v = np.concatenate(vertices) * float(radius) + np.asarray(center, float)
    return (
        v.astype(np.float32),
        np.array(faces, np.int32),
        np.concatenate(normals).astype(np.float32),
    )


def site_meshes(positions, radii, sites, colors_for_symbol) -> list[MeshBatch]:
    """Pie spheres for the given sites: one mesh per colour.

    ``positions`` and ``radii`` are per drawn atom; ``sites`` maps the index of a
    drawn atom to its :class:`~lumacryst.io.occupancy.Site`.
    """
    if not sites:
        return []
    pieces: dict[tuple, list] = {}
    wedges = sum(len(site.species) + (1 if site.is_partial else 0) for site in sites.values())
    if wedges > MAX_WEDGES:
        return []
    for index, site in sites.items():
        start = 0.0
        shares = [(sym, frac) for sym, frac in site.species]
        if site.is_partial:
            shares.append(("", max(0.0, 1.0 - site.total)))
        total = sum(f for _, f in shares) or 1.0
        for symbol, fraction in shares:
            if fraction <= 1e-6:
                continue
            end = start + 2 * np.pi * fraction / total
            colour = tuple(colors_for_symbol(symbol)) if symbol else VACANCY_COLOR
            pieces.setdefault(colour, []).append(
                wedge(positions[index], float(radii[index]), start, end)
            )
            start = end
    out = []
    for colour, parts in pieces.items():
        vertices, faces, normals, offset = [], [], [], 0
        for v, f, n in parts:
            vertices.append(v)
            faces.append(f + offset)
            normals.append(n)
            offset += len(v)
        out.append(MeshBatch(np.concatenate(vertices), np.concatenate(faces),
                             np.concatenate(normals), colour, role="occupancy"))  # fmt: skip
    return out
