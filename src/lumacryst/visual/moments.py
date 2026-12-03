"""Magnetic-moment arrows through the atoms (E07, moments part).

Each arrow is centred on its atom (as in VESTA), along the moment, with a length
proportional to its size: a cylinder shaft plus a cone head. By default the scale makes
the largest arrow stick out 0.7 Å on both sides of its atom. Collinear moments are
vermillion when up (along +z, VASP's collinear axis) and blue when down; non-collinear
ones shade from blue to vermillion with their z component.
"""

from __future__ import annotations

import numpy as np

from lumacryst.visual.scene import CylinderBatch, MeshBatch

UP = np.array([0.84, 0.37, 0.0, 1.0], dtype=np.float32)  # Okabe-Ito vermillion
DOWN = np.array([0.0, 0.45, 0.70, 1.0], dtype=np.float32)  # Okabe-Ito blue
NEUTRAL = np.array([0.45, 0.45, 0.45, 1.0], dtype=np.float32)
SHAFT = 0.07  # Å
HEAD = 0.18  # Å
OUTSIDE = 0.7  # Å the largest arrow reaches beyond its atom on each side


def display_moments(data) -> tuple[np.ndarray, bool] | None:
    """(N, 3) moments to draw and whether they are collinear: final moments of a run,
    else initial moments stored in the structure; None when there are none."""
    m = getattr(data, "magnetism", None)
    if m is not None and len(m) == len(data.structure):
        return m.moments, m.collinear
    from lumacryst.analysis.magnetic_order import moments

    start = moments(data.structure) if data.structure is not None else None
    if start is None:
        return None
    vec = np.zeros((len(start), 3))
    vec[:, 2] = start
    return vec, True


def auto_scale(moments: np.ndarray, radii: np.ndarray, threshold: float) -> float:
    """Å per μB so that the largest arrow sticks out ``OUTSIDE`` on each side."""
    size = np.linalg.norm(moments, axis=1)
    if size.max(initial=0) < threshold:
        return 0.0
    k = int(np.argmax(size))
    return (2 * (radii[k] + OUTSIDE)) / size[k]


def arrows(positions: np.ndarray, atom: np.ndarray, moments: np.ndarray, collinear: bool,
           radii: np.ndarray, scale: float | None = None,
           threshold: float = 0.1) -> tuple[CylinderBatch | None, list[MeshBatch]]:  # fmt: skip
    """Shafts and heads for the displayed atoms (``atom``: index of each display
    instance into ``moments`` and ``radii``)."""
    if scale is None:
        scale = auto_scale(moments, radii, threshold)
    vec = moments[atom]
    size = np.linalg.norm(vec, axis=1)
    keep = size >= threshold
    if not keep.any() or scale <= 0:
        return None, []
    pos, vec, size = positions[keep], vec[keep], size[keep]
    d = vec / size[:, None]
    length = scale * size
    head = np.clip(0.3 * length, 0.18, 0.5)
    tail = pos - d * (length / 2)[:, None]
    tip = pos + d * (length / 2)[:, None]
    base = tip - d * head[:, None]
    colors = _colors(d, collinear)
    shafts = CylinderBatch(tail, base, np.full(len(pos), SHAFT), colors, colors)
    meshes = []
    for rgba in np.unique(colors, axis=0):
        sel = np.all(colors == rgba, axis=1)
        verts, faces, normals = _cones(base[sel], d[sel], head[sel], HEAD)
        meshes.append(MeshBatch(verts, faces, normals, tuple(float(x) for x in rgba),
                                role="arrow"))  # fmt: skip
    return shafts, meshes


def _colors(d: np.ndarray, collinear: bool) -> np.ndarray:
    z = d[:, 2]
    if collinear:
        return np.where((z >= 0)[:, None], UP, DOWN).astype(np.float32)
    t = np.round((z + 1) / 2 * 4) / 4  # five shades, so heads can share meshes
    lo = NEUTRAL + (DOWN - NEUTRAL) * (1 - 2 * t)[:, None]
    hi = NEUTRAL + (UP - NEUTRAL) * (2 * t - 1)[:, None]
    return np.where((t < 0.5)[:, None], lo, hi).astype(np.float32)


def _cones(base: np.ndarray, axis: np.ndarray, height: np.ndarray, radius: float, n: int = 18):
    """Closed cones (side + base disc) standing on ``base`` along unit ``axis``."""
    helper = np.where(np.abs(axis[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(axis, u)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radial = (np.cos(phi)[None, :, None] * u[:, None, :]
              + np.sin(phi)[None, :, None] * v[:, None, :])  # (C, n, 3)  # fmt: skip
    ring = base[:, None, :] + radius * radial
    apex = base + axis * height[:, None]
    # side normals: perpendicular to the slant, pointing out
    side_n = height[:, None, None] * radial + radius * axis[:, None, :]
    side_n /= np.linalg.norm(side_n, axis=2, keepdims=True)
    verts, normals, faces = [], [], []
    offset = 0
    for c in range(len(base)):
        # side: ring vertices + one apex per segment (with the segment's normal)
        nxt = (np.arange(n) + 1) % n
        mid_n = side_n[c] + side_n[c][nxt]
        mid_n /= np.linalg.norm(mid_n, axis=1, keepdims=True)
        v_side = np.vstack([ring[c], np.repeat(apex[c][None], n, axis=0)])
        n_side = np.vstack([side_n[c], mid_n])
        f_side = np.column_stack([np.arange(n), nxt, n + np.arange(n)])
        # base disc facing -axis
        v_base = np.vstack([ring[c], base[c][None]])
        n_base = np.repeat(-axis[c][None], n + 1, axis=0)
        f_base = np.column_stack([np.full(n, n), nxt, np.arange(n)]) + 2 * n
        verts += [v_side, v_base]
        normals += [n_side, n_base]
        faces += [f_side + offset, f_base + offset]
        offset += 3 * n + 1
    return np.vstack(verts), np.vstack(faces), np.vstack(normals)
