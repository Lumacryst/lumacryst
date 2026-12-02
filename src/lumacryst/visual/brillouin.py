"""Brillouin-zone figures (C08): the first zone, high-symmetry points and the k-path,
as a rotatable matplotlib 3D axes (object API, no pyplot)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.analysis.kpath import KPath, brillouin_zone

ZONE_EDGE = "#2b2f36"
ZONE_FACE = "#9fb4d9"
PATH_COLOR = "#c0392b"
VECTOR_COLOR = "#0072B2"


@dataclass(frozen=True)
class ZoneSettings:
    show_path: bool = True
    show_labels: bool = True
    show_vectors: bool = False
    face_alpha: float = 0.12
    elevation: float = 18.0
    azimuth: float = -58.0


def draw_zone(ax, kpath: KPath, s: ZoneSettings | None = None) -> None:
    """Draw into a 3D axes (``fig.add_subplot(projection="3d")``)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    s = s or ZoneSettings()
    rec = kpath.reciprocal
    faces = brillouin_zone(rec)
    ax.add_collection3d(Poly3DCollection(faces, facecolor=ZONE_FACE, alpha=s.face_alpha,
                                         edgecolor="none"))  # fmt: skip
    for f in faces:
        loop = np.vstack([f, f[:1]])
        ax.plot(*loop.T, color=ZONE_EDGE, lw=0.9)
    extent = float(np.max(np.abs(np.concatenate(faces))))

    if s.show_vectors:
        for i, b in enumerate(rec):
            ax.quiver(0, 0, 0, *b, color=VECTOR_COLOR, lw=1.2, arrow_length_ratio=0.08)
            ax.text(*(b * 1.08), f"b$_{i + 1}$", color=VECTOR_COLOR, fontsize=9)
        extent = max(extent, float(np.max(np.abs(rec))) * 1.1)

    if s.show_path:
        for seg in kpath.segments:
            pts = np.array([kpath.cartesian(f) for _lab, f in seg])
            ax.plot(*pts.T, color=PATH_COLOR, lw=2.0, zorder=5)
    if s.show_path or s.show_labels:
        placed = set()
        for seg in kpath.segments:
            for lab, f in seg:
                p = kpath.cartesian(f)
                key = (lab, *np.round(p, 4))
                if key in placed:
                    continue
                placed.add(key)
                ax.scatter(*p, color=PATH_COLOR, s=14, depthshade=False, zorder=6)
                if s.show_labels:
                    import matplotlib.patheffects as pe

                    halo = [pe.withStroke(linewidth=3, foreground="white")]
                    ax.text(*(p + 0.07 * extent * _outward(p)), lab, fontsize=12,
                            fontweight="bold", ha="center", va="center", zorder=7,
                            path_effects=halo)  # fmt: skip

    lim = 1.05 * extent
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.05 if s.show_vectors else 1.35)
    ax.set_proj_type("ortho")
    ax.view_init(elev=s.elevation, azim=s.azimuth)
    ax.set_axis_off()


def _outward(p: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(p))
    return p / n if n > 1e-9 else np.array([0.0, 0.0, -1.0])


def draw(fig, kpath: KPath, s: ZoneSettings | None = None):
    import matplotlib

    from lumacryst.visual.plots import RC

    fig.clear()
    with matplotlib.rc_context(RC):
        ax = fig.add_subplot(projection="3d")
        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        draw_zone(ax, kpath, s)
    return ax


def figure(kpath: KPath, s: ZoneSettings | None = None, size=(4.5, 4.5)):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100)
    draw(fig, kpath, s)
    return fig
