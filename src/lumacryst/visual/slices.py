"""2D slice figures (F02): colour map, contour lines, 2D cell outline and the atoms that
lie in the plane. matplotlib object API (no pyplot)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.analysis.slices import Slice, atoms_on_plane
from lumacryst.core.data import Structure
from lumacryst.visual.elements import element_colors
from lumacryst.visual.isosurface import is_signed

SEQUENTIAL = ("viridis", "magma", "cividis", "Greys")  # perceptually uniform, print-safe
DIVERGING = ("RdBu_r", "PuOr_r", "coolwarm")


@dataclass(frozen=True)
class SliceStyle:
    colormap: str = "auto"  # "auto": viridis, or RdBu_r centred on 0 for signed data
    log_scale: bool = False  # positive data only
    vmin: float | None = None
    vmax: float | None = None
    contours: int = 0  # number of contour lines (0 = none)
    show_atoms: bool = True
    atom_tolerance: float = 0.5  # Å from the plane
    show_cell: bool = True
    repeat: tuple[int, int] = (1, 1)
    label_size: float = 6.5  # points: the element symbols on the atoms in the plane


def color_range(values: np.ndarray, style: SliceStyle) -> tuple[float, float, bool]:
    """(vmin, vmax, diverging)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0, False
    signed = is_signed(finite)
    if signed and not style.log_scale:
        m = float(np.max(np.abs(finite)))
        lo, hi = -m, m
    else:
        lo, hi = float(finite.min()), float(finite.max())
    if style.vmin is not None:
        lo = style.vmin
    if style.vmax is not None:
        hi = style.vmax
    return lo, hi, signed and not style.log_scale


def draw_slice(ax, sl: Slice, structure: Structure | None, style: SliceStyle | None = None):
    """Draw into an axes; returns the image artist (for a colour bar)."""
    from matplotlib import colors

    style = style or SliceStyle()
    vals = sl.values
    lo, hi, diverging = color_range(vals, style)
    cmap = style.colormap
    if cmap == "auto":
        cmap = "RdBu_r" if diverging else "viridis"
    if style.log_scale:
        positive = vals[np.isfinite(vals) & (vals > 0)]
        floor = max(lo, float(positive.min()) if positive.size else 1e-6, hi * 1e-6)
        norm = colors.LogNorm(vmin=floor, vmax=max(hi, floor * 10))
        shown = np.where(vals > 0, vals, np.nan)
    else:
        norm = colors.TwoSlopeNorm(vcenter=0.0, vmin=lo, vmax=hi) if (
            diverging and lo < 0 < hi) else colors.Normalize(vmin=lo, vmax=hi)  # fmt: skip
        shown = vals
    image = ax.imshow(shown, origin="lower", extent=sl.extent, cmap=cmap, norm=norm,
                      interpolation="bilinear", aspect="equal")  # fmt: skip
    if style.contours > 0:
        x0, x1, y0, y1 = sl.extent
        ny, nx = vals.shape
        xx, yy = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
        if style.log_scale:
            levels = np.geomspace(norm.vmin, norm.vmax, style.contours + 2)[1:-1]
        else:
            levels = np.linspace(norm.vmin, norm.vmax, style.contours + 2)[1:-1]
        ax.contour(xx, yy, shown, levels=levels, colors="k", linewidths=0.5, alpha=0.6)
    if style.show_cell:
        outline = sl.cell_outline(style.repeat)
        ax.plot(outline[:, 0], outline[:, 1], color="white", lw=1.6, alpha=0.9)
        ax.plot(outline[:, 0], outline[:, 1], color="#222", lw=0.8, ls=(0, (4, 3)))
    if style.show_atoms and structure is not None:
        _draw_atoms(ax, sl, structure, style)
    ax.set_xlim(sl.extent[0], sl.extent[1])
    ax.set_ylim(sl.extent[2], sl.extent[3])
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    h, k, l_ = sl.plane.hkl
    where = f"{sl.plane.position:.3f} d = {sl.plane.position * sl.d_spacing:.3f} Å"
    ax.set_title(f"({h} {k} {l_}) plane, {where} from the origin", fontsize=9, pad=8)
    return image


def _draw_atoms(ax, sl: Slice, structure: Structure, style: SliceStyle) -> None:
    import matplotlib.patheffects as pe
    from ase.data import atomic_numbers

    atoms = atoms_on_plane(structure, sl, style.atom_tolerance)
    if not atoms:
        return
    numbers = np.array([atomic_numbers[s] for s, _p, _d in atoms])
    rgba = element_colors(numbers)
    xy = np.array([p for _s, p, _d in atoms])
    size = float(np.clip(style.label_size, 3.0, 40.0))
    grow = size / 6.5  # the discs grow with their labels, so a symbol still fits its atom
    ax.scatter(xy[:, 0], xy[:, 1], s=150 * grow**2, c=rgba[:, :3], edgecolors="k",
               linewidths=0.8, zorder=4, clip_on=True)  # fmt: skip
    halo = [pe.withStroke(linewidth=2.2 * max(1.0, grow**0.5), foreground="white")]
    for sym, p, _d in atoms:
        ax.text(p[0], p[1], sym, ha="center", va="center", fontsize=size, zorder=5,
                path_effects=halo, clip_on=True)  # fmt: skip


def draw(fig, sl: Slice, structure: Structure | None, style: SliceStyle | None = None):
    import matplotlib

    from lumacryst.visual.plots import RC

    fig.clear()
    with matplotlib.rc_context(RC):
        ax = fig.add_subplot()
        image = draw_slice(ax, sl, structure, style)
        bar = fig.colorbar(image, ax=ax, shrink=0.85)
        label = sl.channel + (f" ({sl.unit})" if sl.unit else "")
        bar.set_label(label)
    return ax


def figure(sl: Slice, structure: Structure | None = None, style: SliceStyle | None = None,
           size=(6.0, 4.8)):  # fmt: skip
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100, layout="constrained")
    draw(fig, sl, structure, style)
    return fig


def export_csv(sl: Slice, path) -> None:
    """x (Å), y (Å), X, Y, Z (Cartesian Å) and value for every pixel."""
    import csv

    x0, x1, y0, y1 = sl.extent
    ny, nx = sl.values.shape
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        h, k, l_ = sl.plane.hkl
        w.writerow([f"# ({h} {k} {l_}) plane at s = {sl.plane.position:.6f}, "
                    f"{sl.channel} in {sl.unit or 'file units'}"])  # fmt: skip
        w.writerow(["x", "y", "X", "Y", "Z", "value"])
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                r = sl.to_space(np.array([x, y]))
                w.writerow([f"{x:.5f}", f"{y:.5f}", *(f"{c:.5f}" for c in r),
                            f"{sl.values[j, i]:.8g}"])  # fmt: skip
