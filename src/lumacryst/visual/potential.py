"""Plots of planar/macroscopic averages and the work function (F05, D17)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from lumacryst.analysis.potential import PlanarAverage, WorkFunction
from lumacryst.visual.plots import PALETTE

PLANAR = "#444444"
MACRO = PALETTE[0]
VACUUM = PALETTE[1]
FERMI = PALETTE[2]


def draw(ax, avg: PlanarAverage, macro: np.ndarray | None = None,
         wf: WorkFunction | None = None) -> None:  # fmt: skip
    """Planar average (grey), macroscopic average (blue), vacuum level(s) (vermillion,
    over their plateaus) and the Fermi level (green), with Φ between them."""
    z = np.append(avg.z, avg.period)  # close the period
    ax.plot(z, np.append(avg.values, avg.values[0]), color=PLANAR, lw=0.9, label="planar average")
    if macro is not None:
        ax.plot(z, np.append(macro, macro[0]), color=MACRO, lw=1.6, label="macroscopic average")
    if wf is not None:
        plateaus = [wf.top] if not wf.dipole else [wf.top, wf.bottom]
        labelled = False
        for p in plateaus:
            for lo, hi in _wrap(p.start, p.end, avg.period):
                label = None if labelled else "vacuum level"
                ax.plot([lo, hi], [p.level] * 2, color=VACUUM, lw=2.4, label=label)
                labelled = True
        if wf.efermi is not None:
            ax.axhline(wf.efermi, color=FERMI, lw=1.1, ls="--", label="Fermi level")
            for p in plateaus:
                _phi_arrow(ax, (p.start + p.end) / 2 % avg.period, p.level, wf.efermi)
    ax.set_xlim(0, avg.period)
    ax.set_xlabel(f"distance along the {'abc'[avg.axis]} normal (Å)")
    unit = f" ({avg.unit})" if avg.unit else ""
    ax.set_ylabel(f"{avg.channel}{unit}")
    ax.legend(loc="lower right", fontsize=8, frameon=False)


def _phi_arrow(ax, x: float, vacuum: float, efermi: float) -> None:
    arrow = {"arrowstyle": "<->", "color": "#222222", "lw": 1.0}
    ax.annotate("", xy=(x, vacuum), xytext=(x, efermi), arrowprops=arrow)
    ax.annotate(f"Φ = {vacuum - efermi:.2f} eV", xy=(x, (vacuum + efermi) / 2), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9)  # fmt: skip


def _wrap(lo: float, hi: float, period: float) -> list[tuple[float, float]]:
    """A stretch [lo, hi] (hi may pass the period) as segments inside [0, period]."""
    lo_m = lo % period
    hi_m = lo_m + (hi - lo)
    if hi_m <= period:
        return [(lo_m, hi_m)]
    return [(lo_m, period), (0.0, hi_m - period)]


def figure(avg: PlanarAverage, macro=None, wf=None, size=(6.4, 3.8)):
    """A new Figure (no pyplot state)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100, layout="constrained")
    draw(fig.add_subplot(), avg, macro, wf)
    return fig


def export_csv(avg: PlanarAverage, macro: np.ndarray | None, path: str | Path) -> Path:
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        unit = avg.unit or "-"
        header = ["z (Å)", f"planar average ({unit})"]
        if macro is not None:
            header.append(f"macroscopic average ({unit})")
        w.writerow(header)
        for k in range(len(avg.z)):
            row = [f"{avg.z[k]:.5f}", f"{avg.values[k]:.6f}"]
            if macro is not None:
                row.append(f"{macro[k]:.6f}")
            w.writerow(row)
    return path


def draw_displacement(ax, cd) -> None:
    """Charge displacement Δq(z) (F03): positive where electrons moved towards +z."""
    ax.axhline(0.0, color="#999999", lw=0.8)
    ax.plot(cd.z, cd.dq, color=MACRO, lw=1.6, label="Δq(z)")
    ax.set_xlabel(f"distance along the {'abc'[cd.axis]} normal (Å)")
    ax.set_ylabel("charge displacement Δq (e)")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
