"""Plots and tables of RDFs (M02) and MSDs (M03)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from lumacryst.analysis.md import MSDResult, RDFResult
from lumacryst.visual.plots import PALETTE


def draw_rdf(fig, res: RDFResult, keys=None) -> None:
    """g(r) above, running coordination numbers below."""
    keys = list(keys or res.g)
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for k, key in enumerate(keys):
        color = "#222222" if key == "total" else PALETTE[k % len(PALETTE)]
        top.plot(res.r, res.g[key], color=color, lw=1.6 if key == "total" else 1.2, label=key)
        bottom.plot(res.r, res.coordination[key], color=color, lw=1.2)
    top.axhline(1.0, color="#999999", lw=0.8, ls=":")
    top.set_ylabel("g(r)")
    top.legend(fontsize=8, frameon=False)
    top.set_title(f"Radial distribution, {res.n_frames} frame{'s' if res.n_frames > 1 else ''}",
                  fontsize=10)  # fmt: skip
    bottom.set_xlabel("r (Å)")
    bottom.set_ylabel("n(r)")
    bottom.set_xlim(0, res.rmax)


def draw_msd(fig, res: MSDResult) -> None:
    ax = fig.add_subplot()
    lo, hi = res.fit_window
    ax.axvspan(lo, hi, color="#e8eef7", zorder=0, label="fit window")
    for k, (name, curve) in enumerate(res.msd.items()):
        color = PALETTE[k % len(PALETTE)]
        ax.plot(res.time_ps, curve, color=color, lw=1.5, label=name)
        dif = res.diffusion.get(name)
        if dif is not None:
            t = np.array([lo, hi])
            scale = 2.0 * len(res.dims)
            ax.plot(t, scale * dif.d * t + dif.intercept, color=color, lw=1.0, ls="--")
    ax.set_xlabel("time lag (ps)")
    ax.set_ylabel(f"MSD along {res.dims} (Å²)")
    ax.set_xlim(0, res.time_ps[-1])
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False, loc="upper left")


def figure(draw, *args, size=(6.0, 4.6)):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100, layout="constrained")
    draw(fig, *args)
    return fig


def export_rdf(res: RDFResult, path: str | Path) -> Path:
    path = Path(path)
    keys = list(res.g)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["r (A)", *[f"g {k}" for k in keys], *[f"n {k}" for k in keys]])
        for i, r in enumerate(res.r):
            w.writerow([f"{r:.5f}", *[f"{res.g[k][i]:.6g}" for k in keys],
                        *[f"{res.coordination[k][i]:.6g}" for k in keys]])  # fmt: skip
    return path


def export_msd(res: MSDResult, path: str | Path) -> Path:
    path = Path(path)
    names = list(res.msd)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for dif in res.diffusion.values():
            w.writerow([f"# D {dif.group} = {dif.d:.6g} +- {dif.error:.2g} A2/ps "
                        f"({dif.cm2_s:.4e} cm2/s)"])  # fmt: skip
        w.writerow(["time (ps)", *[f"MSD {n} (A2)" for n in names]])
        for i, t in enumerate(res.time_ps):
            w.writerow([f"{t:.6g}", *[f"{res.msd[n][i]:.6g}" for n in names]])
    return path


def draw_distribution(fig, dist, keys=None, top_groups: int = 6) -> None:
    """A bond-length or bond-angle distribution (M06): the total, then the groups.

    The total is filled in grey behind, so a group is always read against the whole.
    """
    ax = fig.add_subplot()
    total = dist.total
    ax.fill_between(total.centres, total.counts, step="mid", color="#cfd4da",
                    label=f"all ({total.n})")  # fmt: skip
    chosen = (
        list(keys)
        if keys is not None
        else [s.label for s in sorted(dist.series, key=lambda s: -s.n)[:top_groups]]
    )
    for k, series in enumerate([s for s in dist.series if s.label in chosen]):
        ax.step(series.centres, series.counts, where="mid", lw=1.4,
                color=PALETTE[k % len(PALETTE)], label=f"{series.label} ({series.n})")  # fmt: skip
    kind = "Bond length" if dist.kind == "length" else "Bond angle"
    ax.set_xlabel(f"{kind} ({dist.unit})")
    ax.set_ylabel("count")
    over = f", {dist.frames} frames" if dist.frames > 1 else ""
    ax.set_title(f"{kind} distribution{over}", fontsize=10)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8, frameon=False)


def export_distribution(dist, path: str | Path) -> Path:
    """The histogram of every group, one column each, beside the bin centres."""
    path = Path(path)
    series = [dist.total, *sorted(dist.series, key=lambda s: -s.n)]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([f"{dist.kind} ({dist.unit})"] + [s.label for s in series])
        for row, centre in enumerate(dist.total.centres):
            writer.writerow([f"{centre:.6g}"] + [f"{s.counts[row]:d}" for s in series])
        writer.writerow([])
        writer.writerow(list(type(dist).COLUMNS))
        for values in dist.table():
            writer.writerow([values[0], values[1]] + [f"{v:.6g}" for v in values[2:]])
    return path
