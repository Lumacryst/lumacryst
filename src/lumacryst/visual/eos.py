"""E(V) plots of equation-of-state fits (K04)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from lumacryst.analysis.eos import FORMS, EosFit
from lumacryst.visual.plots import PALETTE


def draw(fig, result: EosFit, residuals: bool = True) -> None:
    """E(V): points (black), fitted curve (blue), V0 (dashed), results in a corner box;
    below it, when asked, a small panel with the residuals in meV."""
    if residuals:
        ax, res = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))
    else:
        ax, res = fig.add_subplot(), None
    v, e = result.volumes, result.energies
    lo, hi = v.min(), v.max()
    pad = 0.08 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, 300)
    unit = "atom" if result.per == "atom" else "cell"
    ax.plot(grid, result.energy(grid), color=PALETTE[0], lw=1.6, label=FORMS[result.form])
    ax.plot(v, e, "o", color="#222222", ms=5, label="calculations")
    ax.axvline(result.v0, color=PALETTE[1], lw=1.0, ls="--", label=f"V0 = {result.v0:.3f} Å³")
    ax.set_ylabel(f"energy (eV/{unit})")
    text = f"B0 = {result.b0:.1f} GPa\nB0' = {result.b1:.2f}"
    if "a0" in result.lattice:
        text += f"\na0 = {result.lattice['a0']:.4f} Å"
    box = {"facecolor": "white", "edgecolor": "#cccccc", "boxstyle": "round,pad=0.35"}
    ax.text(0.97, 0.96, text, transform=ax.transAxes, va="top", ha="right", fontsize=9, bbox=box)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    if res is None:
        ax.set_xlabel(f"volume (Å³/{unit})")
        return
    r = (e - result.energy(v)) * 1000
    res.axhline(0.0, color="#999999", lw=0.8)
    res.plot(v, r, "o", color=PALETTE[3], ms=4)
    bound = max(float(np.abs(r).max()) * 1.3, 1e-3)
    res.set_ylim(-bound, bound)
    res.set_ylabel("residual\n(meV)", fontsize=8)
    res.set_xlabel(f"volume (Å³/{unit})")


def figure(result: EosFit, size=(6.0, 4.6), residuals: bool = True):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100, layout="constrained")
    draw(fig, result, residuals)
    return fig


def export_csv(result: EosFit, path: str | Path) -> Path:
    path = Path(path)
    unit = "atom" if result.per == "atom" else "cell"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"# {FORMS[result.form]}", f"V0={result.v0:.6f}", f"E0={result.e0:.8f}",
                    f"B0_GPa={result.b0:.4f}", f"B0'={result.b1:.5f}"])  # fmt: skip
        w.writerow([f"volume (Å³/{unit})", f"energy (eV/{unit})", f"fit (eV/{unit})"])
        for v, e in zip(result.volumes, result.energies, strict=True):
            w.writerow([f"{v:.6f}", f"{e:.8f}", f"{float(result.energy(v)):.8f}"])
    return path
