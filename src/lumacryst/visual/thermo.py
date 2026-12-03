"""Plots of free-energy corrections against temperature (D16)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from lumacryst.analysis.thermo import EV_TO_J_MOL, ThermoResult, mode_table
from lumacryst.visual.plots import PALETTE


def draw(fig, results: list[ThermoResult], current: ThermoResult | None = None) -> None:
    """ZPE, ∫C dT, −TS and their sum against T; the chosen temperature dashed."""
    ax = fig.add_subplot()
    t = np.array([r.temperature for r in results])
    c = "Cp" if results and results[0].model == "gas" else "Cv"
    series = [
        ("ZPE", [r.zpe for r in results], PALETTE[2], "-"),
        (f"∫{c} dT", [r.heat for r in results], PALETTE[4], "-"),
        ("−TS", [-r.ts for r in results], PALETTE[5], "-"),
        ("correction", [r.correction for r in results], PALETTE[0], "-"),
    ]
    for label, y, color, ls in series:
        ax.plot(t, y, color=color, ls=ls, lw=2.0 if label == "correction" else 1.4, label=label)
    ax.axhline(0.0, color="#999999", lw=0.8)
    if current is not None:
        ax.axvline(current.temperature, color="#666666", lw=0.9, ls="--")
        box = {"facecolor": "white", "edgecolor": "#cccccc", "boxstyle": "round,pad=0.35"}
        ax.text(0.03, 0.04, f"T = {current.temperature:.2f} K\ncorrection = "
                f"{current.correction:+.4f} eV", transform=ax.transAxes, fontsize=9,
                va="bottom", bbox=box)  # fmt: skip
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel("energy (eV)")
    ax.set_xlim(t.min(), t.max())
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.18), fontsize=8, frameon=False)
    kind = "ideal gas" if results and results[0].model == "gas" else "harmonic (adsorbate)"
    ax.set_title(f"Free-energy correction, {kind}", fontsize=10)


def figure(results, current=None, size=(6.0, 4.4)):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100, layout="constrained")
    draw(fig, results, current)
    return fig


def export_csv(result: ThermoResult, scan: list[ThermoResult], path: str | Path) -> Path:
    """The result, its modes (per-mode ZPE, ∫Cv dT, S) and the temperature scan."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"# {line}" for line in result.text.splitlines()[:1]])
        w.writerow(["quantity", "eV"])
        for name, value in (("ZPE", result.zpe), ("heat (integral of C dT)", result.heat),
                            ("TS", result.ts), ("correction", result.correction),
                            ("E", result.energy), ("free energy", result.free_energy)):  # fmt: skip
            w.writerow([name, f"{value:.6f}"])
        w.writerow(["S (J/mol/K)", f"{result.entropy * EV_TO_J_MOL:.4f}"])
        w.writerow([])
        w.writerow(["mode (cm-1)", "ZPE (eV)", "heat (eV)", "S (meV/K)"])
        for nu, z, h, s in mode_table(result.used, result.temperature):
            w.writerow([f"{nu:.2f}", f"{z:.6f}", f"{h:.6f}", f"{s * 1000:.6f}"])
        for nu in result.imaginary:
            w.writerow([f"{nu:.2f}i", "left out", "", ""])
        w.writerow([])
        w.writerow(["T (K)", "ZPE (eV)", "heat (eV)", "TS (eV)", "correction (eV)"])
        for r in scan:
            w.writerow([f"{r.temperature:.2f}", f"{r.zpe:.6f}", f"{r.heat:.6f}", f"{r.ts:.6f}",
                        f"{r.correction:.6f}"])  # fmt: skip
    return path
