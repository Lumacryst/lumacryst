"""Figures for surface energetics (D19-D21) and local order (N11-N13). Matplotlib
object API only, drawn into a figure the caller owns."""

from __future__ import annotations

import numpy as np

from lumacryst.analysis.surface_energetics import EV_A2_TO_J_M2

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")


def draw_surface_energy(figure, result) -> None:
    figure.clear()
    ax = figure.add_subplot(111)
    if result.direct is not None:
        ax.plot(
            result.units,
            result.direct * EV_A2_TO_J_M2,
            "o-",
            color=COLORS[0],
            label="with the bulk energy given",
        )
    if result.fitted is not None:
        ax.axhline(
            result.fitted * EV_A2_TO_J_M2,
            color=COLORS[1],
            ls="--",
            label=f"from the line through the slabs: {result.fitted * EV_A2_TO_J_M2:.3f} J/m²",
        )
    ax.set_xlabel("Thickness (bulk units in the slab)")
    ax.set_ylabel("Surface energy (J/m²)")
    ax.legend(frameon=False, fontsize=9)
    ax.margins(x=0.08, y=0.25)


def draw_boundary_energy(figure, result) -> None:
    figure.clear()
    ax = figure.add_subplot(111)
    values = result.gamma * EV_A2_TO_J_M2
    where = np.arange(len(values))
    colors = [COLORS[1] if k == result.lowest else COLORS[0] for k in where]
    ax.bar(where, values, color=colors, width=0.6)
    ax.set_xticks(where)
    crowded = len(values) > 6
    ax.set_xticklabels(
        result.labels,
        rotation=60 if crowded else 0,
        ha="right" if crowded else "center",
        fontsize=8 if crowded else 9,
    )
    ax.set_ylabel("Grain-boundary energy (J/m²)")
    ax.axhline(0.0, color="0.5", lw=0.6)
    ax.margins(x=0.08, y=0.2)


def draw_adsorption(figure, result) -> None:
    figure.clear()
    ax = figure.add_subplot(111)
    covered = result.sites is not None
    x = np.array([r.coverage if covered else r.count for r in result.rows])
    ax.plot(
        x, [r.average for r in result.rows], "o-", color=COLORS[0], label="average per adsorbate"
    )
    steps = [
        (xi, r.differential)
        for xi, r in zip(x, result.rows, strict=True)
        if r.differential is not None
    ]
    if steps:
        ax.plot(
            *zip(*steps, strict=True),
            "s--",
            color=COLORS[1],
            label="differential (the adsorbates just added)",
        )
    ax.axhline(0.0, color="0.6", lw=0.8)
    for xi, r in zip(x, result.rows, strict=True):
        ax.annotate(
            r.label,
            (xi, r.average),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )
    ax.set_xlabel("Coverage (per site)" if covered else "Adsorbates in the cell")
    ax.set_ylabel("ΔG (eV)" if result.correction else "Adsorption energy (eV)")
    ax.legend(frameon=False, fontsize=9)
    ax.margins(x=0.1, y=0.2)


def draw_surface_phases(
    figure, diagram, window=(-3.0, 0.5), gas: str | None = None, temperature: float | None = None
) -> None:
    """Δgamma of each phase against Δμ, the lowest line drawn heavier; with a gas and a
    temperature, a second axis gives the pressure that Δμ corresponds to."""
    from lumacryst.analysis.surface_energetics import delta_mu

    figure.clear()
    ax = figure.add_subplot(111)
    mu = np.linspace(window[0], window[1], 400)
    gamma = diagram.gamma(mu) * 1000  # meV/Å²
    lowest = np.argmin(gamma, axis=1)
    for k, phase in enumerate(diagram.phases):
        color = COLORS[k % len(COLORS)]
        ax.plot(mu, gamma[:, k], color=color, lw=1.0, alpha=0.55)
        on = lowest == k
        if on.any():
            ax.plot(
                np.where(on, mu, np.nan),
                np.where(on, gamma[:, k], np.nan),
                color=color,
                lw=2.8,
                label=phase.label,
            )
        else:
            ax.plot([], [], color=color, lw=1.0, alpha=0.55, label=f"{phase.label} (never)")
    for at, _a, _b in diagram.transitions:
        if window[0] < at < window[1]:
            ax.axvline(at, color="0.75", lw=0.7, ls=":")
    low = gamma[np.arange(len(mu)), lowest]
    ax.set_ylim(low.min() - 0.15 * (np.ptp(low) + 1), max(low.max(), 0) + 0.6 * (np.ptp(low) + 1))
    ax.set_xlim(*window)
    ax.set_xlabel("Chemical potential of the adsorbate, Δμ (eV)")
    ax.set_ylabel("Surface free energy against the clean surface (meV/Å²)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    if gas and temperature and temperature > 0:
        standard = float(delta_mu(gas, temperature))
        from lumacryst.analysis.surface_energetics import GASES, KB

        per = GASES[gas].per_molecule
        top = ax.secondary_xaxis(
            "top",
            functions=(
                lambda m: (m - standard) * per / (KB * temperature) / np.log(10),
                lambda logp: standard + logp * np.log(10) * KB * temperature / per,
            ),
        )
        top.set_xlabel(f"log₁₀ p({gas}) / bar at {temperature:.0f} K")


def draw_phase_map(figure, diagram, gas: str, temperatures, pressures) -> None:
    """Which phase is stable at each temperature and pressure."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    from lumacryst.analysis.surface_energetics import phase_map

    figure.clear()
    ax = figure.add_subplot(111)
    grid = phase_map(diagram, gas, temperatures, pressures)
    n = len(diagram.phases)
    cmap = ListedColormap([COLORS[k % len(COLORS)] for k in range(n)])
    ax.pcolormesh(
        temperatures,
        np.log10(pressures),
        grid,
        cmap=cmap,
        norm=BoundaryNorm(np.arange(n + 1) - 0.5, n),
        shading="nearest",
        alpha=0.85,
    )
    present = sorted(set(np.unique(grid).tolist()))
    ax.legend(
        handles=[
            Patch(color=COLORS[k % len(COLORS)], label=diagram.phases[k].label) for k in present
        ],
        frameon=True,
        fontsize=8,
        loc="lower left",
    )
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(f"log₁₀ p({gas}) / bar")


def draw_short_range_order(figure, result) -> None:
    """alpha of every pair, one group of bars per shell, with the random scatter."""
    figure.clear()
    ax = figure.add_subplot(111)
    pairs = [(i, j) for i in range(len(result.elements)) for j in range(i, len(result.elements))]
    width = 0.8 / len(pairs)
    for k, (i, j) in enumerate(pairs):
        x = np.arange(len(result.shells)) + (k - (len(pairs) - 1) / 2) * width
        ax.bar(
            x,
            result.alpha[:, i, j],
            width * 0.92,
            yerr=result.noise[:, i, j],
            color=COLORS[k % len(COLORS)],
            capsize=2,
            label=f"{result.elements[i]}–{result.elements[j]}",
        )
    ax.axhline(0.0, color="0.3", lw=0.8)
    ax.set_xticks(np.arange(len(result.shells)))
    ax.set_xticklabels(
        [f"shell {m + 1}\n{lo:.2f}–{hi:.2f} Å" for m, (lo, hi) in enumerate(result.shells)],
        fontsize=8,
    )
    ax.set_ylabel("Warren–Cowley parameter (0 random; < 0 the pair is favoured)")
    ax.legend(frameon=False, fontsize=8, ncols=min(4, len(pairs)))


def draw_distribution(
    figure, values, label: str, threshold: float | None = None, span=(0.0, 1.0)
) -> None:
    figure.clear()
    ax = figure.add_subplot(111)
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    ax.hist(v, bins=50, range=span, color=COLORS[0], alpha=0.85)
    if threshold is not None:
        ax.axvline(threshold, color=COLORS[1], ls="--", lw=1.2)
    ax.set_xlabel(label)
    ax.set_ylabel("Atoms")
    ax.set_yscale("symlog", linthresh=10)
