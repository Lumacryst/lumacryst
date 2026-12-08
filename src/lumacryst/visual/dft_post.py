"""Figures for the DFT post-processing tools: reaction diagrams (D18), elastic
surfaces (K03), band surfaces (J07), COHP (J08), phase and Pourbaix diagrams (K07),
LEED patterns (H10) and the genetic search (D12).

Drawn on a Matplotlib ``Figure`` that is handed in (no pyplot), so the same functions
serve a window and a file.
"""

from __future__ import annotations

import numpy as np

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")


# ------------------------------------------------------------------ D18
def draw_reaction(figure, pathways, width: float = 0.6, labels: bool = True) -> None:
    """Step diagrams of one or more pathways: a level per state, joined by dashed
    lines, with a smooth hump through each transition state."""
    figure.clear()
    ax = figure.add_subplot(111)
    for number, path in enumerate(pathways):
        color = COLORS[number % len(COLORS)]
        energy = path.shifted()
        x = 0.0
        last = None  # (x right end, energy) of the previous minimum
        pending = None  # a transition state waiting for the next minimum
        first = True
        for state, e in zip(path.states, energy, strict=True):
            if state.ts:
                pending = (state, e)
                continue
            left, right = x, x + width
            ax.plot(
                [left, right],
                [e, e],
                color=color,
                lw=2.5,
                solid_capstyle="butt",
                label=path.name if first else None,
            )
            first = False
            if labels and number == 0:
                ax.annotate(
                    state.label,
                    ((left + right) / 2, e),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
            if last is not None:
                if pending is None:
                    ax.plot([last[0], left], [last[1], e], color=color, lw=1.0, ls="--")
                else:
                    ts_state, ts_e = pending
                    mid = (last[0] + left) / 2
                    xs = np.linspace(last[0], left, 60)
                    # a cubic through the two minima with its top at the barrier
                    t = (xs - last[0]) / (left - last[0])
                    base = last[1] + (e - last[1]) * (3 * t**2 - 2 * t**3)
                    hump = (ts_e - (last[1] + e) / 2) * (16 * t**2 * (1 - t) ** 2)
                    ax.plot(xs, base + hump, color=color, lw=1.2)
                    if labels and number == 0:
                        ax.annotate(
                            ts_state.label,
                            (mid, ts_e),
                            xytext=(0, 4),
                            textcoords="offset points",
                            ha="center",
                            fontsize=8,
                        )
            last, pending = (right, e), None
            x += 2 * width
    ax.axhline(0.0, color="0.7", lw=0.6, zorder=0)
    ax.set_xticks([])
    ax.margins(x=0.08, y=0.1)
    ax.set_xlabel("Reaction coordinate")
    potential = pathways[0].potential if pathways else 0.0
    ax.set_ylabel("Free energy (eV)" + (f" at U = {potential:g} V" if potential else ""))
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    if len(pathways) > 1:
        ax.legend(frameon=False, fontsize=8)


# ------------------------------------------------------------------ K03
SURFACE_TITLES = {
    "young": "Young's modulus (GPa)",
    "compressibility": "Linear compressibility (TPa⁻¹)",
    "shear max": "Largest shear modulus (GPa)",
    "shear min": "Smallest shear modulus (GPa)",
    "poisson max": "Largest Poisson's ratio",
    "poisson min": "Smallest Poisson's ratio",
}


def draw_elastic_surface(figure, result, what: str = "young") -> None:
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    figure.clear()
    ax = figure.add_subplot(111, projection="3d")
    x, y, z, values = result.surface(what)
    span = values.max() - values.min()
    norm = (
        Normalize(values.min() - 1e-9, values.max() + 1e-9)
        if span > 1e-9 * max(abs(values).max(), 1e-30)
        else Normalize(values.min() * 0.99, values.max() * 1.01 + 1e-12)
    )
    cmap = colormaps["viridis"]
    ax.plot_surface(
        x,
        y,
        z,
        facecolors=cmap(norm(values)),
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=True,
        shade=False,
    )
    reach = float(np.abs([x, y, z]).max()) * 1.05
    for setter in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        setter(-reach, reach)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(SURFACE_TITLES[what], fontsize=10)
    figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, pad=0.08)


# ------------------------------------------------------------------ J07
def draw_band_surfaces(figure, surfaces, spin: int = 0) -> None:
    from matplotlib import colormaps
    from matplotlib.colors import Normalize

    figure.clear()
    ax = figure.add_subplot(111, projection="3d")
    e = surfaces.energies[spin]
    norm = Normalize(float(e.min()), float(e.max()))
    for k in range(e.shape[-1]):
        ax.plot_surface(
            surfaces.kx,
            surfaces.ky,
            e[..., k],
            cmap=colormaps["coolwarm"],
            norm=norm,
            linewidth=0,
            antialiased=True,
            alpha=0.92,
            rstride=1,
            cstride=1,
        )
    ax.set_xlabel("kₓ (Å⁻¹)")
    ax.set_ylabel("k_y (Å⁻¹)")
    ax.set_zlabel("E − E_F (eV)")
    ax.set_title("Bands " + ", ".join(str(b) for b in surfaces.bands), fontsize=10)


# ------------------------------------------------------------------ J08
def draw_cohp(
    figure,
    cohp,
    bonds=None,
    emin: float = -10.0,
    emax: float = 5.0,
    total: bool = False,
    limit: int = 6,
) -> None:
    """−COHP (or COOP, COBI) against energy, energy upwards as is usual: bonding to
    the right, antibonding to the left."""
    from lumacryst.analysis.cohp import KINDS

    figure.clear()
    ax = figure.add_subplot(111)
    chosen = cohp.bonds if bonds is None else bonds
    keep = (cohp.energies >= emin) & (cohp.energies <= emax)
    e = cohp.energies[keep]
    styles = ("-", "--")
    curves = (
        [("sum of the chosen bonds", cohp.total(chosen))]
        if total
        else [(f"{b.name} ({b.length:.2f} Å)", b.values) for b in chosen[:limit]]
    )
    for number, (label, values) in enumerate(curves):
        for s in range(cohp.nspin):
            ax.plot(
                cohp.sign * values[s][keep],
                e,
                color=COLORS[number % len(COLORS)],
                ls=styles[s],
                lw=1.3,
                label=label + (" ↓" if s else (" ↑" if cohp.nspin == 2 else "")),
            )
    ax.axhline(0.0, color="0.4", lw=0.7, ls=":")
    ax.axvline(0.0, color="0.4", lw=0.7)
    name = KINDS[cohp.kind]
    ax.set_xlabel(f"−{name}" if cohp.kind == "cohp" else name)
    ax.set_ylabel("E − E_F (eV)")
    ax.set_ylim(emin, emax)
    lo, hi = ax.get_xlim()
    ax.text(hi, emin, "bonding ", ha="right", va="bottom", fontsize=8, color="0.35")
    ax.text(lo, emin, " antibonding", ha="left", va="bottom", fontsize=8, color="0.35")
    ax.legend(frameon=False, fontsize=8)


# ------------------------------------------------------------------ K07
def draw_phase_diagram(figure, result) -> None:
    figure.clear()
    ax = figure.add_subplot(111)
    elements = result.elements
    if len(elements) == 2:
        a, b = elements
        hull = sorted((r.fractions[b], r.formation) for r in result.stable)
        ax.plot(
            [x for x, _ in hull],
            [y for _, y in hull],
            color=COLORS[0],
            lw=1.4,
            marker="o",
            ms=6,
            zorder=3,
        )
        for r in result.rows:
            if not r.stable:
                ax.plot(r.fractions[b], r.formation, marker="s", color=COLORS[1], ms=5, ls="")
            ax.annotate(
                r.reduced,
                (r.fractions[b], r.formation),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_xlabel(f"Fraction of {b}  ({a} → {b})")
        ax.set_ylabel("Formation energy (eV/atom)")
        ax.set_xlim(-0.03, 1.03)
        ax.axhline(0.0, color="0.7", lw=0.6, zorder=0)
    elif len(elements) == 3:
        corner = {
            elements[0]: np.array([0.0, 0.0]),
            elements[1]: np.array([1.0, 0.0]),
            elements[2]: np.array([0.5, np.sqrt(3) / 2]),
        }

        def xy(fractions):
            return sum(fractions[el] * corner[el] for el in elements)

        for facet in result.facets:
            pts = np.array([xy(c) for c in facet])
            for i in range(len(pts)):
                p, q = pts[i], pts[(i + 1) % len(pts)]
                ax.plot([p[0], q[0]], [p[1], q[1]], color="0.35", lw=0.9, zorder=1)
        for r in result.rows:
            p = xy(r.fractions)
            ax.plot(
                *p,
                marker="o" if r.stable else "s",
                ls="",
                ms=6 if r.stable else 5,
                color=COLORS[0] if r.stable else COLORS[1],
                zorder=3,
            )
            ax.annotate(
                r.reduced + ("" if r.stable else f" (+{1000 * r.above_hull:.0f})"),
                p,
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("● stable   ■ above the hull (meV/atom)", fontsize=9)
    else:
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "Diagrams are drawn for two or three elements;\nthe table lists every entry.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )


def draw_pourbaix(figure, result) -> None:
    from matplotlib.patches import Polygon

    figure.clear()
    ax = figure.add_subplot(111)
    for number, domain in enumerate(result.domains):
        shade = "#dfe9f5" if domain.solid else "#fff3d6"
        ax.add_patch(
            Polygon(
                domain.vertices,
                closed=True,
                facecolor=shade,
                edgecolor="0.25",
                lw=0.9,
                zorder=1 + number * 0,
            )
        )
        ax.text(*domain.centre, domain.name, ha="center", va="center", fontsize=8, zorder=5)
    ph = np.array(result.ph)
    for offset in (0.0, 1.229):
        ax.plot(ph, offset - 0.0591 * ph, color=COLORS[1], ls="--", lw=1.0, zorder=4)
    ax.set_xlim(*result.ph)
    ax.set_ylim(*result.potential)
    ax.set_xlabel("pH")
    ax.set_ylabel("Potential (V vs SHE)")
    ax.set_title("blue: solid   yellow: dissolved   dashed: water stable between", fontsize=9)


# ------------------------------------------------------------------ H10
def draw_leed(figure, pattern, labels: bool = True) -> None:
    from matplotlib.patches import Circle

    figure.clear()
    ax = figure.add_subplot(111)
    edge = np.sin(np.radians(pattern.screen))
    ax.add_patch(Circle((0, 0), edge, facecolor="#0b1a0b", edgecolor="0.3", lw=1.0, zorder=0))
    for spot in pattern.spots:
        if spot.integer:
            ax.plot(*spot.xy, marker="o", ms=9, color="#b8ff9a", ls="", zorder=3)
        else:
            ax.plot(*spot.xy, marker="o", ms=5, color=COLORS[4 + spot.domain % 2], ls="", zorder=2)
        if labels and (spot.integer or len(pattern.spots) < 60):
            ax.annotate(
                spot.label,
                spot.xy,
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color="white",
            )
    ax.set_xlim(-edge * 1.05, edge * 1.05)
    ax.set_ylim(-edge * 1.05, edge * 1.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{pattern.energy:g} eV   {pattern.wood}".rstrip(), fontsize=10)


# ------------------------------------------------------------------ D12
def draw_genetic(figure, result) -> None:
    figure.clear()
    ax = figure.add_subplot(111)
    generations = np.arange(1, len(result.history) + 1)
    ax.plot(generations, [h[0] for h in result.history], color=COLORS[0], lw=1.6, label="best")
    ax.plot(
        generations,
        [h[1] for h in result.history],
        color=COLORS[1],
        lw=1.0,
        ls="--",
        label="population mean",
    )
    ax.axhline(result.start_energy, color="0.5", lw=0.7, ls=":", label="starting ordering")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Energy (eV)")
    ax.legend(frameon=False, fontsize=8)
