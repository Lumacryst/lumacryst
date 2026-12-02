"""Band-structure and DOS figures (J01, J02, J03). Headless: matplotlib's object API
(no pyplot), so the same figure serves the GUI, the CLI and exports.

Conventions: energies relative to a reference (Fermi level for metals, VBM for
insulators by default); spin up solid, spin down dashed; spin-down DOS mirrored to
negative values; projections in the Okabe–Ito colour-blind-safe palette.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumacryst.core.electronic import ElectronicStructure

#: Okabe & Ito (2008), safe for the common forms of colour blindness.
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000")
SPIN_COLORS = ("#1b3d8f", "#c0392b")
SPIN_STYLES = ("-", "--")


@dataclass(frozen=True)
class PlotSettings:
    reference: str = "auto"  # "auto", "fermi" or "vbm"
    emin: float = -4.0
    emax: float = 4.0
    spins: str = "both"  # "both", "up" or "down"
    projections: tuple[str, ...] = ()  # e.g. ("Fe d", "O p")
    fat_scale: float = 30.0  # marker area (pt²) for weight 1
    show_total_dos: bool = True
    mark_edges: bool = True
    dos_smearing: float = 0.0  # extra Gaussian broadening of the DOS (eV, 0 = none)


def _spin_indices(nspin: int, which: str, identical: bool = False) -> list[int]:
    if nspin == 1 or (identical and which == "both"):
        return [0]
    return {"up": [0], "down": [1]}.get(which, [0, 1])


def spins_identical(es: ElectronicStructure, tol: float = 5e-3) -> bool:
    """Spin-polarised run that came out non-magnetic: the same occupations in both
    channels and eigenvalues that agree on average to ``tol`` eV (high, unconverged
    empty bands of non-self-consistent runs can differ by more)."""
    b = es.bands
    if b is not None and b.nspin == 2:
        if b.occupations is not None and np.max(np.abs(b.occupations[0] - b.occupations[1])) > 1e-3:
            return False
        return bool(np.mean(np.abs(b.eigenvalues[0] - b.eigenvalues[1])) < tol)
    d = es.dos
    if d is not None and d.nspin == 2:
        return bool(np.max(np.abs(d.total[0] - d.total[1])) < 1e-3 * max(d.total.max(), 1))
    return False


def energy_label(es: ElectronicStructure, s: PlotSettings) -> str:
    ref = s.reference
    if ref == "auto":
        ref = "fermi" if es.gap is None or es.gap.is_metal else "vbm"
    return "E − E$_\\mathrm{F}$ (eV)" if ref == "fermi" else "E − E$_\\mathrm{VBM}$ (eV)"


def _tick_positions(bands) -> tuple[list[float], list[str]]:
    """Label positions along the path; labels that meet at one distance (a repeated
    point, or a break such as K|U) are merged."""
    pos: list[float] = []
    names: list[str] = []
    for k, lab in bands.labels:
        x = float(bands.distances[k])
        if pos and abs(pos[-1] - x) < 1e-6:
            if lab not in names[-1].split("|"):
                names[-1] += f"|{lab}"
            continue
        pos.append(x)
        names.append(lab)
    return pos, names


# --------------------------------------------------------------------------- bands
def plot_bands(ax, es: ElectronicStructure, s: PlotSettings) -> None:
    b = es.bands
    if b is None or not b.path:
        raise ValueError("no band-structure path in this calculation (DOS only)")
    ref = es.reference(s.reference)
    x = b.distances
    segments = np.split(np.arange(b.nk), np.asarray(b.breaks, int) + 1)
    same = spins_identical(es)
    shown = _spin_indices(b.nspin, s.spins, same)
    for spin in shown:
        e = b.eigenvalues[spin] - ref  # (nk, nb)
        for seg in segments:
            ax.plot(x[seg], e[seg], color=SPIN_COLORS[spin], ls=SPIN_STYLES[spin], lw=1.1,
                    label=None, zorder=2)  # fmt: skip
        for j, key in enumerate(s.projections):
            w = b.projections.get(key)
            if w is None:
                continue
            ww = np.clip(w[spin], 0, None)
            visible = (e >= s.emin - 0.5) & (e <= s.emax + 0.5) & (ww > 0.02)
            kk, nn = np.nonzero(visible)
            first = spin == shown[0]
            ax.scatter(x[kk], e[kk, nn], s=s.fat_scale * ww[kk, nn],
                       color=PALETTE[j % len(PALETTE)], alpha=0.55, lw=0, zorder=3,
                       label=key if first else None)  # fmt: skip
    if len(shown) == 2:
        ax.plot([], [], color=SPIN_COLORS[0], ls="-", label="spin ↑")
        ax.plot([], [], color=SPIN_COLORS[1], ls="--", label="spin ↓")
    g = es.gap
    if s.mark_edges and g is not None and not g.is_metal and g.vbm_k is not None:
        ax.scatter([x[g.vbm_k]], [g.vbm - ref], s=36, marker="o", facecolor="white",
                   edgecolor="#222", lw=1.2, zorder=5)  # fmt: skip
        ax.scatter([x[g.cbm_k]], [g.cbm - ref], s=36, marker="o", facecolor="#222",
                   edgecolor="#222", lw=1.2, zorder=5)  # fmt: skip
    pos, names = _tick_positions(b)
    for p in pos:
        ax.axvline(p, color="#b8bcc4", lw=0.7, zorder=1)
    ax.axhline(0, color="#777", lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(pos, names)
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_ylim(s.emin, s.emax)
    ax.set_ylabel(energy_label(es, s))
    if ax.get_legend_handles_labels()[0]:
        _legend(ax)


def _legend(ax) -> None:
    leg = ax.legend(fontsize=8, loc="upper right", frameon=True, framealpha=0.9,
                    edgecolor="none", markerscale=1.5)  # fmt: skip
    leg.set_zorder(10)


# --------------------------------------------------------------------------- DOS
def _broaden(e: np.ndarray, y: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or len(e) < 3:
        return y
    de = float(np.mean(np.diff(e)))
    half = int(np.ceil(4 * sigma / de))
    t = np.arange(-half, half + 1) * de
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    kernel /= kernel.sum()
    return np.convolve(y, kernel, mode="same")


def dos_curves(es: ElectronicStructure, s: PlotSettings):
    """[(label, energies - ref, spin, values)] for the curves to draw."""
    d = es.dos
    if d is None:
        raise ValueError("no DOS in this calculation")
    ref = es.reference(s.reference)
    e = d.energies - ref
    curves = []
    for spin in _spin_indices(d.nspin, s.spins, spins_identical(es)):
        if s.show_total_dos:
            curves.append(("Total", e, spin, _broaden(e, d.total[spin], s.dos_smearing)))
        for key in s.projections:
            if key in d.projected:
                curves.append((key, e, spin, _broaden(e, d.projected[key][spin], s.dos_smearing)))
    return curves


def plot_dos(ax, es: ElectronicStructure, s: PlotSettings, vertical: bool = True) -> None:
    """DOS with energy on the y axis (``vertical``, next to bands) or on the x axis."""
    curves = dos_curves(es, s)
    window = None
    for label, e, spin, y in curves:
        sign = -1.0 if spin == 1 else 1.0
        inside = (e >= s.emin) & (e <= s.emax)
        window = inside if window is None else window | inside
        if label == "Total":
            color, kw = "#555", {"lw": 0.9}
        else:
            color = PALETTE[s.projections.index(label) % len(PALETTE)]
            kw = {"lw": 1.2}
        lab = label if spin == curves[0][2] else None
        if vertical:
            if label == "Total":
                ax.fill_betweenx(e, 0, sign * y, color="#d9dce1", lw=0, zorder=1)
            ax.plot(sign * y, e, color=color, label=lab, zorder=2, **kw)
        else:
            if label == "Total":
                ax.fill_between(e, 0, sign * y, color="#d9dce1", lw=0, zorder=1)
            ax.plot(e, sign * y, color=color, label=lab, zorder=2, **kw)
    # Scale to the visible energy window, not to deep core peaks.
    peak = max((float(np.max(np.abs(y[window]))) for *_, y in curves if window.any()),
               default=1.0)  # fmt: skip
    lim = 1.08 * peak if peak > 0 else 1.0
    mirrored = any(spin == 1 for _l, _e, spin, _y in curves) and s.spins == "both"
    lo = -lim if mirrored else 0.0
    if vertical:
        ax.set_ylim(s.emin, s.emax)
        ax.set_xlim(lo, lim)
        ax.axhline(0, color="#777", lw=0.8, ls=(0, (4, 3)))
        ax.set_xlabel("DOS (states/eV)")
        ax.set_xticks([])
    else:
        ax.set_xlim(s.emin, s.emax)
        ax.set_ylim(lo, lim)
        ax.axvline(0, color="#777", lw=0.8, ls=(0, (4, 3)))
        ax.set_xlabel(energy_label(es, s))
        ax.set_ylabel("DOS (states/eV)")
    if lo < 0:
        (ax.axvline if vertical else ax.axhline)(0, color="#999", lw=0.6)
    _legend(ax)


# --------------------------------------------------------------------------- figures
def available_kinds(es: ElectronicStructure) -> list[str]:
    """Plots that make sense. A band-path run's own DOS is not meaningful (k-points on
    lines, not a mesh), so it is only plotted when it came from another (SCF) run."""
    kinds = []
    has_bands = es.bands is not None and es.bands.path
    has_dos = es.dos is not None and (not has_bands or es.details.get("dos source"))
    if has_bands:
        kinds.append("bands")
    if has_dos:
        kinds.append("dos")
    if has_bands and has_dos:
        kinds.append("both")
    return kinds


def default_kind(es: ElectronicStructure) -> str:
    kinds = available_kinds(es)
    if not kinds:
        raise ValueError("no bands or DOS to plot")
    return "both" if "both" in kinds else kinds[0]


#: Journal-like type sizes (pt), applied to everything a plot draws.
RC = {
    "font.size": 9,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
}


def draw(fig, es: ElectronicStructure, s: PlotSettings, kind: str = "auto") -> None:
    """Draw into an existing (cleared) matplotlib Figure."""
    import matplotlib

    with matplotlib.rc_context(RC):
        _draw(fig, es, s, kind)


def _draw(fig, es: ElectronicStructure, s: PlotSettings, kind: str) -> None:
    fig.clear()
    kind = default_kind(es) if kind == "auto" else kind
    if kind == "both":
        gs = fig.add_gridspec(1, 2, width_ratios=(3, 1), wspace=0.05)
        ax_b = fig.add_subplot(gs[0])
        ax_d = fig.add_subplot(gs[1], sharey=ax_b)
        plot_bands(ax_b, es, s)
        plot_dos(ax_d, es, s, vertical=True)
        ax_d.tick_params(labelleft=False)
        ax_d.set_ylabel("")
        ax_d.set_xlabel("DOS")
    elif kind == "bands":
        plot_bands(fig.add_subplot(), es, s)
    elif kind == "dos":
        plot_dos(fig.add_subplot(), es, s, vertical=False)
    else:
        raise ValueError(f"unknown plot kind {kind!r}")


def figure(es: ElectronicStructure, s: PlotSettings | None = None, kind: str = "auto",
           size: tuple[float, float] = (6.4, 4.2)):  # fmt: skip
    """A new Figure (no pyplot state), e.g. for ``fig.savefig("bands.pdf")``."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100, layout="constrained")  # layout independent of rc
    draw(fig, es, s or PlotSettings(), kind)
    return fig


# --------------------------------------------------------------------------- data export
def export_csv(es: ElectronicStructure, s: PlotSettings, path: str | Path, kind: str) -> Path:
    """The plotted data as CSV: bands (one row per k-point and band) or DOS columns."""
    path = Path(path)
    ref = es.reference(s.reference)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        zero = "Fermi level" if es.reference(s.reference) == es.efermi else "VBM"
        w.writerow([f"# energies in eV relative to the {zero} ({ref:.6f} eV)"])
        if kind == "bands":
            b = es.bands
            keys = [k for k in s.projections if k in b.projections]
            w.writerow(["spin", "k_index", "distance", "kx", "ky", "kz", "label", "band",
                        "energy", *keys])  # fmt: skip
            for spin in range(b.nspin):
                for k in range(b.nk):
                    for n in range(b.nbands):
                        w.writerow([
                            "up" if spin == 0 else "down", k, f"{b.distances[k]:.6f}",
                            *(f"{x:.6f}" for x in b.kpoints[k]), b.label_at(k), n,
                            f"{b.eigenvalues[spin, k, n] - ref:.6f}",
                            *(f"{b.projections[key][spin, k, n]:.5f}" for key in keys),
                        ])  # fmt: skip
        else:
            d = es.dos
            keys = [k for k in s.projections if k in d.projected]
            names = ["total", *keys]
            spins = ["up", "down"] if d.nspin == 2 else [""]
            w.writerow(["energy", *[f"{n} {sp}".strip() for n in names for sp in spins]])
            for i, e in enumerate(d.energies):
                row = [f"{e - ref:.6f}"]
                for n in names:
                    arr = d.total if n == "total" else d.projected[n]
                    row += [f"{arr[sp, i]:.6f}" for sp in range(d.nspin)]
                w.writerow(row)
    return path
