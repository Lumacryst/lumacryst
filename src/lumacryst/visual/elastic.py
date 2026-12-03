"""Plots of elastic constants (K01, K02): the Cij matrix and the directional Young's modulus."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from lumacryst.analysis.elastic import ElasticResult
from lumacryst.visual.plots import PALETTE

LABELS = ("1 xx", "2 yy", "3 zz", "4 yz", "5 xz", "6 xy")


def directional_young(c: np.ndarray, plane: str = "xy", n: int = 361):
    """(angles, E(angle)) in GPa for directions in a Cartesian plane:
    1/E(d) = d_i d_j d_k d_l S_ijkl with S the compliance tensor."""
    from pymatgen.analysis.elasticity import ElasticTensor

    s = np.asarray(ElasticTensor.from_voigt(c).compliance_tensor)
    i, j = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    t = np.linspace(0, 2 * np.pi, n)
    d = np.zeros((n, 3))
    d[:, i], d[:, j] = np.cos(t), np.sin(t)
    inv = np.einsum("ni,nj,nk,nl,ijkl->n", d, d, d, d, s)
    with np.errstate(divide="ignore"):
        return t, 1.0 / inv


def draw(fig, result: ElasticResult, plane: str = "xy") -> None:
    """Left: the 6×6 matrix in GPa with its values. Right: Young's modulus by direction in
    a plane, with the polycrystal (Hill) value as a dashed circle; only for stable tensors."""
    ax, polar = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2, projection="polar")
    c = result.matrix
    bound = max(float(np.abs(c).max()), 1e-9)
    ax.imshow(c, cmap="RdBu_r", vmin=-bound, vmax=bound)
    for (r, k), v in np.ndenumerate(c):
        if abs(v) >= 0.05:
            ax.text(k, r, f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}", ha="center",
                    va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * bound else "#222222")  # fmt: skip
    ax.set_xticks(range(6), LABELS, fontsize=7, rotation=45)
    ax.set_yticks(range(6), LABELS, fontsize=7)
    ax.set_title("Cij (GPa)", fontsize=10)
    if not result.stable:
        polar.set_axis_off()
        polar.text(0.5, 0.5, "not mechanically stable\n(no directional modulus)",
                   transform=polar.transAxes, ha="center", va="center", fontsize=9)  # fmt: skip
        return
    t, e = directional_young(c, plane)
    polar.plot(t, e, color=PALETTE[0], lw=1.6, label="E(direction)")
    polar.plot(t, np.full_like(t, result.young), color=PALETTE[1], lw=1.0, ls="--",
               label=f"Hill average {result.young:.0f} GPa")  # fmt: skip
    polar.set_ylim(0, float(np.nanmax(e)) * 1.1)
    polar.set_title(f"Young's modulus in the {plane} plane (GPa)", fontsize=10)
    polar.tick_params(labelsize=7)
    polar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), fontsize=8, frameon=False)


def figure(result: ElasticResult, size=(9.0, 4.2), plane: str = "xy"):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=100, layout="constrained")
    draw(fig, result, plane)
    return fig


def to_dict(result: ElasticResult) -> dict:
    return {"C_GPa": result.matrix.tolist(), "C_raw_GPa": result.c.tolist(),
            "K_voigt": result.k_voigt, "K_reuss": result.k_reuss, "K_vrh": result.k_vrh,
            "G_voigt": result.g_voigt, "G_reuss": result.g_reuss, "G_vrh": result.g_vrh,
            "E_GPa": result.young, "poisson": result.poisson, "anisotropy": result.anisotropy,
            "debye_K": result.debye, "stable": result.stable, "pairs": result.n_pairs,
            "eigenvalues_GPa": np.asarray(result.eigenvalues).tolist(),
            "residual_GPa": result.residual, "warnings": list(result.warnings),
            **{k: float(v) for k, v in result.extra.items()}}  # fmt: skip


def export(result: ElasticResult, path: str | Path) -> Path:
    """JSON for ``.json``, otherwise the 6×6 matrix as CSV with the moduli as comments."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(to_dict(result), indent=2, ensure_ascii=False),
                        encoding="utf-8")  # fmt: skip
        return path
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["# Cij (GPa), Voigt order xx yy zz yz xz xy"])
        for row in result.matrix:
            w.writerow([f"{v:.4f}" for v in row])
        w.writerow([f"# K_VRH={result.k_vrh:.3f}", f"G_VRH={result.g_vrh:.3f}",
                    f"E={result.young:.3f}", f"nu={result.poisson:.4f}",
                    f"stable={result.stable}"])  # fmt: skip
    return path
