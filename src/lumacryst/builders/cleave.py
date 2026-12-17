"""Cleavage and adhesion (R24): open a stack along a plane and measure what it costs.

A plane parallel to the a-b face of the cell is chosen at a height along its normal.
Every atom above the plane moves away by the opening, and the cell grows by the same
amount along the normal, so exactly one gap opens (the periodic image below the
cell is not touched). From the energies of the joined and the opened structure:

* work of separation W_sep = (E_open - E_joined) / A, the reversible energy to make
  the two new surfaces (= 2 gamma for a cut through a single crystal, = gamma_1 +
  gamma_2 - gamma_12 for an interface);
* the Griffith energy release rate of a brittle crack, G_c = W_sep, and the
  fracture toughness K_Ic = sqrt(E' G_c) with E' = E / (1 - nu^2) in plane strain;
* from a series of openings, the universal binding energy relation of Rose, Smith
  and Ferrante (Phys. Rev. B 29, 2963 (1984)), E(d) = E_inf - W A (1 + d/l) e^(-d/l),
  whose fit gives W and the length scale l.

Written from those definitions; nothing is taken from another program.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

#: eV/Å² to J/m².
EV_A2_TO_J_M2 = 16.021766208


class CleaveError(ValueError):
    """The stack cannot be opened as asked."""


def normal(cell) -> np.ndarray:
    """Unit normal of the a-b face, pointing the way c goes."""
    cell = np.asarray(cell, float)
    n = np.cross(cell[0], cell[1])
    length = np.linalg.norm(n)
    if length < 1e-9:
        raise CleaveError("the cell has no a-b face")
    n /= length
    return n if n @ cell[2] > 0 else -n


def heights(atoms) -> np.ndarray:
    """Height of every atom along the normal, measured from the cell's origin and
    wrapped into the cell's own height."""
    cell = atoms.cell.array
    frac = np.linalg.solve(cell.T, atoms.positions.T).T
    frac[:, 2] %= 1.0
    return frac[:, 2] * float(cell[2] @ normal(cell))


def cleavage_planes(atoms, tol: float = 0.3) -> list[float]:
    """Heights half way between neighbouring layers: the places a cut makes sense."""
    h = np.sort(heights(atoms))
    planes = []
    for a, b in itertools.pairwise(h):
        if b - a > tol:
            planes.append(float((a + b) / 2))
    return planes


@dataclass
class CleaveReport:
    height: float
    gap: float
    area: float  # Å²
    above: int
    below: int
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        text = (f"Opened {self.gap:g} Å at height {self.height:.3f} Å: {self.below} atoms "
                f"below, {self.above} above, face {self.area:.3f} Å²")  # fmt: skip
        return "\n".join([text, *self.notes])


def cleave(atoms, height: float, gap: float):
    """Open a gap of ``gap`` Å at ``height`` Å along the normal. Returns (atoms, report)."""
    if atoms.cell.rank < 3:
        raise CleaveError("opening a stack needs a cell")
    if gap < 0:
        raise CleaveError("the opening cannot be negative")
    cell = atoms.cell.array.copy()
    n = normal(cell)
    top = float(cell[2] @ n)
    if not 0.0 < height < top:
        raise CleaveError(f"the plane must lie inside the cell (0 to {top:.3f} Å)")
    h = heights(atoms)
    above = h > height
    out = atoms.copy()
    frac = np.linalg.solve(cell.T, out.positions.T).T
    frac[:, 2] %= 1.0
    positions = frac @ cell + np.outer(above, n) * gap
    cell[2] = cell[2] + n * gap
    out.set_cell(cell, scale_atoms=False)
    out.set_positions(positions)
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    notes = []
    closest = float(np.min(np.abs(h - height))) if len(h) else 0.0
    if closest < 0.3:
        notes.append(f"an atom lies {closest:.2f} Å from the plane: the cut goes through a "
                     "layer; pick a height between layers")  # fmt: skip
    if not above.any() or above.all():
        notes.append("every atom is on one side of the plane: nothing is separated")
    return out, CleaveReport(float(height), float(gap), area, int(above.sum()),
                             int((~above).sum()), notes)  # fmt: skip


def opening_series(atoms, height: float, gaps) -> list:
    """The stack opened by each of ``gaps`` Å, for an energy-against-opening curve."""
    return [cleave(atoms, height, float(g))[0] for g in gaps]


@dataclass
class Separation:
    work: float  # J/m²
    area: float  # Å²
    toughness: float | None = None  # MPa m^1/2
    length: float | None = None  # Å, from the binding-energy fit
    fit_rms: float | None = None  # eV

    def summary(self) -> str:
        lines = [f"work of separation {self.work:.4g} J/m² (Griffith G_c the same)"]
        if self.toughness is not None:
            lines.append(f"fracture toughness K_Ic {self.toughness:.4g} MPa·m^1/2")
        if self.length is not None:
            lines.append(f"binding-energy length l = {self.length:.3g} Å "
                         f"(fit RMS {1000 * (self.fit_rms or 0):.3g} meV)")  # fmt: skip
        return "\n".join(lines)


def work_of_separation(e_joined: float, e_open: float, area: float) -> float:
    """W_sep in J/m² from two total energies (eV) and the face area (Å²)."""
    if area <= 0:
        raise CleaveError("the face area must be positive")
    return (float(e_open) - float(e_joined)) / float(area) * EV_A2_TO_J_M2


def toughness(work: float, youngs: float, poisson: float = 0.3,
              plane_strain: bool = True) -> float:  # fmt: skip
    """Griffith K_Ic (MPa m^1/2) from W_sep (J/m²) and Young's modulus (GPa)."""
    if youngs <= 0:
        raise CleaveError("Young's modulus must be positive")
    if not -1.0 < poisson < 0.5:
        raise CleaveError("Poisson's ratio lies between -1 and 0.5")
    modulus = youngs * 1e9 / ((1.0 - poisson**2) if plane_strain else 1.0)
    return float(np.sqrt(modulus * max(work, 0.0))) / 1e6


def binding_curve(gaps, energies, area: float) -> Separation:
    """Fit E(d) = E_inf - W A (1 + d/l) exp(-d/l) to energies (eV) at openings (Å)."""
    from scipy.optimize import curve_fit

    d = np.asarray(gaps, float)
    e = np.asarray(energies, float)
    if len(d) < 4 or len(d) != len(e):
        raise CleaveError("the fit needs at least four openings with an energy each")
    if area <= 0:
        raise CleaveError("the face area must be positive")

    def model(x, e_inf, w, length):
        return e_inf - w * area * (1.0 + x / length) * np.exp(-x / length)

    order = np.argsort(d)
    d, e = d[order], e[order]
    guess = (e[-1], max((e[-1] - e[0]) / area, 1e-3), 0.6)
    try:
        params, _cov = curve_fit(model, d, e, p0=guess, maxfev=20000)
    except Exception as error:  # scipy raises several kinds
        raise CleaveError(f"the binding-energy fit did not converge ({error})") from error
    _e_inf, w, length = (float(p) for p in params)
    rms = float(np.sqrt(np.mean((model(d, *params) - e) ** 2)))
    return Separation(w * EV_A2_TO_J_M2, float(area), length=abs(length), fit_rms=rms)
