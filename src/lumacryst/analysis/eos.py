"""Equation-of-state fits (K04): E(V) → V0, E0, B0, B0'.

The fits are pymatgen's (``pymatgen.analysis.eos.EOS``): Birch–Murnaghan, Vinet,
Murnaghan, Birch, Poirier–Tarantola, deltafactor and a numerical polynomial. What we
add is the bookkeeping around them:

* energies and volumes are normalised per atom (default) or per cell, so runs of
  different cells (a primitive and a conventional cell) can be fitted together;
* checks that the fit can be trusted: at least ``n_params + 2`` points, the minimum
  inside the sampled volumes, the sampled range around V0, and the RMS residual;
* for a reference structure, V0 as a lattice parameter: the reference cell scaled
  isotropically to V0 (and a0 itself for a cubic cell).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

#: Fit forms: pymatgen model name -> label.
FORMS = {
    "birch_murnaghan": "Birch–Murnaghan (3rd order)",
    "vinet": "Vinet",
    "murnaghan": "Murnaghan",
    "birch": "Birch",
    "pourier_tarantola": "Poirier–Tarantola",
    "deltafactor": "deltafactor (polynomial in V^(-2/3))",
    "numerical_eos": "numerical (polynomial)",
}
EV_A3_TO_GPA = 160.21766208
PARAMETERS = 4  # E0, V0, B0, B0'


@dataclass(frozen=True)
class EosPoint:
    volume: float  # Å³ of the whole cell
    energy: float  # eV of the whole cell
    n_atoms: int
    source: str = ""
    formula: str = ""


@dataclass(frozen=True)
class EosFit:
    form: str
    per: str  # "atom" or "cell"
    v0: float  # Å³ per atom (or cell)
    e0: float  # eV per atom (or cell)
    b0: float  # GPa
    b1: float  # B0' (dimensionless; nan for the numerical fit's own definition)
    rms: float  # meV per atom (or cell)
    volumes: np.ndarray
    energies: np.ndarray
    warnings: tuple[str, ...] = ()
    lattice: dict = field(default_factory=dict)  # a0 or scaled cell for a reference structure
    _eos: object = None

    def energy(self, v) -> np.ndarray:
        return np.asarray(self._eos.func(np.asarray(v, float)), float)

    @property
    def text(self) -> str:
        unit = "atom" if self.per == "atom" else "cell"
        lines = [
            f"{FORMS[self.form]}: V0 = {self.v0:.4f} Å³/{unit}, E0 = {self.e0:.6f} eV/{unit}",
            f"B0 = {self.b0:.2f} GPa, B0' = {self.b1:.3f}, RMS {self.rms:.3f} meV/{unit}",
        ]
        if "a0" in self.lattice:
            lines.append(f"a0 = {self.lattice['a0']:.5f} Å (cubic cell)")
        elif "scale" in self.lattice:
            abc = ", ".join(f"{x:.4f}" for x in self.lattice["abc"])
            lines.append(
                f"Reference cell scaled by {self.lattice['scale']:.5f} (a, b, c = {abc} Å)"
            )
        lines += [f"Warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def normalise(points: list[EosPoint], per: str = "atom") -> tuple[np.ndarray, np.ndarray]:
    if per not in ("atom", "cell"):
        raise ValueError("per must be 'atom' or 'cell'")
    if per == "cell" and len({p.n_atoms for p in points}) > 1:
        raise ValueError("the runs have different numbers of atoms: fit per atom")
    scale = np.array([p.n_atoms if per == "atom" else 1 for p in points], float)
    v = np.array([p.volume for p in points]) / scale
    e = np.array([p.energy for p in points]) / scale
    return v, e


def fit(points: list[EosPoint], form: str = "birch_murnaghan", per: str = "atom",
        reference=None) -> EosFit:  # fmt: skip
    """Fit ``points``. ``reference``: a Structure whose cell is scaled to V0."""
    from pymatgen.analysis.eos import EOS

    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}; choose from {', '.join(FORMS)}")
    if len(points) < PARAMETERS:
        raise ValueError(f"an equation of state needs at least {PARAMETERS} points "
                         "(6 or more advised)")  # fmt: skip
    formulas = {p.formula for p in points if p.formula}
    notes = []
    if len(formulas) > 1:
        raise ValueError(f"the runs are of different compounds: {', '.join(sorted(formulas))}")
    v, e = normalise(points, per)
    order = np.argsort(v)
    v, e = v[order], e[order]
    if len(np.unique(np.round(v, 6))) < len(v):
        notes.append("some points share a volume")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            eos = EOS(form).fit(v, e)
        except Exception as exc:  # pymatgen raises several kinds on a failed fit
            raise ValueError(f"the {FORMS[form]} fit failed: {exc}") from exc
    v0, e0, b0 = float(eos.v0), float(eos.e0), float(eos.b0) * EV_A3_TO_GPA
    b1 = float(eos.b1)
    rms = float(np.sqrt(np.mean((eos.func(v) - e) ** 2)) * 1000)
    if len(v) < PARAMETERS + 2:
        notes.append(f"only {len(v)} points for {PARAMETERS} parameters: use 6 or more")
    if not (v.min() < v0 < v.max()):
        notes.append("the minimum lies outside the sampled volumes: extend the range")
    else:
        lo, hi = (v0 - v.min()) / v0, (v.max() - v0) / v0
        if min(lo, hi) < 0.02:
            notes.append(f"the points reach only {100 * min(lo, hi):.1f} % on one side of V0: "
                         "sample about ±5 % around it")  # fmt: skip
    if b0 <= 0:
        notes.append("negative bulk modulus: the points do not describe a minimum")
    lattice = scaled_reference(reference, v0, per) if reference is not None else {}
    return EosFit(form, per, v0, e0, b0, b1, rms, v, e, tuple(notes), lattice, eos)


def scaled_reference(structure, v0: float, per: str) -> dict:
    """The reference cell scaled isotropically to the volume V0 (per atom or cell)."""
    cell = np.asarray(structure.cell, float)
    volume = abs(np.linalg.det(cell))
    target = v0 * (len(structure) if per == "atom" else 1)
    scale = (target / volume) ** (1 / 3)
    abc = np.linalg.norm(cell, axis=1) * scale
    out = {"scale": float(scale), "abc": tuple(float(x) for x in abc)}
    unit = cell / np.linalg.norm(cell, axis=1)[:, None]
    angles = [np.degrees(np.arccos(np.clip(unit[i] @ unit[j], -1, 1)))
              for i, j in ((1, 2), (0, 2), (0, 1))]  # fmt: skip
    if np.allclose(abc, abc[0], rtol=1e-4) and np.allclose(angles, 90.0, atol=1e-3):
        out["a0"] = float(abc[0])
    return out


def strained_volumes(points: int = 7, span: float = 0.06) -> np.ndarray:
    """Volume factors from 1 − span to 1 + span (evenly spaced, 1 included when the
    number of points is odd)."""
    if points < 3:
        raise ValueError("at least 3 points")
    return np.linspace(1 - span, 1 + span, points)
