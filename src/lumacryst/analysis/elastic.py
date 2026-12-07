"""Second-order elastic constants from stress and strain (K01, K02).

The fit and the derived moduli are pymatgen's (``pymatgen.analysis.elasticity``); this
module does the bookkeeping around them:

* **strains** are Green–Lagrange strains of each deformed cell relative to the
  reference cell, inferred from the two cells (F = (L_ref⁻¹ L_def)ᵀ, E = ½(FᵀF − I)),
  so any set of deformed runs can be fitted, not only ones we wrote;
* **stresses** are in GPa, tensile positive (VASP's kB values are converted when
  read, see :mod:`lumacryst.io.elastic`); the reference cell's residual stress is
  subtracted before fitting;
* the fit is a least-squares solution of stress = C strain over all pairs (pymatgen's
  ``from_pseudoinverse``), so it works for any number of strain states covering the
  six independent ones;
* **checks**: the six strain states must be covered; the tensor symmetrised by the
  crystal's point group (``fit_to_structure``) is compared with the raw fit; Born
  stability is the positive definiteness of the 6×6 matrix (Mouhat & Coudert, Phys.
  Rev. B 90, 224104 (2014)), which holds for every crystal system;
* **moduli**: Voigt, Reuss and Hill bulk and shear moduli, Young's modulus, Poisson's
  ratio, the universal anisotropy index A^U (Ranganathan & Ostoja-Starzewski 2008) and
  the Debye temperature (Anderson's formula, needs the structure).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")


@dataclass(frozen=True)
class StrainStress:
    strain: np.ndarray  # 3×3 Green–Lagrange strain
    stress: np.ndarray  # 3×3, GPa, tensile positive
    source: str = ""


def green_lagrange(reference_cell, deformed_cell) -> np.ndarray:
    """Strain of ``deformed_cell`` relative to ``reference_cell`` (rows: lattice vectors)."""
    ref = np.asarray(reference_cell, float)
    dfm = np.asarray(deformed_cell, float)
    f = (np.linalg.inv(ref) @ dfm).T  # deformation gradient: dfm.T = F ref.T
    return 0.5 * (f.T @ f - np.eye(3))


def voigt(tensor: np.ndarray, strain: bool = False) -> np.ndarray:
    """3×3 → 6 (strains with engineering shear: gamma = 2 eps)."""
    t = np.asarray(tensor, float)
    v = np.array([t[0, 0], t[1, 1], t[2, 2], t[1, 2], t[0, 2], t[0, 1]])
    if strain:
        v[3:] *= 2
    return v


@dataclass(frozen=True)
class ElasticResult:
    c: np.ndarray  # 6×6 Voigt, GPa (as fitted)
    c_sym: np.ndarray | None  # symmetrised by the crystal's point group
    n_pairs: int
    k_voigt: float
    k_reuss: float
    k_vrh: float
    g_voigt: float
    g_reuss: float
    g_vrh: float
    young: float  # GPa, from K_VRH and G_VRH
    poisson: float
    anisotropy: float  # universal index A^U (0 for isotropic)
    debye: float | None  # K
    stable: bool
    eigenvalues: np.ndarray  # of the 6×6 matrix, GPa
    residual: float  # GPa, RMS of stress − C strain over the pairs
    warnings: tuple[str, ...] = ()
    extra: dict = field(default_factory=dict)  # cubic: Zener ratio, Cauchy pressure

    @property
    def matrix(self) -> np.ndarray:
        """The tensor to report: symmetrised when a structure was given."""
        return self.c if self.c_sym is None else self.c_sym

    @property
    def text(self) -> str:
        lines = ["Cij (GPa, Voigt):"]
        lines += ["  " + " ".join(f"{x:8.1f}" for x in row) for row in self.matrix]
        lines.append(f"Bulk modulus K: Voigt {self.k_voigt:.1f}, Reuss {self.k_reuss:.1f}, "
                     f"Hill {self.k_vrh:.1f} GPa")  # fmt: skip
        lines.append(f"Shear modulus G: Voigt {self.g_voigt:.1f}, Reuss {self.g_reuss:.1f}, "
                     f"Hill {self.g_vrh:.1f} GPa")  # fmt: skip
        lines.append(f"Young's modulus {self.young:.1f} GPa, Poisson's ratio {self.poisson:.3f}, "
                     f"universal anisotropy {self.anisotropy:.3f}")  # fmt: skip
        if self.debye is not None:
            lines.append(f"Debye temperature {self.debye:.0f} K")
        for k, v in self.extra.items():
            lines.append(f"{k} {v:.3f}")
        low = self.eigenvalues.min()
        lines.append("Mechanically stable (Born)" if self.stable
                     else f"NOT mechanically stable: lowest eigenvalue {low:.1f} GPa")  # fmt: skip
        lines.append(f"{self.n_pairs} strain–stress pairs, RMS residual {self.residual:.3f} GPa")
        lines += [f"Warning: {w}" for w in self.warnings]
        return "\n".join(lines)


def strain_states(pairs: list[StrainStress], tol: float = 1e-5) -> set[int]:
    """Which of the six Voigt strain components the pairs exercise."""
    covered = set()
    for p in pairs:
        v = voigt(p.strain, strain=True)
        covered |= {k for k in range(6) if abs(v[k]) > tol}
    return covered


def fit(pairs: list[StrainStress], structure=None, eq_stress=None) -> ElasticResult:
    """Least-squares Cij from the pairs; ``structure`` symmetrises the tensor and gives
    the Debye temperature; ``eq_stress`` (3×3 GPa) is subtracted from every stress."""
    from pymatgen.analysis.elasticity import ElasticTensor, Strain, Stress

    if len(pairs) < 6:
        raise ValueError(f"need at least 6 strain–stress pairs, got {len(pairs)}")
    missing = set(range(6)) - strain_states(pairs)
    if missing:
        names = ", ".join(VOIGT[k] for k in sorted(missing))
        raise ValueError(f"the strains never exercise {names}: add those deformations")
    eq = np.zeros((3, 3)) if eq_stress is None else np.asarray(eq_stress, float)
    strains = [Strain(p.strain) for p in pairs]
    stresses = [Stress(p.stress - eq) for p in pairs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        et = ElasticTensor.from_pseudoinverse(strains, stresses)
    c = np.asarray(et.voigt, float)
    eps = np.array([voigt(p.strain, True) for p in pairs])
    sig = np.array([voigt(p.stress - eq) for p in pairs])
    residual = float(np.sqrt(np.mean((eps @ c.T - sig) ** 2)))
    notes = []
    if np.abs(eps).max() > 0.03:
        notes.append(f"strains up to {100 * np.abs(eps).max():.1f} % (engineering): the "
                     "linear fit may pick up non-linear effects; ±0.5–1 % is usual")  # fmt: skip
    if np.abs(eq).max() > 1.0:
        notes.append(f"the reference cell is under {np.abs(eq).max():.1f} GPa of stress: "
                     "relax it first")  # fmt: skip
    asym = float(np.abs(c - c.T).max())
    if asym > 0.05 * max(np.abs(c).max(), 1e-9) and asym > 2.0:
        notes.append(f"Cij is not symmetric (up to {asym:.1f} GPa): noisy stresses or "
                     "unrelaxed ions")  # fmt: skip
    return _finish(c, structure, len(pairs), residual, notes)


def _finish(c, structure, n_pairs: int, residual: float, notes: list, unit: str = "GPa"):
    """Symmetrise the fitted tensor and work out everything that follows from it."""
    from pymatgen.analysis.elasticity import ElasticTensor

    c = 0.5 * (c + c.T)
    c_sym = None
    debye = None
    pmg = None
    if structure is not None:
        pmg = structure.to_pymatgen() if hasattr(structure, "to_pymatgen") else structure
        if not hasattr(pmg, "lattice"):
            pmg = None  # a molecule has no crystal symmetry to fit to
    if pmg is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sym = ElasticTensor.from_voigt(c).fit_to_structure(pmg)
        c_sym = np.asarray(sym.voigt, float)
        dev = float(np.abs(c - c_sym).max())
        if dev > max(2.0, 0.05 * np.abs(c).max()):
            notes.append(f"the fit breaks the crystal's symmetry by up to {dev:.1f} GPa")
    final = ElasticTensor.from_voigt(c if c_sym is None else c_sym)
    eig = np.linalg.eigvalsh(np.asarray(final.voigt))
    stable = bool(eig.min() > 0)
    if stable:
        k_v, k_r, k_h = float(final.k_voigt), float(final.k_reuss), float(final.k_vrh)
        g_v, g_r, g_h = float(final.g_voigt), float(final.g_reuss), float(final.g_vrh)
        young = 9 * k_h * g_h / (3 * k_h + g_h)
        poisson = (3 * k_h - 2 * g_h) / (2 * (3 * k_h + g_h))
        anis = 5 * g_v / g_r + k_v / k_r - 6
        if pmg is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    debye = float(final.debye_temperature(pmg))
                except Exception:  # pymatgen needs a valid structure
                    debye = None
    else:  # Reuss averages and derived moduli are meaningless for unstable tensors
        k_v, g_v = float(final.k_voigt), float(final.g_voigt)
        k_r = g_r = k_h = g_h = young = poisson = anis = float("nan")
    m = np.asarray(final.voigt)
    extra = {}
    if np.allclose(m[0, 0], [m[1, 1], m[2, 2]], rtol=1e-3) and np.allclose(
        m[3, 3], [m[4, 4], m[5, 5]], rtol=1e-3) and np.allclose(m[0, 1], [m[0, 2], m[1, 2]],
                                                                 rtol=1e-3):  # fmt: skip
        extra["Zener anisotropy 2C44/(C11−C12)"] = 2 * m[3, 3] / (m[0, 0] - m[0, 1])
        extra["Cauchy pressure C12−C44 (GPa)"] = m[0, 1] - m[3, 3]
    return ElasticResult(c, c_sym, n_pairs, k_v, k_r, k_h, g_v, g_r, g_h, young, poisson,
                         anis, debye, stable, eig, residual, tuple(notes), extra)  # fmt: skip


#: eV/Å³ in GPa.
EV_A3_GPA = 160.21766208

#: The 21 pairs (i ≤ j) of Voigt components, in the order the energy route strains them.
PAIRS = tuple((i, j) for i in range(6) for j in range(i, 6))


def fit_energy(strains, energies, volume: float, structure=None) -> ElasticResult:
    """Cij from the *energies* of strained cells (K01, the energy–strain route).

    ``strains`` are 3×3 Green–Lagrange strains relative to the reference cell,
    ``energies`` the total energies of the same cells in eV (the reference may be
    among them, at zero strain), ``volume`` the reference cell's volume in Å³. The fit
    is E = E₀ + V₀(σ₀·ε + ½ εᵀCε) in Voigt notation with engineering shears: one
    energy, six residual stresses and 21 constants, so it needs at least 28 cells and,
    unlike the stress route, cells that strain two components at once: an energy has
    one number per run where a stress has six.
    """
    eps = np.array([voigt(np.asarray(e, float), True) for e in strains])
    energy = np.asarray(energies, float)
    if len(eps) != len(energy):
        raise ValueError("one energy per strained cell is needed")
    if volume <= 0:
        raise ValueError("the reference volume must be positive")
    columns = [np.ones(len(eps)), *eps.T]
    for i, j in PAIRS:
        columns.append(0.5 * eps[:, i] ** 2 if i == j else eps[:, i] * eps[:, j])
    design = np.array(columns).T
    if len(eps) < design.shape[1]:
        raise ValueError(f"the energy route needs at least {design.shape[1]} cells "
                         f"(21 constants, 6 stresses, 1 energy); there are {len(eps)}")  # fmt: skip
    # scaled so that a strain of 1 % is of order one: the columns differ by 10⁴ otherwise
    scale = np.abs(design).max(axis=0)
    if np.any(scale < 1e-14):
        raise ValueError("the strains do not exercise every pair of components: use the "
                         "cells written for the energy route")  # fmt: skip
    solution, _res, rank, _sv = np.linalg.lstsq(design / scale, energy, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("the strained cells do not determine all 21 constants: some pair "
                         "of strain components never varies together")  # fmt: skip
    solution = solution / scale
    c = np.zeros((6, 6))
    for value, (i, j) in zip(solution[7:], PAIRS, strict=True):
        c[i, j] = c[j, i] = value / volume * EV_A3_GPA
    stress0 = solution[1:7] / volume * EV_A3_GPA
    misfit = energy - design @ solution
    notes = [f"fitted to energies; RMS misfit {1000 * np.sqrt(np.mean(misfit**2)):.3f} meV "
             "per cell"]  # fmt: skip
    if np.abs(eps).max() > 0.03:
        notes.append(f"strains up to {100 * np.abs(eps).max():.1f} %: the quadratic fit may "
                     "pick up anharmonic terms; ±0.5–1 % is usual")  # fmt: skip
    if np.abs(stress0).max() > 1.0:
        notes.append(f"the reference cell is under {np.abs(stress0).max():.1f} GPa of stress "
                     "(from the linear term): relax it first")  # fmt: skip
    # the residual is reported in GPa like the stress route's: the misfit as a pressure
    residual = float(np.sqrt(np.mean(misfit**2)) / volume * EV_A3_GPA / max(
        np.abs(eps).max() ** 2, 1e-12))  # fmt: skip
    return _finish(c, structure, len(eps), residual, notes)


def energy_deformations(magnitudes=(-0.01, -0.005, 0.005, 0.01)) -> list[tuple[str, np.ndarray]]:
    """(name, 3×3 tensor strain) for the energy route: every pair of Voigt components
    strained together, at each magnitude. 21 pairs × the magnitudes."""
    index = {3: (1, 2), 4: (0, 2), 5: (0, 1)}
    out = []
    for i, j in PAIRS:
        for e in magnitudes:
            strain = np.zeros((3, 3))
            for k in {i, j}:
                if k < 3:
                    strain[k, k] = e
                else:
                    a, b = index[k]
                    strain[a, b] = strain[b, a] = e
            name = VOIGT[i] if i == j else f"{VOIGT[i]}+{VOIGT[j]}"
            out.append((f"{name}_{e:+.4f}", strain))
    return out


def deformations(norm_strains=(-0.01, -0.005, 0.005, 0.01),
                 shear_strains=(-0.01, -0.005, 0.005, 0.01)) -> list[np.ndarray]:  # fmt: skip
    """Deformation gradients for independent strain states: each of the six Voigt
    components alone, at the given (tensor) strains."""
    out = []
    for k in range(6):
        for e in norm_strains if k < 3 else shear_strains:
            strain = np.zeros((3, 3))
            if k < 3:
                strain[k, k] = e
            else:
                i, j = {3: (1, 2), 4: (0, 2), 5: (0, 1)}[k]
                strain[i, j] = strain[j, i] = e
            out.append(deformation_from_strain(strain))
    return out


def deformation_from_strain(strain: np.ndarray) -> np.ndarray:
    """The symmetric deformation gradient F with ½(FᵀF − I) = strain."""
    from scipy.linalg import sqrtm

    f = np.real(sqrtm(np.eye(3) + 2 * np.asarray(strain, float)))
    return 0.5 * (f + f.T)
