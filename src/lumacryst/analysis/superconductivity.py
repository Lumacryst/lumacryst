"""Superconducting Tc from the electron-phonon coupling (R09).

Two closed forms are given, both from Eliashberg theory:

* **McMillan (1968)**, with the Debye temperature:
  Tc = (Theta_D / 1.45) exp[-1.04 (1 + lam) / (lam - mu* (1 + 0.62 lam))]
* **Allen and Dynes (1975)**, with the logarithmic average frequency and, for strong
  coupling, the second moment:
  Tc = f1 f2 (omega_log / 1.2) exp[...the same...], with
  f1 = [1 + (lam / L1)^(3/2)]^(1/3),  L1 = 2.46 (1 + 3.8 mu*),
  f2 = 1 + (omega_2 / omega_log - 1) lam^2 / (lam^2 + L2^2),
  L2 = 1.82 (1 + 6.3 mu*) (omega_2 / omega_log).
  With f1 = f2 = 1 this is the "modified McMillan" formula most papers quote.

lam is the electron-phonon coupling constant and mu* the Coulomb pseudopotential
(0.10-0.15 for ordinary metals; not computed from first principles here). From an
Eliashberg function alpha^2 F(omega):

  lam = 2 int alpha^2F / omega,   omega_log = exp[(2 / lam) int ln(omega) alpha^2F / omega],
  omega_2 = [(2 / lam) int omega alpha^2F]^(1/2).

Frequencies are carried in kelvin (k_B = 1); helpers convert meV, THz and cm^-1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

K_PER_MEV = 11.604518  # 1 meV / k_B in K
K_PER_THZ = 47.992430  # h * 1 THz / k_B in K
K_PER_CM = 1.4387769  # h c * 1 cm^-1 / k_B in K
UNITS = {"K": 1.0, "meV": K_PER_MEV, "THz": K_PER_THZ, "cm-1": K_PER_CM}


class TcError(ValueError):
    """Parameters the formulas cannot use."""


def to_kelvin(value: float, unit: str) -> float:
    try:
        return float(value) * UNITS[unit]
    except KeyError:
        raise TcError(f"unknown unit {unit!r}; use one of {', '.join(UNITS)}") from None


def _exponent(lam: float, mu: float) -> float:
    denominator = lam - mu * (1 + 0.62 * lam)
    if denominator <= 0:
        return -np.inf  # the Coulomb repulsion wins: no superconductivity in these forms
    return -1.04 * (1 + lam) / denominator


def _check(lam: float, mu: float) -> None:
    if lam <= 0:
        raise TcError("the coupling constant must be positive")
    if not 0 <= mu < 0.5:
        raise TcError("mu* must be between 0 and 0.5 (usually 0.10-0.15)")


def mcmillan(lam: float, theta_d: float, mu: float = 0.10) -> float:
    """McMillan's Tc in K, from the Debye temperature in K."""
    _check(lam, mu)
    return float(theta_d / 1.45 * np.exp(_exponent(lam, mu)))


def strong_coupling(lam: float, mu: float, omega_log: float,
                    omega_2: float | None = None) -> tuple[float, float]:  # fmt: skip
    """Allen and Dynes' correction factors f1 and f2 (f2 = 1 without omega_2)."""
    l1 = 2.46 * (1 + 3.8 * mu)
    f1 = (1 + (lam / l1) ** 1.5) ** (1 / 3)
    if omega_2 is None:
        return float(f1), 1.0
    ratio = omega_2 / omega_log
    l2 = 1.82 * (1 + 6.3 * mu) * ratio
    f2 = 1 + (ratio - 1) * lam**2 / (lam**2 + l2**2)
    return float(f1), float(f2)


def allen_dynes(lam: float, omega_log: float, mu: float = 0.10,
                omega_2: float | None = None, corrected: bool = True) -> float:  # fmt: skip
    """Allen and Dynes' Tc in K, from omega_log (and omega_2) in K. With
    ``corrected`` False, the modified McMillan formula (f1 = f2 = 1)."""
    _check(lam, mu)
    if omega_log <= 0:
        raise TcError("omega_log must be positive")
    f1, f2 = strong_coupling(lam, mu, omega_log, omega_2) if corrected else (1.0, 1.0)
    return float(f1 * f2 * omega_log / 1.2 * np.exp(_exponent(lam, mu)))


def coupling_for(tc: float, omega_log: float, mu: float = 0.10,
                 omega_2: float | None = None, corrected: bool = True) -> float:  # fmt: skip
    """The coupling constant that gives ``tc`` (K) with the Allen-Dynes formula."""
    from scipy.optimize import brentq

    if tc <= 0:
        raise TcError("Tc must be positive")

    def gap(lam: float) -> float:
        return allen_dynes(lam, omega_log, mu, omega_2, corrected) - tc

    lo = mu * 1.0001 / (1 - 0.62 * mu) + 1e-9  # where the exponent's denominator is zero
    hi = 1.0
    while gap(hi) < 0:
        hi *= 2
        if hi > 1e4:
            raise TcError("no coupling reaches that Tc with these frequencies")
    return float(brentq(gap, lo, hi, xtol=1e-12))


@dataclass
class Moments:
    """What the Tc formulas need from an Eliashberg function."""

    lam: float
    omega_log: float  # K
    omega_2: float  # K
    notes: list[str] = field(default_factory=list)


def moments(omega, a2f, unit: str = "meV") -> Moments:
    """lam, omega_log and omega_2 of alpha^2 F(omega), integrated by the trapezoid rule
    over the positive frequencies (any zero or negative ones are left out)."""
    w = np.asarray(omega, float) * UNITS.get(unit, np.nan)
    f = np.asarray(a2f, float)
    if np.isnan(w).any():
        raise TcError(f"unknown unit {unit!r}")
    if w.shape != f.shape or w.size < 3:
        raise TcError("give at least three rows of frequency and alpha^2F")
    notes = []
    keep = w > 0
    if not keep.all():
        notes.append(f"{int((~keep).sum())} rows at zero or negative frequency left out")
    w, f = w[keep], f[keep]
    order = np.argsort(w)
    w, f = w[order], f[order]
    lam = 2 * np.trapezoid(f / w, w)
    if lam <= 0:
        raise TcError("alpha^2F integrates to no coupling")
    omega_log = float(np.exp(2 / lam * np.trapezoid(np.log(w) * f / w, w)))
    omega_2 = float(np.sqrt(2 / lam * np.trapezoid(w * f, w)))
    return Moments(float(lam), omega_log, omega_2, notes)


@dataclass
class TcEstimate:
    lam: float
    mu: float
    omega_log: float | None
    omega_2: float | None
    theta_d: float | None
    mcmillan: float | None
    modified: float | None  # Allen-Dynes with f1 = f2 = 1
    allen_dynes: float | None
    f1: float | None = None
    f2: float | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"λ = {self.lam:.3f}, μ* = {self.mu:.3f}"]
        if self.omega_log is not None:
            lines.append(f"ω_log = {self.omega_log:.1f} K ({self.omega_log / K_PER_MEV:.2f} meV)")
        if self.omega_2 is not None:
            lines.append(f"ω₂ = {self.omega_2:.1f} K ({self.omega_2 / K_PER_MEV:.2f} meV)")
        if self.mcmillan is not None:
            lines.append(f"McMillan (Θ_D = {self.theta_d:.0f} K): Tc = {self.mcmillan:.2f} K")
        if self.modified is not None:
            lines.append(f"McMillan in Allen-Dynes form (ω_log / 1.2): Tc = {self.modified:.2f} K")
        if self.allen_dynes is not None:
            lines.append(f"Allen-Dynes with f1 = {self.f1:.3f}, f2 = {self.f2:.3f}: "
                         f"Tc = {self.allen_dynes:.2f} K")  # fmt: skip
        return "\n".join(lines + self.notes)


def estimate(lam: float, mu: float = 0.10, omega_log: float | None = None,
             omega_2: float | None = None, theta_d: float | None = None) -> TcEstimate:  # fmt: skip
    """Every Tc the given numbers allow, in K, with notes on where each holds."""
    _check(lam, mu)
    if omega_log is None and theta_d is None:
        raise TcError("give omega_log or the Debye temperature")
    notes = []
    mc = mcmillan(lam, theta_d, mu) if theta_d else None
    modified = ad = f1 = f2 = None
    if omega_log:
        modified = allen_dynes(lam, omega_log, mu, corrected=False)
        f1, f2 = strong_coupling(lam, mu, omega_log, omega_2)
        ad = allen_dynes(lam, omega_log, mu, omega_2)
        if omega_2 is None:
            notes.append("without ω₂ the shape factor f2 is taken as 1")
        elif omega_2 < omega_log:
            notes.append("ω₂ below ω_log cannot come from a positive α²F: check the numbers")  # noqa: RUF001
    if lam - mu * (1 + 0.62 * lam) <= 0:
        notes.append("μ* outweighs the coupling: these formulas give no superconductivity")
    if lam > 1.5:
        notes.append("λ above 1.5: only the Allen-Dynes form with its corrections holds; "
                     "solve the Eliashberg equations for a number to report")  # fmt: skip
    if not 0.08 <= mu <= 0.2:
        notes.append("μ* outside 0.08-0.2, the range of ordinary metals")
    return TcEstimate(lam, mu, omega_log, omega_2, theta_d, mc, modified, ad, f1, f2, notes)


def curve(lams, mu: float, omega_log: float, omega_2: float | None = None) -> np.ndarray:
    """Allen-Dynes Tc (K) over a range of coupling constants."""
    return np.array([allen_dynes(x, omega_log, mu, omega_2) for x in lams])
