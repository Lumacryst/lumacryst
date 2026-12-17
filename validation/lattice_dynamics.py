"""Validation for the superconducting Tc estimator (R09) and the soft-mode tracker (R19).

R09
1. **The formulas are the published ones.** The modified McMillan form equals
   omega_log/1.2 exp[-1.04(1 + lam)/(lam - mu*(1 + 0.62 lam))] computed by hand, and
   McMillan's form with Theta_D = 1.45/1.2 omega_log gives the same number.
2. **The strong-coupling limit is Allen and Dynes'.** For very large lam their
   corrected formula tends to Tc = 0.15 (lam <omega^2>)^(1/2) at mu* = 0.1, as their
   abstract states (Phys. Rev. B 12, 905 (1975)).
3. **The corrections vanish where they should**: f2 = 1 when omega_2 = omega_log (a
   single frequency), and f1 -> 1 as lam -> 0.
4. **Moments of alpha^2F.** For two narrow peaks of couplings lam1, lam2 at omega1,
   omega2: lam = lam1 + lam2, omega_log = exp[(lam1 ln omega1 + lam2 ln omega2)/lam]
   and omega_2 = [(lam1 omega1^2 + lam2 omega2^2)/lam]^(1/2).
5. **The inverse** (the lam that gives a Tc) returns the lam that made it.
6. **Against Eliashberg.** With the lam and omega_log Heid et al. computed for MgB2,
   AlB2 and TaB2 (arXiv:cond-mat/0302411, mu* = 0.13), the Allen-Dynes Tc lies within
   1 K of their Tc from the linearised gap equation.

R19 (a model crystal whose energy is known in closed form)
7. A CsCl-type crystal A-B (a = 3 Å) in which each B is held by its eight A
   neighbours with phi(r) = -alpha r^2 + beta r^4 and like atoms are joined by
   springs. Moving B by u against its cage costs exactly
   (-8 alpha + 20 beta a^2) u^2 + 8 beta u^4 per cell. With phonopy's finite
   displacements: the zone-centre optical mode is imaginary and three-fold; the
   harmonic coefficient from its frequency is the closed form's; the frozen-phonon
   curve fits it to 1e-6; the well depth -c2^2/4c4 and the minimum are recovered;
   following along x, [110] and [111] gives P4mm, Amm2 and R3m from Pm-3m, the
   ferroelectric sequence of a cubic perovskite, each with the closed-form energy gain.

Run: python validation/lattice_dynamics.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list

from lumacryst.analysis import superconductivity as sc

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def tc_formulas() -> bool:
    lam, mu, w = 0.9, 0.12, 300.0
    hand = w / 1.2 * np.exp(-1.04 * (1 + lam) / (lam - mu * (1 + 0.62 * lam)))
    ours = sc.allen_dynes(lam, w, mu, corrected=False)
    ok = check("modified McMillan, lam 0.9, mu* 0.12, 300 K", f"{hand:.6f} K", f"{ours:.6f} K",
               abs(ours - hand) < 1e-9)  # fmt: skip
    mc = sc.mcmillan(lam, w * 1.45 / 1.2, mu)
    ok &= check("McMillan with Theta_D = 1.45/1.2 omega_log", f"{hand:.6f} K", f"{mc:.6f} K",
                abs(mc - hand) < 1e-9)  # fmt: skip
    ratio = sc.allen_dynes(1e5, 300.0, 0.1, 300.0) / np.sqrt(1e5 * 300.0**2)
    ok &= check("Tc / (lam <w^2>)^1/2 at lam = 1e5, mu* 0.1", "0.15 (Allen & Dynes)",
                f"{ratio:.4f}", abs(ratio - 0.15) < 0.002)  # fmt: skip
    _f1, f2 = sc.strong_coupling(0.8, 0.1, 300.0, 300.0)
    f1_small, _ = sc.strong_coupling(1e-4, 0.1, 300.0)
    ok &= check("f2 for a single frequency; f1 at lam -> 0", "1, 1",
                f"{f2:.12f}, {f1_small:.8f}",
                abs(f2 - 1) < 1e-12 and abs(f1_small - 1) < 1e-6)  # fmt: skip

    # two narrow peaks
    w_grid = np.linspace(0.01, 120, 240000)
    lam1, lam2, w1, w2, width = 0.6, 0.3, 20.0, 80.0, 0.15

    def peak(lam_k, w_k):
        return 0.5 * lam_k * w_k * np.exp(-((w_grid - w_k) ** 2) / (2 * width**2)) / (
            np.sqrt(2 * np.pi) * width)  # fmt: skip

    m = sc.moments(w_grid, peak(lam1, w1) + peak(lam2, w2), "meV")
    lam = lam1 + lam2
    wlog = np.exp((lam1 * np.log(w1) + lam2 * np.log(w2)) / lam) * sc.K_PER_MEV
    w2_ = np.sqrt((lam1 * w1**2 + lam2 * w2**2) / lam) * sc.K_PER_MEV
    ok &= check("two peaks: lam, omega_log, omega_2", f"{lam:.4f}, {wlog:.2f}, {w2_:.2f}",
                f"{m.lam:.4f}, {m.omega_log:.2f}, {m.omega_2:.2f}",
                abs(m.lam - lam) < 1e-3 and abs(m.omega_log / wlog - 1) < 1e-3
                and abs(m.omega_2 / w2_ - 1) < 1e-3)  # fmt: skip
    tc = sc.allen_dynes(0.73, 700.0, 0.13, 800.0)
    back = sc.coupling_for(tc, 700.0, 0.13, 800.0)
    ok &= check("inverse: lam for that Tc", "0.73", f"{back:.10f}", abs(back - 0.73) < 1e-9)
    for name, lam_k, w_mev, published in (("MgB2", 0.73, 60.9, 21.7), ("AlB2", 0.43, 49.9, 2.3),
                                          ("TaB2", 0.79, 25.8, 10.6)):  # fmt: skip
        ours = sc.allen_dynes(lam_k, sc.to_kelvin(w_mev, "meV"), 0.13)
        ok &= check(f"{name}: Allen-Dynes vs linearised gap (Heid et al.)", f"{published} K",
                    f"{ours:.2f} K", abs(ours - published) < 1.0)  # fmt: skip
    return ok


class CageModel(Calculator):
    implemented_properties = ("energy", "forces")

    def __init__(self, a=3.0, alpha=0.24, beta=0.01, k=5.0, cage="Ti"):
        super().__init__()
        self.p = (a, alpha, beta, k, cage)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a, alpha, beta, k, cage = self.p
        at = self.atoms
        inner = np.array(at.get_chemical_symbols()) == cage
        i, j, d, vec = neighbor_list("ijdD", at, 3.6)
        unlike = inner[i] != inner[j]
        like = (inner[i] == inner[j]) & (d < 1.2 * a)
        g = np.zeros((len(at), 3))
        du = d[unlike]
        e = 0.5 * np.sum(-alpha * du**2 + beta * du**4)
        dphi = -2 * alpha * du + 4 * beta * du**3
        np.add.at(g, i[unlike], -(dphi / du)[:, None] * vec[unlike])
        dl = d[like]
        e += 0.25 * k * np.sum((dl - a) ** 2)
        np.add.at(g, i[like], -((k * (dl - a)) / dl)[:, None] * vec[like])
        self.results = {"energy": float(e), "forces": -g}


def soft_modes() -> bool:
    from lumacryst.analysis import phonons as ph
    from lumacryst.analysis import soft_modes as sm
    from lumacryst.core.data import Structure

    unit = Atoms("BaTi", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=np.eye(3) * 3.0,
                 pbc=True)  # fmt: skip
    setup = ph.setup(Structure.from_ase(unit), (3, 3, 3), amplitude=0.01)
    forces = []
    for cell in setup.supercells:
        cell = cell.copy()
        cell.calc = CageModel()
        forces.append(cell.get_forces())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ph.compute(setup, np.array(forces))
    m_a, m_b = unit.get_masses()
    c2, c4 = -8 * 0.24 + 20 * 0.01 * 9, 8 * 0.01
    r = 1 + m_b / m_a  # Q is B's move; B against A moves u = r Q
    modes, _notes = sm.find(result)
    first = modes[0]
    ok = check("softest mode: Γ, three-fold, imaginary", "q = 0, 2 partners, f < 0",
               f"q = {first.q}, {len(first.degenerate)} partners, {first.frequency:.3f} THz",
               not any(first.q) and len(first.degenerate) == 2 and first.frequency < 0)  # fmt: skip
    calc = lambda atoms: CageModel()  # noqa: E731
    gains = []
    for direction, group in (((1, 0, 0), "P4mm"), ((1, 1, 0), "Amm2"), ((1, 1, 1), "R3m")):
        shape = sm.pattern(result, first, direction)
        curve = sm.energy_curve(shape, calc, np.linspace(-0.6, 0.6, 13))
        if direction == (1, 0, 0):
            ok &= check("Q^2 term from the frequency", f"{c2 * r**2:.6f} eV/Å²",
                        f"{shape.harmonic:.6f}",
                        abs(shape.harmonic / (c2 * r**2) - 1) < 2e-3)  # fmt: skip
            ok &= check("fitted Q^2 and Q^4 terms", f"{c2 * r**2:.6f}, {c4 * r**4:.6f}",
                        f"{curve.a:.6f}, {curve.b:.6f}",
                        abs(curve.a / (c2 * r**2) - 1) < 1e-6
                        and abs(curve.b / (c4 * r**4) - 1) < 1e-6)  # fmt: skip
            ok &= check("bottom of the well, Q* = u*/r", f"{np.sqrt(-c2 / (2 * c4)) / r:.6f} Å",
                        f"{curve.q_min:.6f}",
                        abs(curve.q_min - np.sqrt(-c2 / (2 * c4)) / r) < 1e-4)  # fmt: skip
        followed = sm.follow(shape, calc, curve=curve)
        gains.append(followed.energy_gain)
        ok &= check(f"following along {direction}", f"Pm-3m → {group}",
                    f"{followed.before.split()[0]} → {followed.after.split()[0]}",
                    followed.before.startswith("Pm-3m")
                    and followed.after.startswith(group))  # fmt: skip
    depth = -(c2**2) / (4 * c4)
    ok &= check("energy gained, each direction", f"{depth * 1000:.3f} meV",
                ", ".join(f"{g * 1000:.3f}" for g in gains),
                all(abs(g - depth) < 1e-5 for g in gains))  # fmt: skip
    return ok


def main() -> int:
    ok = tc_formulas() & soft_modes()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<30}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
