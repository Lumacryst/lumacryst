"""Validation for free-energy corrections (D16).

1. Experiment. Standard entropies S°(298.15 K, 1 bar) and enthalpy increments
   H°(298.15) − H°(0) of seven gases (NIST-JANAF / CODATA) from the ideal-gas, rigid-rotor,
   harmonic-oscillator model with the experimental fundamentals and geometries
   (NIST CCCBDB). The model leaves out anharmonicity and rotation–vibration coupling, so
   agreement within 1 J/mol/K and 0.05 kJ/mol is what it can give.
2. Independent formulas. The textbook statistical-mechanics expressions (written out
   below, not taken from ASE) for translation, rotation, vibration and electronic
   degeneracy reproduce S, ∫Cp dT and ZPE of the gas model and ∫Cv dT, S of the harmonic
   model at 100, 298.15 and 1000 K to 1e-6 relative (ASE uses CODATA 2014 constants, these
   formulas CODATA 2018).
3. Limits. A harmonic mode's entropy tends to the classical k(1 + ln(kT/h nu)) at high T
   and to 0 at low T; modes below the floor are raised to it.
4. Geometry. Point groups give the symmetry numbers chemists use (H2O 2, NH3 3, CH4 12,
   CO2 2, CO 1) and linearity, also for a molecule split across the cell boundary.

Run: python validation/thermo.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms

from lumacryst.analysis.thermo import EV_TO_J_MOL, adsorbate, gas, mode_table, point_group

rows: list[tuple[str, str, str, bool]] = []

# Fundamentals (cm⁻¹, degenerate modes repeated) and geometries: NIST CCCBDB, experimental.
# S° (J/mol/K) and H°(298.15) − H°(0) (kJ/mol) at 1 bar: NIST-JANAF tables / CODATA.
GASES = {
    "H2O": ([3657, 1595, 3756], 0, 188.835, 9.905),
    "CO": ([2170], 0, 197.660, 8.671),
    "N2": ([2359], 0, 191.609, 8.670),
    "O2": ([1580], 1, 205.152, 8.683),  # triplet ground state
    "CO2": ([1333, 667.4, 667.4, 2349], 0, 213.785, 9.365),
    "NH3": ([3337, 950, 3444, 3444, 1627, 1627], 0, 192.774, 10.045),
    "CH4": ([2917, 1534, 1534, 3019, 3019, 3019, 1306, 1306, 1306], 0, 186.369, 10.024),
}
SIGMA = {"H2O": 2, "CO": 1, "N2": 2, "O2": 2, "CO2": 2, "NH3": 3, "CH4": 12}


def geometry(name: str) -> Atoms:
    if name == "H2O":
        r, t = 0.9572, np.radians(104.52)
        return Atoms("OH2", [[0, 0, 0], [r * np.sin(t / 2), 0, r * np.cos(t / 2)],
                             [-r * np.sin(t / 2), 0, r * np.cos(t / 2)]])  # fmt: skip
    if name in ("CO", "N2", "O2"):
        d = {"CO": 1.1283, "N2": 1.0977, "O2": 1.2075}[name]
        return Atoms(name, [[0, 0, 0], [0, 0, d]])
    if name == "CO2":
        return Atoms("CO2", [[0, 0, 0], [0, 0, 1.1600], [0, 0, -1.1600]])
    if name == "NH3":
        r, t = 1.0124, np.radians(106.67)
        # three H, HNH angle t, around the C3 axis z
        rho = r * np.sqrt(2 * (1 - np.cos(t)) / 3)  # distance of H from the axis
        h = -np.sqrt(r**2 - rho**2)
        hs = [[rho * np.cos(a), rho * np.sin(a), h] for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)]
        return Atoms("NH3", [[0, 0, 0], *hs])
    if name == "CH4":
        d = 1.087 / np.sqrt(3)
        return Atoms("CH4", [[0, 0, 0], [d, d, d], [-d, -d, d], [-d, d, -d], [d, -d, -d]])
    raise KeyError(name)


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def experiment() -> bool:
    ok = True
    for name, (freqs, spin, s_ref, h_ref) in GASES.items():
        r = gas(freqs, geometry(name), 298.15, 1e5, spin=spin)
        s = r.entropy * EV_TO_J_MOL
        h = r.heat * EV_TO_J_MOL / 1000
        good = abs(s - s_ref) < 1.0 and abs(h - h_ref) < 0.05
        ref = f"{s_ref:.2f} J/mol/K, {h_ref:.3f} kJ/mol"
        ok &= check(f"{name}: S°, H(298) − H(0)", ref, f"{s:.2f}, {h:.3f}", good)
    return ok


# ----------------------------------------------------------------- independent formulas
H = 6.62607015e-34
KB_J = 1.380649e-23
NA = 6.02214076e23
C_CM = 2.99792458e10  # cm/s
AMU = 1.66053906660e-27
J_TO_EV = 1 / 1.602176634e-19


def textbook_gas(freqs, atoms, t, p, sigma, spin, geom):
    """S (J/mol/K), ∫Cp dT and ZPE (J/mol), from the standard formulas."""
    m = atoms.get_masses().sum() * AMU
    s_tr = KB_J * (np.log((2 * np.pi * m * KB_J * t / H**2) ** 1.5 * KB_J * t / p) + 2.5)
    pos = atoms.positions - atoms.get_center_of_mass()
    inertia = np.zeros((3, 3))
    for mass, r in zip(atoms.get_masses(), pos, strict=True):
        inertia += mass * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    moments = np.linalg.eigvalsh(inertia) * AMU * 1e-20
    if geom == "linear":
        s_rot = KB_J * (np.log(8 * np.pi**2 * moments.max() * KB_J * t / (sigma * H**2)) + 1)
        h_rot = KB_J * t
    else:
        s_rot = KB_J * (np.log(np.sqrt(np.pi * np.prod(moments)) / sigma
                               * (8 * np.pi**2 * KB_J * t / H**2) ** 1.5) + 1.5)  # fmt: skip
        h_rot = 1.5 * KB_J * t
    s_vib = h_vib = zpe = 0.0
    for nu in freqs:
        e = H * C_CM * nu
        x = e / (KB_J * t)
        s_vib += KB_J * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
        h_vib += e / np.expm1(x)
        zpe += e / 2
    s = s_tr + s_rot + s_vib + KB_J * np.log(2 * spin + 1)
    return s * NA, (2.5 * KB_J * t + h_rot + h_vib) * NA, zpe * NA


def formulas() -> bool:
    ok = True
    worst = 0.0
    for name, (freqs, spin, _s, _h) in GASES.items():
        atoms = geometry(name)
        geom = "linear" if name in ("CO", "N2", "O2", "CO2") else "nonlinear"
        for t in (100.0, 298.15, 1000.0):
            r = gas(freqs, atoms, t, 1e5, spin=spin)
            s, h, z = textbook_gas(freqs, atoms, t, 1e5, SIGMA[name], spin, geom)
            for ours, ref in ((r.entropy * EV_TO_J_MOL, s), (r.heat * EV_TO_J_MOL, h),
                              (r.zpe * EV_TO_J_MOL, z)):  # fmt: skip
                worst = max(worst, abs(ours - ref) / abs(ref))
    ok &= check("gas: S, ∫Cp dT, ZPE vs textbook formulas", "7 gases × 3 temperatures",
                f"max relative difference {worst:.1e}", worst < 1e-6)  # fmt: skip

    freqs = [3200.0, 1450.0, 820.0, 410.0, 230.0, 95.0]
    worst = 0.0
    for t in (100.0, 298.15, 1000.0):
        r = adsorbate(freqs, t)
        heat = sum(H * C_CM * nu / np.expm1(H * C_CM * nu / (KB_J * t)) for nu in freqs)
        s = sum(KB_J * (x / np.expm1(x) - np.log1p(-np.exp(-x)))
                for x in (H * C_CM * nu / (KB_J * t) for nu in freqs))  # fmt: skip
        worst = max(worst, abs(r.heat - heat * J_TO_EV) / (heat * J_TO_EV),
                    abs(r.entropy - s * J_TO_EV) / (s * J_TO_EV))  # fmt: skip
        table = mode_table(freqs, t)
        worst = max(worst, abs(sum(row[3] for row in table) - r.entropy) / r.entropy)
    ok &= check("adsorbate: ∫Cv dT, S, mode table vs textbook", "3 temperatures",
                f"max relative difference {worst:.1e}", worst < 1e-6)  # fmt: skip
    return ok


def limits() -> bool:
    ok = True
    nu, t = 100.0, 20000.0
    s = adsorbate([nu], t).entropy
    classical = (1 + np.log(KB_J * t / (H * C_CM * nu))) * KB_J * J_TO_EV
    ok &= check("harmonic S at kT >> h nu", f"classical {classical * 1e3:.5f} meV/K",
                f"{s * 1e3:.5f} meV/K", abs(s - classical) / classical < 1e-4)  # fmt: skip
    s_low = adsorbate([2000.0], 10.0).entropy
    ok &= check("harmonic S at kT << h nu", "0", f"{s_low:.1e} eV/K", s_low < 1e-20)
    r = adsorbate([400.0, 30.0, 12.0], 298.15, floor=50.0)
    ok &= check("floor of 50 cm⁻¹", "30, 12 → 50", ", ".join(f"{v:g}" for v in r.used),
                list(r.used) == [400.0, 50.0, 50.0] and "50" in r.text)  # fmt: skip
    return ok


def symmetry() -> bool:
    got = {n: point_group(geometry(n)) for n in SIGMA}
    want = {n: ("linear" if n in ("CO", "N2", "O2", "CO2") else "nonlinear", s)
            for n, s in SIGMA.items()}  # fmt: skip
    ok = check("geometry and symmetry numbers", ", ".join(f"{n} {s}" for n, s in SIGMA.items()),
               ", ".join(f"{n} {got[n][1]}" for n in SIGMA), got == want)  # fmt: skip
    split = geometry("H2O")
    split.cell = [8.0, 8.0, 8.0]
    split.pbc = True
    split.positions += [0.1, 0.1, 0.1]
    split.wrap()  # O near the origin, the H atoms wrapped to the far side
    r1 = gas(GASES["H2O"][0], split, 298.15, 1e5)
    r0 = gas(GASES["H2O"][0], geometry("H2O"), 298.15, 1e5)
    ok &= check("molecule split across the cell", "same S as whole",
                f"{r1.entropy * EV_TO_J_MOL:.3f} vs {r0.entropy * EV_TO_J_MOL:.3f} J/mol/K",
                abs(r1.entropy - r0.entropy) < 1e-12 and r1.symmetry_number == 2)  # fmt: skip
    return ok


def main() -> int:
    ok = experiment() & formulas() & limits() & symmetry()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<38}  {ours:<40}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
