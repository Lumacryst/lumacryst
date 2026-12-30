"""Are the properties against temperature right? (R51a)

* **An exactly solvable solid**: one vibration per atom whose frequency falls as V^-2 and a
  known E(V). The volume at each temperature is solved here from dF/dV = 0, and the expansion,
  bulk modulus and heat capacity by differentiating that, without the module's fit.
* **Thermodynamics** on a real calculation (EMT copper): Cp from the entropy along V(T), and
  the expansion's integral against the volume.
* **Molecular dynamics** with the same potential, Mishin's copper (with LAMMPS's potentials in
  LUMACRYST_LAMMPS_POTENTIALS): volumes at 300, 500 and 700 K from LAMMPS, 2048 atoms, NPT at
  zero pressure, 120 ps after 15 ps (run 30 Dec 2026): 11.9766, 12.0986 and 12.2309 Å³/atom.
  MD has the anharmonicity that the quasi-harmonic approximation leaves out, and no zero-point
  motion; they agree to 0.3 % in volume, and in expansion to 15 %, MD's the larger.
* **Measured** linear expansion at 293 K: copper 16.5, tungsten 4.5 (1e-6/K; CRC Handbook), to
  25 %: this judges the EAM potentials as much as the method.

Run: python validation/quasi_harmonic.py   (exit status 1 on failure)
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import numpy as np
from ase.build import bulk
from scipy.optimize import brentq

from lumacryst.analysis import quasi_harmonic as qh
from lumacryst.analysis.calculators import model_key

PASS: list[bool] = []
KB, H_THZ = 8.617333262e-5, 4.135667696e-3
MD = {300: 11.9766, 500: 12.0986, 700: 12.2309}


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<56} {got:>18}  (want {want})", flush=True)


class Solid:
    """E(V) of Vinet's form with B' = 5 and one frequency nu (V/V0)^-gamma three times."""

    v0, b0, nu, gamma = 12.0, 140.0 / qh.EV_A3, 5.5, 2.0

    def energy(self, v):
        x = (v / self.v0) ** (1 / 3)
        return self.b0 * self.v0 / 8 * (2 - (12 * x - 10) * np.exp(-6 * (x - 1)))

    def level(self, v):
        return H_THZ * self.nu * (v / self.v0) ** -self.gamma

    def free(self, v, t):
        e = self.level(v)
        heat = 3 * KB * t * np.log1p(-np.exp(-e / (KB * t))) if t else 0.0
        return self.energy(v) + 1.5 * e + heat

    def inner(self, v, t):  # vibrational energy
        e = self.level(v)
        return 3 * e * (0.5 + (1 / np.expm1(e / (KB * t)) if t else 0.0))

    def cv(self, v, t):
        x = self.level(v) / (KB * t)
        return 3 * KB * x**2 * np.exp(x) / np.expm1(x) ** 2

    def volume(self, t):
        def slope(v):
            d = 1e-4
            return (self.energy(v + d) - self.energy(v - d)) / (2 * d) - (
                self.gamma * self.inner(v, t) / v)  # fmt: skip

        return brentq(slope, 11.7, 13.0, xtol=1e-12)

    def thermal(self, volumes, temperatures):
        out = []
        for v in volumes:
            e = self.level(v)
            f = np.array([self.free(v, t) - self.energy(v) for t in temperatures])
            u = np.array([self.inner(v, t) for t in temperatures])
            s = np.array([(a - b) / t if t else 0.0
                          for a, b, t in zip(u, f, temperatures, strict=True)])  # fmt: skip
            c = np.array([self.cv(v, t) if e / (KB * max(t, 1e-9)) < 600 else 0.0
                          for t in temperatures])  # fmt: skip
            out.append((temperatures, f * qh.KJ_MOL, s * qh.KJ_MOL * 1e3, c * qh.KJ_MOL * 1e3))
        return out


def main() -> int:
    warnings.simplefilter("ignore")
    print("A solid solved exactly")
    solid = Solid()
    volumes = solid.v0 * np.linspace(0.96, 1.08, 13)
    t = np.arange(0, 1021, 10.0)
    r = qh.combine(volumes, solid.energy(volumes), solid.thermal(volumes, t), solid.v0)
    for temperature in (0, 300, 900):
        want = solid.volume(temperature)
        got = r.at("volume", temperature)
        check(f"volume at {temperature} K (Å³)", f"{got:.4f}", f"{want:.4f}",
              abs(got - want) < 2e-3)  # fmt: skip
    for temperature in (200, 600):
        v, d = solid.volume(temperature), 1.0
        alpha = (solid.volume(temperature + d) - solid.volume(temperature - d)) / (2 * d * v)
        got = r.at("expansion", temperature)
        check(f"expansion at {temperature} K (1e-6/K)", f"{got * 1e6:.2f}", f"{alpha * 1e6:.2f}",
              abs(got / alpha - 1) < 0.02)  # fmt: skip
        h = 1e-2
        bulk_modulus = v * (solid.free(v + h, temperature) - 2 * solid.free(v, temperature)
                            + solid.free(v - h, temperature)) / h**2  # fmt: skip
        got = r.at("bulk_modulus", temperature)
        want = bulk_modulus * qh.EV_A3
        check(f"bulk modulus at {temperature} K (GPa)", f"{got:.2f}", f"{want:.2f}",
              abs(got / want - 1) < 0.01)  # fmt: skip
        cp = (solid.cv(v, temperature) + alpha**2 * bulk_modulus * v * temperature) * (
            qh.KJ_MOL * 1e3)  # fmt: skip
        got = r.at("heat_capacity", temperature)
        check(f"heat capacity at {temperature} K (J/K/mol)", f"{got:.3f}", f"{cp:.3f}",
              abs(got / cp - 1) < 0.01)  # fmt: skip

    print("EMT copper")
    r = qh.compute(bulk("Cu", a=3.61), "emt", supercell=(4, 4, 4))
    k = r.temperatures <= 800
    grown = np.exp(np.trapezoid(r.expansion[k], r.temperatures[k]))
    ratio = r.volume[k][-1] / r.volume[0]
    check("the expansion adds up to the volume at 800 K", f"{grown:.5f}", f"{ratio:.5f}",
          abs(grown - ratio) < 2e-4)  # fmt: skip
    i = int(np.argmin(abs(r.temperatures - 500)))
    c = np.polyfit(r.volumes - 12, r.free[i], 4)
    grid = np.linspace(r.volumes[0], r.volumes[-1], 200001)
    own = grid[np.argmin(np.polyval(c, grid - 12))]
    check("volume at 500 K by another fit (Å³)", f"{r.volume[i]:.4f}", f"{own:.4f}",
          abs(own - r.volume[i]) < 0.01)  # fmt: skip

    folder = os.environ.get("LUMACRYST_LAMMPS_POTENTIALS", "")
    if not folder or not (Path(folder) / "Cu_mishin1.eam.alloy").is_file():
        print("Skipped the EAM checks: set LUMACRYST_LAMMPS_POTENTIALS to LAMMPS's potentials")
        print(f"{sum(PASS)}/{len(PASS)} checks passed")
        return 0 if all(PASS) else 1
    print("Mishin's copper against molecular dynamics (LAMMPS)")
    key = model_key(Path(folder) / "Cu_mishin1.eam.alloy")
    r = qh.compute(bulk("Cu", a=3.615), key, supercell=(6, 6, 6))
    for temperature, want in MD.items():
        got = r.at("volume", temperature)
        check(f"volume at {temperature} K (Å³)", f"{got:.4f}", f"{want}",
              abs(got / want - 1) < 3e-3)  # fmt: skip
    ours = np.log(r.at("volume", 700) / r.at("volume", 300)) / 400
    theirs = np.log(MD[700] / MD[300]) / 400
    check("mean volume expansion, 300 to 700 K (1e-6/K)", f"{ours * 1e6:.1f}",
          f"{theirs * 1e6:.1f}", 0.85 < ours / theirs < 1.05)  # fmt: skip
    print("Measured linear expansion at 293 K")
    got = r.at("linear", 293) * 1e6
    check("copper (1e-6/K)", f"{got:.1f}", "16.5", abs(got / 16.5 - 1) < 0.25)
    w = qh.compute(bulk("W", a=3.165), model_key(Path(folder) / "W_zhou.eam.alloy"),
                   supercell=(5, 5, 5))  # fmt: skip
    got = w.at("linear", 293) * 1e6
    check("tungsten (1e-6/K)", f"{got:.1f}", "4.5", abs(got / 4.5 - 1) < 0.25)
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    return 0 if all(PASS) else 1


if __name__ == "__main__":
    sys.exit(main())
