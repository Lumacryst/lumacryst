"""Validation of molecular dynamics in the app.

Each check is against physics that does not depend on the code under test: a free
atom moves at constant velocity (the timestep's units), NVE conserves energy, a
harmonic solid shares kinetic energy equally with potential energy, a thermostat
holds the canonical mean and spread of the temperature, and a barostat at zero
pressure finds the volume where the 0 K equation of state has its minimum.

Run:  python validation/md_run.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.eos import EquationOfState
from ase.io import read

from lumacryst.analysis.md_run import MDSettings, run_md
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def main() -> int:
    ok = True
    tmp = Path(tempfile.mkdtemp())

    # 1. a lone atom with no forces: x(t) = x0 + v t, which checks the fs conversion
    atom = Atoms("Cu", positions=[[10, 10, 10]], cell=[20, 20, 20], pbc=False)
    amu_per_ase = 1.0
    v = np.array([0.01, 0.0, 0.0])  # Å per ASE time unit
    atom.set_momenta([v * atom.get_masses()[0] * amu_per_ase])
    s = MDSettings(ensemble="nve", timestep=1.0, steps=100, interval=100,
                   initial_velocities=False)  # fmt: skip
    run_md(Structure.from_ase(atom), s, tmp / "free.extxyz")
    moved = read(tmp / "free.extxyz", -1).positions[0, 0] - 10.0
    from ase import units

    expected = 0.01 * 100 * units.fs  # Å
    ok &= check("free atom, 100 steps of 1 fs", f"{expected:.6f} Å", f"{moved:.6f} Å",
                abs(moved - expected) < 1e-6)  # fmt: skip

    # 2. NVE: energy conserved; 3. equipartition in a nearly harmonic crystal
    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.590, cubic=True).repeat(3))  # 108, EMT a0
    s = MDSettings(ensemble="nve", temperature=200.0, timestep=1.0, steps=3000, interval=10)
    r = run_md(cu, s, tmp / "nve.extxyz")
    drift = abs(r.drift_per_atom_ps) * 1000
    ok &= check("NVE, 1 fs, 3 ps: total-energy drift", "< 0.5 meV/atom/ps",
                f"{drift:.3f} meV/atom/ps", drift < 0.5)  # fmt: skip
    spread = np.std(r.total) / np.std(r.kinetic)
    ok &= check("NVE: total-energy noise against kinetic-energy noise", "< 1 %",
                f"{spread * 100:.2f} %", spread < 0.01)  # fmt: skip
    started = r.temperatures[0]
    ok &= check("starting velocities drawn at exactly the temperature", "200.0 K",
                f"{started:.1f} K", abs(started - 200.0) < 1e-6)  # fmt: skip
    half = r.mean_temperature / 200.0
    ok &= check("equipartition: from lattice sites at 200 K", "0.50 of the start",
                f"{half:.3f}", abs(half - 0.5) < 0.03)  # fmt: skip

    # 4. Langevin: canonical mean and spread of the temperature
    for target in (300.0, 700.0):
        s = MDSettings(ensemble="langevin", temperature=target, timestep=2.0, steps=4000,
                       interval=10, friction=10.0, seed=7)  # fmt: skip
        r = run_md(cu, s, tmp / f"nvt{target:.0f}.extxyz")
        rel = r.mean_temperature / target - 1
        ok &= check(f"Langevin at {target:g} K: mean temperature", f"{target:g} K ± 3 %",
                    f"{r.mean_temperature:.1f} K", abs(rel) < 0.03)  # fmt: skip
        n_dof = 3 * len(cu) - 3  # Langevin here does not hold the centre of mass
        expected = target * np.sqrt(2.0 / n_dof)
        ratio = r.temperature_spread / expected
        ok &= check(f"Langevin at {target:g} K: spread against T·√(2/N_dof)",
                    f"{expected:.1f} K (ratio 0.75–1.25)", f"{r.temperature_spread:.1f} K",
                    0.75 < ratio < 1.25)  # fmt: skip

    # 5. Berendsen NPT at zero pressure finds the EMT equilibrium volume
    ref = bulk("Cu", "fcc", a=3.6, cubic=True)
    volumes, energies = [], []
    for x in np.linspace(0.97, 1.03, 9):
        a = ref.copy()
        a.set_cell(ref.cell * x, scale_atoms=True)
        a.calc = EMT()
        volumes.append(a.get_volume())
        energies.append(a.get_potential_energy())
    v0, _e0, _b = EquationOfState(volumes, energies).fit()
    v0_cell = v0 * 27  # the 3 × 3 × 3 cell
    squeezed = bulk("Cu", "fcc", a=3.6 * 0.98, cubic=True).repeat(3)
    s = MDSettings(ensemble="npt_berendsen", temperature=20.0, timestep=2.0, steps=4000,
                   interval=20, tau_t=100.0, tau_p=500.0, pressure=0.0)  # fmt: skip
    r = run_md(Structure.from_ase(squeezed), s, tmp / "npt.extxyz")
    v_end = float(np.mean(r.volumes[len(r.volumes) // 2 :]))
    rel = v_end / v0_cell - 1
    ok &= check("NPT at 0 GPa, 20 K, from a cell squeezed by 2 %", f"{v0_cell:.1f} Å³ (EOS)",
                f"{v_end:.1f} Å³ ({rel * 100:+.2f} %)", abs(rel) < 0.01)  # fmt: skip

    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<28}  {ours:<28}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
