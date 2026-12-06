"""Validation for in-app relaxation and vibrations (I08, K06).

The calculator is ASE's and is not under test. What is under test is whether we
drive it correctly, so every check has a reference computed a different way:

1. **A relaxed structure really is at a minimum.** Not by trusting the optimiser's
   own convergence flag but by recomputing the forces afterwards, and by checking
   that displacing any atom raises the energy.
2. **The relaxed lattice constant against the equation of state.** Relaxing a cubic
   Cu cell with the cell free must land on the same volume that an E(V) fit finds
   (K04, already validated against ASE). Two quite different routes to one number.
3. **A dimer's frequency against its own potential curve.** For Cu2 the stretch
   frequency follows from the curvature of E(r) at the minimum: omega = sqrt(k/mu)
   with k = d2E/dr2 and mu the reduced mass. That curvature is computed here by a
   one-dimensional scan and finite differences, which shares nothing with the
   3N x 3N Hessian that ASE builds.
4. **Fixed atoms stay out.** A slab with its substrate held has exactly 3 modes per
   free atom, and the held atoms do not move during a relaxation -- checked, because
   a constraint silently ignored is the kind of thing that only shows up in a
   published number.
5. **The ZPE two ways.** Half the sum of the mode energies, against what D16's
   thermochemistry reports from the same modes.

Run: python validation/calculate.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms

from lumacryst.analysis.relax import relax
from lumacryst.analysis.vibrations import frequencies, thermochemistry
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


# ------------------------------------------------- 1. a minimum is really a minimum
def really_a_minimum() -> bool:
    atoms = bulk("Cu", "fcc", a=3.7, cubic=True)
    atoms.rattle(0.12, seed=3)
    relaxed, report = relax(Structure.from_ase(atoms), "emt", fmax=0.02, steps=200)

    # the forces, recomputed rather than taken from the optimiser's word
    check_atoms = relaxed.copy()
    check_atoms.calc = EMT()
    forces = np.linalg.norm(check_atoms.get_forces(), axis=1).max()
    ok = check(
        "the relaxed forces, recomputed",
        "≤ 0.02 eV/Å",
        f"{forces:.5f} eV/Å",
        forces <= 0.02 + 1e-9,
    )

    # and displacing an atom must cost energy
    energy = float(check_atoms.get_potential_energy())
    rng = np.random.default_rng(0)
    raised = 0
    for _ in range(20):
        nudged = relaxed.copy()
        nudged.calc = EMT()
        nudged.positions[0] += rng.normal(scale=0.05, size=3)
        if float(nudged.get_potential_energy()) > energy:
            raised += 1
    ok &= check(
        "every small displacement raises the energy",
        "20 of 20",
        f"{raised} of 20",
        raised == 20,
    )
    ok &= check(
        "and the optimiser agrees it converged",
        "converged",
        "converged" if report.converged else "not converged",
        report.converged,
    )
    return ok


# ------------------------------- 2. the relaxed cell against the equation of state
def against_the_equation_of_state() -> bool:
    from ase.eos import EquationOfState

    volumes, energies = [], []
    for scale in np.linspace(0.94, 1.06, 9):
        cell = bulk("Cu", "fcc", a=3.6, cubic=True)
        cell.set_cell(cell.cell * scale, scale_atoms=True)
        cell.calc = EMT()
        volumes.append(cell.get_volume() / len(cell))
        energies.append(cell.get_potential_energy() / len(cell))
    fit = EquationOfState(volumes, energies)
    v0, _e0, _b = fit.fit()

    start = bulk("Cu", "fcc", a=3.52, cubic=True)
    relaxed, report = relax(
        Structure.from_ase(start), "emt", fmax=0.001, steps=300, relax_cell=True
    )
    ours = relaxed.get_volume() / len(relaxed)
    return check(
        "the relaxed volume per atom, against an E(V) fit",
        f"{v0:.4f} Å³",
        f"{ours:.4f} Å³ (cell relaxed: {report.cell_changed})",
        abs(ours - v0) < 0.02,
    )


# --------------------------------- 3. a dimer's frequency against its own curvature
def dimer_frequency() -> bool:
    """omega = sqrt(k/mu) with k from a one-dimensional scan of E(r)."""
    from ase.units import _amu, _e, _hbar

    # relax the dimer along its axis
    dimer = Atoms("Cu2", positions=[(0, 0, 0), (0, 0, 2.3)])
    dimer.center(vacuum=8.0)
    relaxed, _ = relax(Structure.from_ase(dimer), "emt", fmax=1e-4, steps=400)
    r0 = float(np.linalg.norm(relaxed.positions[1] - relaxed.positions[0]))

    # curvature of E(r) by central differences, which shares nothing with the Hessian
    def energy_at(r: float) -> float:
        pair = relaxed.copy()
        axis = (relaxed.positions[1] - relaxed.positions[0]) / r0
        pair.positions[1] = pair.positions[0] + axis * r
        pair.calc = EMT()
        return float(pair.get_potential_energy())

    h = 0.01
    k = (energy_at(r0 + h) - 2 * energy_at(r0) + energy_at(r0 - h)) / h**2  # eV/Å²
    mass = relaxed.get_masses()[0]
    mu = mass / 2.0  # reduced mass of a homonuclear dimer, amu
    # omega = sqrt(k/mu); convert eV/Å²/amu to s^-2 then to meV
    k_si = k * _e * 1e20
    mu_si = mu * _amu
    omega = np.sqrt(k_si / mu_si)
    expected_mev = _hbar * omega / _e * 1000.0

    report = frequencies(Structure.from_ase(relaxed), "emt")
    ours_mev = max(report.real) if report.real else 0.0
    return check(
        "the Cu₂ stretch, against the curvature of E(r)",
        f"{expected_mev:.3f} meV",
        f"{ours_mev:.3f} meV",
        abs(ours_mev - expected_mev) < 0.05 * max(expected_mev, 1e-9),
    )


# ------------------------------------------------------------- 4. constraints hold
def constraints_hold() -> bool:
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab.set_constraint(FixAtoms(indices=list(range(8))))
    slab.rattle(0.08, seed=5)
    held_before = slab.get_positions()[:8].copy()

    relaxed, _ = relax(Structure.from_ase(slab), "emt", fmax=0.05, steps=80)
    moved = float(np.abs(relaxed.get_positions()[:8] - held_before).max())
    ok = check(
        "fixed atoms do not move in a relaxation",
        "0 Å",
        f"{moved:.2e} Å",
        moved < 1e-9,
    )

    report = frequencies(Structure.from_ase(slab), "emt")
    total = len(report.real) + len(report.imaginary)
    ok &= check(
        "and only the free atoms are in the Hessian",
        "3 × 4 = 12 modes",
        f"{total} modes from {report.moving} atom(s)",
        total == 12 and report.moving == 4,
    )
    return ok


# ---------------------------------------------------------------- 5. the ZPE twice
def zero_point_twice() -> bool:
    from ase.build import molecule

    water = molecule("H2O")
    water.center(vacuum=6.0)
    relaxed, _ = relax(Structure.from_ase(water), "emt", fmax=0.01, steps=300)
    structure = Structure.from_ase(relaxed)
    report = frequencies(structure, "emt")

    # For an adsorbate every one of the 3N modes is a vibration, so the two routes
    # must agree exactly.
    harmonic = thermochemistry(report, temperature=298.15, kind="adsorbate")
    ok = check(
        "the ZPE of an adsorbate, ours against D16's",
        f"{float(harmonic.zpe):.5f} eV",
        f"{report.zero_point:.5f} eV",
        abs(report.zero_point - float(harmonic.zpe)) < 1e-4,
    )

    # For a gas six modes are translations and rotations and carry no zero-point
    # energy. Summing all of them -- which the first version of this check did --
    # overstates the ZPE by exactly those modes.
    gas = thermochemistry(report, temperature=298.15, kind="gas", structure=structure)
    ok &= check(
        "the ZPE of a gas drops its translations and rotations",
        f"{float(gas.zpe):.5f} eV",
        f"{report.zero_point_for('gas'):.5f} eV",
        abs(report.zero_point_for("gas") - float(gas.zpe)) < 1e-4,
    )
    ok &= check(
        "and that is lower than counting every mode",
        f"below {report.zero_point:.5f} eV",
        f"{float(gas.zpe):.5f} eV",
        float(gas.zpe) < report.zero_point,
    )
    return ok


def main() -> int:
    ok = really_a_minimum() & against_the_equation_of_state() & dimer_frequency()
    ok &= constraints_hold() & zero_point_twice()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
