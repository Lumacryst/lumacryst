"""Validation for Bader, wavefunction grids, defect energies and piezoelectrics.

F08, F10, J10, K08. Three of the four are mostly convention, and a convention is
only validated against something that does not share it:

1. **Piezoelectric column order, against pymatgen.** VASP prints xx yy zz xy yz xz
   and standard Voigt is xx yy zz yz xz xy. Our reorder plus our Voigt-to-full
   expansion is compared with pymatgen's ``PiezoTensor.from_vasp_voigt``, which
   does the whole job in one step and knows nothing of how we split it.
2. **Piezoelectric d, against the definition.** d = e.S with S the compliance, so
   for a diagonal stiffness every d_iv is e_iv / C_vv, worked out here in closed
   form and compared.
3. **The longitudinal surface, against an analytic case.** For a tensor with only
   e33 the longitudinal response along a direction at angle theta to z must be
   e33 cos^3(theta): one factor from the polarisation projected on n, two from the
   strain. That is a closed form, not a number read off a plot.
4. **A wavefunction density, against the plane wave it came from.** A single plane
   wave has |psi|^2 constant, and a sum of two has the beat between them; both are
   integrated here and must come back as one electron over the cell.
5. **Defect formation energies, against the algebra.** The lines are straight with
   slope q, the crossing of two of them is at the level the formula gives, and the
   level does not move when a chemical potential is added, because a reservoir term
   shifts every line equally. Each is checked symbolically rather than by eye.
6. **Bader, as far as it can be without the program.** The charge is valence minus
   population and nothing else; with the program absent the message has to name
   where to get it rather than fail obscurely.

Run: python validation/electronic_extras.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np

from lumacryst.analysis.bader import BaderError, BaderReport, available
from lumacryst.analysis.defect_energy import ChargeState, build
from lumacryst.analysis.parchg import to_grid
from lumacryst.analysis.piezoelectric import (
    _from_voigt,
    from_vasp_order,
    longitudinal,
    to_d,
)

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


# ------------------------------------------------------- 1. the column order
def column_order() -> bool:
    from pymatgen.analysis.piezo import PiezoTensor

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(50):
        vasp = rng.normal(size=(3, 6))
        ours = _from_voigt(from_vasp_order(vasp))
        theirs = np.asarray(PiezoTensor.from_vasp_voigt(vasp))
        worst = max(worst, float(np.abs(ours - theirs).max()))
    ok = check(
        "VASP's Voigt order, against pymatgen's own converter",
        "identical",
        f"largest difference {worst:.2e}",
        worst < 1e-12,
    )
    # and the thing that would be wrong if the order were ignored
    vasp = np.zeros((3, 6))
    vasp[0, 3] = 1.0  # VASP column 4 is xy
    full = _from_voigt(from_vasp_order(vasp))
    ok &= check(
        "VASP's fourth column is xy, not yz",
        "e_1,xy = 1 and e_1,yz = 0",
        f"e_1,xy = {full[0, 0, 1]:.1f}, e_1,yz = {full[0, 1, 2]:.1f}",
        full[0, 0, 1] == 1.0 and full[0, 1, 2] == 0.0,
    )
    return ok


# ---------------------------------------------------------------- 2. e to d
def strain_charge_to_stress_charge() -> bool:
    rng = np.random.default_rng(1)
    e = rng.normal(size=(3, 6))
    diagonal = np.array([120.0, 130.0, 140.0, 50.0, 55.0, 60.0])
    stiffness = np.diag(diagonal)
    ours = to_d(e, stiffness)
    # d_iv = 1000 * e_iv / C_vv for a diagonal stiffness
    expected = 1000.0 * e / diagonal[None, :]
    return check(
        "d = e.S for a diagonal stiffness",
        "1000 e_iv / C_vv",
        f"largest difference {np.abs(ours - expected).max():.2e}",
        np.allclose(ours, expected, atol=1e-9),
    )


# ------------------------------------------------- 3. the longitudinal surface
def longitudinal_surface() -> bool:
    e = np.zeros((3, 6))
    e[2, 2] = 2.0  # e33 only
    angles = np.linspace(0.0, np.pi, 37)
    directions = np.stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)], axis=-1)
    ours = longitudinal(e, directions)
    expected = 2.0 * np.cos(angles) ** 3
    return check(
        "the longitudinal response of an e33-only crystal",
        "e33 cos³θ",
        f"largest difference {np.abs(ours - expected).max():.2e}",
        np.allclose(ours, expected, atol=1e-12),
    )


# -------------------------------------------------- 4. the wavefunction density
def wavefunction_density() -> bool:
    cell = np.diag([5.0, 5.0, 5.0])
    n = 16
    x = np.arange(n) / n
    # one plane wave: |psi|^2 is flat
    psi = np.exp(2j * np.pi * x)[:, None, None] * np.ones((n, n, n))
    data, integral = to_grid(psi, "density", cell)
    flat = float(np.ptp(data))
    ok = check(
        "a single plane wave has a flat density",
        "no variation",
        f"range {flat:.2e}",
        flat < 1e-12,
    )
    ok &= check(
        "and it integrates to one electron",
        "1.000000",
        f"{integral:.6f}",
        abs(integral - 1.0) < 1e-9,
    )
    # two plane waves: the density beats, and still holds one electron
    psi2 = (np.exp(2j * np.pi * x) + np.exp(4j * np.pi * x))[:, None, None] * np.ones((n, n, n))
    data2, integral2 = to_grid(psi2, "density", cell)
    ok &= check(
        "two plane waves beat against each other",
        "a varying density",
        f"range {np.ptp(data2):.4f}",
        float(np.ptp(data2)) > 1e-6,
    )
    ok &= check(
        "and still hold one electron",
        "1.000000",
        f"{integral2:.6f}",
        abs(integral2 - 1.0) < 1e-9,
    )
    signed, _ = to_grid(psi2, "real", cell)
    ok &= check(
        "the signed component has lobes of both signs",
        "both",
        f"min {signed.min():+.3f}, max {signed.max():+.3f}",
        signed.min() < 0 < signed.max(),
    )
    return ok


# ------------------------------------------------------- 5. defect energies
def defect_algebra() -> bool:
    states = [
        ChargeState(charge=+1, energy=-100.0),
        ChargeState(charge=0, energy=-100.5),
        ChargeState(charge=-1, energy=-100.2),
    ]
    report = build(
        "V_O", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=3.0,
        balance={"O": 1}, potentials={"O": -4.5},
    )  # fmt: skip
    fermi = np.linspace(0.0, 3.0, 61)
    energies = report.formation_energies(fermi)
    ok = True
    for charge, line in energies.items():
        slope = np.polyfit(fermi, line, 1)[0]
        ok &= check(
            f"E_f of q = {charge:+d} is a straight line of slope q",
            f"{charge:+d}",
            f"{slope:+.6f}",
            abs(slope - charge) < 1e-9,
        )
    # the crossing, from the formula
    at_zero = {q: v[0] for q, v in energies.items()}
    expected = (at_zero[0] - at_zero[-1]) / (-1 - 0)
    levels = report.transition_levels()
    ok &= check(
        "ε(0/−1) is where the two lines meet",
        f"{expected:.6f} eV",
        f"{levels[0][2]:.6f} eV" if levels else "none found",
        bool(levels) and abs(levels[0][2] - expected) < 1e-6,
    )
    ok &= check(
        "the never-stable +1 state contributes no level",
        "one level",
        f"{len(levels)} level(s)",
        len(levels) == 1,
    )
    shifted = build(
        "V_O", bulk_energy=-110.0, states=states, vbm=0.0, band_gap=3.0,
        balance={"O": 1}, potentials={"O": +12.0},
    )  # fmt: skip
    ok &= check(
        "a chemical potential does not move the levels",
        f"{levels[0][2]:.6f} eV",
        f"{shifted.transition_levels()[0][2]:.6f} eV",
        abs(shifted.transition_levels()[0][2] - levels[0][2]) < 1e-9,
    )
    ok &= check(
        "but it does move the formation energies",
        "by 16.5 eV",
        f"{shifted.formation_energies([0.0])[0][0] - at_zero[0]:.4f} eV",
        abs((shifted.formation_energies([0.0])[0][0] - at_zero[0]) - 16.5) < 1e-9,
    )
    return ok


# ------------------------------------------------------------------ 6. Bader
def bader_arithmetic() -> bool:
    report = BaderReport(
        population=np.array([7.25, 6.80]), valence=np.array([6.0, 6.0]),
        symbols=("O", "O"),
    )  # fmt: skip
    ok = check(
        "a Bader charge is the valence minus the population",
        "[-1.25, -0.80]",
        f"{np.round(report.charge, 3).tolist()}",
        np.allclose(report.charge, [-1.25, -0.80]),
    )
    bare = BaderReport(population=np.array([7.25]), symbols=("O",))
    refused = ""
    try:
        _ = bare.charge
    except BaderError as e:
        refused = str(e)
    ok &= check(
        "without the valence count there is no charge to give",
        "refused with the reason",
        "refused" if "valence electron count" in refused else "not refused",
        "valence electron count" in refused,
    )
    found, why = available("/definitely/not/a/program")
    ok &= check(
        "a missing bader program says where to get it",
        "a link to the Henkelman group",
        "names it" if (found or "henkelman" in why.lower()) else "does not",
        found or "henkelman" in why.lower(),
    )
    return ok


def main() -> int:
    ok = column_order() & strain_charge_to_stress_charge() & longitudinal_surface()
    ok &= wavefunction_density() & defect_algebra() & bader_arithmetic()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<28}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
