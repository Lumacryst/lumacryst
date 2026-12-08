"""Validation of cracks (B32) and of straining by a stress (B33).

Each against something known without the code under test:

* crack fields: the *stresses* of the three modes, which the code never writes down.
  They are found here by differentiating the displacements and applying Hooke's law,
  and compared with the textbook near-tip stresses: K/√(2πr) ahead of the tip, zero
  traction on the crack faces, the angular forms of mode I at any angle, and
  equilibrium (div sigma = 0) at random points;
* the opening between the faces, 8·K·(1 − nu²)/E·√(r/2π) in plane strain, and the
  same in SI units, so the unit of K (MPa·√m) is checked;
* plane stress against plane strain; Griffith's K = √(2gammaE');
* in a crystal: no atom lost, the tip does not move, the faces open as √r;
* stress: Young's modulus and Poisson's ratio along a cube axis, the bulk modulus
  under pressure and C44 under shear, from their closed forms; random stable tensors;
  and EMT copper, where the elastic constants come from finite differences of the
  calculator's own stress and the strained cell is handed back to the calculator.

Run:  python validation/crack_stress.py
"""

from __future__ import annotations

import sys

import numpy as np

rows: list[tuple[str, str, str, bool]] = []
K, MU, NU = 0.8, 44.0, 0.29


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def stress_at(x, y, mode, plane_stress=False, h=1e-4):
    """sigma (GPa) from the displacement field by central differences and Hooke's law."""
    from lumacryst.builders.crack import crack_field

    def f(a, b):
        return crack_field(a, b, mode, K, MU, NU, plane_stress)

    dx = (f(x + h, y) - f(x - h, y)) / (2 * h)
    dy = (f(x, y + h) - f(x, y - h)) / (2 * h)
    exx, eyy, exy = dx[0], dy[1], (dy[0] + dx[1]) / 2
    if plane_stress:
        e = 2 * MU * (1 + NU)
        sxx = e / (1 - NU**2) * (exx + NU * eyy)
        syy = e / (1 - NU**2) * (eyy + NU * exx)
    else:
        lam = 2 * MU * NU / (1 - 2 * NU)
        sxx = lam * (exx + eyy) + 2 * MU * exx
        syy = lam * (exx + eyy) + 2 * MU * eyy
    return {"xx": sxx, "yy": syy, "xy": 2 * MU * exy, "xz": MU * dx[2], "yz": MU * dy[2]}


def field_checks() -> bool:
    from lumacryst.builders.crack import MPA_SQRT_M, crack_field, griffith_k, kappa

    r = 6.5
    singular = K * MPA_SQRT_M / np.sqrt(2 * np.pi * r)
    ahead = {m: stress_at(r, 0.0, m) for m in ("I", "II", "III")}
    ok = check(
        f"mode I, {r} Å ahead of the tip: sigma_yy = sigma_xx = K/√(2πr), no shear",
        f"{singular:.4f}, {singular:.4f}, 0 GPa",
        f"{ahead['I']['yy']:.4f}, {ahead['I']['xx']:.4f}, {ahead['I']['xy']:.1e} GPa",
        abs(ahead["I"]["yy"] / singular - 1) < 1e-6
        and abs(ahead["I"]["xx"] / singular - 1) < 1e-6
        and abs(ahead["I"]["xy"]) < 1e-6,
    )
    ok &= check(
        "mode II ahead of the tip: sigma_xy = K/√(2πr), no normal stress",
        f"{singular:.4f}, 0, 0 GPa",
        f"{ahead['II']['xy']:.4f}, {ahead['II']['xx']:.1e}, {ahead['II']['yy']:.1e} GPa",
        abs(ahead["II"]["xy"] / singular - 1) < 1e-6
        and abs(ahead["II"]["xx"]) < 1e-6
        and abs(ahead["II"]["yy"]) < 1e-6,
    )
    ok &= check(
        "mode III ahead of the tip: sigma_yz = K/√(2πr), sigma_xz = 0",
        f"{singular:.4f}, 0 GPa",
        f"{ahead['III']['yz']:.4f}, {ahead['III']['xz']:.1e} GPa",
        abs(ahead["III"]["yz"] / singular - 1) < 1e-6 and abs(ahead["III"]["xz"]) < 1e-6,
    )
    worst = 0.0
    for theta in np.linspace(-3.0, 3.0, 13):
        got = stress_at(r * np.cos(theta), r * np.sin(theta), "I")
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        s3, c3 = np.sin(1.5 * theta), np.cos(1.5 * theta)
        book = {"xx": singular * c * (1 - s * s3), "yy": singular * c * (1 + s * s3),
                "xy": singular * c * s * c3}  # fmt: skip
        worst = max(worst, *(abs(got[k] - book[k]) for k in book))
    ok &= check(
        "mode I at 13 angles: all three stresses against cos(θ/2)·(1 ∓ sin(θ/2)·sin(3θ/2)) …",
        "largest difference 0 GPa",
        f"largest difference {worst:.1e} GPa",
        worst < 1e-5,
    )
    faces = []
    for mode, parts in (("I", ("yy", "xy")), ("II", ("yy", "xy")), ("III", ("yz",))):
        for side in (1e-6, -1e-6):
            got = stress_at(-r, side, mode, h=1e-7)
            faces += [abs(got[p]) for p in parts]
    ok &= check(
        "the crack faces carry no traction, in all three modes",
        "0 GPa",
        f"{max(faces):.1e} GPa",
        max(faces) < 1e-3 * singular,
    )
    rng = np.random.default_rng(5)
    residual = 0.0
    for _ in range(20):
        x, y = rng.uniform(-9, 9, 2)
        if np.hypot(x, y) < 2 or (x < 0 and abs(y) < 0.5):
            continue
        h = 1e-3
        for mode in ("I", "II"):
            a, b = stress_at(x + h, y, mode), stress_at(x - h, y, mode)
            c, d = stress_at(x, y + h, mode), stress_at(x, y - h, mode)
            fx = (a["xx"] - b["xx"]) / (2 * h) + (c["xy"] - d["xy"]) / (2 * h)
            fy = (a["xy"] - b["xy"]) / (2 * h) + (c["yy"] - d["yy"]) / (2 * h)
            residual = max(residual, abs(fx), abs(fy))
    ok &= check(
        "equilibrium at random points: div sigma = 0 (modes I and II)",
        "0 GPa/Å",
        f"{residual:.1e} GPa/Å",
        residual < 1e-4,
    )
    young = 2 * MU * (1 + NU)
    behind = 20.0
    up = crack_field(-behind, 1e-12, "I", K, MU, NU)[1]
    down = crack_field(-behind, -1e-12, "I", K, MU, NU)[1]
    book = 8 * K * MPA_SQRT_M * (1 - NU**2) / young * np.sqrt(behind / (2 * np.pi))
    si = 8 * (K * 1e6) * (1 - NU**2) / (young * 1e9) * np.sqrt(behind * 1e-10 / (2 * np.pi)) * 1e10
    ok &= check(
        f"opening {behind:g} Å behind the tip: 8K(1 − nu²)/E·√(r/2π); the same in SI units",
        f"{book:.5f} Å; {si:.5f} Å",
        f"{up - down:.5f} Å",
        abs((up - down) / book - 1) < 1e-9 and abs(book / si - 1) < 1e-9,
    )
    thin = crack_field(-behind, 1e-12, "I", K, MU, NU, plane_stress=True)[1]
    ok &= check(
        "a thin sheet (plane stress) opens 1/(1 − nu²) times as far",
        f"{1 / (1 - NU**2):.5f}",
        f"{thin / up:.5f}",
        abs(thin / up * (1 - NU**2) - 1) < 1e-9
        and abs(kappa(NU, True) - (3 - NU) / (1 + NU)) < 1e-12,
    )
    slip = crack_field(-behind, 1e-12, "III", K, MU, NU)[2] * 2
    ok &= check(
        "mode III: the faces slide by (4K/μ)·√(r/2π) along the front",
        f"{4 * K * MPA_SQRT_M / MU * np.sqrt(behind / (2 * np.pi)):.5f} Å",
        f"{slip:.5f} Å",
        abs(slip / (4 * K * MPA_SQRT_M / MU * np.sqrt(behind / (2 * np.pi))) - 1) < 1e-9,
    )
    griffith = griffith_k(2.0, 200.0, 0.3)
    ok &= check(
        "Griffith: gamma = 2 J/m², E = 200 GPa, nu = 0.3 gives √(2·2·200e9/0.91) Pa·√m",
        f"{np.sqrt(2 * 2 * 200e9 / 0.91) / 1e6:.4f} MPa·√m",
        f"{griffith:.4f} MPa·√m",
        abs(griffith - np.sqrt(2 * 2 * 200e9 / 0.91) / 1e6) < 1e-9,
    )
    return ok


def crystal_checks() -> bool:
    from ase.build import bulk

    from lumacryst.builders.crack import MPA_SQRT_M, insert_crack, isotropic_moduli

    block = bulk("Cu", cubic=True) * (16, 16, 1)
    block.positions += 0.3  # no atom exactly on the crack plane
    cracked, report = insert_crack(block, "I", 0.5, MU, NU, vacuum=12.0)
    ok = check(
        "a copper block with a mode I crack: every atom still there, none on top of another",
        f"{len(block)} atoms, closest pair above 2 Å",
        f"{len(cracked)} atoms, closest pair {report.closest:.2f} Å",
        len(cracked) == len(block) and report.closest > 2.0,
    )
    centre = np.array([0.5, 0.5, 0.5]) @ block.cell.array
    rel = block.positions - centre
    moved = (
        cracked.positions
        - cracked.positions.mean(axis=0)
        - (block.positions - block.positions.mean(axis=0))
    )
    nearest = np.argmin(np.hypot(rel[:, 0], rel[:, 1]))
    far = np.argmax(np.hypot(rel[:, 0], rel[:, 1]))
    raw, _ = insert_crack(block, "I", 0.5, MU, NU)
    shift = raw.positions - block.positions
    ok &= check(
        "the atom nearest the tip moves least; no atom moves along the front",
        "much less than the far corner; 0 Å along z",
        f"{np.linalg.norm(shift[nearest]):.3f} Å against {np.linalg.norm(shift[far]):.3f} Å; "
        f"{np.abs(shift[:, 2]).max():.1e} Å",
        np.linalg.norm(shift[nearest]) < 0.25 * np.linalg.norm(shift[far])
        and np.abs(shift[:, 2]).max() < 1e-12
        and np.isfinite(moved).all(),
    )
    upper = (rel[:, 0] < -4) & (rel[:, 1] > 0) & (rel[:, 1] < 1.9)
    lower = (rel[:, 0] < -4) & (rel[:, 1] < 0) & (rel[:, 1] > -1.9)
    distance = -rel[upper, 0]
    gap = []
    for k in np.nonzero(upper)[0]:
        partner = np.nonzero(lower)[0][np.argmin(np.abs(rel[lower, 0] - rel[k, 0]))]
        gap.append(shift[k, 1] - shift[partner, 1])
    slope = np.polyfit(np.log(distance), np.log(np.array(gap)), 1)[0]
    young = 2 * MU * (1 + NU)
    front = 8 * 0.5 * MPA_SQRT_M * (1 - NU**2) / young / np.sqrt(2 * np.pi)
    measured = np.mean(np.array(gap) / np.sqrt(distance))
    ok &= check(
        "the rows of atoms either side of the crack part as √r, with the textbook factor",
        f"exponent 0.50, factor {front:.4f} Å^½",
        f"exponent {slope:.2f}, factor {measured:.4f} Å^½",
        abs(slope - 0.5) < 0.03 and abs(measured / front - 1) < 0.05,
    )
    c = np.zeros((6, 6))
    c[:3, :3] = 60.0
    np.fill_diagonal(c, [140.0, 140.0, 140.0, 40.0, 40.0, 40.0])  # isotropic: C44 = (C11 − C12)/2
    mu, nu, e = isotropic_moduli(c)
    ok &= check(
        "moduli of an isotropic tensor: μ = C44, nu = C12/(C11 + C12)",
        f"μ 40.000 GPa, nu {60 / 200:.4f}, E {2 * 40 * 1.3:.2f} GPa",
        f"μ {mu:.3f} GPa, nu {nu:.4f}, E {e:.2f} GPa",
        abs(mu - 40) < 1e-9 and abs(nu - 0.3) < 1e-9 and abs(e - 104) < 1e-9,
    )
    return ok


def cubic(c11, c12, c44):
    c = np.zeros((6, 6))
    c[:3, :3] = c12
    np.fill_diagonal(c, [c11, c11, c11, c44, c44, c44])
    return c


def stress_checks() -> bool:
    from lumacryst.builders.crack import CrackError, strain_for_stress

    c11, c12, c44 = 176.0, 121.0, 82.0
    c = cubic(c11, c12, c44)
    young = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12)
    e = strain_for_stress([1.5, 0, 0, 0, 0, 0], c).strain
    ok = check(
        "cubic crystal pulled along x: ε = sigma/E₁₀₀, sideways −nu·ε with nu = C12/(C11 + C12)",
        f"{1.5 / young:.6f}, {-c12 / (c11 + c12) * 1.5 / young:.6f}",
        f"{e[0]:.6f}, {e[1]:.6f}",
        abs(e[0] - 1.5 / young) < 1e-12
        and abs(e[1] + c12 / (c11 + c12) * 1.5 / young) < 1e-12
        and abs(e[1] - e[2]) < 1e-15,
    )
    p = 3.0
    r = strain_for_stress([-p, -p, -p, 0, 0, 0], c)
    bulk_modulus = (c11 + 2 * c12) / 3
    ok &= check(
        f"a pressure of {p:g} GPa: each axis −p/(3K), K = (C11 + 2C12)/3",
        f"{-p / (3 * bulk_modulus):.6f}",
        f"{r.strain[0]:.6f}",
        np.allclose(r.strain[:3], -p / (3 * bulk_modulus)) and np.allclose(r.strain[3:], 0),
    )
    e = strain_for_stress([0, 0, 0, 0, 0, 0.82], c).strain
    ok &= check(
        "a shear stress τxy: engineering shear τ/C44, nothing else",
        f"{0.82 / c44:.6f}",
        f"{e[5]:.6f}",
        abs(e[5] - 0.82 / c44) < 1e-12 and np.allclose(e[:5], 0),
    )
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(50):
        a = rng.normal(size=(6, 6))
        stable = a @ a.T + 6 * np.eye(6)
        sigma = rng.normal(size=6)
        worst = max(worst, np.abs(stable @ np.array(strain_for_stress(sigma, stable).strain)
                                  - sigma).max())  # fmt: skip
    ok &= check(
        "50 random stable tensors: C·ε gives back the stress",
        "largest difference 0",
        f"largest difference {worst:.1e}",
        worst < 1e-10,
    )
    try:
        strain_for_stress([1, 0, 0, 0, 0, 0], cubic(100.0, 120.0, 50.0))
        refused = False
    except CrackError:
        refused = True
    ok &= check(
        "an unstable tensor (C12 > C11) is refused",
        "refused",
        "refused" if refused else "accepted",
        refused,
    )
    return ok


def emt_checks() -> bool:
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.units import GPa

    from lumacryst.builders.crack import strain_for_stress
    from lumacryst.pipeline.steps import Strain

    def stress_of(cell_strain):
        atoms = bulk("Cu", a=3.5898, cubic=True)
        atoms.set_cell(atoms.cell.array @ Strain(tuple(cell_strain)).matrix(), scale_atoms=True)
        atoms.calc = EMT()
        return atoms.get_stress() / GPa  # Voigt xx yy zz yz xz xy

    zero = stress_of([0] * 6)
    h = 1e-4
    c = np.zeros((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        c[:, j] = (stress_of(e) - stress_of(-e)) / (2 * h)
    target = np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    got = stress_of(strain_for_stress(target, c).strain) - zero
    ok = check(
        "EMT copper asked for 0.2 GPa along x: the stress the calculator then reports",
        "0.2000 GPa along x, 0 elsewhere (to 1 %)",
        f"{got[0]:.4f} GPa along x, largest other {np.abs(got[1:]).max():.4f} GPa",
        abs(got[0] - 0.2) < 0.002 and np.abs(got[1:]).max() < 0.003,
    )
    target = np.array([-2.0, -2.0, -2.0, 0.0, 0.0, 0.0])
    got = stress_of(strain_for_stress(target, c).strain) - zero
    ok &= check(
        "… and for a pressure of 2 GPa, where copper is already a little non-linear",
        "−2.00 GPa on each axis (to 5 %)",
        "  ".join(f"{v:.2f}" for v in got[:3]) + " GPa",
        np.abs(got[:3] / -2.0 - 1).max() < 0.05,
    )
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = field_checks()
    ok &= crystal_checks()
    ok &= stress_checks()
    ok &= emt_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<52}  {ours:<52}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
