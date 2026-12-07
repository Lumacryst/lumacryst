"""Validation of the DFT post-processing tools: reaction diagrams (D18), elastic
anisotropy (K03), band surfaces (J07), COHP (J08), phase and Pourbaix diagrams (K07),
LEED patterns (H10) and the genetic search (D12).

Each against something known without the code under test:

* reaction: the hydrogen-electrode arithmetic of a four-step reduction, and a
  two-barrier pathway worked by hand;
* elastic surfaces: the closed forms for a cubic crystal (E[100], E[111], the two
  shear moduli), an isotropic one, and the sum rule for the compressibility;
* band surfaces: a tight-binding model of graphene at every mesh point, with its
  Dirac point at K;
* COHP: a LOBSTER-format file whose curves are Gaussians of known area;
* phase diagram: a binary hull worked by hand; Pourbaix: the zinc–water boundaries
  from tabulated free energies and the Nernst equation;
* LEED: the electron wavelength, the beams of a square mesh inside the Ewald circle,
  the third-order spots of (√3×√3)R30°, the meshes read off built slabs;
* genetic search: the true minimum of a 13-atom Cu–Au cluster found by enumeration.

Run:  python validation/dft_post.py
"""

from __future__ import annotations

import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def reaction_checks() -> bool:
    from lumacryst.analysis import reaction

    text = "start 4.92\nOOH* 3.94 1e\nO* 2.20 1e\nOH* 0.80 1e\nend 0.00 1e"
    path = reaction.parse(text)
    steps = [s.delta for s in path.steps()]
    ok = check(
        "four-electron reduction: step energies at U = 0",
        "-0.98 -1.74 -1.40 -0.80",
        " ".join(f"{d:.2f}" for d in steps),
        np.allclose(steps, [-0.98, -1.74, -1.40, -0.80]),
    )
    limit = path.limiting_potential()
    ok &= check(
        "... limiting potential: the smallest step, in volts",
        "+0.800 V",
        f"{limit:+.3f} V",
        abs(limit - 0.80) < 1e-12,
    )
    at = reaction.parse(text, potential=0.80)
    shifted = [s.delta for s in at.steps()]
    ok &= check(
        "... at U = 0.80 V every step is 0.80 eV higher, the last is zero",
        "-0.18 -0.94 -0.60 0.00",
        " ".join(f"{d:.2f}" for d in shifted),
        np.allclose(shifted, [-0.18, -0.94, -0.60, 0.0]),
    )
    ok &= check(
        "... and at U = 1.23 V the overall change vanishes",
        "0.000 eV",
        f"{reaction.parse(text, potential=1.23).overall:.3f} eV",
        abs(reaction.parse(text, potential=1.23).overall) < 1e-9,
    )
    two = reaction.parse("A 0\nTS1 0.9 ts\nB -0.4\nTS2 0.7 ts\nC -0.2")
    barriers = [s.barrier for s in two.steps()]
    ok &= check(
        "two barriers: 0.9 and 1.1 eV; the second limits; span 1.1 eV",
        "0.90 1.10, B → C, 1.10",
        f"{barriers[0]:.2f} {barriers[1]:.2f}, {two.limiting_step().start} → "
        f"{two.limiting_step().end}, {two.energy_span():.2f}",
        np.allclose(barriers, [0.9, 1.1])
        and two.limiting_step().start == "B"
        and abs(two.energy_span() - 1.1) < 1e-12,
    )
    return ok


def cubic(c11, c12, c44):
    c = np.zeros((6, 6))
    c[:3, :3] = c12
    np.fill_diagonal(c, [c11] * 3 + [c44] * 3)
    return c


def elastic_checks() -> bool:
    from lumacryst.analysis import elastic_surface as es

    ok = True
    c11, c12, c44 = 168.4, 121.4, 75.4  # copper
    r = es.analyse(cubic(c11, c12, c44), 181, 361)
    s = np.linalg.inv(cubic(c11, c12, c44))
    e100 = 1 / s[0, 0]
    e111 = 1 / (s[0, 0] - 2 * (s[0, 0] - s[0, 1] - s[3, 3] / 2) / 3)
    young = next(e for e in r.extremes if e.name.startswith("Young"))
    ok &= check(
        "cubic Cu: Young's modulus, softest [100] and stiffest [111]",
        f"{e100:.2f} and {e111:.2f} GPa",
        f"{young.low:.2f} and {young.high:.2f} GPa",
        abs(young.low - e100) < 0.01 and abs(young.high / e111 - 1) < 1e-3,
    )
    shear = next(e for e in r.extremes if e.name.startswith("Shear"))
    ok &= check(
        "... shear modulus between (C11 − C12)/2 and C44",
        f"{(c11 - c12) / 2:.2f} and {c44:.2f} GPa",
        f"{shear.low:.2f} and {shear.high:.2f} GPa",
        abs(shear.low - (c11 - c12) / 2) < 0.02 and abs(shear.high - c44) < 0.02,
    )
    beta = 1000 * (s[0, 0] + 2 * s[0, 1])
    ok &= check(
        "... linear compressibility the same in every direction (cubic)",
        f"{beta:.4f} TPa⁻¹",
        f"{r.beta.min():.4f}–{r.beta.max():.4f} TPa⁻¹",
        np.allclose(r.beta, beta, rtol=1e-9),
    )
    iso = es.analyse(cubic(200.0, 100.0, 50.0))  # C44 = (C11 − C12)/2: isotropic
    spread = max(np.ptp(iso.young), np.ptp(iso.g_max - iso.g_min), np.ptp(iso.nu_max))
    ok &= check(
        "isotropic tensor: every surface is a sphere (E = 133.33 GPa, nu = 1/3)",
        "no variation",
        f"largest variation {spread:.1e}; E {iso.young.mean():.2f}, nu {iso.nu_max.mean():.4f}",
        spread < 1e-9
        and abs(iso.young.mean() - 400 / 3) < 1e-9
        and abs(iso.nu_max.mean() - 1 / 3) < 1e-9,
    )
    hexagonal = np.zeros((6, 6))  # zinc: c is its soft axis
    hexagonal[:3, :3] = [[163.7, 36.4, 53.0], [36.4, 163.7, 53.0], [53.0, 53.0, 63.5]]
    np.fill_diagonal(hexagonal[3:, 3:], [38.8, 38.8, (163.7 - 36.4) / 2])
    h = es.analyse(hexagonal, 181, 361)
    sh = np.linalg.inv(hexagonal)
    s4 = es.compliance_tensor(hexagonal)
    axes = np.eye(3)
    total = sum(es.compressibility(s4, axes[k]) for k in range(3))
    ok &= check(
        "hexagonal Zn: E along c is 1/S33, and β along x, y, z adds to 1/K (Reuss)",
        f"{1 / sh[2, 2]:.2f} GPa, {1000 * sh[:3, :3].sum():.4f} TPa⁻¹",
        f"{es.youngs(s4, axes[2]):.2f} GPa, {total:.4f} TPa⁻¹",
        abs(es.youngs(s4, axes[2]) - 1 / sh[2, 2]) < 1e-9
        and abs(total - 1000 * sh[:3, :3].sum()) < 1e-9,
    )
    around = h.young[90]  # the equator: directions in the basal plane
    ok &= check(
        "... and Young's modulus does not vary in the basal plane",
        "constant",
        f"varies by {np.ptp(around):.1e} GPa",
        np.ptp(around) < 1e-6,
    )
    return ok


def graphene_model(n=24, t=2.7):
    import spglib
    from ase.build import graphene

    g = graphene(a=2.46, vacuum=10)
    f = g.get_scaled_positions()
    shifts = np.array(
        [
            (i, j, 0)
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if abs(np.linalg.norm((f[1] - f[0] + [i, j, 0]) @ g.cell.array) - 2.46 / np.sqrt(3))
            < 1e-3
        ]
    )

    def energy(kf):
        return t * np.abs(np.exp(2j * np.pi * kf @ shifts.T).sum(axis=1))

    cell = (g.cell.array, f, g.numbers)
    mapping, grid = spglib.get_ir_reciprocal_mesh([n, n, 1], cell, is_shift=[0, 0, 0])
    k = grid[np.unique(mapping)] / np.array([n, n, 1])
    e = energy(k)
    return g, k, np.stack([-e, e], axis=1)[None], energy


def band_checks() -> bool:
    from lumacryst.analysis.bands3d import band_surfaces

    g, k, eig, energy = graphene_model()
    r = band_surfaces(g, k, eig, 0.0)
    recip = 2 * np.pi * np.linalg.inv(g.cell.array).T
    ex = recip[0] / np.linalg.norm(recip[0])
    normal = np.cross(recip[0], recip[1])
    ey = np.cross(normal / np.linalg.norm(normal), ex)
    frac = (r.kx[..., None] * ex + r.ky[..., None] * ey) @ np.linalg.inv(recip)
    worst = np.abs(r.energies[0, :, :, 1] - energy(frac.reshape(-1, 3)).reshape(r.kx.shape)).max()
    ok = check(
        "graphene tight binding: the surface at all 625 mesh points, from "
        f"{len(k)} irreducible ones",
        "exact",
        f"largest error {worst:.1e} eV",
        worst < 1e-10,
    )
    low = r.extremum(2, False)
    ok &= check(
        "... the bands touch at K, |K| = 4π/3a",
        f"0 eV at {4 * np.pi / (3 * 2.46):.4f} Å⁻¹",
        f"{low[0]:.1e} eV at {np.hypot(low[1], low[2]):.4f} Å⁻¹",
        abs(low[0]) < 1e-9 and abs(np.hypot(low[1], low[2]) - 4 * np.pi / 7.38) < 1e-9,
    )
    top = r.extremum(2, True)
    ok &= check(
        "... and are 3t apart from zero at Γ",
        "8.100 eV at 0",
        f"{top[0]:.3f} eV at {np.hypot(top[1], top[2]):.3f}",
        abs(top[0] - 8.1) < 1e-9,
    )
    return ok


def write_cohpcar(path, spin=1, n=1601):
    e = np.linspace(-12, 6, n)
    de = e[1] - e[0]

    def bump(centre, width, height):
        return height * np.exp(-0.5 * ((e - centre) / width) ** 2)

    bonds = [
        ("Fe1", "O2", 2.0123, bump(-4, 0.8, -1.0) + bump(3, 0.5, 0.6)),
        ("Fe1", "Fe3", 2.4871, bump(-5, 0.5, -0.3) + bump(-1.5, 0.2, 0.25)),
    ]
    columns = []
    for s in range(spin):
        scale = 1.0 if s == 0 else 0.8
        curves = [scale * b[3] for b in bonds]
        for c in [np.mean(curves, axis=0), *curves]:
            columns += [c, np.cumsum(c) * de]
    lines = [
        "  made-up COHP",
        f"  {len(bonds) + 1}  {spin}  {n}  {e[0]:.5f}  {e[-1]:.5f}  1.2345",
        "Average",
    ] + [f"No.{k + 1}:{a}->{b}({length:.4f})" for k, (a, b, length, _c) in enumerate(bonds)]
    lines += [f"{e[i]:10.5f} " + " ".join(f"{c[i]:.9f}" for c in columns) for i in range(n)]
    Path(path).write_text("\n".join(lines) + "\n")


def cohp_checks() -> bool:
    from lumacryst.analysis import cohp

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for spin in (1, 2):
            path = Path(tmp) / "COHPCAR.lobster"
            write_cohpcar(path, spin)
            c = cohp.read(path)
            first = next(b for b in c.bonds if b.atoms == ("Fe1", "O2"))
            exact = -0.8 * np.sqrt(2 * np.pi) * (1.0 if spin == 1 else 1.8)
            ok &= check(
                f"Gaussian model, {spin} spin channel(s): ICOHP of Fe1–O2 at E_F",
                f"{exact:.4f} eV (the bonding Gaussian's area)",
                f"{c.at_fermi(first):.4f} eV, bond {first.length:.4f} Å",
                abs(c.at_fermi(first) - exact) < 2e-3 and first.length == 2.0123,
            )
        second = next(b for b in c.bonds if b.atoms == ("Fe1", "Fe3"))
        share = (0.25 * 0.2) / (0.3 * 0.5)  # areas of two Gaussians well apart, below E_F
        ok &= check(
            "... antibonding share of what is filled in Fe1–Fe3",
            f"{100 * share:.1f} %",
            f"{100 * c.antibonding_below_fermi(second):.1f} %",
            abs(c.antibonding_below_fermi(second) - share) < 0.02,
        )
        strongest = c.table()[0][0].name
        ok &= check(
            "... strongest bond first in the table", "Fe1–O2", strongest, strongest == "Fe1–O2"
        )
    return ok


def phase_checks() -> bool:
    from lumacryst.analysis import phase

    ok = True
    r = phase.phase_diagram(
        phase.parse_entries(
            "A_ 0".replace("A_", "Cu") + "\nAu 0\nCuAu -2.0\nCu3Au -1.2\nCuAu3 -2.4"
        )
    )
    by = {row.reduced: row for row in r.rows}
    # hull: CuAu at −1 eV/atom. Cu3Au (x = 1/4) lies on Cu–CuAu at −0.5: it is at −0.3
    # CuAu3 (x = 3/4): hull −0.5, it is at −0.6, so it is stable and CuAu still is
    ok &= check(
        "binary hull by hand: Cu3Au is 0.2 eV/atom above Cu + CuAu",
        "0.200 eV/atom → 0.50 CuAu + 0.50 Cu",
        f"{by['Cu3Au'].above_hull:.3f} eV/atom → {by['Cu3Au'].decomposition}",
        abs(by["Cu3Au"].above_hull - 0.2) < 1e-9 and "0.50" in by["Cu3Au"].decomposition,
    )
    ok &= check(
        "... CuAu3 at −0.6 eV/atom is below the Cu–CuAu–Au line and is stable",
        "stable, with CuAu",
        "stable" if by["CuAu3"].stable and by["CuAu"].stable else "not stable",
        by["CuAu3"].stable and by["CuAu"].stable,
    )
    refused = False
    try:
        phase.phase_diagram(phase.parse_entries("Cu 0\nCuAu -2"))
    except phase.PhaseError as e:
        refused = "Au" in str(e)
    ok &= check(
        "an element with no entry of its own is refused by name",
        "names Au",
        "names Au" if refused else "accepted",
        refused,
    )

    kj = 1 / 96.485
    species = [
        ("Zn", 0.0, "solid"),
        ("ZnO", -320.5 * kj, "solid"),
        ("Zn[2+]", -147.1 * kj, "ion"),
        ("HZnO2[-]", -457.1 * kj, "ion"),
        ("ZnO2[2-]", -384.2 * kj, "ion"),
    ]
    p = phase.pourbaix(phase.pourbaix_entries(species), 1e-6)
    # Zn2+ + 2e → Zn: E = ΔG°f/2F + (0.05916/2) log c
    nernst = -147.1 * kj / 2 + 0.05916 / 2 * np.log10(1e-6)

    def boundary(ph, lo, hi, below):
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if p.stable_at(ph, mid) == below else (lo, mid)
        return (lo + hi) / 2

    found = boundary(2.0, -2.0, 0.0, "Zn")
    ok &= check(
        "Zn / Zn²⁺ at 10⁻⁶ M against the Nernst equation",
        f"{nernst:.3f} V",
        f"{found:.3f} V",
        abs(found - nernst) < 2e-3,
    )
    # Zn²⁺ + H2O → ZnO + 2H⁺: ΔG = ΔGf(ZnO) − ΔGf(Zn²⁺) − ΔGf(H2O) + 2·0.05916·(−pH) − …
    water = -237.14 * kj
    ph_exact = ((-320.5 * kj) - (-147.1 * kj) - water - 0.05916 * np.log10(1e-6)) / (2 * 0.05916)
    lo, hi = 4.0, 12.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p.stable_at(mid, 0.0) != "ZnO" else (lo, mid)
    ok &= check(
        "Zn²⁺ / ZnO: the pH where the oxide precipitates",
        f"pH {ph_exact:.2f} ± 0.05",
        f"pH {(lo + hi) / 2:.2f}",
        abs((lo + hi) / 2 - ph_exact) < 0.05,
    )
    names = {d.name for d in p.domains}
    ok &= check(
        "... five regions: the metal, the oxide and three dissolved species",
        "5",
        f"{len(p.domains)}: {', '.join(sorted(names))}",
        len(p.domains) == 5,
    )
    return ok


def leed_checks() -> bool:
    from ase.build import add_adsorbate, fcc100, fcc111

    from lumacryst.analysis import leed

    ok = True
    wavelength = 2 * np.pi / (leed.K_PER_ROOT_EV * np.sqrt(150.4))
    ok &= check(
        "electron wavelength at 150.4 eV (λ = √(150.4/E) Å)",
        "1.0000 Å",
        f"{wavelength:.4f} Å",
        abs(wavelength - 1.0) < 2e-4,
    )
    a = 2.55
    square = np.array([[a, 0.0], [0.0, a]])
    energy = 150.0
    k = leed.K_PER_ROOT_EV * np.sqrt(energy)
    inside = sum(
        1
        for h, m in itertools.product(range(-9, 10), repeat=2)
        if 2 * np.pi / a * np.hypot(h, m) <= k * np.sin(np.radians(60.0))
    )
    p = leed.pattern(square, np.eye(2), energy, 60.0, symmetry=4)
    ok &= check(
        "square mesh, 150 eV: beams with |g| ≤ k sin 60°, counted directly",
        str(inside),
        f"{sum(s.integer for s in p.spots)}",
        sum(s.integer for s in p.spots) == inside and len(p.spots) == inside,
    )
    first = (2 * np.pi / a / (leed.K_PER_ROOT_EV * np.sin(np.radians(60.0)))) ** 2
    below = leed.pattern(square, np.eye(2), first - 0.5, 60.0)
    above = leed.pattern(square, np.eye(2), first + 0.5, 60.0)
    ok &= check(
        "... the (1 0) beams appear on the screen at the energy where sin θ = sin 60°",
        f"{first:.1f} eV: 1 spot below, 5 above",
        f"{len(below.spots)} below, {len(above.spots)} above",
        len(below.spots) == 1 and len(above.spots) == 5,
    )
    hexagonal = np.array([[2.77, 0.0], [-1.385, 2.77 * np.sqrt(3) / 2]])
    root3 = leed.pattern(hexagonal, [[2, 1], [-1, 1]], 100.0, symmetry=6, mirror=True)
    extra = sorted(
        {(round(abs(s.h) % 1, 3), round(abs(s.k) % 1, 3)) for s in root3.spots if not s.integer}
    )
    ok &= check(
        "(√3×√3)R30° on a hexagonal mesh: extra spots at thirds, one domain",
        "(1/3, 1/3) and (2/3, 2/3) kinds; (√3×√3)R30°; 1 domain",
        f"{extra}; {root3.wood}; {root3.n_domains} domain(s)",
        set(extra) <= {(0.333, 0.333), (0.667, 0.667), (0.333, 0.667), (0.667, 0.333)}
        and root3.wood == "(√3×√3)R30°"
        and root3.n_domains == 1,
    )
    two_one = leed.pattern(square, [[2, 0], [0, 1]], 100.0, symmetry=4)
    ok &= check(
        "p(2×1) on a square mesh: two domains at right angles",
        "2, p(2×1)",
        f"{two_one.n_domains}, {two_one.wood}",
        two_one.n_domains == 2 and two_one.wood == "p(2×1)",
    )

    d = 3.6 / np.sqrt(2)
    slab = fcc100("Cu", (2, 2, 4), a=3.6, vacuum=8)
    add_adsorbate(slab, "O", 1.0, position=(d / 2, d / 2))
    add_adsorbate(slab, "O", 1.0, position=(1.5 * d, 1.5 * d))
    sub, matrix, order = leed.meshes_of_slab(slab)
    ok &= check(
        "a Cu(100) slab with O on every other hollow: meshes read off the atoms",
        "substrate 2.546 Å square, c(2×2) = (√2×√2)R45°, 4-fold",
        f"{np.linalg.norm(sub[0]):.3f} Å, {leed.wood_notation(sub, matrix)}, "
        f"{order}-fold, area ×{abs(np.linalg.det(matrix)):.0f}",
        abs(np.linalg.norm(sub[0]) - d) < 1e-6
        and order == 4
        and abs(abs(np.linalg.det(matrix)) - 2) < 1e-9
        and leed.wood_notation(sub, matrix) == "(√2×√2)R45°",
    )
    clean = fcc111("Pt", (3, 2, 4), a=3.92, vacuum=8)
    sub, matrix, order = leed.meshes_of_slab(clean)
    ok &= check(
        "a clean Pt(111) slab in a 3×2 cell is (1×1), 6-fold",
        "(1×1), 6",
        f"{leed.wood_notation(sub, matrix)}, {order}",
        leed.wood_notation(sub, matrix) == "(1×1)" and order == 6,
    )
    return ok


def genetic_checks() -> bool:
    from ase.calculators.emt import EMT
    from ase.cluster import Icosahedron

    from lumacryst.analysis import genetic

    cluster = Icosahedron("Cu", 2)
    symbols = ["Cu"] * 13
    for i in (1, 3, 5, 7, 9, 11):
        symbols[i] = "Au"
    cluster.set_chemical_symbols(symbols)
    calc = EMT()
    energies = []
    for combo in itertools.combinations(range(13), 6):
        trial = cluster.copy()
        chosen = ["Cu"] * 13
        for i in combo:
            chosen[i] = "Au"
        trial.set_chemical_symbols(chosen)
        trial.calc = calc
        energies.append(trial.get_potential_energy())
    best = min(energies)
    hits, evaluated = 0, []
    for seed in range(10):
        r = genetic.search(
            cluster, settings=genetic.GeneticSettings(population=16, generations=25, seed=seed)
        )
        hits += abs(r.energy - best) < 1e-6
        evaluated.append(r.evaluated)
    ok = check(
        "Cu7Au6 icosahedron: the lowest of all 1716 orderings (EMT), in 10 runs",
        f"{best:.4f} eV, found in ≥ 8 runs",
        f"found in {hits} of 10, evaluating {int(np.mean(evaluated))} orderings a run",
        hits >= 8 and np.mean(evaluated) < 600,
    )
    kept = sorted(r.best) == sorted(symbols)
    ok &= check("... the composition is kept", "Cu7Au6", "Cu7Au6" if kept else "changed", kept)
    return ok


def main() -> int:
    ok = reaction_checks()
    ok &= elastic_checks()
    ok &= band_checks()
    ok &= cohp_checks()
    ok &= phase_checks()
    ok &= leed_checks()
    ok &= genetic_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<44}  {ours:<48}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
