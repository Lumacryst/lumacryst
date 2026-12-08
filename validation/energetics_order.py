"""Validation of surface energetics (D19, D20, D21) and local order (N11, N12, N13).

Each against something known without the code under test:

* surface energy: slabs made from a known surface energy; a bulk energy that is
  slightly off, whose effect is a known drift; real slabs (EMT copper), where the two
  routes must agree;
* adsorption: a lattice gas with a known site energy and pair repulsion;
* the gas: the oxygen chemical potential tabulated by Reuter & Scheffler (2001) from
  thermochemical tables, the standard entropy of O2 and H2 (NIST), and the ideal-gas
  pressure dependence;
* surface phases: transitions worked by hand, and the lowest line found by brute force;
* short-range order: B2 and L1_2, whose Warren-Cowley parameters are exact fractions;
  the sum rule; random alloys, whose scatter must be what is reported;
* similarity: invariance under turning, moving and renumbering; a vacancy changes
  exactly its twelve neighbours; a stacking fault exactly its two planes;
* angular order: diamond, random directions, and the square, triangular and honeycomb
  nets.

Run:  python validation/energetics_order.py
"""

from __future__ import annotations

import sys

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


# ------------------------------------------------------------------ surfaces
def surface_energy_checks() -> bool:
    from ase.build import bulk, fcc111
    from ase.calculators.emt import EMT

    from lumacryst.analysis import surface_energetics as se

    area, gamma, e_bulk = 5.6, 0.085, -3.7412
    n = np.array([4, 6, 8, 10, 12.0])
    energies = n * e_bulk + 2 * area * gamma
    r = se.surface_energy(n, energies, area, e_bulk)
    ok = check(
        "model slabs: both routes give the surface energy put in",
        f"{gamma:.6f} eV/Å², bulk {e_bulk:.4f}",
        f"{r.fitted:.6f} and {r.direct[0]:.6f}…{r.direct[-1]:.6f}, bulk {r.bulk_fitted:.4f}",
        abs(r.fitted - gamma) < 1e-10
        and np.allclose(r.direct, gamma, atol=1e-10)
        and abs(r.bulk_fitted - e_bulk) < 1e-10,
    )
    off = 0.004  # the bulk run 4 meV per atom too low
    r = se.surface_energy(n, energies, area, e_bulk - off)
    drift = (r.direct[-1] - r.direct[0]) / (n[-1] - n[0])
    ok &= check(
        "... a bulk energy 4 meV off makes the direct value drift, not the fitted one",
        f"drift {off / (2 * area):.6f} eV/Å² per unit; fit {gamma:.6f}",
        f"drift {drift:.6f}; fit {r.fitted:.6f}; said so: {bool(r.notes)}",
        abs(drift - off / (2 * area)) < 1e-10
        and abs(r.fitted - gamma) < 1e-10
        and any("Quote the fitted" in note for note in r.notes),
    )

    a = 3.6
    atom = bulk("Cu", "fcc", a=a)
    atom.calc = EMT()
    e_atom = atom.get_potential_energy()
    layers, slab_energies = [], []
    for count in (5, 7, 9, 11, 13):
        slab = fcc111("Cu", (1, 1, count), a=a, vacuum=10.0)
        slab.calc = EMT()
        layers.append(count)
        slab_energies.append(slab.get_potential_energy())
    face = se.face_area(slab.cell)
    r = se.surface_energy(layers, slab_energies, face, e_atom)
    ok &= check(
        "EMT Cu(111), 5 to 13 layers: the line through the slabs and the bulk run agree",
        "same surface energy and bulk energy",
        f"{r.fitted * se.EV_A2_TO_J_M2:.4f} and {r.direct[-1] * se.EV_A2_TO_J_M2:.4f} J/m²; "
        f"bulk {r.bulk_fitted:.5f} and {e_atom:.5f} eV",
        abs(r.fitted / r.direct[-1] - 1) < 0.01 and abs(r.bulk_fitted - e_atom) < 2e-3,
    )
    ok &= check(
        "... area of the (111) face of the 1×1 cell",
        f"{a * a * np.sqrt(3) / 4:.5f} Å²",
        f"{face:.5f} Å²",
        abs(face - a * a * np.sqrt(3) / 4) < 1e-9,
    )
    return ok


def adsorption_checks() -> bool:
    from lumacryst.analysis import surface_energetics as se

    # a lattice gas on four sites in a row with periodic ends: site energy e0, and J for
    # each pair of occupied neighbours. Filling sites 1, 3, 2, 4 gives 0, 0, 2, 4 pairs
    e0, pair, clean, reference = -1.20, 0.30, -250.0, -4.90
    pairs = {1: 0, 2: 0, 3: 2, 4: 4}
    rows_ = [(f"n={k}", k, clean + k * (reference + e0) + pair * pairs[k]) for k in (3, 1, 4, 2)]
    r = se.adsorption(rows_, clean, reference, sites=4)
    average = [row.average for row in r.rows]
    step = [row.differential for row in r.rows]
    ok = check(
        "lattice gas: average adsorption energy at 1 to 4 adsorbates",
        "-1.200 -1.200 -1.000 -0.900",
        " ".join(f"{v:.3f}" for v in average),
        np.allclose(average, [e0, e0, e0 + 2 * pair / 3, e0 + pair]),
    )
    ok &= check(
        "... and what each further adsorbate gains (the third and fourth meet 2 pairs)",
        "-1.200 -1.200 -0.600 -0.600",
        " ".join(f"{v:.3f}" for v in step),
        np.allclose(step, [e0, e0, e0 + 2 * pair, e0 + 2 * pair])
        and [row.coverage for row in r.rows] == [0.25, 0.5, 0.75, 1.0],
    )
    shifted = se.adsorption(rows_, clean, reference, correction=0.35)
    ok &= check(
        "... a free-energy correction is added once per adsorbate",
        "-0.850 at n = 1",
        f"{shifted.rows[0].average:.3f}",
        abs(shifted.rows[0].average - (e0 + 0.35)) < 1e-12,
    )
    return ok


def gas_checks() -> bool:
    from lumacryst.analysis import surface_energetics as se

    table = {
        100: -0.08,
        200: -0.17,
        300: -0.27,
        400: -0.38,
        500: -0.50,
        600: -0.61,
        700: -0.73,
        800: -0.85,
        900: -0.98,
        1000: -1.10,
    }
    ours = {t: float(se.delta_mu("O2", t)) for t in table}
    worst = max(abs(ours[t] - v) for t, v in table.items())
    ok = check(
        "Δμ of O from O2 at 1 bar, 100 to 1000 K, against Reuter & Scheffler's table",
        "−0.08 … −1.10 eV (two decimals)",
        f"{ours[100]:.3f} … {ours[1000]:.3f} eV, largest difference {worst:.3f}",
        worst < 0.008,
    )
    kj = 96.48533212  # kJ/mol per eV
    for gas, known in (("O2", 205.15), ("H2", 130.68), ("N2", 191.61), ("CO", 197.66)):
        per = se.GASES[gas].per_molecule
        slope = (float(se.delta_mu(gas, 298.65)) - float(se.delta_mu(gas, 297.65))) * per
        entropy = -slope * kj * 1000
        ok &= check(
            f"standard entropy of {gas} at 298.15 K, from the slope of its Δμ",
            f"{known:.2f} J/mol/K (NIST)",
            f"{entropy:.2f} J/mol/K",
            abs(entropy - known) < 0.4,
        )
    t, p = 750.0, 1e-9
    change = float(se.delta_mu("O2", t, p)) - float(se.delta_mu("O2", t))
    ok &= check(
        "pressure: Δμ of O changes by ½ kT ln p",
        f"{0.5 * se.KB * t * np.log(p):.5f} eV",
        f"{change:.5f} eV",
        abs(change - 0.5 * se.KB * t * np.log(p)) < 1e-12,
    )
    back = se.pressure_at("O2", float(se.delta_mu("O2", t, p)), t)
    ok &= check(
        "... and the pressure is recovered from Δμ; Δμ is zero at 0 K",
        "1.000e-09 bar, 0",
        f"{back:.3e} bar, {float(se.delta_mu('O2', 0.0)):.1f}",
        abs(back / p - 1) < 1e-9 and float(se.delta_mu("O2", 0.0)) == 0.0,
    )
    return ok


def phase_checks() -> bool:
    from lumacryst.analysis import surface_energetics as se

    # against the clean slab, with the reference at zero: binding energies −1.9, −3.4,
    # −5.0 for 1, 2, 4 adsorbates, and a 3-adsorbate phase too weak to ever win
    phases = [("quarter", 1, -101.9), ("half", 2, -103.4), ("full", 4, -105.0), ("weak", 3, -103.0)]
    d = se.surface_phases(phases, -100.0, 0.0, 30.0)
    at = [round(float(t[0]), 6) for t in d.transitions]
    order = [d.phases[k].label for _lo, _hi, k in d.stable]
    ok = check(
        "phases by hand: clean → 1 at −1.9, → 2 at −1.5, → 4 at −0.8 eV; 3 never",
        "[-1.9, -1.5, -0.8], clean quarter half full",
        f"{at}, {' '.join(order)}",
        at == [-1.9, -1.5, -0.8] and order == ["clean", "quarter", "half", "full"],
    )
    mu = np.linspace(-4, 1, 5001)
    lines = d.gamma(mu)
    listed = np.array([next(k for lo, hi, k in d.stable if lo <= m < hi) for m in mu])
    above = lines[np.arange(len(mu)), listed] - lines.min(axis=1)  # a tie at a transition is 0
    ok &= check(
        "... the listed ranges are the lowest line at 5001 chemical potentials",
        "never above the lowest",
        f"largest excess {above.max():.1e} eV/Å²",
        above.max() < 1e-12,
    )
    rng = np.random.default_rng(3)
    agree = True
    for _ in range(200):
        count = rng.integers(1, 9, size=6)
        energy = -100.0 - count * rng.uniform(0.5, 2.5, size=6)
        dd = se.surface_phases(
            [
                (f"p{k}", int(c), float(e))
                for k, (c, e) in enumerate(zip(count, energy, strict=True))
            ],
            -100.0,
            0.0,
            20.0,
        )
        got = np.array([next(k for lo, hi, k in dd.stable if lo <= m < hi) for m in mu])
        lowest = dd.gamma(mu)
        agree &= bool(np.allclose(lowest[np.arange(len(mu)), got], lowest.min(axis=1)))
    ok &= check(
        "... and for 200 random sets of six phases",
        "always the lowest",
        "always" if agree else "not always",
        agree,
    )
    grid = se.phase_map(d, "O2", [300.0, 900.0], [1e-12, 1.0])
    expected = [
        [d.stable_at(float(se.delta_mu("O2", t, p))) for t in (300.0, 900.0)] for p in (1e-12, 1.0)
    ]
    ok &= check(
        "the (T, p) map is the same choice at each temperature and pressure",
        "equal",
        "equal" if np.array_equal(grid, expected) else "different",
        np.array_equal(grid, expected),
    )
    return ok


# ------------------------------------------------------------------ local order
def ordered(kind: str, repeat: int = 4):
    from ase import Atoms

    if kind == "B2":
        cell = Atoms(
            "FeAl", cell=[2.9] * 3, pbc=True, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]]
        )
    else:  # L1_2
        cell = Atoms(
            "AuCu3",
            cell=[3.75] * 3,
            pbc=True,
            scaled_positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
        )
    return cell * ((repeat,) * 3)


def random_alloy(seed: int, fraction: float = 0.3, repeat: int = 8):
    from ase.build import bulk

    atoms = bulk("Cu", cubic=True) * ((repeat,) * 3)
    rng = np.random.default_rng(seed)
    symbols = np.array(["Cu"] * len(atoms))
    symbols[rng.permutation(len(atoms))[: round(fraction * len(atoms))]] = "Ni"
    atoms.set_chemical_symbols(list(symbols))
    return atoms


def order_checks() -> bool:
    from lumacryst.analysis import local_order as lo

    r = lo.short_range_order(ordered("B2"), count=2)
    ok = check(
        "B2: every first neighbour unlike, every second neighbour like",
        "alpha(Fe–Al) = −1, +1; alpha(Fe–Fe) = +1, −1",
        f"{r.value('Fe', 'Al'):+.3f}, {r.value('Fe', 'Al', 2):+.3f}; "
        f"{r.value('Fe', 'Fe'):+.3f}, {r.value('Fe', 'Fe', 2):+.3f}",
        np.allclose(
            [
                r.value("Fe", "Al"),
                r.value("Fe", "Al", 2),
                r.value("Fe", "Fe"),
                r.value("Fe", "Fe", 2),
            ],
            [-1, 1, 1, -1],
        ),
    )
    r = lo.short_range_order(ordered("L12"), count=2)
    ok &= check(
        "L1_2 Cu3Au: Au has 12 Cu first neighbours and 6 Au second ones",
        "alpha(Au–Cu) = −1/3, alpha(Au–Au) = +1; second shell alpha(Au–Au) = −3",
        f"{r.value('Au', 'Cu'):+.4f}, {r.value('Au', 'Au'):+.4f}; {r.value('Au', 'Au', 2):+.4f}",
        np.allclose(
            [r.value("Au", "Cu"), r.value("Au", "Au"), r.value("Au", "Au", 2)], [-1 / 3, 1, -3]
        ),
    )
    ok &= check(
        "... shells found from the distances: 12 and 6 neighbours at a/√2 and a",
        "12 and 6; edges between 2.652, 3.750 and 4.593 Å",
        f"{r.neighbours[0, 0]:.0f} and {r.neighbours[1, 0]:.0f}; "
        f"{r.shells[0][1]:.3f}, {r.shells[1][1]:.3f} Å",
        np.allclose(r.neighbours, [[12, 12], [6, 6]])
        and 2.652 < r.shells[0][1] < 3.750 < r.shells[1][1] < 4.593,
    )
    alloy = random_alloy(0)
    r = lo.short_range_order(alloy, count=2)
    rule = np.abs((r.alpha * r.fractions[None, None, :]).sum(axis=2)).max()
    ok &= check(
        "sum rule: Σ_j c_j alpha_ij = 0 for every centre and shell; alpha is symmetric",
        "0",
        f"{rule:.1e}; asymmetry {np.abs(r.alpha - r.alpha.transpose(0, 2, 1)).max():.1e}",
        rule < 1e-12 and np.abs(r.alpha - r.alpha.transpose(0, 2, 1)).max() < 1e-12,
    )
    values = np.array(
        [lo.short_range_order(random_alloy(seed), count=1).alpha[0] for seed in range(40)]
    )
    measured, predicted = values.std(axis=0), r.noise[0]
    ok &= check(
        "40 random alloys: alpha averages zero, and scatters as much as is reported",
        "mean 0; spread within a factor 1.6 of the ± shown",
        f"largest mean {np.abs(values.mean(axis=0)).max():.4f}; spread/± "
        f"{(measured / predicted).min():.2f}…{(measured / predicted).max():.2f}",
        np.abs(values.mean(axis=0)).max() < 0.01
        and (measured / predicted).min() > 1 / 1.6
        and (measured / predicted).max() < 1.6,
    )
    halves = random_alloy(0)
    symbols = np.where(halves.get_scaled_positions()[:, 0] < 0.3, "Ni", "Cu")
    halves.set_chemical_symbols(list(symbols))
    r = lo.short_range_order(halves, count=1)
    ok &= check(
        "separated into two slabs: unlike pairs are rare, alpha(Cu–Ni) is large and positive",
        "> 0.7",
        f"{r.value('Cu', 'Ni'):+.3f}",
        r.value("Cu", "Ni") > 0.7,
    )
    return ok


def similarity_checks() -> bool:
    from ase import Atoms
    from ase.build import bulk
    from ase.geometry import find_mic

    from lumacryst.analysis import local_order as lo

    crystal = bulk("Cu", cubic=True) * (5, 5, 5)
    prints = lo.fingerprints(crystal)
    same = lo.similarity(crystal, [0]).values
    ok = check(
        "perfect crystal: every atom is like every other",
        "1 for all 500",
        f"lowest {same.min():.12f}",
        same.min() > 1 - 1e-12,
    )
    moved = crystal.copy()
    moved.rotate(33.0, (1, 2, 3), rotate_cell=True)
    moved.translate((1.3, -0.4, 2.2))
    shuffle = np.random.default_rng(1).permutation(len(crystal))
    turned = lo.fingerprints(moved[shuffle])
    ok &= check(
        "turned, moved and renumbered: the fingerprints are the same numbers",
        "unchanged",
        f"largest change {np.abs(turned - prints[shuffle]).max():.1e}",
        np.abs(turned - prints[shuffle]).max() < 1e-10,
    )
    hole = crystal.copy()
    where = hole.positions[0].copy()
    del hole[0]
    first = lo.FingerprintSettings(cutoff=3.2)  # the first shell only (2.55 Å)
    sim = lo.similarity(hole, [300], first)
    distance = find_mic(hole.positions - where, hole.cell)[1]
    near = distance < 2.7
    ok &= check(
        "a vacancy, looking at first neighbours: exactly its 12 neighbours differ",
        "12 below 0.98, all others 1",
        f"{int((sim.values < 0.98).sum())} below 0.98 (at {sim.values[near].max():.3f}); "
        f"others ≥ {sim.values[~near].min():.6f}",
        int(near.sum()) == 12
        and sim.values[near].max() < 0.98
        and sim.values[~near].min() > 1 - 1e-9,
    )
    # close-packed layers stacked ABCAB|ABCABC: the two layers at the fault are hcp-like
    a, sequence = 2.55, "ABCABABCABC"
    shift = {"A": (0.0, 0.0), "B": (1 / 3, 1 / 3), "C": (2 / 3, 2 / 3)}
    cell = np.array(
        [[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, len(sequence) * a * np.sqrt(2 / 3)]]
    )
    scaled = [(*shift[letter], k / len(sequence)) for k, letter in enumerate(sequence)]
    fault = Atoms(f"Cu{len(sequence)}", cell=cell, scaled_positions=scaled, pbc=True) * (4, 4, 1)
    layer = np.round(fault.get_scaled_positions()[:, 2] * len(sequence)).astype(int) % len(sequence)
    hcp_like = np.isin(
        layer,
        [k for k in range(len(sequence)) if sequence[k - 1] == sequence[(k + 1) % len(sequence)]],
    )
    sim = lo.similarity(fault, [int(np.nonzero(layer == 8)[0][0])], first)
    ok &= check(
        "a stacking fault: only the two layers stacked ABA differ from fcc",
        "2 layers below 0.999, the other 9 at 1",
        f"{len(set(layer[sim.values < 0.999]))} layers (at {sim.values[hcp_like].max():.3f}); "
        f"others ≥ {sim.values[~hcp_like].min():.6f}",
        int(hcp_like.sum()) == 32
        and sim.values[hcp_like].max() < 0.999
        and sim.values[~hcp_like].min() > 1 - 1e-9,
    )
    return ok


def angular_checks() -> bool:
    from ase import Atoms
    from ase.build import bulk, graphene

    from lumacryst.analysis import local_order as lo

    q = lo.tetrahedral_order(bulk("Si", cubic=True) * (2, 2, 2))
    ok = check(
        "diamond silicon: tetrahedral order of every atom",
        "1",
        f"{q.min():.12f}…{q.max():.12f}",
        np.allclose(q, 1.0, atol=1e-12),
    )
    rng = np.random.default_rng(5)
    gas = Atoms("H4000", positions=rng.random((4000, 3)) * 40, cell=[40] * 3, pbc=True)
    q = lo.tetrahedral_order(gas, reach=8.0)
    ok &= check(
        "4000 random points: the mean tetrahedral order",
        "0 (within 0.02)",
        f"{np.nanmean(q):+.4f}",
        abs(np.nanmean(q)) < 0.02,
    )

    def net(vectors, basis=((0.0, 0.0),), turn=0.0):
        cell = np.zeros((3, 3))
        cell[:2, :2] = vectors
        cell[2, 2] = 15.0
        atoms = Atoms(
            f"C{len(basis)}", cell=cell, pbc=True, scaled_positions=[(u, v, 0.5) for u, v in basis]
        ) * (4, 4, 1)
        atoms.rotate(turn, "z", rotate_cell=True)
        return atoms

    square = net([[2.5, 0], [0, 2.5]], turn=17.0)
    triangular = net([[2.5, 0], [1.25, 2.5 * np.sqrt(3) / 2]], turn=17.0)
    values = [
        lo.planar_order(square, 4).min(),
        lo.planar_order(square, 6).max(),
        lo.planar_order(triangular, 6).min(),
        lo.planar_order(triangular, 4).max(),
    ]
    ok &= check(
        "square and triangular nets turned by 17°: |ψ4| and |ψ6|",
        "square 1 and 0; triangular 1 and 0",
        f"square {values[0]:.6f} and {values[1]:.1e}; triangular {values[2]:.6f} and "
        f"{values[3]:.1e}",
        np.allclose(values, [1, 0, 1, 0], atol=1e-9),
    )
    honeycomb = graphene(vacuum=8.0) * (4, 4, 1)
    tilted = honeycomb.copy()
    tilted.rotate(40.0, (1, 1, 0), rotate_cell=True)
    normal = np.cross(tilted.cell[0], tilted.cell[1])
    values = [
        lo.planar_order(honeycomb, 3).min(),
        lo.planar_order(honeycomb, 4).max(),
        lo.planar_order(tilted, 3, normal=normal).min(),
    ]
    ok &= check(
        "honeycomb: |ψ3| = 1 and |ψ4| = 0, also for a layer tilted out of the xy plane",
        "1, 0, 1",
        f"{values[0]:.6f}, {values[1]:.1e}, {values[2]:.6f}",
        np.allclose(values, [1, 0, 1], atol=1e-9),
    )
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = surface_energy_checks()
    ok &= adsorption_checks()
    ok &= gas_checks()
    ok &= phase_checks()
    ok &= order_checks()
    ok &= similarity_checks()
    ok &= angular_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<44}  {ours:<48}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
