"""Validation of exchange constants (L04) and the adlayer search (D12).

Each against something known without the code under test:

* exchange: the numbers of parallel and antiparallel neighbours of the textbook
  orders (fcc ferromagnet 12 and 6; type I: 4 parallel and 8 antiparallel first
  neighbours; type II: 6 and 6, all second neighbours antiparallel; bcc: 8, 6, 12);
  a Heisenberg model with constants chosen here, whose energies are summed pair by
  pair over an explicit block of the crystal (no neighbour list, no shells), is
  fitted back, with arrangements in cells of different size; the closed-form
  differences E(FM) − E(type I) = −8 J1 and E(FM) − E(type II) = −6 J1 − 6 J2 per
  atom; arrangements that cannot tell two constants apart are refused; noise on the
  energies shows up in the leave-one-out spread;
* adlayer search: every arrangement of a few adsorbates on a small surface is
  computed one by one, and the search must find the same lowest energy in every run
  from different seeds while computing far fewer; no two adsorbates closer than
  asked; the step it hands over rebuilds exactly the structure whose energy was
  reported.

Run:  python validation/exchange_adlayer.py
"""

from __future__ import annotations

import itertools
import sys

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def brute_energy(atoms, moments, constants_at: dict[float, float], reach: int = 3) -> float:
    """Heisenberg energy of the cell, −Σ J e·e over pairs counted once, by looping over
    an explicit block of periodic images: independent of the code under test."""
    index = np.flatnonzero(np.abs(moments) > 0.3)
    sign = np.sign(moments[index])
    home = atoms.positions[index]
    cell = atoms.cell.array
    total = 0.0
    for shift in itertools.product(range(-reach, reach + 1), repeat=3):
        other = home + np.array(shift) @ cell
        d = np.linalg.norm(home[:, None, :] - other[None, :, :], axis=2)
        for distance, j in constants_at.items():
            total -= 0.5 * j * float((sign[:, None] * sign[None, :])[np.abs(d - distance) < 0.02]
                                     .sum())  # fmt: skip
    return total


def configurations(structure, element, magnitude=2.0):
    """The ferromagnet and every compensated order LumaCryst enumerates."""
    from lumacryst.analysis import exchange as ex
    from lumacryst.analysis import magnetic_order as mo

    atoms = structure.to_ase()
    atoms.set_initial_magnetic_moments(
        [magnitude if s == element else 0.0 for s in atoms.get_chemical_symbols()])  # fmt: skip
    out = [ex.Configuration(atoms, atoms.get_initial_magnetic_moments(), 0.0, "ferromagnet")]
    for order in mo.enumerate_orders(structure):
        cell = order.apply(structure, {element: magnitude})
        out.append(ex.Configuration(cell.to_ase(), mo.moments(cell), 0.0, order.name))
    return out


def exchange_checks() -> bool:
    from ase.build import bulk

    from lumacryst.analysis import exchange as ex
    from lumacryst.core.data import Structure

    ok = True
    a = 4.17
    nio = Structure.from_ase(bulk("NiO", "rocksalt", a=a))
    configs = configurations(nio, "Ni")
    distances = ex.shell_distances(configs[0], 2)
    table = {c.label: ex.correlations(c, distances)[0] for c in configs}
    # Σ pairs e·e per atom = (parallel − antiparallel)/2
    expected = {"ferromagnet": (6.0, 3.0), "Type I (fcc)": (-2.0, 3.0),
                "Type II (fcc)": (0.0, -3.0)}  # fmt: skip
    ok &= check("fcc Ni sublattice of NiO: (parallel − antiparallel)/2 in shells 1 and 2",
                "FM 6, 3; type I −2, 3; type II 0, −3",
                "; ".join(f"{k.split(' (')[0]} {v[0]:g}, {v[1]:g}" for k, v in table.items()),
                all(np.allclose(table[k], v) for k, v in expected.items()))  # fmt: skip
    ok &= check("... shell distances", f"{a / np.sqrt(2):.4f}, {a:.4f} Å",
                f"{distances[0]:.4f}, {distances[1]:.4f} Å",
                np.allclose(distances, [a / np.sqrt(2), a]))  # fmt: skip
    j1, j2 = -0.0017, -0.0191  # eV: NiO-like, second neighbours dominate
    for c in configs:
        c.energy = brute_energy(c.atoms, np.asarray(c.moments), {distances[0]: j1,
                                                                 distances[1]: j2}) \
                   - 5.0 * len(c.magnetic())  # fmt: skip
    per_atom = {c.label: c.energy / len(c.magnetic()) for c in configs}
    d1 = per_atom["ferromagnet"] - per_atom["Type I (fcc)"]
    d2 = per_atom["ferromagnet"] - per_atom["Type II (fcc)"]
    ok &= check("energies summed pair by pair: E(FM) − E(I) and E(FM) − E(II) per atom",
                f"−8 J1 = {-8 * j1 * 1000:.2f}; −6 J1 − 6 J2 = {(-6 * j1 - 6 * j2) * 1000:.2f} meV",
                f"{d1 * 1000:.2f}; {d2 * 1000:.2f} meV",
                abs(d1 + 8 * j1) < 1e-9 and abs(d2 + 6 * j1 + 6 * j2) < 1e-9)  # fmt: skip
    result = ex.fit(configs, 2, spin=1.0)
    ok &= check("fitted back from three arrangements in cells of 2, 4 and 4 atoms",
                f"J1 {j1 * 1000:.3f}, J2 {j2 * 1000:.3f} meV, E0 −5 eV",
                f"J1 {result.constants[0] * 1000:.3f}, J2 {result.constants[1] * 1000:.3f} meV, "
                f"E0 {result.e0:.6f} eV",
                np.allclose(result.constants, [j1, j2], atol=1e-9)
                and abs(result.e0 + 5.0) < 1e-9 and result.rms < 1e-9)  # fmt: skip
    t_mf = (12 * j1 + 6 * j2) / (3 * ex.K_B)
    ok &= check("... mean-field temperature Σ z J / 3 k_B (negative: not a ferromagnet)",
                f"{t_mf:.1f} K", f"{result.mean_field_temperature():.1f} K",
                abs(result.mean_field_temperature() - t_mf) < 1e-6)  # fmt: skip
    # bcc with three shells, more arrangements than unknowns, and noise
    iron = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True))
    configs = configurations(iron, "Fe", 2.2)
    extra = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 1, 1))
    configs += configurations(extra, "Fe", 2.2)[1:]
    extra = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 1))
    configs += configurations(extra, "Fe", 2.2)[1:]
    distances = ex.shell_distances(configs[0], 3)
    counts = 2 * ex.correlations(configs[0], distances)[1]
    ok &= check("bcc: neighbours in the first three shells", "8, 6, 12",
                ", ".join(f"{c:g}" for c in counts), np.allclose(counts, [8, 6, 12]))  # fmt: skip
    true = {distances[0]: 0.0210, distances[1]: 0.0085, distances[2]: -0.0032}
    for c in configs:
        c.energy = brute_energy(c.atoms, np.asarray(c.moments), true)
    distinct = len({tuple(np.round(ex.correlations(c, distances)[0], 6)) for c in configs})
    result = ex.fit(configs, 3)
    ok &= check(f"bcc Fe-like model, {len(configs)} arrangements ({distinct} different) in "
                "cells of 2 to 8 atoms: three constants",
                ", ".join(f"{1000 * v:.2f}" for v in true.values()) + " meV",
                ", ".join(f"{1000 * v:.2f}" for v in result.constants) + " meV",
                np.allclose(result.constants, list(true.values()), atol=1e-8)
                and result.spread is not None and result.spread.max() < 1e-8)  # fmt: skip
    rng = np.random.default_rng(4)
    for c in configs:
        c.energy += rng.normal(0, 0.002) * len(c.magnetic())
    noisy = ex.fit(configs, 3)
    error = np.abs(noisy.constants - np.array(list(true.values())))
    ok &= check("... 2 meV per atom of noise on the energies",
                "constants off by about a meV; the leave-one-out spread is not zero",
                f"off by {1000 * error.max():.2f} meV, spread {1000 * noisy.spread.max():.2f} meV, "
                f"misfit {1000 * noisy.rms:.2f} meV",
                1e-5 < error.max() < 5e-3 and noisy.spread.max() > 1e-5
                and noisy.rms > 1e-4)  # fmt: skip
    refused = []
    try:  # FM and type I alone cannot give two constants
        ex.fit(configurations(nio, "Ni")[:2], 2)
        refused.append(False)
    except ex.ExchangeError:
        refused.append(True)
    same = configurations(nio, "Ni")
    try:  # the same arrangement three times
        ex.fit([same[0], same[0], same[0]], 2)
        refused.append(False)
    except ex.ExchangeError:
        refused.append(True)
    strained = bulk("NiO", "rocksalt", a=4.6)
    strained.set_initial_magnetic_moments([2.0, 0.0])
    try:  # another lattice constant: not the same shells
        ex.fit([same[0], same[1],
                ex.Configuration(strained, strained.get_initial_magnetic_moments(), 0.0, "x")],
               1)  # fmt: skip
        refused.append(False)
    except ex.ExchangeError:
        refused.append(True)
    ok &= check("too few arrangements, three alike, a different lattice constant",
                "all refused", f"{sum(refused)} of 3 refused", all(refused))  # fmt: skip
    return ok


def adlayer_checks() -> bool:
    from ase.build import fcc100
    from ase.calculators.emt import EMT

    from lumacryst.analysis import adlayer_search as search
    from lumacryst.analysis.genetic import GeneticSettings
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import AddAdlayer

    ok = True
    slab = fcc100("Cu", (3, 3, 3), vacuum=8.0)
    structure = Structure.from_ase(slab)
    sites = search.candidate_sites(structure, ("4fold", "bridge"))
    kinds = sorted({s.kind for s in sites})
    ok &= check("Cu(100) 3 × 3: hollow and bridge sites", "9 four-fold and 18 bridge",
                f"{sum(s.kind == '4fold' for s in sites)} four-fold, "
                f"{sum(s.kind == 'bridge' for s in sites)} bridge",
                len(sites) == 27 and kinds == ["4fold", "bridge"])  # fmt: skip
    minimum, count = 1.5, 3
    heights = search._heights(sites, None)
    distance = search._distances(sites, slab)
    calc = EMT()
    energies = {}
    for chosen in itertools.combinations(range(len(sites)), count):
        index = np.array(chosen)
        block = distance[np.ix_(index, index)]
        if (block[np.triu_indices(count, 1)] < minimum).any():
            continue
        energies[chosen] = search.adlayer_energy(slab, sites, chosen, "O", calc, heights)
    lowest = min(energies.values())
    found, evaluated, apart = [], [], []
    for seed in range(8):
        result = search.search(slab, sites, "O", count,
                               GeneticSettings(population=14, generations=25, seed=seed),
                               minimum=minimum)  # fmt: skip
        found.append(result.energy)
        evaluated.append(result.evaluated)
        index = np.array(result.best)
        apart.append(distance[np.ix_(index, index)][np.triu_indices(count, 1)].min())
    hits = int(np.sum(np.abs(np.array(found) - lowest) < 1e-6))
    ok &= check(f"3 O on those sites, at least {minimum} Å apart: every arrangement "
                f"computed ({len(energies)})",
                f"lowest {lowest:.4f} eV; found in 8 of 8 runs from different seeds",
                f"found in {hits} of 8 runs; {int(np.mean(evaluated))} arrangements computed "
                "per run on average",
                hits == 8 and np.mean(evaluated) < 0.5 * len(energies))  # fmt: skip
    ok &= check("... no two adsorbates closer than asked", f"at least {minimum} Å",
                f"closest {min(apart):.3f} Å", min(apart) >= minimum)  # fmt: skip
    spread = max(energies.values()) - lowest
    ok &= check("... the search has something to find", "arrangements differ by more than 0.1 eV",
                f"{spread:.3f} eV between the best and the worst", spread > 0.1)  # fmt: skip
    placed = result.placements()
    step = AddAdlayer(tuple(p[0] for p in placed), tuple(tuple(p[1]) for p in placed),
                      tuple(tuple(p[2]) for p in placed), tuple(p[3] for p in placed))  # fmt: skip
    built = step.apply(DataCollection(structure=structure)).structure.to_ase()
    built.calc = EMT()
    ok &= check("the step handed over rebuilds the arrangement whose energy was reported",
                f"{result.energy:.6f} eV, {len(slab) + count} atoms",
                f"{built.get_potential_energy():.6f} eV, {len(built)} atoms",
                abs(built.get_potential_energy() - result.energy) < 1e-8
                and len(built) == len(slab) + count)  # fmt: skip
    relaxed = search.search(slab, sites, "O", 2,
                            GeneticSettings(population=6, generations=3, relax=True,
                                            relax_steps=20, fmax=0.01), minimum=2.0)  # fmt: skip
    rigid = search.search(slab, sites, "O", 2, GeneticSettings(population=6, generations=3),
                          minimum=2.0)  # fmt: skip
    ok &= check("relaxing the adsorbates over the frozen slab (to 0.01 eV/Å) lowers the energy",
                "below the unrelaxed best", f"{relaxed.energy:.5f} against {rigid.energy:.5f} eV",
                relaxed.energy < rigid.energy - 1e-5)  # fmt: skip
    refused = []
    for arguments in ((27,), (0,), (20,)):
        try:
            search.search(slab, sites, "O", arguments[0], GeneticSettings(population=6,
                                                                          generations=2),
                          minimum=3.0)  # fmt: skip
            refused.append(False)
        except search.GeneticError:
            refused.append(True)
    ok &= check("as many adsorbates as sites, none, or too many to keep 3 Å apart",
                "all refused", f"{sum(refused)} of 3 refused", all(refused))  # fmt: skip
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = exchange_checks()
    ok &= adlayer_checks()
    width = max(len(r[0]) for r in rows) + 2
    for name, reference, ours, good in rows:
        print(f"{name:<{width}} {reference:<45} {ours:<45} {'ok' if good else 'FAILED'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
