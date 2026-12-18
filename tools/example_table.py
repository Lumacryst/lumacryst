"""Write ``src/lumacryst/help/data/fcc_alloys_emt.csv``, the table Learn from Data opens
as its example (R45), also offered for download in the user guide.

    python tools/example_table.py

Each row is a random fcc solid solution of two to five of Al, Ni, Cu, Pd, Ag, Pt and
Au, with its mixing energy and lattice constant computed here with ASE's EMT
potential: a 4 × 4 × 4 conventional cell (256 atoms) with the elements placed at
random, the lattice constant found by fitting the energy at seven volumes, and the
mixing energy measured from the pure metals relaxed the same way. EMT is a cheap
model, so the numbers describe EMT alloys, not real ones; they are here so the
window has something real to learn from, made by a stated procedure and repeatable
with the seed. Takes a few minutes.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.eos import EquationOfState

OUT = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "lumacryst"
    / "help"
    / "data"
    / "fcc_alloys_emt.csv"
)
ELEMENTS = ("Al", "Ni", "Cu", "Pd", "Ag", "Pt", "Au")
ROWS = 300
SIZE = 4  # conventional cells per edge: 4 * 4**3 = 256 atoms


def relaxed(atoms, a0: float) -> tuple[float, float]:
    """Energy per atom and lattice constant at the minimum of seven volumes."""
    atoms.calc = EMT()
    cell = atoms.get_cell()
    scales = np.linspace(0.97, 1.03, 7)
    volumes, energies = [], []
    for s in scales:
        atoms.set_cell(cell * s, scale_atoms=True)
        volumes.append(atoms.get_volume())
        energies.append(atoms.get_potential_energy())
    atoms.set_cell(cell, scale_atoms=True)
    v0, e0, _ = EquationOfState(volumes, energies).fit()
    return e0 / len(atoms), a0 * (v0 / volumes[3]) ** (1 / 3)


def main() -> None:
    rng = np.random.default_rng(2026)
    a_start = {e: bulk(e).cell.cellpar()[0] * np.sqrt(2) for e in ELEMENTS}
    pure = {e: relaxed(bulk(e, cubic=True).repeat(SIZE), a_start[e])[0] for e in ELEMENTS}
    n = 4 * SIZE**3
    rows = []
    for _ in range(ROWS):
        k = int(rng.integers(2, 6))
        chosen = sorted(rng.choice(ELEMENTS, k, replace=False), key=ELEMENTS.index)
        weights = rng.dirichlet(np.ones(k))
        counts = np.maximum(1, np.round(weights * n)).astype(int)
        counts[np.argmax(counts)] += n - counts.sum()
        symbols = np.repeat(chosen, counts)
        rng.shuffle(symbols)
        a0 = float(np.dot(counts, [a_start[e] for e in chosen]) / n)  # Vegard's guess
        atoms = bulk("Cu", "fcc", a=a0, cubic=True).repeat(SIZE)
        atoms.set_chemical_symbols(list(symbols))
        energy, a = relaxed(atoms, a0)
        mixing = energy - float(np.dot(counts, [pure[e] for e in chosen]) / n)
        alloy = "".join(f"{e}{c / n:.4f}" for e, c in zip(chosen, counts, strict=True))
        rows.append((alloy, round(1000 * mixing, 2), round(a, 4)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["alloy", "mixing energy (meV/atom)", "lattice constant (Å)"])
        writer.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} alloys)")


if __name__ == "__main__":
    main()
