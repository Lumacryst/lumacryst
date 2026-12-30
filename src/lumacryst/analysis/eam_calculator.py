"""EAM potential files as a calculator (I08): setfl (``.eam.alloy``, ``.alloy``),
Finnis–Sinclair (``.eam.fs``, ``.fs``) and funcfl (``.eam``), the files LAMMPS reads.

ASE's :class:`~ase.calculators.eam.EAM` reads the file and makes its splines. Its sums run
atom by atom in Python, a millisecond an atom; here they run over all pairs at once, thirty
times faster for a few hundred atoms, with the same numbers (a test compares them).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

SUFFIXES = (".eam", ".alloy", ".fs")


def is_eam(path) -> bool:
    return Path(path).suffix.lower() in SUFFIXES


class EamCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]  # noqa: RUF012

    def __init__(self, path):
        super().__init__()
        from ase.calculators.eam import EAM

        from lumacryst.analysis.calculators import CalculatorError

        self.path = Path(path)
        form = {".eam": "eam", ".alloy": "alloy", ".fs": "fs"}[self.path.suffix.lower()]
        try:
            self.table = EAM(potential=str(self.path), form=form)
        except Exception as error:
            raise CalculatorError(
                f"{self.path.name} could not be read as an EAM potential ({error})"
            ) from error
        self.elements = frozenset(self.table.elements)
        self.cutoff = float(self.table.cutoff)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        from lumacryst.core.neighbors import pairs_within

        super().calculate(atoms, properties, system_changes)
        atoms, table = self.atoms, self.table
        n = len(atoms)
        order = {symbol: k for k, symbol in enumerate(table.elements)}
        try:
            kind = np.array([order[s] for s in atoms.get_chemical_symbols()], dtype=int)
        except KeyError as error:
            from lumacryst.analysis.calculators import CalculatorError

            raise CalculatorError(f"{self.path.name} has no {error.args[0]}") from None
        i, j, d, vector = pairs_within(atoms, self.cutoff)
        fs = table.form == "fs"
        present = np.unique(kind)
        pairs = [(a, b, np.flatnonzero((kind[i] == a) & (kind[j] == b)))
                 for a in present for b in present]  # fmt: skip

        def felt(table_, a, b, r):  # the density that an atom b gives an atom a
            return (table_[b, a] if fs else table_[b])(r)

        phi = np.zeros(len(d))
        rho = np.zeros(len(d))
        for a, b, at in pairs:
            phi[at] = table.phi[a, b](d[at])
            rho[at] = felt(table.electron_density, a, b, d[at])
        density = np.bincount(i, rho, minlength=n)
        energies = 0.5 * np.bincount(i, phi, minlength=n)
        slope = np.zeros(n)
        for a in present:
            own = kind == a
            energies[own] += table.embedded_energy[a](density[own])
            slope[own] = table.d_embedded_energy[a](density[own])
        pull = np.zeros(len(d))
        for a, b, at in pairs:
            r = d[at]
            pull[at] = (
                table.d_phi[a, b](r)
                + slope[i[at]] * felt(table.d_electron_density, a, b, r)
                + slope[j[at]] * felt(table.d_electron_density, b, a, r)
            )
        force = (pull / d)[:, None] * vector
        self.results = {
            "energy": float(energies.sum()), "free_energy": float(energies.sum()),
            "energies": energies,
            "forces": np.stack([np.bincount(i, force[:, k], minlength=n) for k in range(3)], 1),
        }  # fmt: skip
        if atoms.cell.rank == 3:
            s = 0.5 * force.T @ vector / atoms.get_volume()
            self.results["stress"] = s[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
