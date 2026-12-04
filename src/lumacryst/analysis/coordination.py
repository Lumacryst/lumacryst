"""Coordination numbers from the bonds that are drawn (H07).

The numbers come from the structure's own bond list (E04), so what the table says
matches what the viewport shows: change the bond rules and the coordination
numbers change with them. Each bond counts at both of its ends, periodic images
included; hydrogen bonds are left out unless asked for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Bonds, DataCollection, Structure


@dataclass(frozen=True)
class ElementRow:
    element: str
    n_atoms: int
    mean: float
    low: int
    high: int
    neighbours: dict[str, float]  # average number of neighbours of each element

    @property
    def environment(self) -> str:
        """The average environment, e.g. "O 6.0" or "O 4.0, Ti 2.0"."""
        parts = [f"{el} {v:.3g}" for el, v in sorted(self.neighbours.items(),
                                                     key=lambda kv: -kv[1]) if v]  # fmt: skip
        return ", ".join(parts)

    @property
    def range_text(self) -> str:
        return str(self.low) if self.low == self.high else f"{self.low}–{self.high}"


@dataclass(frozen=True)
class Coordination:
    numbers: np.ndarray  # coordination number of every atom
    partial: dict[str, np.ndarray]  # neighbours of each element, per atom
    elements: tuple[ElementRow, ...]
    hydrogen_bonds: bool

    @property
    def mean(self) -> float:
        return float(self.numbers.mean()) if len(self.numbers) else 0.0

    def distribution(self) -> list[tuple[int, int, str]]:
        """(coordination number, atoms, which elements), commonest first."""
        out = []
        for cn in sorted(set(self.numbers.tolist())):
            mask = self.numbers == cn
            elements = sorted(set(np.asarray(self._symbols)[mask].tolist()))
            out.append((int(cn), int(mask.sum()), ", ".join(elements)))
        return out

    def atoms_with(self, cn: int) -> np.ndarray:
        return np.flatnonzero(self.numbers == cn)

    def of_element(self, element: str) -> np.ndarray:
        return np.flatnonzero(np.asarray(self._symbols) == element)

    _symbols: tuple[str, ...] = ()


def coordination(data: DataCollection | Structure, bonds: Bonds | None = None,
                 hydrogen_bonds: bool = False) -> Coordination:  # fmt: skip
    """Coordination numbers of every atom. ``data`` may be a data collection (its
    bonds are used) or a structure with ``bonds`` given."""
    if isinstance(data, DataCollection):
        structure, bonds = data.structure, data.bonds if bonds is None else bonds
    else:
        structure = data
    if structure is None or len(structure) == 0:
        raise ValueError("there are no atoms")
    if bonds is None:
        from lumacryst.analysis.bonding import detect_bonds

        bonds = detect_bonds(structure)
    symbols = np.array(structure.symbols)
    n = len(structure)
    pairs = bonds.pairs
    if len(pairs):
        keep = np.ones(len(pairs), bool) if hydrogen_bonds else bonds.kind == 0
        pairs = pairs[keep]
    ends = np.concatenate([pairs[:, 0], pairs[:, 1]]) if len(pairs) else np.zeros(0, int)
    others = np.concatenate([pairs[:, 1], pairs[:, 0]]) if len(pairs) else np.zeros(0, int)
    cn = np.bincount(ends, minlength=n)
    partial = {}
    for el in sorted(set(symbols.tolist())):
        m = symbols[others] == el if len(others) else np.zeros(0, bool)
        partial[el] = np.bincount(ends[m], minlength=n) if len(others) else np.zeros(n, int)

    rows = []
    for el in sorted(set(symbols.tolist())):
        mask = symbols == el
        vals = cn[mask]
        rows.append(ElementRow(
            el, int(mask.sum()), float(vals.mean()), int(vals.min()), int(vals.max()),
            {other: float(counts[mask].mean()) for other, counts in partial.items()},
        ))  # fmt: skip
    return Coordination(cn, partial, tuple(rows), hydrogen_bonds, tuple(symbols.tolist()))


def table(result: Coordination) -> str:
    """The element summary as CSV."""
    lines = ["element,atoms,mean,min,max,neighbours"]
    for r in result.elements:
        lines.append(f"{r.element},{r.n_atoms},{r.mean:.4g},{r.low},{r.high},{r.environment}")
    return "\n".join(lines)
