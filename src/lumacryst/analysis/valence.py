"""Bond-valence sums and oxidation states (H04).

Two independent routes, both wrapped rather than reimplemented:

* **Bond-valence sums** over the bonds the structure already has:
  ``V_i = Σ_j exp((R_0 − d_ij) / b)`` with ``b = 0.37 Å`` (Brown & Altermatt,
  *Acta Cryst.* B41, 244 (1985)), and ``R_0`` from the bond-valence radii of
  O'Keeffe & Brese, *J. Am. Chem. Soc.* 113, 3226 (1991), whose table pymatgen
  ships. The sum of a cation's bond valences should come close to its oxidation
  state, so the difference is a check on a structure or on a guessed valence.
* **Oxidation states** from pymatgen's ``BVAnalyzer``, which searches the whole
  structure for the charge-balanced assignment that best fits those sums.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Bonds, DataCollection, Structure

#: Brown & Altermatt's softness parameter (Å).
B = 0.37


class ValenceError(ValueError):
    """Raised when no charge-balanced assignment can be found."""


@dataclass(frozen=True)
class SiteValence:
    """One atom's bond-valence sum."""

    atom: int
    element: str
    oxidation: int | None  # the state used for the parameters
    bvs: float  # bond-valence sum
    n_bonds: int
    mean_length: float

    @property
    def deviation(self) -> float | None:
        """How far the sum is from the oxidation state it was computed for."""
        if self.oxidation is None:
            return None
        return float(self.bvs - abs(self.oxidation))


@dataclass(frozen=True)
class Valences:
    sites: tuple[SiteValence, ...]
    oxidation_states: tuple[int, ...] | None  # from BVAnalyzer, when it succeeded
    note: str = ""

    @property
    def charge(self) -> int | None:
        if self.oxidation_states is None:
            return None
        return int(sum(self.oxidation_states))

    def of_element(self, element: str) -> list[SiteValence]:
        return [s for s in self.sites if s.element == element]


def oxidation_states(structure: Structure, symmetry_tolerance: float = 0.1) -> tuple[int, ...]:
    """Charge-balanced oxidation states from pymatgen's ``BVAnalyzer`` (H04)."""
    from pymatgen.analysis.bond_valence import BVAnalyzer

    try:
        states = BVAnalyzer(symm_tol=symmetry_tolerance).get_valences(structure.to_pymatgen())
    except Exception as e:  # pymatgen raises several kinds for "no solution"
        raise ValenceError(
            "No charge-balanced set of oxidation states fits this structure. "
            "It may be a metal, a partially occupied structure or an unusual compound."
        ) from e
    return tuple(int(v) for v in states)


def bond_valence_parameters(element: str, oxidation: int, other: str,
                            other_oxidation: int) -> tuple[float, float] | None:  # fmt: skip
    """``(R0, b)`` for one cation--anion pair, or None when the elements are not
    tabulated. ``R0`` follows O'Keeffe & Brese, *J. Am. Chem. Soc.* 113, 3226 (1991):

    ``R_ij = r_i + r_j − r_i r_j (√c_i − √c_j)² / (c_i r_i + c_j r_j)``

    with their bond-valence radii ``r`` and parameters ``c``, as tabulated in pymatgen.
    """
    values = _radii()
    a, b_ = values.get(element), values.get(other)
    if a is None or b_ is None:
        return None
    (c_i, r_i), (c_j, r_j) = a, b_
    denominator = c_i * r_i + c_j * r_j
    if denominator <= 0:
        return None
    r0 = r_i + r_j - r_i * r_j * (np.sqrt(c_i) - np.sqrt(c_j)) ** 2 / denominator
    return float(r0), B


def _radii() -> dict[str, tuple[float, float]]:
    """``{element: (c, r)}`` from pymatgen's bond-valence parameters."""
    global _PARAMS
    if _PARAMS is None:
        from pymatgen.analysis.bond_valence import BV_PARAMS

        _PARAMS = {str(element): (float(v["c"]), float(v["r"]))
                   for element, v in BV_PARAMS.items()}  # fmt: skip
    return _PARAMS


_PARAMS: dict[str, tuple[float, float]] | None = None


def bond_valence(data: DataCollection | Structure, bonds: Bonds | None = None,
                 states: tuple[int, ...] | None = None) -> Valences:  # fmt: skip
    """Bond-valence sums for every atom (H04). ``states`` are the oxidation states to
    use; without them they come from ``BVAnalyzer``, and the sums are reported without
    a deviation if that cannot find a solution."""
    from lumacryst.visual.decorations import neighbour_vectors

    structure = data.structure if isinstance(data, DataCollection) else data
    if bonds is None and isinstance(data, DataCollection):
        bonds = data.bonds
    if structure is None or len(structure) == 0:
        return Valences((), None, "Open or build a structure first.")
    note = ""
    if states is None:
        try:
            states = oxidation_states(structure)
        except ValenceError as e:
            states, note = None, str(e)
    if bonds is None or len(bonds) == 0:
        return Valences((), states, note or "This structure has no bonds to sum over.")

    symbols = structure.symbols
    vectors = neighbour_vectors(structure, bonds)
    partners = _partners(bonds, len(symbols))
    sites = []
    missing = set()
    for k, element in enumerate(symbols):
        lengths = np.linalg.norm(vectors[k], axis=1) if len(vectors[k]) else np.zeros(0)
        total = 0.0
        ox = int(states[k]) if states is not None else None
        for neighbour, d in zip(partners[k], lengths, strict=True):
            other = symbols[neighbour]
            other_ox = int(states[neighbour]) if states is not None else None
            if ox is None or other_ox is None or (ox > 0) == (other_ox > 0):
                continue  # bond valence is defined between a cation and an anion
            found = bond_valence_parameters(element, ox, other, other_ox)
            if found is None:
                missing.add(f"{element}{ox:+d}–{other}{other_ox:+d}")
                continue
            r0, b = found
            total += float(np.exp((r0 - d) / b))
        sites.append(SiteValence(k, element, ox, total, len(lengths),
                                 float(lengths.mean()) if len(lengths) else 0.0))  # fmt: skip
    if missing:
        note = (note + " " if note else "") + (
            "No tabulated parameters for " + ", ".join(sorted(missing)) + "."
        )
    return Valences(tuple(sites), states, note.strip())


def _partners(bonds: Bonds, n: int) -> list[list[int]]:
    """Neighbour indices in the same order as ``neighbour_vectors``."""
    out: list[list[int]] = [[] for _ in range(n)]
    for a, b in bonds.pairs:
        out[int(a)].append(int(b))
        out[int(b)].append(int(a))
    return out


@dataclass(frozen=True)
class ElementValence:
    element: str
    oxidation: int | None
    n_atoms: int
    bvs: float
    deviation: float | None


def grouped(result: Valences) -> list[ElementValence]:
    """One row per element and oxidation state."""
    out = []
    keys = sorted({(s.element, s.oxidation) for s in result.sites},
                  key=lambda k: (k[0], k[1] if k[1] is not None else 0))  # fmt: skip
    for element, ox in keys:
        group = [s for s in result.sites if s.element == element and s.oxidation == ox]
        mean = float(np.mean([s.bvs for s in group]))
        dev = None if ox is None else mean - abs(ox)
        out.append(ElementValence(element, ox, len(group), mean, dev))
    return out


def table(result: Valences) -> str:
    if not result.sites:
        return result.note or "No bond-valence sums."
    head = f"{'Element':<9}{'Ox.':>5}{'Atoms':>7}{'BVS':>9}{'Deviation':>11}"
    lines = [head, "-" * len(head)]
    for row in grouped(result):
        ox = "—" if row.oxidation is None else f"{row.oxidation:+d}"
        dev = "—" if row.deviation is None else f"{row.deviation:+.3f}"
        lines.append(f"{row.element:<9}{ox:>5}{row.n_atoms:>7}{row.bvs:>9.3f}{dev:>11}")
    if result.charge is not None:
        lines.append(f"\nTotal charge: {result.charge:+d}")
    if result.note:
        lines.append(result.note)
    return "\n".join(lines)
