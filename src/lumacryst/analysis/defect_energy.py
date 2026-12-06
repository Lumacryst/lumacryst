"""Defect formation energies and charge-transition levels (J10).

The formation energy of a defect in charge state *q*, as a function of the Fermi
level, is

    E_f(q, E_F) = E_def(q) - E_bulk + sum_i n_i mu_i + q (E_VBM + E_F + dV) + E_corr

written out term by term because every one of them is somewhere a published number
goes wrong:

- ``n_i`` counts atoms **removed** from the bulk cell (so a vacancy has n = +1 for
  the element it took out) and ``mu_i`` is the chemical potential of the reservoir
  it went to. The sign convention is the one place a formation energy flips, so the
  report prints the species balance it used rather than only the answer.
- ``E_F`` runs from 0 at the valence-band maximum to the band gap, so the plot's
  x-axis means nothing without the gap and the VBM of the *bulk* calculation.
- ``dV`` is the potential alignment between the defect cell and the bulk one, which
  LumaCryst already measures (F13). It is zero only for a neutral defect in a cell
  that happens to line up.
- ``E_corr`` is the finite-size correction. The Freysoldt scheme is pymatgen's and
  is used as-is; it needs the dielectric constant, and a wrong one is the usual
  reason charged-defect energies disagree between groups.

The **charge-transition level** ``eps(q/q')`` is where two charge states cross:

    eps(q/q') = (E_f(q, 0) - E_f(q', 0)) / (q' - q)

measured from the VBM. Those crossings are what a defect level in the gap is, and
they are computed here from the same lines the plot draws, so the two cannot
disagree.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Charge states further from neutral than this are almost certainly a typo.
MAX_CHARGE = 8


class DefectError(ValueError):
    """A defect formation energy cannot be formed from what was given."""


@dataclass(frozen=True)
class ChargeState:
    """One calculated charge state of one defect."""

    charge: int
    energy: float  # total energy of the defect supercell, eV
    correction: float = 0.0  # finite-size correction, eV
    alignment: float = 0.0  # potential alignment dV, eV
    label: str = ""

    def formation_energy(self, bulk_energy: float, reservoir: float, vbm: float,
                         fermi: float) -> float:  # fmt: skip
        """E_f at a Fermi level measured from the VBM."""
        return (
            self.energy
            - bulk_energy
            + reservoir
            + self.charge * (vbm + fermi + self.alignment)
            + self.correction
        )


@dataclass
class DefectReport:
    """Every charge state, where they cross, and which is stable where."""

    name: str = "defect"
    states: tuple[ChargeState, ...] = ()
    bulk_energy: float = 0.0
    reservoir: float = 0.0  # sum_i n_i mu_i, eV
    vbm: float = 0.0
    band_gap: float = 0.0
    balance: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def formation_energies(self, fermi) -> dict[int, np.ndarray]:
        """E_f of each charge state over an array of Fermi levels."""
        fermi = np.atleast_1d(np.asarray(fermi, float))
        return {
            state.charge: np.array(
                [
                    state.formation_energy(self.bulk_energy, self.reservoir, self.vbm, f)
                    for f in fermi
                ]
            )
            for state in self.states
        }

    def transition_levels(self) -> list[tuple[int, int, float]]:
        """(q, q', level) for every crossing inside the gap, lowest first.

        Only crossings between charge states that are *stable* somewhere are real
        transition levels; a state that is never the lowest has no level of its own,
        and listing its crossings would invent levels that are not there.
        """
        if len(self.states) < 2:
            return []
        grid = np.linspace(0.0, self.band_gap, 2001) if self.band_gap > 0 else np.zeros(1)
        energies = self.formation_energies(grid)
        charges = sorted(energies)
        stack = np.vstack([energies[q] for q in charges])
        lowest = [charges[i] for i in np.argmin(stack, axis=0)]

        levels: list[tuple[int, int, float]] = []
        for index in range(1, len(lowest)):
            before, after = lowest[index - 1], lowest[index]
            if before == after:
                continue
            crossing = self._crossing(before, after)
            if crossing is not None:
                levels.append((before, after, crossing))
        return levels

    def _crossing(self, q: int, other: int) -> float | None:
        if q == other:
            return None
        first = next(s for s in self.states if s.charge == q)
        second = next(s for s in self.states if s.charge == other)
        at_zero = first.formation_energy(self.bulk_energy, self.reservoir, self.vbm, 0.0)
        other_zero = second.formation_energy(self.bulk_energy, self.reservoir, self.vbm, 0.0)
        return float((at_zero - other_zero) / (other - q))

    def stable_charge(self, fermi: float) -> int:
        """Which charge state has the lowest formation energy at this Fermi level."""
        energies = self.formation_energies([fermi])
        return min(energies, key=lambda q: float(energies[q][0]))

    def text(self) -> str:
        lines = [f"{self.name}: {len(self.states)} charge state(s)"]
        if self.balance:
            parts = ", ".join(
                f"{'removed' if n > 0 else 'added'} {abs(n)} {s}"
                for s, n in sorted(self.balance.items())
            )
            lines.append(f"species balance: {parts}; reservoir term {self.reservoir:+.4f} eV")
        lines.append(f"VBM {self.vbm:.4f} eV, gap {self.band_gap:.4f} eV")
        for state in sorted(self.states, key=lambda s: s.charge):
            at_vbm = state.formation_energy(self.bulk_energy, self.reservoir, self.vbm, 0.0)
            lines.append(
                f"  q = {state.charge:+d}: E_f at the VBM {at_vbm:+.4f} eV "
                f"(correction {state.correction:+.4f}, alignment {state.alignment:+.4f})"
            )
        levels = self.transition_levels()
        if levels:
            for q, other, level in levels:
                lines.append(f"  ε({q:+d}/{other:+d}) = {level:.4f} eV above the VBM")
        elif len(self.states) > 1:
            lines.append("  no charge state crosses another inside the gap")
        lines.extend(self.notes)
        return "\n".join(lines)


def reservoir_term(balance: dict[str, int], potentials: dict[str, float]) -> float:
    """sum_i n_i mu_i, with n positive for an atom taken out of the cell."""
    missing = [s for s in balance if s not in potentials]
    if missing:
        raise DefectError(
            f"no chemical potential given for {', '.join(sorted(missing))}; a "
            "formation energy cannot be formed without one for every species that "
            "changed"
        )
    return float(sum(count * potentials[symbol] for symbol, count in balance.items()))


def species_balance(bulk_symbols, defect_symbols) -> dict[str, int]:
    """How many of each element the defect cell lost, relative to the bulk one."""
    from collections import Counter

    before, after = Counter(bulk_symbols), Counter(defect_symbols)
    balance = {}
    for symbol in set(before) | set(after):
        change = before[symbol] - after[symbol]
        if change:
            balance[symbol] = int(change)
    return balance


def build(
    name: str,
    bulk_energy: float,
    states,
    vbm: float,
    band_gap: float,
    balance: dict[str, int] | None = None,
    potentials: dict[str, float] | None = None,
) -> DefectReport:
    """Assemble a report from calculated charge states (J10)."""
    states = tuple(states)
    if not states:
        raise DefectError("no charge states were given")
    charges = [s.charge for s in states]
    if len(set(charges)) != len(charges):
        raise DefectError("the same charge state was given twice")
    if any(abs(q) > MAX_CHARGE for q in charges):
        raise DefectError(f"a charge state beyond ±{MAX_CHARGE} is almost certainly a mistake")
    if band_gap < 0:
        raise DefectError("the band gap cannot be negative")

    balance = dict(balance or {})
    reservoir = 0.0
    report_notes: list[str] = []
    if balance:
        if potentials:
            reservoir = reservoir_term(balance, potentials)
        else:
            report_notes.append(
                "no chemical potentials were given, so the reservoir term is zero: "
                "the formation energies are shifted by a constant and the transition "
                "levels, which do not depend on it, are unaffected"
            )
    report = DefectReport(
        name=name,
        states=states,
        bulk_energy=float(bulk_energy),
        reservoir=reservoir,
        vbm=float(vbm),
        band_gap=float(band_gap),
        balance=balance,
    )
    report.notes.extend(report_notes)
    if any(s.charge != 0 and s.correction == 0.0 for s in states):
        report.notes.append(
            "a charged state has no finite-size correction: in a periodic cell that "
            "leaves a sizeable error, so add the Freysoldt correction"
        )
    return report


def freysoldt(
    charge: int,
    dielectric,
    defect_locpot,
    bulk_locpot,
    defect_frac_coords=None,
) -> tuple[float, object]:
    """pymatgen's Freysoldt correction for a charged defect, in eV.

    Wrapped, not reimplemented: the scheme is Freysoldt, Neugebauer and Van de
    Walle's and pymatgen's implementation is the reference one.
    """
    try:
        from pymatgen.analysis.defects.corrections.freysoldt import (
            get_freysoldt_correction,
        )
    except ImportError as e:
        raise DefectError(
            "the Freysoldt correction needs pymatgen-analysis-defects, which is not installed"
        ) from e
    if charge == 0:
        return 0.0, None
    try:
        result = get_freysoldt_correction(
            q=int(charge),
            dielectric=dielectric,
            defect_locpot=defect_locpot,
            bulk_locpot=bulk_locpot,
            defect_frac_coords=defect_frac_coords,
        )
    except Exception as e:
        raise DefectError(f"the Freysoldt correction failed ({e})") from e
    return float(result.correction_energy), result
