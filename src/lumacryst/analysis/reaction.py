"""Reaction and free-energy diagrams (D18).

A pathway is a list of states with their (free) energies: minima, and optionally the
transition states between them. From that come the step energies, the barriers, the
step that limits the reaction, and for electrochemical steps the limiting potential
of the computational hydrogen electrode (Nørskov et al., *J. Phys. Chem. B* **108**,
17886 (2004)): each proton–electron transfer shifts by −eU, so at potential U a step
that transfers n electrons has ΔG(U) = ΔG(0) + n·e·U for a reduction written left to
right, and the reaction runs downhill throughout only below U_L = −max(ΔG/n).

Energies are whatever the user gives, in eV: this does the bookkeeping, and says what
it assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class ReactionError(ValueError):
    """The pathway cannot be analysed."""


@dataclass(frozen=True)
class State:
    label: str
    energy: float  # eV
    #: True for a transition state between the minima on either side of it.
    ts: bool = False
    #: Electrons transferred to the adsorbate system in reaching this state from the
    #: previous minimum (reductions positive), for the hydrogen-electrode shift.
    electrons: float = 0.0


@dataclass
class Step:
    start: str
    end: str
    delta: float  # eV, end − start
    barrier: float | None  # eV above the start, when a transition state was given
    electrons: float


@dataclass
class Pathway:
    name: str
    states: list[State]
    potential: float = 0.0  # V against the reversible hydrogen electrode
    notes: list[str] = field(default_factory=list)

    def __post_init__(self):
        if len([s for s in self.states if not s.ts]) < 2:
            raise ReactionError(
                "a pathway needs at least two states that are not transition states"
            )
        if self.states[0].ts or self.states[-1].ts:
            raise ReactionError("a pathway starts and ends at a minimum, not at a transition state")
        for a, b in zip(self.states, self.states[1:], strict=False):
            if a.ts and b.ts:
                raise ReactionError(
                    f"two transition states in a row ({a.label}, {b.label}): "
                    "there is a minimum between them"
                )

    # ------------------------------------------------------------------ energies
    def shifted(self) -> np.ndarray:
        """Energies of all states relative to the first, at the pathway's potential.

        A transition state is shifted with the electrons of the step it belongs to,
        half of them: the usual assumption of a symmetric barrier (β = ½), which the
        notes state whenever it is used.
        """
        out = []
        transferred = 0.0
        states = self.states
        for k, s in enumerate(states):
            if s.ts:
                after = states[k + 1].electrons
                n = transferred + 0.5 * after
            else:
                transferred += s.electrons
                n = transferred
            out.append(s.energy - states[0].energy + n * self.potential)
        return np.array(out)

    def steps(self) -> list[Step]:
        energy = self.shifted()
        out = []
        last = 0
        barrier = None
        for k in range(1, len(self.states)):
            s = self.states[k]
            if s.ts:
                barrier = float(energy[k] - energy[last])
                continue
            out.append(
                Step(
                    self.states[last].label,
                    s.label,
                    float(energy[k] - energy[last]),
                    barrier,
                    s.electrons,
                )
            )
            last, barrier = k, None
        return out

    @property
    def overall(self) -> float:
        return float(self.shifted()[-1])

    def limiting_step(self) -> Step:
        """The step that costs most: the highest barrier when barriers are given for
        every step, otherwise the most uphill reaction energy."""
        steps = self.steps()
        if all(s.barrier is not None for s in steps):
            return max(steps, key=lambda s: s.barrier)
        return max(steps, key=lambda s: s.delta)

    def energy_span(self) -> float:
        """The energetic span (Kozuch & Shaik): the largest climb from any earlier
        state to any later one, which is what limits a catalytic cycle's rate."""
        energy = self.shifted()
        low = np.minimum.accumulate(energy)
        return float((energy - low).max())

    def limiting_potential(self) -> float | None:
        """The most positive potential (V vs RHE) at which every electrochemical step
        of a reduction is downhill; None when no step transfers electrons."""
        zero = Pathway(self.name, self.states, 0.0)
        candidates = [-s.delta / s.electrons for s in zero.steps() if abs(s.electrons) > 1e-9]
        if not candidates:
            return None
        return float(min(candidates))

    def summary(self, equilibrium: float | None = None) -> str:
        steps = self.steps()
        lines = [
            f"{self.name}: {len(steps)} step(s), overall {self.overall:+.3f} eV"
            + (f" at U = {self.potential:g} V" if self.potential else "")
        ]
        for s in steps:
            text = f"  {s.start} → {s.end}: {s.delta:+.3f} eV"
            if s.barrier is not None:
                text += f", barrier {s.barrier:.3f} eV"
            if s.electrons:
                text += f" ({s.electrons:g} e⁻)"
            lines.append(text)
        worst = self.limiting_step()
        what = (
            f"barrier {worst.barrier:.3f} eV"
            if worst.barrier is not None and all(s.barrier is not None for s in steps)
            else f"{worst.delta:+.3f} eV"
        )
        lines.append(f"Hardest step: {worst.start} → {worst.end} ({what})")
        lines.append(f"Energetic span {self.energy_span():.3f} eV")
        limit = self.limiting_potential()
        if limit is not None:
            lines.append(f"Limiting potential {limit:+.3f} V vs RHE")
            if equilibrium is not None:
                lines.append(
                    f"Overpotential {equilibrium - limit:.3f} V (equilibrium {equilibrium:g} V)"
                )
            if any(s.ts for s in self.states) and self.potential:
                lines.append(
                    "Transition states are shifted by half their step's electrons "
                    "(a symmetric barrier)."
                )
        return "\n".join(lines + self.notes)


def parse(text: str, name: str = "pathway", potential: float = 0.0) -> Pathway:
    """A pathway from lines of ``label  energy  [ts]  [n e]``.

    ``*`` starts a comment. A line ending in ``ts`` (or whose label ends in ``‡``) is a
    transition state; ``1e`` (or ``e``, ``2e``, ``-1e``) says the step into that state
    transfers that many electrons. Labels may contain spaces::

        * + O2 + 4(H+ + e-)    4.92
        OOH*                   3.94   1e
        O* + H2O               2.20   1e
    """
    states = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].rstrip()
        if not line.strip():
            continue
        words = line.split()
        ts, electrons = False, 0.0
        while len(words) > 2:
            last = words[-1].lower()
            if last in ("ts", "‡"):
                ts = True
            elif last.endswith("e") and _is_number(last[:-1] or "1"):
                electrons = float(last[:-1] or 1)
            elif last.endswith("e-") and _is_number(last[:-2] or "1"):
                electrons = float(last[:-2] or 1)
            else:
                break
            words = words[:-1]
        if len(words) < 2 or not _is_number(words[-1]):
            raise ReactionError(f"line {number}: expected a label and an energy, got {raw!r}")
        label = " ".join(words[:-1])
        if label.endswith("‡"):
            ts = True
        states.append(State(label, float(words[-1]), ts, electrons))
    return Pathway(name, states, potential)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
