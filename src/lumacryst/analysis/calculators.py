"""Calculators that can run inside the app (I08, and the engine behind K06).

LumaCryst does not do DFT: it prepares inputs and reads outputs, and that is a
deliberate non-goal. What it *can* do is the cheap kind of calculation that makes
the structure in front of you usable — push a rattled cell downhill before writing
a POSCAR, or get vibrational frequencies for a molecule without queueing a job.

Three things matter about how this is offered.

**Say what the calculator is worth.** EMT is an effective-medium potential fitted to
a handful of fcc metals; it is fine for pushing a surface into shape and useless for
an energy you would quote. A machine-learned potential is far better and still not
DFT. Each entry here carries that in :attr:`Calculator.caveat`, and every report
repeats it, because a relaxed structure with no note attached looks like a result.

**Do not pretend to have what is not installed.** MACE and CHGNet are large (torch,
and a model download), so they are optional and detected. A missing one is named
with the command that installs it, not hidden from the list.

**Know which elements a potential covers.** EMT silently gives nonsense for an
element it was not fitted to rather than refusing, so the elements are checked here
before the calculator ever sees the structure.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

#: Elements EMT was fitted for. ASE will happily run on others using default
#: parameters, which is worse than refusing, so this is checked first.
EMT_ELEMENTS = frozenset({"Ag", "Al", "Au", "C", "Cu", "H", "N", "Ni", "O", "Pd", "Pt"})


class CalculatorError(ValueError):
    """The calculator asked for cannot be used here."""


@dataclass(frozen=True)
class Calculator:
    """One way of getting energies and forces inside the app."""

    key: str
    name: str
    caveat: str
    install: str = ""
    elements: frozenset[str] | None = None  # None: anything

    def covers(self, symbols) -> tuple[bool, str]:
        if self.elements is None:
            return True, ""
        missing = sorted(set(symbols) - self.elements)
        if not missing:
            return True, ""
        return False, (
            f"{self.name} was not fitted for {', '.join(missing)}. It covers "
            f"{', '.join(sorted(self.elements))}; for anything else it returns numbers "
            "that look fine and mean nothing, so it is refused here."
        )


CALCULATORS: dict[str, Calculator] = {
    "emt": Calculator(
        key="emt",
        name="EMT",
        caveat=(
            "an effective-medium potential fitted to a few fcc metals: good for "
            "pushing a structure into shape, not for an energy you would quote"
        ),
        elements=EMT_ELEMENTS,
    ),
    "mace": Calculator(
        key="mace",
        name="MACE-MP",
        caveat=(
            "a machine-learned potential trained on Materials Project data: much "
            "closer to DFT than EMT across the periodic table, and still not DFT"
        ),
        install="pip install mace-torch",
    ),
    "chgnet": Calculator(
        key="chgnet",
        name="CHGNet",
        caveat=(
            "a machine-learned potential trained on Materials Project relaxations, "
            "with magnetic moments; close to its training data and not beyond it"
        ),
        install="pip install chgnet",
    ),
}


def installed(key: str) -> bool:
    """Whether this calculator can actually be made here."""
    if key == "emt":
        return True
    module = {"mace": "mace", "chgnet": "chgnet"}.get(key)
    return bool(module) and importlib.util.find_spec(module) is not None


def available() -> list[Calculator]:
    """The ones that can be used now, EMT first."""
    return [c for c in CALCULATORS.values() if installed(c.key)]


def describe() -> str:
    """A line per calculator, installed or not, for a dialog or the CLI."""
    lines = []
    for calculator in CALCULATORS.values():
        if installed(calculator.key):
            lines.append(f"{calculator.name}: {calculator.caveat}")
        else:
            lines.append(f"{calculator.name}: not installed ({calculator.install})")
    return "\n".join(lines)


def make(key: str, structure=None):
    """An ASE calculator, or a :class:`CalculatorError` saying why not."""
    key = str(key).lower()
    if key not in CALCULATORS:
        raise CalculatorError(
            f"unknown calculator {key!r}; the ones there are: {', '.join(CALCULATORS)}"
        )
    calculator = CALCULATORS[key]
    if structure is not None:
        ok, why = calculator.covers(structure.symbols)
        if not ok:
            raise CalculatorError(why)
    if not installed(key):
        raise CalculatorError(
            f"{calculator.name} is not installed. {calculator.install} installs it; "
            "it is a large download and is deliberately not part of LumaCryst."
        )
    if key == "emt":
        from ase.calculators.emt import EMT

        return EMT()
    if key == "mace":
        try:
            from mace.calculators import mace_mp
        except Exception as e:
            raise CalculatorError(f"MACE could not be loaded ({e})") from e
        return mace_mp()
    try:
        from chgnet.model.dynamics import CHGNetCalculator
    except Exception as e:
        raise CalculatorError(f"CHGNet could not be loaded ({e})") from e
    return CHGNetCalculator()


def caveat(key: str) -> str:
    """The sentence that has to travel with any number this calculator produced."""
    calculator = CALCULATORS.get(str(key).lower())
    return f"{calculator.name}: {calculator.caveat}" if calculator else ""


@dataclass
class EnergyReport:
    """A single-point energy, with what produced it."""

    calculator: str = ""
    energy: float = 0.0
    max_force: float = 0.0
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(
            [
                f"energy {self.energy:.6f} eV, largest force {self.max_force:.4f} eV/Å",
                caveat(self.calculator),
                *self.notes,
            ]
        )


def single_point(structure, key: str = "emt") -> EnergyReport:
    """Energy and forces of the structure as it stands."""
    import numpy as np

    atoms = structure.to_ase().copy()
    atoms.calc = make(key, structure)
    try:
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), float)
    except Exception as e:
        raise CalculatorError(f"the calculation did not finish ({e})") from e
    return EnergyReport(
        calculator=key,
        energy=energy,
        max_force=float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0,
    )
