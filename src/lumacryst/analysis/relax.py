"""Quick relaxation inside the app (I08).

A geometry optimisation with one of the calculators in
:mod:`lumacryst.analysis.calculators`. It exists to make a structure usable --
settle a rattled cell, pull a hand-placed adsorbate down to a sensible height,
tidy a passivated edge before a POSCAR is written -- not to replace a DFT run, and
every report says so.

Two choices worth naming.

**The relaxation runs once and the result is carried, not recomputed.** A pipeline
step that reran an optimisation whenever it replayed would make opening a project
slow and, with a stochastic optimiser or a different potential version, could give
a different structure from the one that was saved. The step therefore holds the
relaxed positions, exactly as the console edit (``SetStructure``) and the adlayer do.

**The cell is held fixed unless asked.** Relaxing the cell with a cheap potential is
the fastest way to get a plausible-looking crystal with the wrong lattice constant,
so it is off by default and the report says which it did.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.calculators import (
    CalculatorError,
    caveat,
    device_note,
    display_name,
    make,
    plain_info,
)

log = logging.getLogger(__name__)

#: Optimisers offered, in the order a dialog lists them.
OPTIMISERS = {
    "bfgs": "BFGS — quasi-Newton, the usual choice",
    "lbfgs": "LBFGS — the same with less memory, for large cells",
    "fire": "FIRE — damped dynamics, slower but steadier far from a minimum",
}
#: Atoms past which BFGS gives way to LBFGS. BFGS keeps the full 3N × 3N Hessian and
#: diagonalises it every step: 3,750 atoms (the guide's split dislocation) is an
#: 11,250 × 11,250 matrix, minutes per step, where LBFGS took 26 s for the whole
#: relaxation (22 Dec report).
BFGS_UP_TO = 500
#: Force convergence when none is given (eV/Å).
DEFAULT_FMAX = 0.05
#: Steps allowed when none is given.
DEFAULT_STEPS = 200
#: Atoms past which a relaxation is refused outright: these potentials are cheap,
#: but the optimiser is not, and an unresponsive window is not a relaxation.
MAX_ATOMS = 20_000


class RelaxError(ValueError):
    """The relaxation cannot be run."""


@dataclass
class RelaxReport:
    """What the optimiser did, and how far it got."""

    calculator: str = ""
    optimiser: str = "bfgs"
    steps: int = 0
    converged: bool = False
    fmax: float = DEFAULT_FMAX
    energy_before: float = 0.0
    energy_after: float = 0.0
    max_force_before: float = 0.0
    max_force_after: float = 0.0
    largest_move: float = 0.0
    cell_changed: bool = False
    stopped: bool = False  # the user stopped it; what was reached is kept
    notes: list[str] = field(default_factory=list)

    @property
    def energy_change(self) -> float:
        return self.energy_after - self.energy_before

    def text(self) -> str:
        lines = [
            f"{self.optimiser.upper()} with {display_name(self.calculator)}: "
            f"{self.steps} step(s), "
            + (
                "converged"
                if self.converged
                else "stopped before it converged"
                if self.stopped
                else f"NOT converged to {self.fmax} eV/Å"
            ),
            f"energy {self.energy_before:.6f} → {self.energy_after:.6f} eV "
            f"({self.energy_change:+.6f})",
            f"largest force {self.max_force_before:.4f} → {self.max_force_after:.4f} eV/Å",
            f"the furthest an atom moved was {self.largest_move:.3f} Å",
            "the cell was relaxed too" if self.cell_changed else "the cell was held fixed",
            caveat(self.calculator),
        ]
        lines.extend(self.notes)
        return "\n".join(lines)


def relax(
    structure,
    calculator: str = "emt",
    optimiser: str = "bfgs",
    fmax: float = DEFAULT_FMAX,
    steps: int = DEFAULT_STEPS,
    relax_cell: bool = False,
    fix_mask=None,
    progress=None,
    watch=None,
):
    """Relax the structure and return ``(atoms, RelaxReport)`` (I08).

    ``fix_mask`` is True for atoms to hold still; the structure's own constraints
    are kept either way, so a slab with its bottom layers fixed (B13) stays fixed
    without having to say so again.

    ``watch(step, largest_force, atoms)`` is called after every step. If it (or
    ``progress``) raises :class:`~lumacryst.core.cancel.Cancelled` the relaxation
    stops there and what it had reached is returned, marked as stopped.
    """
    optimiser = str(optimiser).lower()
    if optimiser not in OPTIMISERS:
        raise RelaxError(
            f"unknown optimiser {optimiser!r}; the ones there are: {', '.join(OPTIMISERS)}"
        )
    if fmax <= 0:
        raise RelaxError("the force tolerance must be positive")
    if steps < 1:
        raise RelaxError("a relaxation needs at least one step")

    atoms = structure.to_ase().copy()
    if len(atoms) > MAX_ATOMS:
        raise RelaxError(
            f"{len(atoms)} atoms is past the {MAX_ATOMS} this relaxes in reasonable "
            "time; relax a smaller cell, or use a proper code"
        )
    if len(atoms) == 0:
        raise RelaxError("there is nothing to relax")
    swapped = optimiser == "bfgs" and len(atoms) > BFGS_UP_TO
    if swapped:
        optimiser = "lbfgs"

    if fix_mask is not None:
        from ase.constraints import FixAtoms

        held = np.flatnonzero(np.asarray(fix_mask, bool))
        if len(held):
            others = [c for c in atoms.constraints if not isinstance(c, FixAtoms)]
            atoms.set_constraint([*others, FixAtoms(indices=held)])

    plain_info(atoms)
    try:
        atoms.calc = make(calculator, structure)
    except CalculatorError as e:
        raise RelaxError(str(e)) from e

    before = atoms.get_positions().copy()
    cell_before = np.asarray(atoms.cell, float).copy()
    try:
        energy_before = float(atoms.get_potential_energy())
        forces_before = np.asarray(atoms.get_forces(), float)
    except Exception as e:
        raise RelaxError(f"the first energy could not be computed ({e})") from e

    target = atoms
    if relax_cell:
        if not atoms.pbc.any():
            raise RelaxError("there is no cell to relax: this structure is not periodic")
        from ase.filters import FrechetCellFilter

        target = FrechetCellFilter(atoms)

    from ase.optimize import BFGS, FIRE, LBFGS

    engine = {"bfgs": BFGS, "lbfgs": LBFGS, "fire": FIRE}[optimiser]
    runner = engine(target, logfile=None)
    from lumacryst.core.cancel import Cancelled

    def tick() -> None:
        n = int(runner.get_number_of_steps())
        if progress is not None:
            progress(n, steps)
        if watch is not None:
            watch(n, _largest(np.asarray(atoms.get_forces(), float)), atoms)

    if progress is not None or watch is not None:
        runner.attach(tick, interval=1)
    stopped = False
    try:
        converged = bool(runner.run(fmax=float(fmax), steps=int(steps)))
    except Cancelled:
        converged, stopped = False, True
    except Exception as e:
        raise RelaxError(f"the relaxation stopped: {e}") from e

    forces_after = np.asarray(atoms.get_forces(), float)
    report = RelaxReport(
        calculator=calculator,
        optimiser=optimiser,
        steps=int(runner.get_number_of_steps()),
        converged=converged,
        fmax=float(fmax),
        energy_before=energy_before,
        energy_after=float(atoms.get_potential_energy()),
        max_force_before=_largest(forces_before),
        max_force_after=_largest(forces_after),
        largest_move=float(np.linalg.norm(atoms.get_positions() - before, axis=1).max()),
        cell_changed=bool(
            relax_cell and not np.allclose(np.asarray(atoms.cell, float), cell_before)
        ),
        stopped=stopped,
    )
    if swapped:
        report.notes.append(f"LBFGS was used: BFGS keeps a matrix that grows with the "
                            f"square of the atoms and is slow past {BFGS_UP_TO} atoms")  # fmt: skip
    if device_note(calculator):
        report.notes.append(device_note(calculator))
    if stopped:
        report.notes.append(
            f"stopped by you at {report.max_force_after:.4f} eV/Å; this is the "
            "structure it had reached"
        )
    elif not converged:
        report.notes.append(
            f"it ran out of steps at {report.max_force_after:.4f} eV/Å: raise the step "
            "limit, or loosen the tolerance"
        )
    if report.energy_change > 0:
        report.notes.append(
            "the energy went up, which an optimiser should not do: the structure may "
            "have had overlapping atoms, or the potential may not suit it"
        )
    atoms.calc = None  # a calculator does not belong in the pipeline's data
    return atoms, report


def _largest(forces: np.ndarray) -> float:
    return float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0
