"""Vibrational frequencies computed in the app, and the thermochemistry from them (K06).

D16 already turns frequencies into ZPE, entropy and free energies; what it could not
do is *produce* frequencies -- it read them from a finished VASP run. This closes
that loop: ASE's finite-difference ``Vibrations`` with one of the calculators from
:mod:`lumacryst.analysis.calculators`, feeding the same thermochemistry.

Three things a bare wrapper would get wrong.

**Relax first, or the frequencies are meaningless.** A Hessian at a geometry that is
not a stationary point has imaginary modes that mean nothing about the structure and
everything about the forces left in it. The largest residual force is measured and
reported, and above a threshold the result is marked as not a stationary point
rather than quietly tabulated.

**Only the atoms that move.** A slab's fixed bottom layers must be left out of the
Hessian: including them triples the cost and adds modes of a frozen substrate. The
constraint already on the structure decides this, so a slab held with B13 does the
right thing without being told again.

**An imaginary mode is a result, not an error.** One imaginary mode at a saddle is
the transition state everybody is looking for; several mean the geometry is wrong.
They are counted and reported separately, never silently dropped, and never folded
into the entropy.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.analysis.calculators import CalculatorError, caveat, display_name, make, plain_info

log = logging.getLogger(__name__)

#: Residual force (eV/Å) above which the geometry is not a stationary point and the
#: frequencies should not be trusted.
NOT_A_MINIMUM = 0.05
#: Step for the finite differences (Å). ASE's own default, which is a reasonable
#: compromise between truncation and noise for these potentials.
DEFAULT_DELTA = 0.01
#: Atoms past which the Hessian is refused: the cost is 6N energy evaluations.
MAX_MOVING = 120


class VibrationError(ValueError):
    """Frequencies cannot be computed for this structure."""


@dataclass
class VibrationReport:
    """The modes, and whether the geometry they were taken at deserves them."""

    calculator: str = ""
    #: Real mode energies, meV, largest first.
    real: tuple[float, ...] = ()
    #: Imaginary mode energies, meV (reported as positive magnitudes).
    imaginary: tuple[float, ...] = ()
    moving: int = 0
    max_force: float = 0.0
    delta: float = DEFAULT_DELTA
    notes: list[str] = field(default_factory=list)

    @property
    def stationary(self) -> bool:
        return self.max_force <= NOT_A_MINIMUM

    @property
    def zero_point(self) -> float:
        """Harmonic ZPE in eV: half the sum of **all** real modes.

        That is the right number for an adsorbate, where every one of the 3N modes
        is a vibration. It is *not* the right number for a gas: six of its modes are
        translations and rotations, which carry no zero-point energy, and the
        ideal-gas thermochemistry of D16 drops them. Use :meth:`zero_point_for` when
        the answer has to be right for both, or read the ZPE off the
        thermochemistry, which knows which case it is in.
        """
        return float(sum(self.real) / 2000.0)

    def zero_point_for(self, kind: str) -> float:
        """ZPE in eV for an ``"adsorbate"`` (all modes) or a ``"gas"``.

        A gas keeps only its 3N-6 highest modes (3N-5 if linear, 0 if a single
        atom); the rest are the translations and rotations.
        """
        if kind == "adsorbate":
            return self.zero_point
        if kind != "gas":
            raise VibrationError(f"unknown kind {kind!r}; use 'adsorbate' or 'gas'")
        atoms = max(1, self.moving)
        keep = max(0, 3 * atoms - 6) if atoms > 2 else (1 if atoms == 2 else 0)
        return float(sum(sorted(self.real, reverse=True)[:keep]) / 2000.0)

    def frequencies_cm(self) -> list[float]:
        """Real modes in cm^-1, which is how a spectrum is quoted."""
        return [e * 8.065544 for e in self.real]  # meV -> cm^-1

    def text(self) -> str:
        lines = [
            f"{len(self.real)} real and {len(self.imaginary)} imaginary mode(s) "
            f"from {self.moving} moving atom(s), with {display_name(self.calculator)}",
            f"largest residual force {self.max_force:.4f} eV/Å"
            + ("" if self.stationary else "  — NOT a stationary point"),
            f"zero-point energy {self.zero_point:.4f} eV "
            "(all real modes: for a gas, see the thermochemistry, which drops the "
            "translations and rotations)",
        ]
        if self.real:
            top = ", ".join(f"{e:.1f}" for e in self.real[:6])
            lines.append(f"highest modes (meV): {top}")
        if self.imaginary:
            worst = ", ".join(f"{e:.1f}i" for e in self.imaginary[:4])
            lines.append(f"imaginary (meV): {worst}")
            lines.append(
                "one imaginary mode at a saddle is a transition state; several mean "
                "the geometry is not converged"
            )
        lines.append(caveat(self.calculator))
        lines.extend(self.notes)
        return "\n".join(lines)


def _moving_atoms(atoms) -> list[int]:
    """Indices that are free to move: a fixed substrate is left out of the Hessian."""
    from ase.constraints import FixAtoms

    held: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            held.update(int(i) for i in constraint.get_indices())
    return [i for i in range(len(atoms)) if i not in held]


def frequencies(
    structure,
    calculator: str = "emt",
    delta: float = DEFAULT_DELTA,
    indices=None,
    progress=None,
) -> VibrationReport:
    """Vibrational frequencies by finite differences (K06).

    ``indices`` overrides which atoms move; by default every atom that the
    structure's own constraints leave free.
    """
    atoms = structure.to_ase().copy()
    if len(atoms) == 0:
        raise VibrationError("there is nothing to vibrate")
    moving = list(indices) if indices is not None else _moving_atoms(atoms)
    if not moving:
        raise VibrationError(
            "every atom is held fixed, so there is nothing to displace; free some "
            "atoms, or choose which ones should move"
        )
    if len(moving) > MAX_MOVING:
        raise VibrationError(
            f"{len(moving)} moving atoms needs {6 * len(moving)} energy evaluations, "
            f"which is past what this does interactively (the limit is {MAX_MOVING}); "
            "fix the atoms that are not of interest, or run it in a proper code"
        )
    plain_info(atoms)
    try:
        atoms.calc = make(calculator, structure)
    except CalculatorError as e:
        raise VibrationError(str(e)) from e

    forces = np.asarray(atoms.get_forces(), float)
    max_force = float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0

    from ase.vibrations import Vibrations

    from lumacryst.core.cancel import Cancelled

    total = 6 * len(moving) + 1  # two displacements along each axis, and the start
    done = [0]

    class Counted(Vibrations):
        """Tells ``progress`` after every displaced geometry; ``progress`` may raise
        Cancelled, which stops the run between two of them."""

        def calculate(self, displaced, disp):
            if progress is not None:
                progress(done[0], total)
            result = super().calculate(displaced, disp)
            done[0] += 1
            return result

    with tempfile.TemporaryDirectory() as folder:
        runner = Counted(atoms, indices=moving, delta=float(delta), name=str(Path(folder) / "vib"))
        try:
            runner.run()
            energies = np.asarray(runner.get_energies())  # eV, complex for imaginary
        except Cancelled:
            raise
        except Exception as e:
            raise VibrationError(f"the Hessian could not be built ({e})") from e
        if progress is not None:
            progress(total, total)

    real = sorted(
        (float(np.real(e)) * 1000.0 for e in energies if abs(np.imag(e)) < 1e-12),
        reverse=True,
    )
    imaginary = sorted(
        (abs(float(np.imag(e))) * 1000.0 for e in energies if abs(np.imag(e)) >= 1e-12),
        reverse=True,
    )
    report = VibrationReport(
        calculator=calculator,
        real=tuple(real),
        imaginary=tuple(imaginary),
        moving=len(moving),
        max_force=max_force,
        delta=float(delta),
    )
    if not report.stationary:
        report.notes.append(
            f"the forces are still {max_force:.3f} eV/Å, above {NOT_A_MINIMUM}: relax "
            "the structure first, or these frequencies describe the forces left in it "
            "rather than the structure"
        )
    return report


def thermochemistry(
    report: VibrationReport,
    temperature: float = 298.15,
    kind: str = "adsorbate",
    energy: float = 0.0,
    pressure: float = 101325.0,
    structure=None,
    spin: float = 0.0,
):
    """Feed computed frequencies into the thermochemistry of D16.

    ``kind`` is ``"adsorbate"`` (harmonic) or ``"gas"`` (ideal gas, rigid rotor),
    the same two D16 offers, so a frequency computed here and one read from an
    OUTCAR go through exactly the same formulas.
    """
    from lumacryst.analysis import thermo

    if not report.real:
        raise VibrationError("there are no real modes to do thermochemistry with")
    # D16 works in cm^-1 and takes the imaginary modes separately, so the conversion
    # happens here rather than in two places with two chances to differ.
    real_cm = report.frequencies_cm()
    imaginary_cm = [e * 8.065544 for e in report.imaginary]
    if kind == "adsorbate":
        return thermo.adsorbate(
            real_cm, temperature=temperature, energy=energy, imaginary=imaginary_cm
        )
    if kind == "gas":
        if structure is None:
            raise VibrationError("a gas needs its geometry for the rotations: pass the structure")
        return thermo.gas(
            real_cm,
            structure.to_ase(),
            temperature=temperature,
            pressure=pressure,
            energy=energy,
            spin=spin,
            imaginary=imaginary_cm,
        )
    raise VibrationError(f"unknown kind {kind!r}; use 'adsorbate' or 'gas'")
