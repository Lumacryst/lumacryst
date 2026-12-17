"""Molecular dynamics inside the app, with EMT or a machine-learned potential.

This is the short-run kind of MD: watch a surface reconstruct, melt a cluster, check
that a salt wets an alloy before committing to a cluster job, or give a structure
thermal disorder to start a DFT run from. It is ASE's integrators driving the same
calculators as Quick Relax (:mod:`lumacryst.analysis.calculators`), and every report
carries the calculator's caveat for the same reason.

What it does carefully:

* **The run is written as it goes**, one extended-XYZ frame every ``interval``
  steps, with energy, forces, velocities and temperature. Stopping a run keeps every
  frame already written, so an hour's work is never lost to the Stop button.
* **Units are said once and converted once.** Timesteps and coupling times are in
  fs, friction in 1/ps, pressure in GPa; ASE's internal units never reach the user.
* **The thermostat is checked against what it was asked for.** The report gives the
  mean and spread of the temperature after the first fifth of the run and says when
  it is far from the target, or when NVE drifted. A run that equilibrated nowhere
  near the target is the commonest way for in-app MD to mislead.
* **Fixed atoms stay fixed** (B13 constraints carry through), and the degrees of
  freedom for the temperature count them out.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.analysis.calculators import CalculatorError, caveat, display_name, make, plain_info
from lumacryst.core.cancel import Cancelled

log = logging.getLogger(__name__)

#: Ensembles offered, and what each is good for.
ENSEMBLES: dict[str, str] = {
    "nve": "NVE (velocity Verlet): energy conserved; the test of a timestep",
    "langevin": "NVT, Langevin: robust, stochastic; the default for equilibrating",
    "nose_hoover": "NVT, Nosé–Hoover chain: deterministic, canonical sampling",
    "berendsen": "NVT, Berendsen: fast to the temperature, not canonical",
    "npt_berendsen": "NPT, Berendsen barostat: lets the cell find its volume",
}
#: Atoms past which a run is refused: the window has to stay usable.
MAX_ATOMS = 20_000
#: Steps past which a run is refused; past this, use a proper MD code.
MAX_STEPS = 1_000_000
#: Default compressibility for the Berendsen barostat (1/GPa); about a metal's.
DEFAULT_COMPRESSIBILITY = 0.01


class MDError(ValueError):
    """The run cannot be started."""


@dataclass
class MDSettings:
    """How to run. Times in fs, friction in 1/ps, pressure in GPa, temperature in K."""

    calculator: str = "emt"
    ensemble: str = "langevin"
    temperature: float = 300.0
    timestep: float = 2.0
    steps: int = 1000
    interval: int = 10
    friction: float = 10.0  # Langevin, 1/ps
    tau_t: float = 100.0  # Berendsen / Nosé–Hoover coupling time, fs
    pressure: float = 0.0  # NPT, GPa
    tau_p: float = 1000.0  # NPT, fs
    compressibility: float = DEFAULT_COMPRESSIBILITY  # NPT, 1/GPa
    initial_velocities: bool = True  # draw Maxwell–Boltzmann velocities when none
    seed: int | None = 1

    def check(self) -> None:
        if self.ensemble not in ENSEMBLES:
            raise MDError(f"unknown ensemble {self.ensemble!r}; "
                          f"the ones there are: {', '.join(ENSEMBLES)}")  # fmt: skip
        if not 0.01 <= self.timestep <= 20.0:
            raise MDError("the timestep must be between 0.01 and 20 fs")
        if not 1 <= self.steps <= MAX_STEPS:
            raise MDError(f"the number of steps must be between 1 and {MAX_STEPS}")
        if not 1 <= self.interval <= self.steps:
            raise MDError("frames are written every 1 to (number of steps) steps")
        if self.temperature < 0:
            raise MDError("the temperature cannot be negative")
        if self.ensemble != "nve" and self.temperature <= 0:
            raise MDError("a thermostat needs a temperature above 0 K")
        if self.ensemble == "langevin" and self.friction <= 0:
            raise MDError("the Langevin friction must be positive")
        if self.ensemble in ("berendsen", "nose_hoover", "npt_berendsen") and self.tau_t <= 0:
            raise MDError("the thermostat coupling time must be positive")
        if self.ensemble == "npt_berendsen" and (self.tau_p <= 0 or self.compressibility <= 0):
            raise MDError("the barostat coupling time and compressibility must be positive")


@dataclass
class MDReport:
    """What the run did."""

    settings: MDSettings = field(default_factory=MDSettings)
    path: Path | None = None
    steps_done: int = 0
    frames: int = 0
    stopped: bool = False
    times: list[float] = field(default_factory=list)  # ps
    temperatures: list[float] = field(default_factory=list)  # K
    potential: list[float] = field(default_factory=list)  # eV
    kinetic: list[float] = field(default_factory=list)  # eV
    volumes: list[float] = field(default_factory=list)  # Å³ (periodic only)
    notes: list[str] = field(default_factory=list)

    @property
    def total(self) -> np.ndarray:
        return np.asarray(self.potential) + np.asarray(self.kinetic)

    @property
    def length_ps(self) -> float:
        return self.steps_done * self.settings.timestep / 1000.0

    def _settled(self, values) -> np.ndarray:
        """The values after the first fifth of the run (the equilibration)."""
        arr = np.asarray(values, float)
        return arr[len(arr) // 5 :] if len(arr) >= 5 else arr

    @property
    def mean_temperature(self) -> float:
        tail = self._settled(self.temperatures)
        return float(tail.mean()) if len(tail) else 0.0

    @property
    def temperature_spread(self) -> float:
        tail = self._settled(self.temperatures)
        return float(tail.std()) if len(tail) > 1 else 0.0

    @property
    def drift_per_atom_ps(self) -> float:
        """NVE: change of the total energy, eV/atom/ps, from a straight-line fit."""
        if len(self.times) < 3 or self.n_atoms == 0:
            return 0.0
        slope = np.polyfit(np.asarray(self.times), self.total, 1)[0]
        return float(slope / self.n_atoms)

    n_atoms: int = 0

    def text(self) -> str:
        s = self.settings
        lines = [
            f"{ENSEMBLES[s.ensemble].split(':')[0]} with {display_name(s.calculator)}: "
            f"{self.steps_done} step(s) of {s.timestep:g} fs = {self.length_ps:.3f} ps, "
            f"{self.frames} frame(s)" + (" (stopped early)" if self.stopped else ""),
        ]
        if self.temperatures:
            lines.append(
                f"temperature after equilibration {self.mean_temperature:.1f} ± "
                f"{self.temperature_spread:.1f} K"
                + ("" if s.ensemble == "nve" else f" (target {s.temperature:g} K)")
            )
        if s.ensemble == "nve" and len(self.times) >= 3:
            lines.append(f"total-energy drift {self.drift_per_atom_ps * 1000:+.3f} meV/atom/ps")
        if self.volumes and s.ensemble == "npt_berendsen":
            v = np.asarray(self.volumes)
            lines.append(f"volume {v[0]:.2f} → {v[-1]:.2f} Å³ ({(v[-1] / v[0] - 1) * 100:+.2f} %)")
        if self.path is not None:
            lines.append(f"written to {self.path.name}")
        lines.append(caveat(s.calculator))
        lines.extend(self.notes)
        return "\n".join(lines)


def _integrator(atoms, s: MDSettings):
    from ase import units

    dt = s.timestep * units.fs
    rng = np.random.default_rng(s.seed)
    if s.ensemble == "nve":
        from ase.md.verlet import VelocityVerlet

        return VelocityVerlet(atoms, timestep=dt)
    if s.ensemble == "langevin":
        from ase.md.langevin import Langevin

        # friction in ASE's inverse time: gamma [1/ps] -> gamma / (1000 fs)
        # fixcm=False: ASE's centre-of-mass fix does not sample NVT exactly
        return Langevin(atoms, dt, temperature_K=s.temperature, fixcm=False,
                        friction=s.friction / (1000.0 * units.fs), rng=rng)  # fmt: skip
    if s.ensemble == "berendsen":
        from ase.md.nvtberendsen import NVTBerendsen

        return NVTBerendsen(atoms, dt, temperature_K=s.temperature, taut=s.tau_t * units.fs)
    if s.ensemble == "nose_hoover":
        try:
            from ase.md.nose_hoover_chain import NoseHooverChainNVT
        except ImportError as e:  # older ASE
            raise MDError("the Nosé–Hoover chain needs ASE 3.24 or newer") from e
        return NoseHooverChainNVT(atoms, dt, temperature_K=s.temperature,
                                  tdamp=s.tau_t * units.fs)  # fmt: skip
    from ase.md.nptberendsen import NPTBerendsen

    return NPTBerendsen(
        atoms, dt, temperature_K=s.temperature, taut=s.tau_t * units.fs,
        pressure_au=s.pressure * units.GPa, taup=s.tau_p * units.fs,
        compressibility_au=s.compressibility / units.GPa,
    )  # fmt: skip


def run_md(structure, settings: MDSettings, path, progress=None, frame_callback=None) -> MDReport:
    """Run MD from ``structure`` and write the frames to ``path`` (extended XYZ).

    ``progress(step, total)`` is called every written frame and may raise
    :class:`~lumacryst.core.cancel.Cancelled` to stop: the run then ends at the last
    frame written, and the report says it stopped early. ``frame_callback(report)``
    is given the report so far after each frame, for a live plot.
    """
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

    s = settings
    s.check()
    atoms = structure.to_ase().copy()
    if not len(atoms):
        raise MDError("there is nothing to run")
    if len(atoms) > MAX_ATOMS:
        raise MDError(f"{len(atoms)} atoms is past the {MAX_ATOMS} this runs in reasonable "
                      "time; use LAMMPS or another MD code (Electronic → Other Codes)")  # fmt: skip
    if s.ensemble == "npt_berendsen" and not atoms.pbc.all():
        raise MDError("constant pressure needs a cell periodic in all three directions")
    plain_info(atoms)
    try:
        atoms.calc = make(s.calculator, structure)
    except CalculatorError as e:
        raise MDError(str(e)) from e

    report = MDReport(settings=s, path=Path(path), n_atoms=len(atoms))
    momenta = atoms.get_momenta()
    if s.initial_velocities and not np.any(momenta) and s.temperature > 0:
        rng = np.random.default_rng(s.seed)
        try:  # ASE 3.27+; the older name is deprecated there
            from ase.md.velocitydistribution import thermalize_momenta
        except ImportError:
            MaxwellBoltzmannDistribution(atoms, temperature_K=s.temperature, rng=rng)
        else:
            thermalize_momenta(atoms, temperature_K=s.temperature, rng=rng)
        Stationary(atoms)
        if not atoms.pbc.any():
            ZeroRotation(atoms)
        drawn = float(atoms.get_temperature())
        if drawn > 0:  # a sample of N atoms is off by ~sqrt(2/3N); start at exactly T
            atoms.set_momenta(atoms.get_momenta() * np.sqrt(s.temperature / drawn))
        report.notes.append(f"velocities drawn at {s.temperature:g} K (seed {s.seed})")
        if s.ensemble == "nve":
            report.notes.append(
                "in NVE from a relaxed structure about half of that kinetic energy goes "
                "into the potential energy, so the temperature settles near half the "
                "starting value"
            )
    elif not np.any(momenta) and s.ensemble == "nve":
        report.notes.append("the atoms start at rest, so NVE will only fall downhill")

    try:
        dyn = _integrator(atoms, s)
    except MDError:
        raise
    except Exception as e:
        raise MDError(f"the integrator could not be set up ({e})") from e

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    def record() -> None:
        step = int(dyn.nsteps)
        try:
            epot = float(atoms.get_potential_energy())
            ekin = float(atoms.get_kinetic_energy())
        except Exception as e:  # a potential that blew up
            raise MDError(f"the run stopped at step {step}: {e}") from e
        temperature = float(atoms.get_temperature())
        report.steps_done = step
        report.times.append(step * s.timestep / 1000.0)
        report.temperatures.append(temperature)
        report.potential.append(epot)
        report.kinetic.append(ekin)
        if atoms.pbc.all():
            report.volumes.append(float(atoms.get_volume()))
        frame = atoms.copy()
        forces = atoms.get_forces(apply_constraint=False)
        frame.calc = SinglePointCalculator(frame, energy=epot, forces=forces)
        frame.info = {k: v for k, v in atoms.info.items() if np.isscalar(v)}
        frame.info.update(time=step * s.timestep, step=step, temperature=temperature,
                          kinetic_energy=ekin)  # fmt: skip
        write(path, frame, format="extxyz", append=True)
        report.frames += 1
        if frame_callback is not None:
            frame_callback(report)
        if progress is not None:
            progress(step, s.steps)

    dyn.attach(record, interval=s.interval)
    try:
        dyn.run(s.steps)  # ASE calls the observers once before the first step too
    except Cancelled:
        report.stopped = True
    except MDError:
        raise
    except Exception as e:
        raise MDError(f"the run stopped at step {report.steps_done}: {e}") from e
    _check(report)
    return report


def _check(report: MDReport) -> None:
    s = report.settings
    if len(report.temperatures) < 5:
        return
    t, spread = report.mean_temperature, report.temperature_spread
    if s.ensemble != "nve" and s.temperature > 0:
        # the expected spread of an N-atom canonical temperature is T * sqrt(2 / 3N)
        expected = s.temperature * np.sqrt(2.0 / (3.0 * max(report.n_atoms, 1)))
        if abs(t - s.temperature) > max(3 * expected, 0.1 * s.temperature):
            report.notes.append(
                f"the temperature settled at {t:.0f} K, not {s.temperature:g} K: run "
                "longer, or couple the thermostat more strongly"
            )
    if s.ensemble == "nve":
        drift = abs(report.drift_per_atom_ps) * 1000
        if drift > 10:
            report.notes.append(
                f"the total energy drifted {drift:.1f} meV/atom/ps: the timestep is too "
                "long for this potential and temperature"
            )
    if spread == 0 and s.temperature > 0:
        report.notes.append("the temperature never moved: check that the atoms are free")
