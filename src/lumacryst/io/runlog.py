"""What a run printed as it went: energy, temperature, pressure against time (M12).

A trajectory says where the atoms were; the run log says whether the run was any good.
Three things are read from it and they answer different questions:

* **energy** — is the simulation conserving what it should? A drifting total energy in
  a microcanonical run means the timestep is too long, and no amount of analysis of
  the positions will reveal that.
* **temperature** — has the system equilibrated, and about what mean? The frames
  before it settles should not be in any average.
* **pressure and volume** — is the cell converged, in a run that relaxes it?

Three formats are read, because between them they cover most of what people run:
VASP's OSZICAR (through pymatgen), a LAMMPS log's thermo table, and the ``info``
dictionary of an extended-XYZ or ASE trajectory. Each returns the same thing — named
series over steps — so the plot does not care where the numbers came from.

The LAMMPS log is the fiddly one: a log holds several runs, each with its own thermo
header, and warnings and timing lines are interleaved with the numbers. Columns are
matched by name across runs so a restart continues the same series rather than
starting a new one, and anything that is not a complete numeric row of the right width
is skipped rather than guessed at.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: Column names we recognise, mapped onto what we call them, with their units.
KNOWN = {
    "step": ("Step", ""),
    "time": ("Time", "ps"),
    "temp": ("Temperature", "K"),
    "t": ("Temperature", "K"),
    "press": ("Pressure", "bar"),
    "pe": ("Potential energy", "eV"),
    "poteng": ("Potential energy", "eV"),  # LAMMPS's own header for pe
    "ke": ("Kinetic energy", "eV"),
    "kineng": ("Kinetic energy", "eV"),
    "etotal": ("Total energy", "eV"),
    "toteng": ("Total energy", "eV"),
    "e0": ("Energy (sigma->0)", "eV"),
    "ek": ("Kinetic energy", "eV"),
    "f": ("Free energy", "eV"),
    "e": ("Energy", "eV"),
    "de": ("Energy change", "eV"),
    "volume": ("Volume", "Å³"),
    "density": ("Density", "g/cm³"),
    "enthalpy": ("Enthalpy", "eV"),
    "sp": ("Nose potential", "eV"),
    "sk": ("Nose kinetic", "eV"),
    "mag": ("Magnetisation", "μB"),
}
#: A LAMMPS thermo header starts with this column.
LAMMPS_FIRST = "step"


class RunLogError(Exception):
    """Raised when a log cannot be read, with the reason in words."""


@dataclass
class Series:
    """One column of a run log."""

    name: str
    values: np.ndarray
    units: str = ""

    def label(self) -> str:
        return f"{self.name} ({self.units})" if self.units else self.name

    def describe(self) -> str:
        values = np.asarray(self.values, float)
        finite = values[np.isfinite(values)]
        if not finite.size:
            return f"{self.name}: nothing to report"
        drift = float(finite[-1] - finite[0])
        return (
            f"{self.name}: {finite.mean():.6g} ± {finite.std():.3g} "
            f"(from {finite[0]:.6g} to {finite[-1]:.6g}, drift {drift:+.3g}) {self.units}"
        )

    def __len__(self) -> int:
        return len(self.values)


@dataclass
class RunLog:
    """The series a run printed, and where they came from."""

    series: dict[str, Series] = field(default_factory=dict)
    source: str = ""
    kind: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return list(self.series)

    @property
    def steps(self) -> np.ndarray:
        for key in ("Step", "Time"):
            if key in self.series:
                return np.asarray(self.series[key].values, float)
        first = next(iter(self.series.values()), None)
        return np.arange(len(first)) if first is not None else np.zeros(0)

    def __len__(self) -> int:
        first = next(iter(self.series.values()), None)
        return len(first) if first is not None else 0

    def describe(self) -> str:
        if not self.series:
            return f"{self.source}: nothing to plot"
        return (
            f"{self.kind} log, {len(self)} steps, "
            f"{len(self.series)} series: {', '.join(self.names)}"
        )


def _named(column: str) -> tuple[str, str]:
    key = column.strip().lower().lstrip("-")
    if key in KNOWN:
        return KNOWN[key]
    return column.strip(), ""


def read(path: str | Path) -> RunLog:
    """Read a run log, working out what it is from its name and its first lines."""
    path = Path(path)
    if not path.exists():
        raise RunLogError(f"{path.name} does not exist")
    if path.stat().st_size == 0:
        raise RunLogError(f"{path.name} is empty")
    name = path.name.lower()
    if "oszicar" in name:
        return read_oszicar(path)
    if name.startswith("log") or name.endswith(".log") or "lammps" in name:
        return read_lammps_log(path)
    head = _head(path)
    if "LAMMPS" in head or re.search(r"^\s*Step\s", head, re.MULTILINE):
        return read_lammps_log(path)
    if re.search(r"^\s*N\s+E\s", head, re.MULTILINE) or "F= " in head:
        return read_oszicar(path)
    raise RunLogError(
        f"{path.name} is not a run log we recognise. Open a VASP OSZICAR, a LAMMPS log, "
        "or a trajectory whose frames carry energies."
    )


def _head(path: Path, lines: int = 60) -> str:
    with path.open("r", errors="replace") as handle:
        return "".join(next(handle, "") for _ in range(lines))


def read_oszicar(path: str | Path) -> RunLog:
    """VASP's OSZICAR: one row per ionic step, through pymatgen's parser."""
    from pymatgen.io.vasp.outputs import Oszicar

    path = Path(path)
    try:
        parsed = Oszicar(str(path))
    except Exception as error:
        raise RunLogError(f"{path.name} could not be read as an OSZICAR: {error}") from error
    steps = list(getattr(parsed, "ionic_steps", []) or [])
    if not steps:
        raise RunLogError(f"{path.name} has no ionic steps in it")
    columns: dict[str, list[float]] = {}
    for index, step in enumerate(steps):
        for key, value in step.items():
            if isinstance(value, int | float):
                columns.setdefault(key, [float("nan")] * index).append(float(value))
        for values in columns.values():
            if len(values) < index + 1:
                values.append(float("nan"))  # a column this step did not print
    out = RunLog(source=path.name, kind="VASP")
    out.series["Step"] = Series("Step", np.arange(1, len(steps) + 1, dtype=float))
    for key, values in columns.items():
        name, units = _named(key)
        out.series.setdefault(name, Series(name, np.asarray(values, float), units))
    return out


def read_lammps_log(path: str | Path) -> RunLog:
    """A LAMMPS log's thermo table, across however many runs it holds."""
    path = Path(path)
    header: list[str] | None = None
    columns: dict[str, list[float]] = {}
    runs = 0
    skipped = 0
    with path.open("r", errors="replace") as handle:
        for line in handle:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0].lower() == LAMMPS_FIRST and len(tokens) > 1:
                header = tokens
                runs += 1
                for column in tokens:
                    columns.setdefault(column, [])
                continue
            if header is None:
                continue
            if len(tokens) != len(header):
                header = None if tokens[0].lower().startswith("loop") else header
                continue
            try:
                values = [float(token) for token in tokens]
            except ValueError:
                skipped += 1
                header = None if tokens[0] in ("Loop", "WARNING:") else header
                continue
            for column, value in zip(header, values, strict=True):
                columns[column].append(value)
    if not columns or not any(columns.values()):
        raise RunLogError(
            f"{path.name} has no thermo table in it. A LAMMPS log needs a run with "
            "thermo output for there to be anything to plot."
        )
    length = max(len(v) for v in columns.values())
    out = RunLog(source=path.name, kind="LAMMPS")
    for column, values in columns.items():
        if len(values) != length:
            continue  # a column that only some runs printed
        name, units = _named(column)
        out.series[name] = Series(name, np.asarray(values, float), units)
    if runs > 1:
        out.warnings.append(f"The log holds {runs} runs; their thermo rows are joined.")
    if skipped:
        out.warnings.append(f"{skipped} line(s) that were not complete numeric rows were skipped.")
    return out


def from_trajectory(reader, limit: int = 100_000) -> RunLog:
    """Energies and temperatures out of a trajectory's own frames.

    Extended XYZ and ASE trajectories carry ``energy``, ``temperature`` and friends in
    each frame's ``info``; a trajectory written by an MD code is often the only record
    of the run that survives.
    """
    count = min(len(reader), int(limit))
    if count == 0:
        raise RunLogError("the trajectory has no frames")
    columns: dict[str, list[float]] = {}
    times: list[float] = []
    for index in range(count):
        atoms = reader[index]
        info = dict(getattr(atoms, "info", {}) or {})
        # The readers follow ASE and put a frame's energy on its calculator, not in
        # ``info``; without this an extended-XYZ run with energies showed none.
        results = getattr(getattr(atoms, "calc", None), "results", None) or {}
        scalars = {k: v for k, v in results.items() if np.ndim(v) == 0 and k not in info}
        for key, value in {**info, **scalars}.items():
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, int | float) and not isinstance(value, bool):
                columns.setdefault(key, [float("nan")] * index).append(float(value))
        try:
            columns.setdefault("temperature", [float("nan")] * index).append(
                float(atoms.get_temperature()) if atoms.has("momenta") else float("nan")
            )
        except Exception:  # a frame with no masses
            columns.setdefault("temperature", []).append(float("nan"))
        times.append(float(info.get("time", index)))
        for values in columns.values():
            if len(values) < index + 1:
                values.append(float("nan"))
    out = RunLog(source=getattr(reader, "path", "trajectory").__str__(), kind="Trajectory")
    out.series["Step"] = Series("Step", np.arange(count, dtype=float))
    if any(abs(t - i) > 1e-12 for i, t in enumerate(times)):
        out.series["Time"] = Series("Time", np.asarray(times, float), "fs")
    for key, values in columns.items():
        array = np.asarray(values, float)
        if np.all(np.isnan(array)):
            continue
        name, units = _named(key)
        out.series.setdefault(name, Series(name, array, units))
    if len(out.series) <= 1:
        raise RunLogError(
            "these frames carry no energies or temperatures, so there is nothing to "
            "plot against time. Open the run's OSZICAR or LAMMPS log instead."
        )
    return out
