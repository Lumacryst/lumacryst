"""Run folders and results of the computational potentiostat (R44).

:func:`write_run` writes everything a cluster needs to run the potentiostat of
Surendralal et al. (Phys. Rev. Lett. 120, 246801, 2018) with VASP: the cell
(:mod:`lumacryst.builders.potentiostat_cell`), POTCAR.base from the user's own
library (the Ne valence is changed by the controller, segment by segment, never in
the library), an INCAR template with the paper's settings (Supplemental Material:
PBE, 500 eV, Fermi smearing of 0.1 eV, EDIFF 1e-6 for MD, 1 fs, 450 K, Γ point, dipole
correction in the vacuum), the controller ``potentiostat.py`` (Python 3.8+ and NumPy;
LumaCryst need not be installed there) and, if asked for, a batch script.

:func:`read_run` reads what the controller wrote: the voltage and the charge against
time (the paper's Fig. 3), the current, and the trajectory of every segment.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.builders.potentiostat_cell import E_OVER_EPS0, PotentiostatCell

DRIVER = Path(__file__).with_name("potentiostat_driver.py")
E_CHARGE = 1.602176634e-19


class PotentiostatError(ValueError):
    """The run cannot be written or read as asked."""


@dataclass
class PotentiostatSettings:
    # what the potential does: "constant" (reached in ramp_step steps), "sweep", "table"
    kind: str = "constant"
    target: float = 1.0  # V, metal against the Ne electrode (positive: anodic)
    ramp_step: float = 0.17  # V per every_ps towards a constant target (paper: 0.15-0.20)
    start: float = 0.86  # sweep, as in the paper
    step: float = 0.17
    stop: float | None = None
    every_ps: float = 5.0
    table: list[tuple[float, float]] = field(default_factory=list)  # (ps, V)
    hold_ps: float = 1.0  # at q = 0 first: the open-circuit voltage
    total_ps: float = 50.0
    steps_per_segment: int = 250
    timestep_fs: float = 1.0
    temperature: float = 450.0
    encut: float = 500.0
    sigma: float = 0.1
    ediff: float = 1e-6
    spin: bool = False
    gain: float | None = None  # e/V; None: learnt from the cell's response
    damping: float = 0.8
    du_max: float = 0.3  # V: the most error corrected at once
    dq_max: float | None = None  # e per segment, if a hard limit is wanted
    average_skip: float = 0.2  # share of each segment left out of <U> after a change of q
    vasp_command: str = "srun vasp_gam"
    keep: str = "small"  # "small": XDATCAR, OSZICAR per segment; "all": also OUTCAR, LOCPOT
    extra_incar: str = ""

    def schedule(self) -> dict:
        if self.kind == "sweep":
            s = {"kind": "sweep", "start": self.start, "step": self.step,
                 "every_ps": self.every_ps}  # fmt: skip
            if self.stop is not None:
                s["stop"] = self.stop
        elif self.kind == "table":
            if not self.table:
                raise PotentiostatError("the table of times and voltages is empty")
            s = {"kind": "table", "points": [list(map(float, p)) for p in self.table]}
        elif self.kind == "constant":
            s = {"kind": "constant", "target": self.target, "ramp_step": self.ramp_step,
                 "every_ps": self.every_ps}  # fmt: skip
        else:
            raise PotentiostatError(f"unknown kind of target {self.kind!r}")
        s["hold_ps"] = self.hold_ps
        return s


def parse_table(text: str) -> list[tuple[float, float]]:
    """``"0 0.5; 5 1.0; 10 1.5"`` (ps and V pairs) as a list."""
    out = []
    for part in text.replace(",", ";").replace("\n", ";").split(";"):
        words = part.split()
        if not words:
            continue
        if len(words) != 2:
            raise PotentiostatError(f"{part.strip()!r}: write a time in ps and a voltage")
        out.append((float(words[0]), float(words[1])))
    return sorted(out)


def incar_text(cell: PotentiostatCell, s: PotentiostatSettings, ncore: int | None = None,
               tasks: int | None = None) -> str:  # fmt: skip
    dipol = " ".join(f"{x:g}" for x in cell.dipol)
    lines = [
        "SYSTEM = LumaCryst potentiostat: "
        + cell.atoms.get_chemical_formula()
        + " (Ne counter electrode)",
        "# electronic (Surendralal et al. 2018, Supplemental Material)",
        f"ENCUT = {s.encut:g}",
        "PREC = Normal",
        "ISMEAR = -1        # Fermi smearing",
        f"SIGMA = {s.sigma:g}",
        f"EDIFF = {s.ediff:g}",
        "ALGO = Normal      # Davidson: sturdier than Fast in long MD of a metal and water",
        "LREAL = Auto",
        "NELM = 120",
        f"ISPIN = {2 if s.spin else 1}",
        "ISYM = 0",
        *(
            [
                f"NCORE = {ncore}          # cores sharing each band, for the job's {tasks} tasks "
                "(speed only)"
            ]
            if ncore
            else []
        ),
        "# molecular dynamics: NSW is set by potentiostat.py for each segment",
        "IBRION = 0",
        f"POTIM = {s.timestep_fs:g}",
        f"TEBEG = {s.temperature:g}",
        f"TEEND = {s.temperature:g}",
        "SMASS = 0          # Nose thermostat, period of 40 time steps",
        "# the dipole correction measures the voltage; its sheet is in the vacuum",
        "LDIPOL = .TRUE.",
        "IDIPOL = 3",
        f"DIPOL = {dipol}",
        "LVHAR = .TRUE.     # LOCPOT at each segment's end fixes the sign of the voltage",
        "LWAVE = .TRUE.",
        "LCHARG = .FALSE.",
        "# NELECT must not be set: VASP counts the electrons from the POTCARs, whose",
        "# Ne valence carries the electrode charge",
    ]
    if s.extra_incar.strip():
        lines += ["# added by hand", *s.extra_incar.strip().splitlines()]
    return "\n".join(lines) + "\n"


def settings_json(cell: PotentiostatCell, s: PotentiostatSettings) -> dict:
    return {
        "method": "Surendralal, Todorova, Finnis, Neugebauer, PRL 120, 246801 (2018)",
        "vasp_command": s.vasp_command,
        "steps_per_segment": s.steps_per_segment,
        "timestep_fs": s.timestep_fs,
        "total_ps": s.total_ps,
        "schedule": s.schedule(),
        "gain": s.gain,
        "damping": s.damping,
        "dq_max": s.dq_max,
        "du_max": s.du_max,
        "average_skip": s.average_skip,
        "capacitance0": cell.capacitance_estimate,
        # a first guess for the cell with its electrolyte: water screens the field, so
        # the cell holds several times the empty cell's charge per volt; learnt from
        # the run after a few segments
        "capacitance_guess": cell.capacitance_estimate * (1.0 if cell.empty else 4.0),
        "area": cell.area,
        "gap": cell.gap,
        "n_counter": cell.n_counter,
        "counter_element": "Ne",
        "zval0": 8.0,
        "sheet_frac": cell.sheet_frac,
        "keep": s.keep,
        "auto_flip": True,
    }


@dataclass
class Written:
    folder: Path
    files: list[Path]
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return "\n".join([f"Wrote {', '.join(p.name for p in self.files)} to {self.folder}",
                          *self.notes])  # fmt: skip


def write_run(cell: PotentiostatCell, folder, settings: PotentiostatSettings | None = None,
              library=None, potcar_set: str | None = None, job=None) -> Written:  # fmt: skip
    """The run folder. ``library`` is the user's POTCAR library (POTCAR.spec without);
    ``job`` a :class:`~lumacryst.io.jobscripts.JobSpec` for a batch script."""
    from dataclasses import replace

    from ase.io import write

    from lumacryst.io import potcar as pot
    from lumacryst.io import vasp_inputs as vi

    s = settings or PotentiostatSettings()
    if s.steps_per_segment < 10:
        raise PotentiostatError("a segment of fewer than 10 steps gives no average")
    if s.total_ps <= 0 or s.timestep_fs <= 0:
        raise PotentiostatError("the run's length and the time step must be positive")
    s.schedule()  # refuses an unusable target
    folder = Path(folder)
    if (folder / "state.json").is_file() or (folder / "potentiostat.csv").is_file():
        raise PotentiostatError(
            f"{folder} holds a potentiostat run already: choose an empty folder (the "
            "controller would carry the old run on)"
        )
    folder.mkdir(parents=True, exist_ok=True)
    atoms = cell.atoms
    symbols = atoms.get_chemical_symbols()
    elements = list(dict.fromkeys(symbols))
    if elements[-1] != "Ne" or symbols.count("Ne") != cell.n_counter:
        raise PotentiostatError("the Ne counter electrode must be the last species")
    files, notes = [], []
    write(folder / "POSCAR.initial", atoms, format="vasp", direct=True, sort=False)
    files.append(folder / "POSCAR.initial")
    choices = [vi.VaspSettings().symbol(e) for e in elements]
    choices[-1] = "Ne"  # the counter electrode is always the plain Ne POTCAR
    if library is not None:
        try:
            infos = pot.write_potcar(choices, library, potcar_set, folder / "POTCAR.base")
            files.append(folder / "POTCAR.base")
            zne = infos[-1].zval
            if zne is not None and abs(zne - 8.0) > 1e-6:
                raise PotentiostatError(f"the Ne POTCAR has ZVAL {zne:g}, not 8")
        except pot.PotcarError as error:
            notes.append(f"POTCAR.base could not be written ({error}); POTCAR.spec instead")
            library = None
    if library is None:
        pot.write_spec(choices, folder / "POTCAR.spec")
        files.append(folder / "POTCAR.spec")
        notes.append(
            "No POTCAR library is set (Electronic → VASP Inputs): put the "
            "POTCARs named in POTCAR.spec, in that order, into POTCAR.base "
            "before running"
        )
    ncore = tasks = None
    if job is not None and "NCORE" not in s.extra_incar.upper():
        # VASP's default (NCORE = 1) spreads every band over all the tasks, slow for a
        # cell of a few hundred atoms on a node or more; the training sets' rule (R01)
        from lumacryst.builders.training_set import ncore_for

        tasks = max(1, int(job.nodes) * int(job.tasks_per_node))
        ncore = ncore_for(tasks)
    _text(folder / "INCAR.template", incar_text(cell, s, ncore, tasks))
    _text(folder / "KPOINTS", "Gamma point only (Surendralal et al. 2018)\n0\nGamma\n1 1 1\n")
    _text(folder / "potentiostat.json", json.dumps(settings_json(cell, s), indent=2) + "\n")
    driver = DRIVER.read_text(encoding="utf-8")
    _text(folder / "potentiostat.py", driver)
    (folder / "potentiostat.py").chmod(0o755)
    files += [folder / n for n in ("INCAR.template", "KPOINTS", "potentiostat.json",
                                   "potentiostat.py")]  # fmt: skip
    if job is not None:
        from lumacryst.io.jobscripts import launch_line, render

        vasp = replace(job, code="vasp", command=job.command or "vasp_gam")
        data = json.loads((folder / "potentiostat.json").read_text(encoding="utf-8"))
        data["vasp_command"] = launch_line(vasp)
        _text(folder / "potentiostat.json", json.dumps(data, indent=2) + "\n")
        controller = replace(
            job,
            code="custom",
            launcher="python3",
            command="potentiostat.py",
            name=job.name or "potentiostat",
        )
        _text(folder / "job.sh", render(controller))
        files.append(folder / "job.sh")
        notes.append(f"job.sh runs potentiostat.py, which starts VASP as "
                     f"'{data['vasp_command']}' for each segment; submit it again when it "
                     "stops at the wall time: the run carries on")  # fmt: skip
    segments = math.ceil(s.total_ps * 1000 / (s.steps_per_segment * s.timestep_fs))
    readme = [
        "Computational potentiostat (Surendralal et al., PRL 120, 246801, 2018)",
        cell.summary(),
        "",
        f"{segments} segments of {s.steps_per_segment} steps of {s.timestep_fs:g} fs "
        f"({s.total_ps:g} ps); the Ne charge is updated after each.",
        "Run:  python3 potentiostat.py   (python3 potentiostat.py --dry-run lists the "
        "targets). Needs NumPy.",
        "Equilibrate the electrolyte first (e.g. a short run at q = 0: the hold time does "
        "this), and raise the voltage in steps of 0.15-0.20 V every few ps, as the "
        "authors advise.",
        "Read the results in LumaCryst: Surface → Potentiostat → Read Run.",
        *notes,
    ]
    _text(folder / "README.txt", "\n".join(readme) + "\n")
    files.append(folder / "README.txt")
    return Written(folder, files, notes)


def _text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# ----------------------------------------------------------------------------- results
@dataclass
class Run:
    folder: Path
    t: np.ndarray  # ps, every MD step
    u: np.ndarray  # V
    target: np.ndarray  # V, NaN where held at q = 0
    q: np.ndarray  # e on the metal (the Ne layer holds -q)
    temperature: np.ndarray
    energy: np.ndarray
    segments: list[dict]
    area: float
    log: list[str] = field(default_factory=list)

    @property
    def current(self) -> tuple[np.ndarray, np.ndarray]:
        """(segment mid-times in ps, charge flowing per ps in e/ps): dq/dt between
        segments, the Faradaic current the potentiostat supplies."""
        if len(self.segments) < 2:
            return np.array([]), np.array([])
        t = np.array([0.5 * (r["t_start"] + r["t_end"]) for r in self.segments])
        q = np.array([r["q"] for r in self.segments])
        return 0.5 * (t[1:] + t[:-1]), np.diff(q) / np.diff(t)

    def current_density(self) -> np.ndarray:
        """The current in mA/cm² (e/ps over the face)."""
        _t, i = self.current
        return i * E_CHARGE * 1e12 / (self.area * 1e-16) * 1e3

    def summary(self) -> str:
        if not len(self.t):
            return "No finished segment yet."
        held = np.isnan(self.target)
        lines = [f"{len(self.segments)} segments, {self.t[-1]:.2f} ps "
                 f"({len(self.t)} MD steps)"]  # fmt: skip
        if held.any():
            lines.append(f"open circuit (q = 0): U = {self.u[held].mean():+.3f} V")
        for row in self.segments[-3:]:
            if row["target"] is None:
                continue
            lines.append(f"  {row['t_start']:.2f}-{row['t_end']:.2f} ps: <U> = "
                         f"{row['u_mean']:+.3f} ± {row['u_sem']:.3f} V for "
                         f"{row['target']:+.3f} V, q = {row['q']:+.4f} e")  # fmt: skip
        on = ~held
        if on.any():
            err = self.u[on] - self.target[on]
            lines.append(f"under control: instantaneous U scatters by {np.std(err):.2f} V "
                         "about the target (the solvent moves); the potentiostat holds "
                         "the average")  # fmt: skip
        if self.segments:
            last = self.segments[-1]
            lines.append(f"charge now {last['q'] + last['dq']:+.4f} e on Ne; the controller's "
                         f"gain {last['capacitance']:.4f} e/V (learnt from how U answered "
                         "changes of q; a gain, not a measured capacitance)")  # fmt: skip
        flips = [x for x in self.log if "flipped" in x]
        if flips:
            lines.append("The controller flipped the sign of U during the run: see "
                         "potentiostat.log")  # fmt: skip
        return "\n".join(lines)


def read_run(folder) -> Run:
    folder = Path(folder)
    settings_path = folder / "potentiostat.json"
    if not settings_path.is_file():
        raise PotentiostatError("no potentiostat.json here: choose the run folder")
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    steps_path = folder / "potentiostat_steps.csv"
    rows = []
    if steps_path.is_file():
        with open(steps_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    def col(name, empty=np.nan):
        return np.array([float(r[name]) if r.get(name) not in ("", None) else empty
                         for r in rows], float)  # fmt: skip

    segments = []
    if (folder / "potentiostat.csv").is_file():
        with open(folder / "potentiostat.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                segments.append({k: (None if v == "" else _number(v)) for k, v in r.items()})
    log = []
    if (folder / "potentiostat.log").is_file():
        log = (folder / "potentiostat.log").read_text(encoding="utf-8").splitlines()
    return Run(folder, col("t_ps"), col("U_V"), col("target_V"), col("q_e"), col("T_K"),
               col("E_eV"), segments, float(settings["area"]), log)  # fmt: skip


def _number(text: str):
    try:
        value = float(text)
    except ValueError:
        return text
    return int(value) if value.is_integer() and "." not in text and "e" not in text else value


def read_frames(folder, every: int = 1) -> tuple[list, np.ndarray]:
    """(frames, times in ps) of the run: every ``every``-th frame of each segment's
    XDATCAR, in order. A frame's time is its segment's start plus its step (XDATCAR
    holds every NBLOCK-th step, NBLOCK from the segment's INCAR)."""
    from ase.io import read

    folder = Path(folder)
    settings = json.loads((folder / "potentiostat.json").read_text(encoding="utf-8"))
    dt = float(settings["timestep_fs"]) / 1000.0
    starts = {}
    if (folder / "potentiostat.csv").is_file():
        with open(folder / "potentiostat.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                starts[int(float(r["segment"]))] = float(r["t_start"])
    frames, times = [], []
    for chunk in sorted((folder / "chunks").glob("[0-9][0-9][0-9][0-9]")):
        x = chunk / "XDATCAR"
        k = int(chunk.name)
        if not x.is_file() or k not in starts:
            continue
        try:
            got = read(x, index=":")
        except Exception:  # a cut segment
            continue
        nblock = 1
        incar = chunk / "INCAR"
        if incar.is_file():
            import re

            m = re.search(r"^\s*NBLOCK\s*=\s*(\d+)", incar.read_text(), re.M | re.I)
            nblock = int(m.group(1)) if m else 1
        for n in range(0, len(got), every):
            frames.append(got[n])
            times.append(starts[k] + (n + 1) * nblock * dt)
    return frames, np.array(times)


def plate_voltage(q: float, area: float, gap: float) -> float:
    """The voltage of an empty parallel-plate cell holding ±q (e) over ``area`` (Å²),
    ``gap`` (Å) apart: q d / (ε0 A)."""
    return q * gap * E_OVER_EPS0 / area
