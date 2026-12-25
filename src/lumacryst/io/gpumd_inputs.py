"""GPUMD runs for the same tasks as LAMMPS Inputs (R57).

Dynamics → LAMMPS Inputs, with *Program: GPUMD*, writes a folder GPUMD runs as it
stands for a trained NEP model: ``model.xyz`` (the structure), ``run.in`` (the
run), ``make_curve.py`` for the tests, and, if asked, a job script for one GPU. The
tasks and their settings are those of the LAMMPS writer (:mod:`lumacryst.io.
lammps_inputs`), in GPUMD's own keywords as its manual (gpumd.org, read 25 Dec
2026) gives them:

* **minimise**: ``minimize fire <force tolerance> <steps>``, with the box relaxed
  (``1``), hydrostatically for "iso" (``1 1``); GPUMD relaxes the box to zero stress
  only. The relaxed structure is written by a run of one step with time step 0;
* **NVT** ``ensemble nvt_nhc T T 100`` (a Nosé–Hoover chain, coupling time 100
  steps), **NPT** ``ensemble npt_scr T T 100 p … C … 1000`` (stochastic cell
  rescaling, 1000 steps; C are rough elastic constants in GPa, which the manual says
  need only the right order of magnitude), **NVE** ``ensemble nve``;
* a **tensile test**: equilibrated at the temperature and pressure, then
  ``deform <component> <Å per step>`` along one axis, the increment being the strain
  rate times the time step times the starting length, so the engineering strain
  grows at the rate asked. The sides are kept at the pressure (``npt_scr`` with
  three pressures, as the manual's tensile example) or held (``nvt_nhc``);
* a **shear test**: ``deform xy`` (or xz, yz) under ``nvt_nhc``: the tilt
  component of the box grows by the strain rate times the time step times the
  length across, as in the LAMMPS test.

GPUMD writes ``thermo.out``: temperature, kinetic and potential energy, the six
pressure components in GPa and the nine box components. ``make_curve.py`` (Python
3, no packages) and :func:`curve` turn it into ``stress_strain.txt``: engineering
strain against the stress along the load, stress being minus pressure, as in LAMMPS.

Held atoms (Edit → Fix Atoms) are group 1 of grouping method 0 in ``model.xyz`` and
are kept still by ``fix 0 1`` in every run. Frames are written by ``dump_xyz`` in
extended XYZ, which LumaCryst opens. Nothing here runs GPUMD, which needs an NVIDIA
GPU: the inputs are checked against the manual's grammar and against the LAMMPS
writer for the same task (``validation/gpumd_inputs.py``), and are done when one of
the owner's cluster runs per task agrees with the same task in LAMMPS.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from lumacryst.io.lammps_inputs import (
    AXES,
    JOB_NAME,
    PLANES,
    LammpsInputError,
    LammpsInputs,
    LammpsSettings,
    held_atoms,
    periodic,
    steps_of,
    tilts,
)

MODEL_NAME = "model.xyz"
RUN_NAME = "run.in"
CURVE_SCRIPT = "make_curve.py"
CURVE_NAME = "stress_strain.txt"
FRAMES_NAME = "movie.xyz"
FINAL_NAME = "final.xyz"
#: Rough elastic constant for the barostat (GPa): the manual asks only the order of
#: magnitude, which this is for metals and most covalent solids.
ROUGH_MODULUS = 100.0
T_COUP = 100  # thermostat coupling, in time steps (the manual's suggestion)
P_COUP = 1000  # barostat coupling, in time steps (the manual's suggestion)


def _velocity_units() -> float:
    """ASE velocities (Å per ASE time unit) to Å/fs: one fs is units.fs time units."""
    from ase import units

    return float(units.fs)


def check(atoms, settings: LammpsSettings) -> list[str]:
    """Raise LammpsInputError when GPUMD cannot run this; else notes about it."""
    from lumacryst.io.lammps_inputs import check as lammps_check

    s = settings
    if s.pair_style != "nep":
        raise LammpsInputError("GPUMD runs a NEP model: choose NEP as the potential and "
                               "give the model file (nep.txt)")  # fmt: skip
    notes = [n for n in lammps_check(atoms, replace(s, pair_style="nep"))
             if "shrink-wrapped" not in n and "fix setforce" not in n]  # fmt: skip
    dims = periodic(atoms)
    orthogonal = all(abs(t) < 1e-8 for t in tilts(atoms))
    if s.task == "minimise" and s.relax_cell:
        if abs(s.pressure) > 1e-12:
            raise LammpsInputError("GPUMD relaxes the box to zero stress only: set the "
                                   "pressure to 0, or relax at a pressure in LAMMPS")  # fmt: skip
        if s.cell_freedom == "iso" and not all(dims):
            raise LammpsInputError("a hydrostatic box relaxation needs every direction "
                                   "periodic")  # fmt: skip
    if s.task == "npt":
        if s.barostat == "iso" and not (all(dims) and orthogonal):
            raise LammpsInputError("GPUMD's isotropic barostat needs an orthogonal box, "
                                   "periodic in every direction: choose Aniso")  # fmt: skip
        if s.barostat == "aniso" and not orthogonal:
            raise LammpsInputError("GPUMD's three-pressure barostat needs an orthogonal box: "
                                   "choose Triclinic")  # fmt: skip
        if s.barostat == "tri" and not all(dims):
            raise LammpsInputError("GPUMD's triclinic barostat needs every direction periodic")
    if s.task == "tensile" and not orthogonal:
        raise LammpsInputError("GPUMD stretches an orthogonal box with the sides at a "
                               "pressure: make the cell orthogonal (Surface → Rectangular "
                               "Cell, or Orient Crystal)")  # fmt: skip
    if s.task == "shear" and s.equilibrate and any(dims) and not orthogonal and not all(dims):
        raise LammpsInputError("equilibrating a tilted box needs every direction periodic "
                               "(GPUMD's six-pressure barostat)")  # fmt: skip
    held = held_atoms(atoms)
    if held:
        notes.append(f"{len(held)} held atoms: group 1 of method 0, kept still by fix 0 1")
        notes.append("held atoms count in GPUMD's temperature, so it reads a little low")
    if not all(dims):
        where = ", ".join(a for a, d in zip(AXES, dims, strict=True) if not d)
        notes.append(f"not periodic along {where}: model.xyz says so (pbc), and GPUMD "
                     "leaves those directions free")  # fmt: skip
    if s.task in ("npt", "tensile"):
        notes.append(f"the barostat's elastic constants are a rough {ROUGH_MODULUS:g} GPa: "
                     "GPUMD needs only their order of magnitude")  # fmt: skip
    if s.task == "shear":
        notes.append("deform xy changes the x component of b (the xy tilt): check the sign "
                     "of the curve against the same test in LAMMPS on the first run")  # fmt: skip
    return notes


def model_text(atoms, velocities: bool) -> str:
    """``model.xyz``: species, positions, masses, velocities (Å/fs) if kept, and a
    group (1 for held atoms) when any atom is held."""
    held = set(held_atoms(atoms))
    cell = atoms.cell.array
    pbc = " ".join("T" if p else "F" for p in periodic(atoms))
    props = "species:S:1:pos:R:3:mass:R:1"
    if velocities:
        props += ":vel:R:3"
    if held:
        props += ":group:I:1"
    lattice = " ".join(f"{x:.10f}" for x in cell.ravel())
    # capitalised as ASE (and so LumaCryst) reads them; GPUMD takes either case
    lines = [str(len(atoms)), f'pbc="{pbc}" Lattice="{lattice}" Properties={props}']
    v = atoms.get_velocities() * _velocity_units() if velocities else None
    masses = atoms.get_masses()
    for k, (symbol, r) in enumerate(zip(atoms.get_chemical_symbols(), atoms.positions,
                                        strict=True)):  # fmt: skip
        row = f"{symbol} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f} {masses[k]:.6f}"
        if v is not None:
            row += f" {v[k, 0]:.10e} {v[k, 1]:.10e} {v[k, 2]:.10e}"
        if held:
            row += f" {1 if k in held else 0}"
        lines.append(row)
    return "\n".join(lines) + "\n"


def _pressures(s: LammpsSettings, kind: str) -> str:
    """The pressure part of an npt_scr line: iso, three, or six components."""
    p, c = f"{s.pressure:g}", f"{ROUGH_MODULUS:g}"
    if kind == "iso":
        return f"{p} {c} {P_COUP}"
    if kind == "aniso":
        return f"{p} {p} {p} {c} {c} {c} {P_COUP}"
    return f"{p} {p} {p} 0 0 0 {c} {c} {c} {c} {c} {c} {P_COUP}"


def _block(ensemble: str, steps: int, s: LammpsSettings, held: bool, extra=(),
           frames: bool = True, dt: float | None = None,
           thermo: bool = True) -> list[str]:  # fmt: skip
    """One run: GPUMD's settings do not all carry over from one run to the next
    (fix and dump_xyz do not), so each block states them all."""
    lines = [f"ensemble      {ensemble}", f"time_step     {s.timestep_fs if dt is None else dt:g}"]
    if held:
        lines.append("fix           0 1")
    lines += list(extra)
    if thermo:
        lines.append(f"dump_thermo   {max(1, int(s.thermo_every))}")
    if frames and s.dump_every > 0:
        every = max(1, round(s.dump_every * 1000.0 / s.timestep_fs))
        lines.append(f"dump_xyz      {every} {FRAMES_NAME}")
    lines.append(f"run           {int(steps)}")
    return lines


def script(atoms, settings: LammpsSettings) -> str:
    """``run.in`` for ``atoms`` and ``settings``."""
    s = settings
    check(atoms, s)
    model = s.potential.split()[0] if s.potential.split() else "nep.txt"
    held = bool(held_atoms(atoms))
    temp = f"{s.temperature:g} {s.temperature:g} {T_COUP}"
    lines = [f"# {s.task}, written by LumaCryst (Dynamics -> LAMMPS Inputs, GPUMD).",
             f"potential     {model}"]  # fmt: skip
    if s.task == "minimise":
        box = ""
        if s.relax_cell:
            box = " 1 1" if s.cell_freedom == "iso" else " 1"
        tolerance, steps = f"{s.force_tolerance:g}", int(s.max_iterations)
        lines += ["", "# ---- minimisation (FIRE; the box only with FIRE)",
                  f"minimize      fire {tolerance} {steps}{box}"]  # fmt: skip
    else:
        keep = s.keep_velocities and _has_velocities(atoms)
        if keep:
            lines.append("# the velocities are those in model.xyz")
        else:
            lines.append(f"velocity      {max(s.temperature, 0.0):g} seed {int(s.seed)}")
        eq, main = steps_of(s)
        lines.append("")
        if s.task == "nvt":
            lines += _block(f"nvt_nhc {temp}", main, s, held)
        elif s.task == "nve":
            lines += _block("nve", main, s, held)
        elif s.task == "npt":
            lines += _block(f"npt_scr {temp} {_pressures(s, s.barostat)}", main, s, held)
        else:
            lines += _test_blocks(atoms, s, temp, held, eq, main)
    lines += ["", "# ---- the structure at the end, written by one step of zero length",
              *_block("nve", 1, s, held, extra=[f"dump_xyz      1 {FINAL_NAME}"], frames=False,
                      dt=0.0, thermo=False)]  # fmt: skip
    return "\n".join(lines) + "\n"


def _test_blocks(atoms, s, temp, held, eq, main) -> list[str]:
    dims = periodic(atoms)
    dt_s = s.timestep_fs * 1.0e-15
    lines: list[str] = []
    if eq:
        lines += ["# ---- equilibrated at the temperature and pressure"]
        if any(dims):
            orthogonal = all(abs(t) < 1e-8 for t in tilts(atoms))
            kind = "aniso" if orthogonal else "tri"  # a tilted box: six pressures
            lines += _block(f"npt_scr {temp} {_pressures(s, kind)}", eq, s, held,
                            frames=False)  # fmt: skip
        else:
            lines += _block(f"nvt_nhc {temp}", eq, s, held, frames=False)
        lines.append("")
    cell = atoms.cell.array
    if s.task == "tensile":
        k = AXES.index(s.axis)
        length = float(np.linalg.norm(cell[k]))
        per_step = s.strain_rate * dt_s * length
        lines.append(f"# ---- stretched along {s.axis} at {s.strain_rate:g} /s (starting "
                     f"length {length:.4f} Å) to a strain of {s.max_strain:g}")  # fmt: skip
        sides = [a for i, a in enumerate(AXES) if i != k and dims[i]]
        ensemble = (f"npt_scr {temp} {_pressures(s, 'aniso')}" if s.sides_free and sides
                    else f"nvt_nhc {temp}")  # fmt: skip
        lines += _block(ensemble, main, s, held,
                        extra=[f"deform        {s.axis}{s.axis} {per_step:.10g}"])  # fmt: skip
    else:
        _tilt, across, _component, _need = PLANES[s.plane]
        k = {"ly": 1, "lz": 2}[across]
        length = float(np.linalg.norm(cell[k]))
        per_step = s.strain_rate * dt_s * length
        lines.append(f"# ---- sheared in {s.plane} at {s.strain_rate:g} /s (length across "
                     f"{length:.4f} Å) to a strain of {s.max_strain:g}")  # fmt: skip
        lines += _block(f"nvt_nhc {temp}", main, s, held,
                        extra=[f"deform        {s.plane} {per_step:.10g}"])  # fmt: skip
    return lines


def _has_velocities(atoms) -> bool:
    v = atoms.get_velocities()
    return v is not None and bool(np.any(np.abs(v) > 0))


# ------------------------------------------------------------------ the curve
#: Columns of thermo.out (gpumd.org, output files: thermo.out).
THERMO_COLUMNS = ("T", "K", "U", "Pxx", "Pyy", "Pzz", "Pyz", "Pxz", "Pxy",
                  "ax", "ay", "az", "bx", "by", "bz", "cx", "cy", "cz")  # fmt: skip


def load_of(settings: LammpsSettings) -> tuple[str, str, str]:
    """(pressure column, box column that grows, box column it is divided by)."""
    if settings.task == "tensile":
        a = settings.axis
        box = {"x": "ax", "y": "by", "z": "cz"}[a]
        return f"P{a}{a}", box, box
    grows = {"xy": "bx", "xz": "cx", "yz": "cy"}[settings.plane]
    across = {"xy": "by", "xz": "cz", "yz": "cz"}[settings.plane]
    return f"P{settings.plane}", grows, across


def curve(thermo, settings: LammpsSettings, skip: int = 0) -> np.ndarray:
    """(strain, stress in GPa) rows from ``thermo.out`` (a path or an array of its
    rows) for a test; ``skip`` drops the equilibration's rows."""
    rows = np.loadtxt(thermo, ndmin=2) if not isinstance(thermo, np.ndarray) else thermo
    rows = rows[skip:]
    if rows.shape[1] < len(THERMO_COLUMNS):
        raise LammpsInputError("thermo.out has fewer columns than GPUMD writes")
    col = {name: k for k, name in enumerate(THERMO_COLUMNS)}
    pressure, grows, across = load_of(settings)
    start_g, start_a = rows[0, col[grows]], rows[0, col[across]]
    strain = (rows[:, col[grows]] - start_g) / start_a
    return np.column_stack([strain, -rows[:, col[pressure]]])


def curve_script(settings: LammpsSettings, skip: int) -> str:
    """``make_curve.py``: thermo.out to stress_strain.txt on the cluster, Python 3
    and nothing else."""
    pressure, grows, across = load_of(settings)
    col = {name: k for k, name in enumerate(THERMO_COLUMNS)}
    return f'''"""thermo.out -> {CURVE_NAME}: engineering strain and the stress along the
load in GPa (minus GPUMD's pressure {pressure}), written by LumaCryst (R57).
Run it in this folder after GPUMD has finished: python3 {CURVE_SCRIPT}"""

rows = [line.split() for line in open("thermo.out") if line.strip()]
rows = rows[{int(skip)}:]  # the equilibration, written before the load
g0, a0 = float(rows[0][{col[grows]}]), float(rows[0][{col[across]}])
with open("{CURVE_NAME}", "w") as out:
    out.write("# engineering strain, stress along the load (GPa)\\n# strain stress_GPa\\n")
    for row in rows:
        strain = (float(row[{col[grows]}]) - g0) / a0
        out.write(f"{{strain:.8f}} {{-float(row[{col[pressure]}]):.8f}}\\n")
'''


# ------------------------------------------------------------------ writing
def write(atoms, folder, settings: LammpsSettings, job=None) -> LammpsInputs:
    """Write model.xyz, run.in, make_curve.py for a test, and job.sh (one GPU)."""
    s = settings
    notes = list(s.notes) + check(atoms, s)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    keep = s.task != "minimise" and s.keep_velocities and _has_velocities(atoms)
    files = []
    model_path = folder / MODEL_NAME
    model_path.write_text(model_text(atoms, keep), encoding="utf-8", newline="\n")
    run_path = folder / RUN_NAME
    run_path.write_text(script(atoms, s), encoding="utf-8", newline="\n")
    files += [model_path, run_path]
    eq, main = steps_of(s)
    if s.task in ("tensile", "shear"):
        every = max(1, int(s.thermo_every))
        skip = math.ceil(eq / every) if eq else 0
        path = folder / CURVE_SCRIPT
        path.write_text(curve_script(s, skip), encoding="utf-8", newline="\n")
        files.append(path)
        notes.append(f"after the run, python3 {CURVE_SCRIPT} writes {CURVE_NAME}")
    if job is not None:
        from lumacryst.io import jobscripts

        spec = replace(job, code="custom", command="gpumd", nodes=1, tasks_per_node=1,
                       gpus_per_node=max(1, job.gpus_per_node))  # fmt: skip
        try:
            notes += [n for n in jobscripts.check(spec) if "custom" not in n.lower()]
        except jobscripts.JobScriptError as error:
            raise LammpsInputError(f"job script: {error}") from error
        files.append(jobscripts.write(spec, folder / JOB_NAME))
    model = s.potential.split()[0] if s.potential.split() else "nep.txt"
    if not (folder / model).exists() and not Path(model).is_absolute():
        notes.append(f"copy {model} into the folder")
    return LammpsInputs(folder=folder, files=files, steps=eq + main, notes=notes)
