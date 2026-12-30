"""LAMMPS inputs for everyday runs (R56).

Dynamics → LAMMPS Inputs writes a folder LAMMPS can run as it stands: the structure
as a data file, an input script for one of the common tasks, and, if asked, a batch
job script. The tasks are

* **minimise**: the atoms, and optionally the cell (``fix box/relax``) to a target
  pressure, with the energy and volume per atom printed at the end;
* **NVT, NPT and NVE** molecular dynamics, with Nosé–Hoover thermostat and
  barostat and the damping times the LAMMPS manual recommends (100 and 1000 steps);
* a **tensile test**: equilibrated at the temperature and pressure first, then
  stretched along one box axis at a constant engineering strain rate
  (``fix deform erate``), the sides either free (zero lateral stress, the usual
  uniaxial-stress test) or held (uniaxial strain);
* a **shear test**: simple shear of one tilt factor at a constant rate.

The tests write ``stress_strain.txt``: engineering strain against the stress
component along the load, in GPa (LAMMPS reports pressure in bar in metal units, and
stress is minus pressure). Every task ends with ``final.data`` and ``final.dump``;
MD runs also write frames to ``dump.lammpstrj``, with element names so the
trajectory opens in LumaCryst without asking which type is which.

The potential is any of the common many-body styles with its file, a trained MACE
or NEP model (R02), or lines typed by the user (pair styles with charges, hybrids,
anything else). Held atoms (Edit → Fix Atoms) are kept still with
``fix setforce`` and left out of the integrator. Directions the structure is not
periodic in become shrink-wrapped boundaries (``s``), so a slab keeps its vacuum.

The commands are standard LAMMPS as documented in its manual; the scripts are
checked by running them in LAMMPS (``validation/lammps_inputs.py``). Nothing here
runs LAMMPS.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCRIPT_NAME = "in.lammps"
DATA_NAME = "structure.data"
DUMP_NAME = "dump.lammpstrj"
#: Where a committee of DeePMD models writes how far their forces differ (R58).
DEVIATION_NAME = "model_devi.out"
CURVE_NAME = "stress_strain.txt"
JOB_NAME = "job.sh"

#: Tasks offered, with the label the window shows.
TASKS: dict[str, str] = {
    "minimise": "Energy minimisation",
    "nvt": "MD at constant temperature (NVT)",
    "npt": "MD at constant temperature and pressure (NPT)",
    "nve": "MD at constant energy (NVE)",
    "tensile": "Tensile test (constant strain rate)",
    "shear": "Shear test (constant strain rate)",
}

#: Potentials offered, with the label the window shows.
POTENTIALS: dict[str, str] = {
    "eam/alloy": "EAM, setfl file (eam/alloy)",
    "eam/fs": "EAM, Finnis-Sinclair file (eam/fs)",
    "eam": "EAM, one funcfl file per element (eam)",
    "meam": "MEAM (library file, then parameter file)",
    "tersoff": "Tersoff",
    "sw": "Stillinger-Weber",
    "mace": "MACE model (the -lammps.pt file)",
    "nep": "NEP model (nep.txt)",
    "deepmd": "DeePMD model (.pth or .pb; several give their deviation)",
    "custom": "Type the lines myself",
}

#: Styles whose one file covers every element on a ``pair_coeff * *`` line.
ONE_FILE = ("eam/alloy", "eam/fs", "tersoff", "sw")

CELL_FREEDOM = {"iso": "Same scaling in every direction",
                "aniso": "Each axis on its own",
                "tri": "Axes and angles (full cell)"}  # fmt: skip

AXES = ("x", "y", "z")
#: Shear planes: the tilt factor, the box length it is divided by, the stress, and
#: the two directions that must be periodic.
PLANES = {"xy": ("xy", "ly", "pxy", (0, 1)), "xz": ("xz", "lz", "pxz", (0, 2)),
          "yz": ("yz", "lz", "pyz", (1, 2))}  # fmt: skip

BAR_PER_GPA = 1.0e4
#: Points written to the stress-strain curve: one per this much strain.
CURVE_STEP = 5.0e-4


class LammpsInputError(ValueError):
    """The inputs cannot be written as asked."""


@dataclass
class LammpsSettings:
    """A LAMMPS run. Times in ps unless named otherwise, pressures in GPa."""

    task: str = "minimise"
    pair_style: str = "eam/alloy"
    potential: str = ""  # the file(s), as LAMMPS will find them
    custom_lines: str = ""  # pair_style, pair_coeff (and any kspace) lines
    elements: tuple[str, ...] = ()  # LAMMPS type order; empty: order of appearance
    # minimisation
    relax_cell: bool = False
    cell_freedom: str = "iso"
    force_tolerance: float = 1.0e-6  # eV/Å, the length of the whole force vector
    max_iterations: int = 10000
    # dynamics
    temperature: float = 300.0  # K
    pressure: float = 0.0  # GPa: box relaxation, NPT, and the sides in a test
    barostat: str = "iso"
    timestep_fs: float = 1.0
    run_time: float = 10.0
    equilibrate: float = 5.0  # before a test is loaded
    keep_velocities: bool = True  # use the structure's velocities when it has them
    seed: int = 12345
    thermo_every: int = 100  # steps
    dump_every: float = 0.1  # ps; 0 writes no frames
    # tests
    axis: str = "x"
    plane: str = "xy"
    strain_rate: float = 1.0e9  # per second
    max_strain: float = 0.2
    sides_free: bool = True  # tensile: zero lateral stress; else the sides are held
    #: "lammps", or "gpumd" for a NEP model in GPUMD (R57, io.gpumd_inputs)
    program: str = "lammps"
    notes: list[str] = field(default_factory=list)


@dataclass
class LammpsInputs:
    folder: Path
    files: list[Path]
    steps: int
    notes: list[str]

    def summary(self) -> str:
        names = ", ".join(p.name for p in self.files)
        lines = [f"Wrote {names} in {self.folder}"]
        if self.steps:
            lines.append(f"{self.steps:,} MD steps")
        return "\n".join(lines + self.notes)


# ------------------------------------------------------------------ the structure
def type_order(atoms, elements=()) -> list[str]:
    """LAMMPS type order: the one given (checked), else order of first appearance."""
    present = list(dict.fromkeys(atoms.get_chemical_symbols()))
    order = [str(e).strip() for e in elements if str(e).strip()]
    if not order:
        return present
    missing = [s for s in present if s not in order]
    if missing:
        raise LammpsInputError(f"the type order leaves out {', '.join(missing)}")
    if len(set(order)) != len(order):
        raise LammpsInputError("an element appears twice in the type order")
    return order


def periodic(atoms) -> tuple[bool, bool, bool]:
    """Which LAMMPS directions are periodic: x, y and z follow the cell vectors."""
    if atoms.cell.rank < 3:
        return (False, False, False)
    return tuple(bool(p) for p in atoms.pbc)


def boundary(atoms) -> str:
    return " ".join("p" if p else "s" for p in periodic(atoms))


def held_atoms(atoms) -> list[int]:
    """Indices (from 0) of the atoms a FixAtoms constraint holds."""
    from ase.constraints import FixAtoms

    held: set[int] = set()
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            held.update(int(i) for i in c.get_indices())
    return sorted(held)


def id_ranges(indices) -> str:
    """LAMMPS atom IDs (from 1) as ranges: ``1:40 55 60:70``."""
    ids = sorted(int(i) + 1 for i in indices)
    parts: list[str] = []
    start = prev = None
    for i in [*ids, None]:
        if i is not None and prev is not None and i == prev + 1:
            prev = i
            continue
        if start is not None:
            parts.append(str(start) if start == prev else f"{start}:{prev}")
        start = prev = i
    return " ".join(parts)


def _prism(atoms):
    from ase.calculators.lammps import Prism

    return Prism(atoms.cell.array, pbc=atoms.pbc, reduce_cell=all(periodic(atoms)))


def tilts(atoms) -> tuple[float, float, float]:
    """xy, xz, yz of the LAMMPS box the data file will hold."""
    if atoms.cell.rank < 3:
        return (0.0, 0.0, 0.0)
    _xhi, _yhi, _zhi, xy, xz, yz = _prism(atoms).get_lammps_prism()
    return float(xy), float(xz), float(yz)


def charged(atoms) -> bool:
    return atoms.has("initial_charges") and bool(np.any(atoms.get_initial_charges()))


def has_velocities(atoms) -> bool:
    return atoms.has("momenta") and bool(np.any(atoms.get_momenta()))


# ------------------------------------------------------------------ the potential
def _frame_steps(s: LammpsSettings) -> int:
    """Steps between frames (100 where there are none)."""
    if s.task == "minimise" or s.dump_every <= 0:
        return 100
    return max(1, round(s.dump_every / (s.timestep_fs / 1000.0)))


def pair_lines(settings: LammpsSettings, order: list[str]) -> tuple[list[str], list[str]]:
    """(lines before read_data, the potential's lines)."""
    style = settings.pair_style
    names = " ".join(order)
    if style == "custom":
        lines = [ln.rstrip() for ln in settings.custom_lines.splitlines() if ln.strip()]
        if not any(ln.split()[0] == "pair_style" for ln in lines):
            raise LammpsInputError("the custom lines need a pair_style line")
        return [], lines
    if style not in POTENTIALS:
        raise LammpsInputError(f"pair style {style!r} is not offered here: "
                               "choose Type the lines myself")  # fmt: skip
    files = settings.potential.split()
    if not files:
        raise LammpsInputError("give the potential file")
    if style in ONE_FILE:
        if len(files) != 1:
            raise LammpsInputError(f"{style} takes one file")
        return [], [f"pair_style {style}", f"pair_coeff * * {files[0]} {names}"]
    if style == "eam":
        if len(files) != len(order):
            raise LammpsInputError(
                f"eam takes one funcfl file per element, in type order ({names}); "
                f"{len(files)} given"
            )
        coeff = [f"pair_coeff {i} {i} {f}" for i, f in enumerate(files, 1)]
        return [], ["pair_style eam", *coeff]
    if style == "meam":
        if len(files) not in (1, 2):
            raise LammpsInputError("meam takes the library file and the parameter file")
        param = files[1] if len(files) == 2 else "NULL"
        return [], ["pair_style meam", f"pair_coeff * * {files[0]} {names} {param} {names}"]
    if style == "mace":
        return (["atom_modify map yes", "newton on"],
                ["pair_style mace no_domain_decomposition",
                 f"pair_coeff * * {files[0]} {names}"])  # fmt: skip
    if style == "deepmd":
        lines = ["# DeePMD is a LAMMPS plugin: LAMMPS_PLUGIN_PATH=<deepmd-kit>/lib/deepmd_lmp"]
        if len(files) == 1:
            lines.append(f"pair_style deepmd {files[0]}")
        else:
            # with the frames, so that a structure can be taken where the models disagree
            lines += ["# the first model moves the atoms; the others say where it can be trusted",
                      f"pair_style deepmd {' '.join(files)} out_file {DEVIATION_NAME} "
                      f"out_freq {_frame_steps(settings)}"]  # fmt: skip
        return [], [*lines, f"pair_coeff * * {names}"]
    # NEP_CPU's interface: the element names follow the order on the model's first line
    return [], ["pair_style nep", f"pair_coeff * * {files[0]} {names}"]


# ------------------------------------------------------------------ the script
def steps_of(settings: LammpsSettings) -> tuple[int, int]:
    """(equilibration steps, main steps) for an MD task; (0, 0) for minimisation."""
    dt = settings.timestep_fs / 1000.0
    if settings.task == "minimise":
        return 0, 0
    if settings.task in ("tensile", "shear"):
        per_step = settings.strain_rate * 1.0e-12 * dt
        main = math.ceil(settings.max_strain / per_step - 1e-6)
        return round(settings.equilibrate / dt), main
    return 0, round(settings.run_time / dt)


def _barostat(kind: str, p: float, damp: float | None,
              dims: tuple[bool, bool, bool]) -> str:  # fmt: skip
    """The pressure part of a fix npt, or of a fix box/relax when ``damp`` is None.
    Only periodic directions are controlled; a box with a non-periodic direction gets
    its periodic axes one by one (coupled for "iso", with the xy tilt for "tri")."""
    target = f"{p:g}" if damp is None else f"{p:g} {p:g} {damp:g}"
    shear = "0.0" if damp is None else f"0.0 0.0 {damp:g}"
    if all(dims):
        return f"{kind} {target}"
    names = [a for a, d in zip(AXES, dims, strict=True) if d]
    parts = [f"{a} {target}" for a in names]
    if kind == "iso" and len(names) > 1:
        parts.append("couple " + "".join(names))
    if kind == "tri" and dims[0] and dims[1]:
        parts.append(f"xy {shear}")
    return " ".join(parts)


def check(atoms, settings: LammpsSettings) -> list[str]:
    """Raise LammpsInputError when the run cannot be written; else notes about it."""
    s = settings
    if len(atoms) == 0:
        raise LammpsInputError("the structure has no atoms")
    if s.task not in TASKS:
        raise LammpsInputError(f"unknown task {s.task!r}")
    dims = periodic(atoms)
    if atoms.cell.rank < 3:
        raise LammpsInputError("LAMMPS needs a box: use Build → Tidy Cell to put a cell "
                               "around the structure first")  # fmt: skip
    xy, xz, yz = tilts(atoms)
    if (abs(xy) > 1e-8 and not dims[1]) or ((abs(xz) > 1e-8 or abs(yz) > 1e-8)
                                            and not dims[2]):  # fmt: skip
        raise LammpsInputError("LAMMPS tilts a box only along periodic directions: the "
                               "non-periodic cell vector must be at right angles to the "
                               "others (Build → Tidy Cell)")  # fmt: skip
    if s.timestep_fs <= 0 or s.timestep_fs > 10:
        raise LammpsInputError("the time step must be between 0 and 10 fs")
    held = held_atoms(atoms)
    notes: list[str] = []
    box_moves = (s.task in ("npt", "tensile", "shear")
                 or (s.task == "minimise" and s.relax_cell))  # fmt: skip
    if held and box_moves:
        raise LammpsInputError("held atoms cannot move with the box: free them (Edit → "
                               "Fix Atoms) or choose a run with a fixed box")  # fmt: skip
    if held and len(held) == len(atoms):
        raise LammpsInputError("every atom is held")
    if (s.task == "npt" or (s.task == "minimise" and s.relax_cell)) and not any(dims):
        raise LammpsInputError("a cell with no periodic direction has no pressure to "
                               "control")  # fmt: skip
    if s.task == "minimise":
        if s.force_tolerance <= 0 or s.max_iterations < 1:
            raise LammpsInputError("the force tolerance and the iterations must be "
                                   "positive")  # fmt: skip
        if s.relax_cell and s.cell_freedom not in CELL_FREEDOM:
            raise LammpsInputError(f"unknown cell freedom {s.cell_freedom!r}")
    else:
        if s.temperature < 0:
            raise LammpsInputError("the temperature cannot be negative")
        if s.task in ("nvt", "npt", "tensile", "shear") and s.temperature <= 0:
            raise LammpsInputError("a thermostat needs a temperature above 0 K")
        if s.task in ("nvt", "npt", "nve") and s.run_time <= 0:
            raise LammpsInputError("the run time must be positive")
        if s.task == "npt" and s.barostat not in CELL_FREEDOM:
            raise LammpsInputError(f"unknown barostat {s.barostat!r}")
        if s.dump_every < 0:
            raise LammpsInputError("the frame interval cannot be negative")
    if s.task == "tensile":
        if s.axis not in AXES:
            raise LammpsInputError("the axis is x, y or z")
        if not dims[AXES.index(s.axis)]:
            raise LammpsInputError(f"the structure is not periodic along {s.axis}: it "
                                   "cannot be stretched that way")  # fmt: skip
    if s.task == "shear":
        if s.plane not in PLANES:
            raise LammpsInputError("the shear plane is xy, xz or yz")
        need = PLANES[s.plane][3]
        if not all(dims[i] for i in need):
            raise LammpsInputError(f"shearing {s.plane} needs the structure periodic along "
                                   f"{' and '.join(AXES[i] for i in need)}")  # fmt: skip
        if s.max_strain > 0.5:
            raise LammpsInputError("LAMMPS keeps a tilt below half the box length: shear "
                                   "to a strain of 0.5 at most")  # fmt: skip
    if s.task in ("tensile", "shear"):
        if s.strain_rate <= 0 or s.max_strain <= 0:
            raise LammpsInputError("the strain rate and the final strain must be positive")
        if s.equilibrate < 0:
            raise LammpsInputError("the equilibration time cannot be negative")
        if s.strain_rate < 1e6:
            raise LammpsInputError("the strain rate is per second: MD reaches 1e7 /s at "
                                   "the slowest")  # fmt: skip
        _eq, main = steps_of(s)
        if main > 5.0e7:
            raise LammpsInputError(f"{main:,} steps: raise the strain rate or lower the "
                                   "final strain")  # fmt: skip
    if s.pair_style != "custom":
        pair_lines(s, type_order(atoms, s.elements))
    else:
        pair_lines(s, [])
    # Notes the user should read.
    if s.task != "minimise":
        if "H" in atoms.get_chemical_symbols() and s.timestep_fs > 0.5:
            notes.append("hydrogen moves fast: 0.5 fs or less is the usual time step")
        elif s.timestep_fs > 2.0:
            notes.append(f"{s.timestep_fs:g} fs is long for most solids: 1-2 fs is usual")
    if not all(dims):
        where = ", ".join(a for a, d in zip(AXES, dims, strict=True) if not d)
        notes.append(f"not periodic along {where}: those boundaries are shrink-wrapped")
    if held:
        notes.append(f"{len(held)} held atoms: kept still with fix setforce")
    if charged(atoms):
        notes.append("the atoms carry charges, so the data file uses atom_style charge")
        if s.pair_style != "custom":
            notes.append(f"{s.pair_style} ignores charges: type the lines (with a "
                         "kspace_style) for a potential that uses them")  # fmt: skip
    if s.task == "tensile" and not s.sides_free:
        notes.append("the sides are held: a uniaxial-strain test, not uniaxial stress")
    return notes


def _velocity_lines(atoms, s: LammpsSettings, group: str) -> list[str]:
    if s.keep_velocities and has_velocities(atoms):
        return ["# the velocities are those in the data file"]
    rot = "no" if any(periodic(atoms)) else "yes"
    temperature = max(s.temperature, 0.0)
    return [f"velocity {group} create {temperature:g} {int(s.seed)} mom yes rot {rot} "
            "dist gaussian"]  # fmt: skip


def script(atoms, settings: LammpsSettings, order: list[str] | None = None) -> str:
    """The LAMMPS input script for ``atoms`` and ``settings``."""
    s = settings
    check(atoms, s)
    order = order or type_order(atoms, s.elements)
    dims = periodic(atoms)
    held = held_atoms(atoms)
    group = "mobile" if held else "all"
    dt = s.timestep_fs / 1000.0
    tdamp, pdamp = 100 * dt, 1000 * dt
    pressure = s.pressure * BAR_PER_GPA
    head, pair = pair_lines(s, order)
    needs_triclinic = (s.task == "shear" or (s.task == "npt" and s.barostat == "tri")
                       or (s.task == "minimise" and s.relax_cell
                           and s.cell_freedom == "tri"))  # fmt: skip
    names = " ".join(order)
    lines = [
        f"# {TASKS[s.task]}, written by LumaCryst (Dynamics -> LAMMPS Inputs).",
        "units metal",
        f"atom_style {'charge' if charged(atoms) else 'atomic'}",
        f"boundary {boundary(atoms)}",
        *head,
        f"read_data {DATA_NAME}",
    ]
    if needs_triclinic:
        lines.append("change_box all triclinic")
    lines += ["", "# ---- potential", *pair, "neighbor 2.0 bin",
              "neigh_modify every 1 delay 0 check yes"]  # fmt: skip
    if held:
        lines += [
            "",
            "# ---- held atoms: no force, no velocity, left out of the integrator",
            f"group held id {id_ranges(held)}",
            "group mobile subtract all held",
            "fix hold held setforce 0.0 0.0 0.0",
            "velocity held set 0.0 0.0 0.0",
        ]
    lines += [
        "",
        "# ---- output",
        "thermo_style custom step time temp pe ke etotal press vol lx ly lz pxx pyy pzz "
        "pxy pxz pyz",
        f"thermo {max(1, int(s.thermo_every))}",
    ]
    main = 0
    if s.task == "minimise":
        lines += ["", "# ---- minimisation"]
        if s.relax_cell:
            target = _barostat(s.cell_freedom, pressure, None, dims)
            lines.append(f"fix relax all box/relax {target} vmax 0.001")
        maxiter = int(s.max_iterations)
        lines += [
            "min_style cg",
            f"minimize 0.0 {s.force_tolerance:g} {maxiter} {10 * maxiter}",
        ]
        if s.relax_cell:
            lines += [
                "# again from the new cell, as the manual advises for box/relax",
                f"minimize 0.0 {s.force_tolerance:g} {maxiter} {10 * maxiter}",
            ]
    else:
        eq, main = steps_of(s)
        lines += ["", "# ---- dynamics", f"timestep {dt:g}", *_velocity_lines(atoms, s, group)]
        if s.dump_every > 0:
            every = max(1, round(s.dump_every / dt))
            lines += [f"dump frames all custom {every} {DUMP_NAME} id type element x y z",
                      f"dump_modify frames element {names} sort id"]  # fmt: skip
        temp = f"temp {s.temperature:g} {s.temperature:g} {tdamp:g}"
        if s.task == "nvt":
            lines += [f"fix md {group} nvt {temp}", f"run {main}"]
        elif s.task == "nve":
            lines += [f"fix md {group} nve", f"run {main}"]
        elif s.task == "npt":
            lines += [f"fix md all npt {temp} {_barostat(s.barostat, pressure, pdamp, dims)}",
                      f"run {main}"]  # fmt: skip
        else:
            lines += _test_lines(s, dims, temp, pressure, pdamp, eq, main)
    lines += [
        "",
        "# ---- the end",
        'print "Energy per atom: $(pe/atoms:%.6f) eV"',
        'print "Volume per atom: $(vol/atoms:%.6f) A^3"',
        "write_data final.data",
        f"write_dump all custom final.dump id type element x y z modify element {names} sort id "
        'format float "%.10g"',
    ]
    return "\n".join(lines) + "\n"


def _test_lines(s, dims, temp, pressure, pdamp, eq, main) -> list[str]:
    """Equilibrate, then load at a constant strain rate and record the curve."""
    dt = s.timestep_fs / 1000.0
    rate = s.strain_rate * 1.0e-12  # per ps
    every = max(1, math.ceil(CURVE_STEP / (rate * dt) - 1e-6))
    lines: list[str] = []
    if eq:
        if any(dims):
            lines += [f"fix eq all npt {temp} {_barostat('aniso', pressure, pdamp, dims)}",
                      f"run {eq}", "unfix eq"]  # fmt: skip
        else:
            lines += [f"fix eq all nvt {temp}", f"run {eq}", "unfix eq"]
    if s.task == "tensile":
        axis = s.axis
        length, component = f"l{axis}", f"p{axis}{axis}"
        sides = [a for i, a in enumerate(AXES) if a != axis and dims[i]]
        lines += [
            "",
            f"# ---- stretched along {axis} at {s.strain_rate:g} /s to a strain of "
            f"{s.max_strain:g}",
            f"variable L0 equal $({length})",
            f"variable strain equal ({length}-v_L0)/v_L0",
            f"variable stress equal -{component}/{BAR_PER_GPA:g}",
        ]
        if s.sides_free and sides:
            sides_part = " ".join(f"{a} {pressure:g} {pressure:g} {pdamp:g}" for a in sides)
            lines.append(f"fix load all npt {temp} {sides_part} drag 1.0")
        else:
            lines.append(f"fix load all nvt {temp}")
        lines.append(f"fix pull all deform 1 {axis} erate {rate:g} units box remap x")
    else:
        tilt, length, component, _need = PLANES[s.plane]
        lines += [
            "",
            f"# ---- sheared in {s.plane} at {s.strain_rate:g} /s to a strain of {s.max_strain:g}",
            f"variable T0 equal $({tilt})",
            f"variable strain equal ({tilt}-v_T0)/{length}",
            f"variable stress equal -{component}/{BAR_PER_GPA:g}",
            f"fix load all nvt {temp}",
            f"fix pull all deform 1 {tilt} erate {rate:g} units box remap x flip no",
        ]
    lines += [
        f"fix curve all ave/time 1 {every} {every} v_strain v_stress file {CURVE_NAME} "
        'title1 "# engineering strain, stress along the load (GPa)" title2 "# step strain '
        'stress_GPa"',
        f"run {main}",
    ]
    return lines


# ------------------------------------------------------------------ writing
def data_text(atoms, order: list[str], velocities: bool) -> str:
    from ase.io.lammpsdata import write_lammps_data

    buffer = io.StringIO()
    write_lammps_data(buffer, atoms, specorder=order, masses=True, velocities=velocities,
                      units="metal", atom_style="charge" if charged(atoms) else "atomic",
                      reduce_cell=all(periodic(atoms)))  # fmt: skip
    return buffer.getvalue()


def write(atoms, folder, settings: LammpsSettings, job=None) -> LammpsInputs:
    """Write the data file, the input script and (with a JobSpec) job.sh; for GPUMD,
    model.xyz and run.in (R57)."""
    if settings.program == "gpumd":
        from lumacryst.io import gpumd_inputs

        return gpumd_inputs.write(atoms, folder, settings, job=job)
    if settings.program != "lammps":
        raise LammpsInputError(f"unknown program {settings.program!r}")
    notes = list(settings.notes) + check(atoms, settings)
    order = type_order(atoms, settings.elements)
    text = script(atoms, settings, order)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    keep = (settings.task != "minimise" and settings.keep_velocities
            and has_velocities(atoms))  # fmt: skip
    files = []
    data_path = folder / DATA_NAME
    data_path.write_text(data_text(atoms, order, keep), encoding="utf-8", newline="\n")
    files.append(data_path)
    script_path = folder / SCRIPT_NAME
    script_path.write_text(text, encoding="utf-8", newline="\n")
    files.append(script_path)
    if job is not None:
        from dataclasses import replace

        from lumacryst.io import jobscripts

        spec = replace(job, code="lammps")
        try:
            notes += jobscripts.check(spec)
        except jobscripts.JobScriptError as error:
            raise LammpsInputError(f"job script: {error}") from error
        files.append(jobscripts.write(spec, folder / JOB_NAME))
    potential = settings.potential.split() if settings.pair_style != "custom" else []
    missing = [f for f in potential if not (folder / f).exists() and not Path(f).is_absolute()]
    if missing:
        notes.append(f"copy {', '.join(missing)} into the folder, or give the path LAMMPS "
                     "will find it by")  # fmt: skip
    return LammpsInputs(folder=folder, files=files, steps=sum(steps_of(settings)),
                        notes=notes)  # fmt: skip
