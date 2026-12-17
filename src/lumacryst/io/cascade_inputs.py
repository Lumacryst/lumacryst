"""LAMMPS inputs for a collision cascade (R41).

The structure comes from Dynamics → Recoil Atom: thermal velocities on every atom and
the primary knock-on atom's recoil on one. This module writes what LAMMPS needs to
run it: a data file that keeps those velocities, and an input script with the parts
a cascade run needs and an ordinary MD script does not have:

* a variable time step (``fix dt/reset``), so the fast recoil moves no more than a
  set distance per step at the start and the step grows as the cascade cools;
* the potential, optionally with a ZBL repulsion added at short range;
* electronic stopping (``fix electron/stopping``) from a table the user supplies;
* a thermostat on a border shell of the box only, so the heat of the cascade can
  leave through the edges while the core evolves freely;
* frames written at fixed intervals of simulated time, with the element names in the
  file, ready for Dynamics → Cascade Damage.

The commands are standard LAMMPS (``dt/reset``, ``electron/stopping``, ``langevin``,
``halt``, ``dump_modify every/time``) as documented in the LAMMPS manual; the
settings follow common practice in cascade studies. Nothing here runs LAMMPS.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.analysis.radiation import STEP_LENGTH

#: Pair styles whose file covers every element in one ``pair_coeff * *`` line.
MANY_BODY_STYLES = ("eam/alloy", "eam/fs", "meam", "tersoff", "sw", "custom")

SCRIPT_NAME = "in.lammps"
DATA_NAME = "cascade.data"
DUMP_NAME = "cascade.dump"


class CascadeInputError(ValueError):
    """The inputs cannot be written as asked."""


@dataclass
class CascadeSettings:
    """What the run needs beyond the structure. Times in ps, energies in eV."""

    potential: str = ""  # the potential file, as LAMMPS will find it
    pair_style: str = "eam/alloy"  # or "custom", which uses ``custom_lines``
    custom_lines: str = ""  # pair_style and pair_coeff lines typed by the user
    elements: tuple[str, ...] = ()  # LAMMPS type order; empty = order of appearance
    zbl: bool = False  # add ZBL below ``zbl_outer``
    zbl_inner: float = 1.0  # Å
    zbl_outer: float = 2.0  # Å
    temperature: float = 300.0  # K, of the border thermostat
    border: float = 5.0  # Å, thickness of the thermostatted shell
    damping: float = 0.1  # ps, the Langevin damping time
    run_time: float = 10.0  # ps of simulated time
    dump_every: float = 0.1  # ps between frames
    max_step: float = 0.002  # ps, the largest time step
    max_displacement: float = STEP_LENGTH  # Å moved by the fastest atom in one step
    stopping_table: str = ""  # electronic stopping file; empty = no stopping
    stopping_cutoff: float = 10.0  # eV: atoms below this lose no energy to electrons
    seed: int = 12345
    notes: list[str] = field(default_factory=list)


@dataclass
class CascadeInputs:
    folder: Path
    files: list[Path]
    first_step: float  # ps
    border_atoms: int
    notes: list[str]

    def summary(self) -> str:
        names = ", ".join(p.name for p in self.files)
        lines = [
            f"Wrote {names} in {self.folder}",
            f"first time step {self.first_step * 1000:.3g} fs; {self.border_atoms} atoms "
            "in the thermostatted border",
        ]
        return "\n".join(lines + self.notes)


def type_order(atoms, elements=()) -> list[str]:
    """LAMMPS type order: the one given (checked), else order of first appearance."""
    present = list(dict.fromkeys(atoms.get_chemical_symbols()))
    if not elements:
        return present
    order = [str(e).strip() for e in elements if str(e).strip()]
    missing = [s for s in present if s not in order]
    if missing:
        raise CascadeInputError(f"the type order leaves out {', '.join(missing)}")
    if len(set(order)) != len(order):
        raise CascadeInputError("an element appears twice in the type order")
    return order


def _lammps_cell(atoms) -> np.ndarray:
    """The box of the data file: a, b, c as rows, in LAMMPS orientation."""
    from ase.calculators.lammps import Prism

    p = Prism(atoms.cell.array)
    xhi, yhi, zhi, xy, xz, yz = p.get_lammps_prism()
    return np.array([[xhi, 0, 0], [xy, yhi, 0], [xz, yz, zhi]], float)


def inner_region(cell: np.ndarray, border: float) -> tuple[str, np.ndarray]:
    """LAMMPS region of the box less a shell ``border`` Å thick, and the fractions
    taken off each side. The region is a prism, so a tilted box works too."""
    a, b, c = cell
    volume = abs(float(np.linalg.det(cell)))
    heights = volume / np.array([
        np.linalg.norm(np.cross(b, c)), np.linalg.norm(np.cross(c, a)),
        np.linalg.norm(np.cross(a, b)),
    ])  # fmt: skip
    f = border / heights
    if np.any(f >= 0.4):
        raise CascadeInputError(
            f"a border of {border:g} Å leaves too little of a box {heights.min():.1f} Å "
            "across: make the box larger or the border thinner"
        )
    origin = f[0] * a + f[1] * b + f[2] * c
    a2, b2, c2 = (1 - 2 * f[0]) * a, (1 - 2 * f[1]) * b, (1 - 2 * f[2]) * c
    xlo, ylo, zlo = origin
    values = (xlo, xlo + a2[0], ylo, ylo + b2[1], zlo, zlo + c2[2], b2[0], c2[0], c2[1])
    text = "region inner prism " + " ".join(f"{v:.6f}" for v in values) + " units box"
    return text, f


def _border_count(atoms, cell: np.ndarray, f: np.ndarray) -> int:
    frac = np.linalg.solve(cell.T, _lammps_positions(atoms, cell).T).T % 1.0
    inside = np.all((frac > f) & (frac < 1 - f), axis=1)
    return int(len(atoms) - inside.sum())


def _lammps_positions(atoms, cell: np.ndarray) -> np.ndarray:
    from ase.calculators.lammps import Prism

    return Prism(atoms.cell.array).vector_to_lammps(atoms.positions, wrap=True)


def first_step(atoms, settings: CascadeSettings) -> float:
    """Time step (ps) at which the fastest atom moves ``max_displacement``, capped."""
    from ase import units

    v = atoms.get_velocities()
    if v is None or not np.any(v):
        return settings.max_step
    fastest = float(np.linalg.norm(v, axis=1).max()) * units.fs  # Å/fs
    return min(settings.max_step, settings.max_displacement / fastest / 1000.0)


def pair_lines(settings: CascadeSettings, order: list[str]) -> list[str]:
    from ase.data import atomic_numbers

    if settings.pair_style == "custom":
        lines = [ln.rstrip() for ln in settings.custom_lines.splitlines() if ln.strip()]
        if not any(ln.split()[0] == "pair_style" for ln in lines):
            raise CascadeInputError("the custom lines need a pair_style line")
        return lines
    if settings.pair_style not in MANY_BODY_STYLES:
        raise CascadeInputError(f"pair style {settings.pair_style!r} is not offered here: "
                                "choose custom and type the lines")  # fmt: skip
    if not settings.potential.strip():
        raise CascadeInputError("give the potential file")
    style, potential = settings.pair_style, settings.potential.strip()
    names = " ".join(order)
    if not settings.zbl:
        return [f"pair_style {style}", f"pair_coeff * * {potential} {names}"]
    if not 0 < settings.zbl_inner < settings.zbl_outer:
        raise CascadeInputError("the ZBL switching distances must satisfy 0 < inner < outer")
    lines = [
        f"pair_style hybrid/overlay {style} zbl {settings.zbl_inner:g} {settings.zbl_outer:g}",
        f"pair_coeff * * {style} {potential} {names}",
    ]
    for i, si in enumerate(order, 1):
        for j, sj in enumerate(order, 1):
            if j >= i:
                zi, zj = atomic_numbers[si], atomic_numbers[sj]
                lines.append(f"pair_coeff {i} {j} zbl {zi} {zj}")
    return lines


def script(atoms, settings: CascadeSettings, order: list[str] | None = None) -> str:
    """The LAMMPS input script for ``atoms`` (already holding their velocities)."""
    order = order or type_order(atoms, settings.elements)
    cell = _lammps_cell(atoms)
    region, _f = inner_region(cell, settings.border)
    if settings.run_time <= 0 or settings.dump_every <= 0:
        raise CascadeInputError("the run time and the frame interval must be positive")
    dt0 = first_step(atoms, settings)
    lines = [
        "# Collision cascade written by LumaCryst (Dynamics -> Cascade Inputs).",
        "# The recoil and thermal velocities are in the data file.",
        "units metal",
        "atom_style atomic",
        "boundary p p p",
        f"read_data {DATA_NAME}",
        "",
        "# ---- potential",
        *pair_lines(settings, order),
        "neighbor 2.0 bin",
        "neigh_modify every 1 delay 0 check yes",
        "",
        "# ---- a thermostat on the border shell only; the core evolves freely",
        region,
        "group inner region inner",
        "group border subtract all inner",
        "fix integrate all nve",
        f"fix border border langevin {settings.temperature:g} {settings.temperature:g} "
        f"{settings.damping:g} {int(settings.seed)} zero yes",
    ]
    if settings.stopping_table.strip():
        lines += [
            "",
            "# ---- electronic stopping (needs the ELECTRON-STOPPING package)",
            f"fix stopping all electron/stopping {settings.stopping_cutoff:g} "
            f"{settings.stopping_table.strip()}",
        ]
    lines += [
        "",
        "# ---- a time step short enough for the recoil, growing as the cascade cools",
        f"timestep {dt0:.6g}",
        f"fix dt all dt/reset 1 NULL {settings.max_step:g} {settings.max_displacement:g} units box",
        "",
        "# ---- output",
        "compute ke all ke/atom",
        "compute kemax all reduce max c_ke",
        "thermo 100",
        "thermo_style custom step dt time temp pe ke c_kemax",
        f"dump frames all custom 100 {DUMP_NAME} id type element x y z",
        f"dump_modify frames element {' '.join(order)} sort id every/time "
        f"{settings.dump_every:g} first yes",
        "",
        "# ---- run for a fixed simulated time, whatever the time step does",
        "variable simtime equal time",
        f"fix stop all halt 10 v_simtime > {settings.run_time:g} error continue",
        "run 100000000",
        "write_data final.data",
    ]
    return "\n".join(lines) + "\n"


def write_check(atoms, settings: CascadeSettings) -> str:
    """The script, or CascadeInputError saying why the inputs cannot be written."""
    if len(atoms) == 0:
        raise CascadeInputError("the structure has no atoms")
    if not atoms.cell.rank == 3 or not all(atoms.pbc):
        raise CascadeInputError("a cascade runs in a periodic box: the structure needs a "
                                "cell that is periodic in all three directions")  # fmt: skip
    velocities = atoms.get_velocities()
    if velocities is None or not np.any(velocities):
        raise CascadeInputError("the atoms have no velocities: give one a recoil first "
                                "(Dynamics → Recoil Atom)")  # fmt: skip
    return script(atoms, settings, type_order(atoms, settings.elements))


def write(atoms, folder, settings: CascadeSettings) -> CascadeInputs:
    """Write the data file and the input script for a cascade run into ``folder``."""
    from ase.io.lammpsdata import write_lammps_data

    text = write_check(atoms, settings)
    notes = list(settings.notes)
    order = type_order(atoms, settings.elements)
    cell = _lammps_cell(atoms)
    _region, f = inner_region(cell, settings.border)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    write_lammps_data(buffer, atoms, specorder=order, masses=True, velocities=True,
                      units="metal", atom_style="atomic")  # fmt: skip
    data_path = folder / DATA_NAME
    data_path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")
    script_path = folder / SCRIPT_NAME
    script_path.write_text(text, encoding="utf-8", newline="\n")
    if not settings.stopping_table.strip():
        notes.append(
            "no electronic stopping: above a few keV most studies include it "
            "(a table of stopping power against energy, for example from SRIM)"
        )
    if settings.pair_style != "custom" and not settings.zbl:
        notes.append(
            "check that the potential has a stiffened short-range core (most "
            "potentials made for cascades do); otherwise tick Add ZBL"
        )
    return CascadeInputs(
        folder=folder, files=[data_path, script_path], first_step=first_step(atoms, settings),
        border_atoms=_border_count(atoms, cell, f), notes=notes,
    )  # fmt: skip
