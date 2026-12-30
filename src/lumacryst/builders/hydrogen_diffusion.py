"""Hydrogen in a metal or an alloy, and the MD runs that measure how fast it moves (R59).

Hydrogen sits between the atoms and hops from gap to gap. Its diffusion coefficient comes
from molecular dynamics at several temperatures high enough for many hops, and the
activation energy from how it changes with temperature
(:mod:`lumacryst.analysis.hydrogen_diffusion`). This module makes the runs:

* the open crystal repeated to at least ``min_length`` (10 Å), so that a hydrogen does not
  meet its own image. A random alloy or an SQS is built first (B08, B09) and opened;
* hydrogen on interstitial sites drawn at random, octahedral or tetrahedral (or either),
  the sites found from the cell itself (B07), no two closer than ``apart`` (2.1 Å, the
  least H–H distance met in metal hydrides: Switendick, Z. Phys. Chem. 117, 89 (1979)).
  One atom by default. Which kind the start is does not matter once it hops: the start is
  thrown away when the runs are read;
* one run per temperature and copy, each copy with its own sites and velocities, in
  ``T0800K_1`` and so on, through the LAMMPS and GPUMD writers (R56, R57). NPT by default,
  so the crystal has its own thermal expansion; the time step is 0.5 fs unless changed,
  because a hydrogen's vibration is fast.

``diffusion.json`` in the top folder tells the reader what each run is. The MD is
classical: below about room temperature hydrogen tunnels, and no classical run has that.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

MANIFEST = "diffusion.json"
SITES = ("octahedral", "tetrahedral", "any")


class HydrogenError(ValueError):
    """The runs cannot be made as asked."""


@dataclass
class DiffusionRun:
    name: str
    atoms: object  # ase.Atoms
    temperature: float
    copy: int


@dataclass
class DiffusionPlan:
    runs: list[DiffusionRun]
    solute: str
    count: int  # solute atoms in each run
    host_atoms: int
    repeat: tuple[int, int, int]
    site: str
    notes: list[str] = field(default_factory=list)

    @property
    def temperatures(self) -> list[float]:
        return sorted({r.temperature for r in self.runs})

    def summary(self) -> str:
        copies = max(r.copy for r in self.runs)
        share = 100 * self.count / (self.count + self.host_atoms)
        lines = [
            f"{self.count} {self.solute} on {self.site} sites in {self.host_atoms} host atoms "
            f"({share:.2f} at.%), cell repeated {self.repeat}",
            f"{len(self.runs)} runs: {len(self.temperatures)} temperatures, {copies} "
            f"cop{'y' if copies == 1 else 'ies'} of each",
        ]
        return "\n".join(lines + self.notes)


def interstitials(crystal, site: str = "octahedral", solute: str = "H"):
    """The fractional positions of every site of that kind in ``crystal`` (ase.Atoms)."""
    from lumacryst.builders.defects import DefectError, every_interstitial_site
    from lumacryst.core.data import Structure

    if site not in SITES:
        raise HydrogenError(f"the site is one of {', '.join(SITES)}")
    try:
        found = every_interstitial_site(Structure.from_ase(crystal))
    except DefectError as error:
        raise HydrogenError(str(error)) from error
    kinds = SITES[:2] if site == "any" else (site,)
    chosen = [s.frac for s in found if s.kind.startswith(kinds)]
    if not chosen:
        have = sorted({s.kind for s in found if s.kind != "linear"})
        raise HydrogenError(f"this crystal has no {site} site"
                            + (f"; it has {', '.join(have)}" if have else ""))  # fmt: skip
    return np.array(chosen)


def place(cell, sites: np.ndarray, count: int, rng, apart: float = 2.1, solute: str = "H"):
    """``cell`` with ``count`` solutes on sites drawn at random, no two within ``apart``."""
    from ase import Atoms

    lattice = cell.cell.array
    order = rng.permutation(len(sites))
    taken: list[np.ndarray] = []
    for k in order:
        if len(taken) == count:
            break
        if taken:
            d = np.array(taken) - sites[k]
            d -= np.round(d)
            if np.linalg.norm(d @ lattice, axis=1).min() < apart:
                continue
        taken.append(sites[k])
    if len(taken) < count:
        raise HydrogenError(f"only {len(taken)} {solute} fit {apart:g} Å apart; "
                            f"{count} were asked for")  # fmt: skip
    out = cell.copy()
    out.extend(Atoms([solute] * count, positions=np.array(taken) @ lattice))
    return out


#: Atoms of the host. The sites of each are searched by symmetry, and each is an MD atom.
LARGEST_CELL = 5000


def plan(crystal, temperatures, count: int = 1, site: str = "octahedral", copies: int = 3,
         min_length: float = 10.0, repeat=None, apart: float = 2.1, solute: str = "H",
         seed: int = 0) -> DiffusionPlan:  # fmt: skip
    """The starting structure of every run. ``crystal``: ase.Atoms, a bulk metal or alloy
    without the solute; ``temperatures`` in K; ``count`` solute atoms in each cell."""
    from lumacryst.builders.defects import supercell_for
    from lumacryst.core.data import Structure

    if not np.all(crystal.pbc) or crystal.cell.rank < 3:
        raise HydrogenError("start from a bulk crystal, periodic in all three directions")
    if len(crystal) > LARGEST_CELL:
        raise HydrogenError(f"the open structure has {len(crystal)} atoms; start from the unit "
                            f"cell or a supercell of up to {LARGEST_CELL}")  # fmt: skip
    if solute in crystal.get_chemical_symbols():
        raise HydrogenError(f"the crystal already holds {solute}: open the one without it")
    temperatures = sorted({float(t) for t in temperatures})
    if not temperatures or temperatures[0] <= 0:
        raise HydrogenError("give temperatures above 0 K")
    if count < 1 or copies < 1:
        raise HydrogenError("at least one atom and one copy")
    if repeat is None:
        repeat = supercell_for(Structure.from_ase(crystal), min_length)
    repeat = tuple(int(r) for r in repeat)
    cell = crystal.repeat(repeat)
    cell.calc = None
    cell.set_constraint()
    sites = interstitials(cell, site, solute)
    rng = np.random.default_rng(seed)
    runs = []
    for copy in range(1, copies + 1):
        atoms = place(cell, sites, int(count), rng, apart, solute)
        for t in temperatures:
            label = f"T{round(t):04d}K_{copy}"
            runs.append(DiffusionRun(label, atoms.copy(), t, copy))
    notes = []
    if len(temperatures) < 3:
        notes.append("An activation energy needs at least three temperatures, better five")
    if temperatures[0] < 300:
        notes.append("Below about 300 K hydrogen tunnels, which classical MD does not have")
    if len(cell) < 60:
        notes.append(f"The cell has only {len(cell)} host atoms: the hydrogen meets its own "
                     "strain field")  # fmt: skip
    runs.sort(key=lambda r: (r.temperature, r.copy))
    if len({r.name for r in runs}) < len(runs):
        raise HydrogenError("two temperatures round to the same whole kelvin")
    return DiffusionPlan(runs, solute, int(count), len(cell), repeat, site, notes)


def write(scan: DiffusionPlan, folder, settings, job=None, skip: float = 0.2) -> list[Path]:
    """A LAMMPS or GPUMD folder per run. ``settings``: a :class:`LammpsSettings` whose task
    is "npt" or "nvt"; its temperature and seed are set for each run. ``skip``: the share
    of each run the reader throws away as equilibration.

    The potential is kept once, in the top folder: a file that exists here is copied
    there, another is expected there."""
    from lumacryst.builders.training_set import _submit_all
    from lumacryst.core.cancel import tracked
    from lumacryst.io import jobscripts
    from lumacryst.io import lammps_inputs as li

    if settings.task not in ("npt", "nvt"):
        raise HydrogenError("the runs are NPT or NVT")
    if settings.dump_every <= 0:
        raise HydrogenError("write frames: the diffusion is read from them")
    if settings.dump_every > 0.5:
        scan.notes.append(f"Frames {settings.dump_every:g} ps apart: a hydrogen may move half a "
                          "cell between two of them at high temperature")  # fmt: skip
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    potential, missing = [], []
    if settings.pair_style != "custom":
        for token in settings.potential.split():
            source = Path(token).expanduser()
            if source.is_file():
                shutil.copy2(source, folder / source.name)
                potential.append(f"../{source.name}")
            elif source.is_absolute() or not re.search(r"[./]", token):
                potential.append(token)  # a path on the cluster, or a word of the style
            else:
                potential.append(f"../{source.name}")
                missing.append(source.name)
        settings = replace(settings, potential=" ".join(potential))
    manifest = {
        "written_by": "LumaCryst R59", "solute": scan.solute, "count": scan.count,
        "host_atoms": scan.host_atoms, "site": scan.site, "program": settings.program,
        "ensemble": settings.task, "timestep_fs": settings.timestep_fs,
        "run_time_ps": settings.run_time, "frame_ps": _frame_ps(settings), "skip": float(skip),
        "runs": [{"name": r.name, "temperature_K": r.temperature, "copy": r.copy}
                 for r in scan.runs],
    }  # fmt: skip
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    written = []
    for k, run in enumerate(tracked(scan.runs, lambda r: r.name)):
        own = replace(settings, temperature=run.temperature, seed=settings.seed + k,
                      keep_velocities=False)  # fmt: skip
        li.write(run.atoms, folder / run.name, own,
                 job=None if job is None else replace(job, name=run.name))  # fmt: skip
        written.append(folder / run.name)
    if job is not None:
        _submit_all(folder, [p.name for p in written], jobscripts.submit_command(job))
    if missing:
        scan.notes.append(f"Put {', '.join(missing)} into the top folder")
    return written


def _frame_ps(settings) -> float:
    """The time between frames as the writers round it, in ps."""
    dt = settings.timestep_fs / 1000.0
    return max(1, round(settings.dump_every / dt)) * dt
