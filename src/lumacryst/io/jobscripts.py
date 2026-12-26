"""Batch-job scripts for SLURM and PBS (I07).

The inputs LumaCryst writes (VASP, LAMMPS, Quantum ESPRESSO, CP2K, …) still have to
be queued on a cluster, and the job script is where a first run most often fails: a
walltime in the wrong format, a task count that does not match the nodes, the wrong
VASP binary for a Γ-only mesh. This module writes the script from a few plain
choices and checks what can be checked before anything is submitted.

What it cannot know is the cluster: partition names, accounts and modules are the
user's, so they are fields to fill in (and remembered), never guessed. Nothing here
submits anything or contacts any machine.

Each code has a launch line with the MPI launcher in front. SLURM uses ``srun``;
PBS uses ``mpirun`` with the task count, which is what most PBS sites document. The
launcher is a field like any other for sites that differ.
"""

from __future__ import annotations

import contextlib
import re
import shlex
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

SCHEDULERS = {"slurm": "SLURM (sbatch)", "pbs": "PBS / Torque (qsub)"}

#: Programs offered, as (label, the command after the launcher, its input notes).
CODES: dict[str, tuple[str, str]] = {
    "vasp": ("VASP", "vasp_std"),
    "lammps": ("LAMMPS", "lmp -in in.lammps"),
    "qe": ("Quantum ESPRESSO", "pw.x -in pw.in"),
    "cp2k": ("CP2K", "cp2k.psmp -i input.inp"),
    "gpaw": ("GPAW", "gpaw python run.py"),
    "custom": ("Other", ""),
}

#: The input files each code needs, checked against a folder when one is given.
NEEDED: dict[str, tuple[str, ...]] = {
    "vasp": ("INCAR", "POSCAR", "KPOINTS", "POTCAR"),
    "lammps": ("in.lammps",),
    "qe": ("pw.in",),
    "cp2k": ("input.inp",),
}

_WALLTIME = re.compile(r"^(?:(\d+)-)?(\d{1,3}):([0-5]\d)(?::([0-5]\d))?$")
_NAME = re.compile(r"^[A-Za-z0-9_.+-]{1,64}$")


class JobScriptError(ValueError):
    """The job cannot be described as given."""


@dataclass
class JobSpec:
    """One batch job."""

    scheduler: str = "slurm"
    name: str = "lumacryst"
    code: str = "vasp"
    command: str = ""  # the program and its arguments; empty: the code's default
    launcher: str = ""  # empty: srun for SLURM, mpirun -np N for PBS
    nodes: int = 1
    tasks_per_node: int = 32
    cpus_per_task: int = 1
    gpus_per_node: int = 0
    memory_gb: float = 0.0  # per node; 0 leaves it to the site default
    walltime: str = "24:00:00"
    partition: str = ""  # SLURM partition / PBS queue
    account: str = ""
    qos: str = ""
    email: str = ""
    modules: list[str] = field(default_factory=list)
    setup: str = ""  # extra lines run before the program (conda activate, exports)
    extra_directives: list[str] = field(default_factory=list)

    @property
    def tasks(self) -> int:
        return self.nodes * self.tasks_per_node

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> JobSpec:
        known = {k: v for k, v in dict(data).items() if k in cls.__dataclass_fields__}
        return cls(**known)


def walltime_seconds(text: str) -> int:
    """Seconds in a walltime written D-HH:MM:SS, HH:MM:SS or HH:MM."""
    m = _WALLTIME.match(str(text).strip())
    if not m:
        raise JobScriptError(
            f"walltime {text!r} is not D-HH:MM:SS, HH:MM:SS or HH:MM (for example 24:00:00)"
        )
    days, hours, minutes, seconds = (int(g) if g else 0 for g in m.groups())
    total = ((days * 24 + hours) * 60 + minutes) * 60 + seconds
    if total <= 0:
        raise JobScriptError("the walltime must be longer than zero")
    return total


def _hms(seconds: int) -> str:
    h, rest = divmod(int(seconds), 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def check(spec: JobSpec) -> list[str]:
    """Errors as JobScriptError; returns warnings worth showing."""
    if spec.scheduler not in SCHEDULERS:
        raise JobScriptError(f"unknown scheduler {spec.scheduler!r}; "
                             f"the ones there are: {', '.join(SCHEDULERS)}")  # fmt: skip
    if spec.code not in CODES:
        raise JobScriptError(f"unknown program {spec.code!r}")
    if not _NAME.match(spec.name):
        raise JobScriptError(
            "the job name may use letters, digits, _ . + - and up to 64 characters"
        )
    for label, value in (("nodes", spec.nodes), ("tasks per node", spec.tasks_per_node),
                         ("CPUs per task", spec.cpus_per_task)):  # fmt: skip
        if int(value) < 1:
            raise JobScriptError(f"{label} must be at least 1")
    if spec.gpus_per_node < 0 or spec.memory_gb < 0:
        raise JobScriptError("GPUs and memory cannot be negative")
    walltime_seconds(spec.walltime)
    if spec.code == "custom" and not spec.command.strip():
        raise JobScriptError("say which program to run")
    for line in spec.extra_directives:
        if line.strip() and not line.strip().startswith("#"):
            raise JobScriptError(f"an extra directive must start with # (got {line!r})")
    warnings = []
    if spec.email and "@" not in spec.email:
        warnings.append(f"{spec.email!r} does not look like an e-mail address")
    cores = spec.tasks_per_node * spec.cpus_per_task
    if cores > 256:
        warnings.append(f"{cores} cores per node is more than most nodes have; check the "
                        "tasks per node and CPUs per task")  # fmt: skip
    if spec.code == "vasp" and spec.gpus_per_node and spec.tasks_per_node != spec.gpus_per_node:
        warnings.append(
            "the GPU port of VASP wants one MPI rank per GPU: tasks per node is "
            f"{spec.tasks_per_node}, GPUs per node {spec.gpus_per_node}"
        )
    if walltime_seconds(spec.walltime) > 7 * 24 * 3600:
        warnings.append("a walltime past a week is refused by most queues")
    return warnings


def vasp_binary(folder) -> tuple[str, str]:
    """Which VASP build the inputs in ``folder`` need, and why.

    ``vasp_ncl`` for spin–orbit or non-collinear magnetism, ``vasp_gam`` for a
    Γ-only mesh (half the memory and faster), otherwise ``vasp_std``.
    """
    folder = Path(folder)
    incar = folder / "INCAR"
    kpoints = folder / "KPOINTS"
    return vasp_binary_for(
        incar.read_text(errors="replace") if incar.is_file() else "",
        kpoints.read_text(errors="replace") if kpoints.is_file() else "",
    )


def vasp_binary_for(incar: str, kpoints: str) -> tuple[str, str]:
    """:func:`vasp_binary` from the INCAR and KPOINTS texts, for inputs not written yet
    or not to be read back (a slow network share)."""
    flags = {}
    if incar:
        for raw in incar.splitlines():
            line = raw.split("#")[0].split("!")[0]
            for part in line.split(";"):
                if "=" in part:
                    key, value = part.split("=", 1)
                    flags[key.strip().upper()] = value.strip().upper()
    if any(flags.get(k, "").startswith((".T", "T")) for k in ("LSORBIT", "LNONCOLLINEAR")):
        return "vasp_ncl", "LSORBIT or LNONCOLLINEAR is set in the INCAR"
    if kpoints:
        lines = [ln.strip() for ln in kpoints.splitlines()]
        if len(lines) >= 4 and lines[1].split()[:1] == ["0"]:
            mode = lines[2][:1].upper()
            grid = lines[3].split()[:3]
            if mode in ("G", "M") and grid == ["1", "1", "1"]:
                return "vasp_gam", "the KPOINTS file is a single Γ point"
    return "vasp_std", "a k-point mesh, collinear or no magnetism"


def missing_inputs(spec: JobSpec, folder) -> list[str]:
    """Input files the program will look for that are not in ``folder``."""
    folder = Path(folder)
    return [n for n in NEEDED.get(spec.code, ()) if not (folder / n).exists()]


def for_folder(spec: JobSpec, folder) -> tuple[JobSpec, list[str]]:
    """The job adjusted to the inputs in ``folder``: the VASP build chosen from the
    INCAR and KPOINTS, and a note for each input that is missing."""
    notes = []
    if spec.code == "vasp" and not spec.command.strip():
        binary, why = vasp_binary(folder)
        spec = replace(spec, command=binary)
        notes.append(f"{binary}: {why}")
    for name in missing_inputs(spec, folder):
        notes.append(f"{name} is not in the folder yet")
    return spec, notes


def launch_line(spec: JobSpec) -> str:
    command = spec.command.strip() or CODES[spec.code][1]
    if spec.launcher.strip():
        launcher = spec.launcher.strip()
    elif spec.scheduler == "slurm":
        launcher = "srun"
    else:
        launcher = f"mpirun -np {spec.tasks}"
    return f"{launcher} {command}".strip()


def render(spec: JobSpec) -> str:
    """The script, ready to save next to the inputs and submit."""
    check(spec)
    lines = ["#!/bin/bash"]
    if spec.scheduler == "slurm":
        d = "#SBATCH"
        lines += [
            f"{d} --job-name={spec.name}",
            f"{d} --nodes={spec.nodes}",
            f"{d} --ntasks-per-node={spec.tasks_per_node}",
            f"{d} --cpus-per-task={spec.cpus_per_task}",
            f"{d} --time={spec.walltime}",
        ]
        if spec.gpus_per_node:
            lines.append(f"{d} --gpus-per-node={spec.gpus_per_node}")
        if spec.memory_gb:
            lines.append(f"{d} --mem={_memory(spec.memory_gb)}")
        if spec.partition:
            lines.append(f"{d} --partition={spec.partition}")
        if spec.account:
            lines.append(f"{d} --account={spec.account}")
        if spec.qos:
            lines.append(f"{d} --qos={spec.qos}")
        if spec.email:
            lines += [f"{d} --mail-user={spec.email}", f"{d} --mail-type=END,FAIL"]
        lines.append(f"{d} --output=%x-%j.out")
    else:
        d = "#PBS"
        select = f"select={spec.nodes}:ncpus={spec.tasks_per_node * spec.cpus_per_task}"
        select += f":mpiprocs={spec.tasks_per_node}"
        if spec.cpus_per_task > 1:
            select += f":ompthreads={spec.cpus_per_task}"
        if spec.gpus_per_node:
            select += f":ngpus={spec.gpus_per_node}"
        if spec.memory_gb:
            select += f":mem={_memory(spec.memory_gb)}"
        lines += [
            f"{d} -N {spec.name}",
            f"{d} -l {select}",
            f"{d} -l walltime={_hms(walltime_seconds(spec.walltime))}",
            f"{d} -j oe",
        ]
        if spec.partition:
            lines.append(f"{d} -q {spec.partition}")
        if spec.account:
            lines.append(f"{d} -A {spec.account}")
        if spec.email:
            lines += [f"{d} -M {spec.email}", f"{d} -m ae"]
    lines += [ln.strip() for ln in spec.extra_directives if ln.strip()]
    lines += [
        "",
        "# written by LumaCryst (I07); check the partition, account and modules",
        "set -eo pipefail",
    ]  # no -u: many module scripts read unset variables
    if spec.scheduler == "pbs":
        lines.append('cd "$PBS_O_WORKDIR"')
    else:
        lines.append('cd "${SLURM_SUBMIT_DIR:-$PWD}"')
    if spec.modules:
        lines += ["", "module purge"] + [f"module load {shlex.quote(m)}" for m in spec.modules]
    lines += ["", f"export OMP_NUM_THREADS={spec.cpus_per_task}"]
    if spec.setup.strip():
        lines += ["", *spec.setup.strip().splitlines()]
    lines += ["", 'echo "started $(date) on $(hostname)"', launch_line(spec),
              'echo "finished $(date)"', ""]  # fmt: skip
    return "\n".join(lines)


def _memory(gb: float) -> str:
    return f"{int(gb)}G" if float(gb).is_integer() else f"{round(gb * 1024)}M"


def submit_command(spec: JobSpec, filename: str = "job.sh") -> str:
    return f"{'sbatch' if spec.scheduler == 'slurm' else 'qsub'} {filename}"


def write(spec: JobSpec, path) -> Path:
    path = Path(path)
    path.write_text(render(spec), newline="\n")
    with contextlib.suppress(OSError):  # Windows or a read-only share; sbatch needs no +x
        path.chmod(path.stat().st_mode | 0o111)
    return path
