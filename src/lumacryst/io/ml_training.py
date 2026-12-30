"""Training and running files for machine-learned potentials (R02).

From a collected training set (R01: frames with reference energies, forces and
stresses) this writes what MACE and GPUMD's NEP need to train on a cluster, the
job scripts that run them (I07), and the files that then run the trained potential
in LAMMPS or GPUMD. Nothing is trained here: the training belongs on a GPU node.

* **MACE**: ``train.xyz`` and ``test.xyz`` (extended XYZ with ``REF_energy``,
  ``REF_forces``, ``REF_stress``) and ``train.sh`` calling ``mace_run_train`` with the
  keys named, the E0s from the isolated atoms when the set has them, and the model
  size chosen; then ``mace_eval_configs`` on the test set, whose output R03 reads.
* **NEP** (GPUMD): ``train.xyz`` and ``test.xyz`` in GPUMD's format (``energy=``,
  ``lattice=``, ``virial=`` in eV, positive when compressed) and ``nep.in``.
* **Running**: ``in.lammps`` for ``pair_style mace`` or ``pair_style nep`` with the
  element order the model was trained with, or ``run.in`` for GPUMD.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MACE_SIZES = {  # hidden_irreps: small, medium and large as in MACE's own examples
    "small": "64x0e",
    "medium": "128x0e + 128x1o",
    "large": "128x0e + 128x1o + 128x2e",
}

#: Foundation models to fine-tune (``--foundation_model``), with the replay data that
#: multihead fine-tuning keeps the model's general knowledge with: MACE downloads it
#: itself by these names. Any other name or a .model file is fine-tuned naively.
FOUNDATIONS = {
    "small": ("MACE-MP-0 small", None),  # None: MACE picks the Materials Project data
    "medium": ("MACE-MP-0 medium", None),
    "large": ("MACE-MP-0 large", None),
    "medium-mpa-0": ("MACE-MPA-0 medium", ""),  # "": no replay data known here
    "medium-omat-0": ("MACE-OMAT-0 medium", "omat"),
    "mace-matpes-pbe-0": ("MACE-MATPES-PBE-0", "matpes_pbe"),
    "mace-matpes-r2scan-0": ("MACE-MATPES-r2SCAN-0", "matpes_r2scan"),
}


def _save(path: Path, text: str) -> None:
    """UTF-8 with Unix line ends on every system: these files run on a Linux cluster."""
    Path(path).write_text(text, encoding="utf-8", newline="\n")


class TrainingFilesError(ValueError):
    """The files cannot be written as asked."""


def elements_of(frames) -> list[str]:
    """Elements in order of atomic number (the order the models are given)."""
    from ase.data import atomic_numbers

    found = {s for f in frames for s in f.get_chemical_symbols()}
    return sorted(found, key=lambda s: atomic_numbers[s])


def _need_reference(frames, energy_key: str, forces_key: str) -> None:
    for k, f in enumerate(frames):
        if energy_key not in f.info or forces_key not in f.arrays:
            raise TrainingFilesError(f"structure {k} has no {energy_key} / {forces_key}: "
                                     "collect the finished runs first")  # fmt: skip


# ------------------------------------------------------------------------------- MACE
@dataclass
class MaceSettings:
    name: str = "model"
    size: str = "medium"
    r_max: float = 5.0
    batch_size: int = 10
    epochs: int = 500
    valid_fraction: float = 0.1
    swa: bool = True
    device: str = "cuda"
    dtype: str = "float64"
    seed: int = 1
    energy_key: str = "REF_energy"
    forces_key: str = "REF_forces"
    stress_key: str = "REF_stress"
    stress: bool = True
    #: Fine-tune this foundation model (a name of FOUNDATIONS or a .model file)
    #: instead of training from scratch; "" trains from scratch.
    foundation: str = ""
    #: Multihead fine-tuning (MACE's default): your data trains a head of its own
    #: while replayed foundation data keeps the rest; False is naive fine-tuning.
    multihead: bool = True


def replay_for(s: MaceSettings) -> str | bool | None:
    """How multihead fine-tuning gets its replay data: None (MACE's default, the
    Materials Project set), a dataset name for --pt_train_file, or False (not
    possible: naive fine-tuning)."""
    if not s.foundation or not s.multihead:
        return False
    replay = FOUNDATIONS.get(s.foundation, ("", ""))[1]
    return False if replay == "" else replay


def mace_model_file(s: MaceSettings) -> str:
    """The model to use once training ends. Training from scratch with stage two
    (``--swa``) leaves two: ``<name>.model``, stage one's best checkpoint from before
    stage two, and ``<name>_stagetwo.model``, the end of training with the energies
    refined. The second is the one to use (its test errors are the ones that count);
    fine-tuning has no stage two and leaves ``<name>.model`` only."""
    if s.swa and not s.foundation:
        return f"{s.name}_stagetwo.model"
    return f"{s.name}.model"


def mace_command(s: MaceSettings, isolated: bool) -> list[str]:
    if s.foundation:
        return _finetune_command(s, isolated)
    if s.size not in MACE_SIZES:
        raise TrainingFilesError(f"size is one of {', '.join(MACE_SIZES)}")
    args = [
        "mace_run_train",
        f"--name={s.name}",
        "--train_file=train.xyz",
        f"--valid_fraction={s.valid_fraction:g}",
        "--test_file=test.xyz",
        f"--energy_key={s.energy_key}",
        f"--forces_key={s.forces_key}",
        "--model=MACE",
        f"--hidden_irreps='{MACE_SIZES[s.size]}'",
        f"--r_max={s.r_max:g}",
        f"--batch_size={s.batch_size}",
        f"--max_num_epochs={s.epochs}",
        "--E0s=" + ("isolated" if isolated else "average"),
        f"--device={s.device}",
        f"--default_dtype={s.dtype}",
        f"--seed={s.seed}",
        "--ema",
        "--ema_decay=0.99",
        "--amsgrad",
        "--restart_latest",
    ]
    if s.stress:
        args.insert(7, f"--stress_key={s.stress_key}")
    if s.swa:
        args += ["--swa", f"--start_swa={max(1, int(0.8 * s.epochs))}"]
    return args


def _finetune_command(s: MaceSettings, isolated: bool) -> list[str]:
    """mace_run_train fine-tuning ``s.foundation``: the architecture, cutoff and
    hidden irreps are the foundation model's own, so they are not passed."""
    replay = replay_for(s)
    multihead = replay is not False
    args = [
        "mace_run_train",
        f"--name={s.name}",
        f"--foundation_model={s.foundation}",
        f"--multiheads_finetuning={multihead}",
        "--train_file=train.xyz",
        f"--valid_fraction={s.valid_fraction:g}",
        "--test_file=test.xyz",
        f"--energy_key={s.energy_key}",
        f"--forces_key={s.forces_key}",
        f"--batch_size={s.batch_size}",
        f"--max_num_epochs={s.epochs}",
        # your isolated atoms when the set has them; otherwise fitted to the data
        # ("average" is refused by multihead fine-tuning)
        "--E0s=" + ("isolated" if isolated else "estimated"),
        f"--device={s.device}",
        f"--default_dtype={s.dtype}",
        f"--seed={s.seed}",
        "--ema",
        "--ema_decay=0.99",
        "--amsgrad",
        "--restart_latest",
    ]
    if isinstance(replay, str):
        args.insert(4, f"--pt_train_file={replay}")
    if s.stress:
        args.insert(args.index(f"--forces_key={s.forces_key}") + 1, f"--stress_key={s.stress_key}")
    return args


@dataclass
class Written:
    folder: Path
    files: list[Path]
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        names = ", ".join(p.name for p in self.files)
        return "\n".join([f"Wrote {names} to {self.folder}", *self.notes])


def _write_extxyz(frames, path: Path) -> None:
    from ase.io import write

    write(path, frames, format="extxyz", write_results=False)


def _finetune_comment(s: MaceSettings) -> list[str]:
    if not s.foundation:
        return []
    name = FOUNDATIONS.get(s.foundation, (s.foundation, ""))[0]
    lines = [f"# Fine-tuning {name}: the cutoff and architecture are the foundation model's."]
    if s.foundation in FOUNDATIONS:
        lines.append(
            "# MACE downloads the model the first time (into ~/.cache/mace). If the GPU "
            "nodes have no internet, run once on a login node:"
        )
        fetch = f"from mace.calculators import mace_mp; mace_mp(model='{s.foundation}')"
        lines.append(f'#   python -c "{fetch}"')
    if replay_for(s) is not False:
        lines.append(
            "# Multihead fine-tuning also downloads the foundation's replay data the first "
            "time (several GB, cached in ~/.cache/mace): the first run needs internet."
        )
    return lines


def write_mace(train, test, folder, settings: MaceSettings | None = None,
               job=None) -> Written:  # fmt: skip
    """train.xyz, test.xyz and train.sh for MACE; ``job`` (a JobSpec) puts the
    training into a batch script for the scheduler."""
    s = settings or MaceSettings()
    _need_reference(train + test, s.energy_key, s.forces_key)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _write_extxyz(train, folder / "train.xyz")
    _write_extxyz(test, folder / "test.xyz")
    isolated = any(f.info.get("config_type") == "IsolatedAtom" for f in train)
    notes = []
    if not isolated:
        notes.append("no isolated atoms in the set: E0s are the average (--E0s=average)")
    if s.stress and not all(s.stress_key in f.info for f in train if len(f) > 1):
        notes.append("some structures have no stress; MACE weights those stresses as zero")
    if s.foundation and replay_for(s) is False and s.multihead:
        notes.append(f"{s.foundation}: no replay data is known for it here, so it is "
                     "fine-tuned naively (--multiheads_finetuning=False); it may forget "
                     "what it knew outside your data")  # fmt: skip
    command = " \\\n    ".join(mace_command(s, isolated))
    final = mace_model_file(s)
    evaluate = (f"mace_eval_configs --configs=test.xyz --model={final} "
                f"--output=test_predicted.xyz --device={s.device}")  # fmt: skip
    stages = []
    if final != f"{s.name}.model":
        stages = [
            f"# Two models are written: {s.name}.model is stage one's best checkpoint, from",
            f"# before stage two; {final} is the end of training, its energies refined",
            "# by stage two. The test set and LAMMPS below use the second.",
        ]
    body = [
        f"# MACE training (R02): the model is {final}, "
        "logs and checkpoints in ./logs and ./checkpoints",
        *stages,
        "# MACE 0.3 needs PyTorch < 2.16: 2.16 removed TorchScript (torch.jit.script),",
        '# which MACE (through e3nn) and its LAMMPS export use. pip install "torch<2.16"',
        *_finetune_comment(s),
        command,
        "",
        "# predictions on the test set, read back by LumaCryst (Dynamics → Model Errors)",
        evaluate,
        "",
        "# for LAMMPS: python <mace>/mace/cli/create_lammps_model.py "
        f"{final}  (writes {final}-lammps.pt)",
    ]
    files = [folder / "train.xyz", folder / "test.xyz"]
    files += _script(folder / "train.sh", body, job, "mace")
    _save((folder / "settings.json"), json.dumps(s.__dict__, indent=2) + "\n")
    files.append(folder / "settings.json")
    return Written(folder, files, notes)


def _script(path: Path, body: list[str], job, name: str) -> list[Path]:
    """``train.sh`` with the steps; with ``job`` (a JobSpec) also ``job.sh``, the batch
    script that runs it once (one task: training is not an MPI program)."""
    from dataclasses import replace

    text = "#!/bin/bash\nset -eo pipefail\n\n" + "\n".join(body) + "\n"
    _save(path, text)
    path.chmod(0o755)
    if job is None:
        return [path]
    from lumacryst.io.jobscripts import render

    spec = replace(job, code="custom", launcher="bash", command=path.name, nodes=1,
                   tasks_per_node=1, name=job.name or name)  # fmt: skip
    batch = path.with_name("job.sh")
    _save(batch, render(spec))
    return [path, batch]


# -------------------------------------------------------------------------------- NEP
@dataclass
class NepSettings:
    cutoff: tuple[float, float] = (6.0, 4.0)  # radial, angular (Å)
    n_max: tuple[int, int] = (4, 4)
    basis_size: tuple[int, int] = (8, 8)
    l_max: tuple[int, int, int] = (4, 2, 1)
    neuron: int = 30
    batch: int = 1000
    population: int = 50
    generation: int = 100000
    lambda_v: float = 0.1
    zbl: float | None = None  # outer cutoff of ZBL for short distances (Å), or none


def nep_in(elements: list[str], s: NepSettings) -> str:
    lines = [
        f"type        {len(elements)} {' '.join(elements)}",
        "version     4",
        f"cutoff      {s.cutoff[0]:g} {s.cutoff[1]:g}",
        f"n_max       {s.n_max[0]} {s.n_max[1]}",
        f"basis_size  {s.basis_size[0]} {s.basis_size[1]}",
        f"l_max       {' '.join(str(x) for x in s.l_max)}",
        f"neuron      {s.neuron}",
        f"lambda_v    {s.lambda_v:g}",
        f"batch       {s.batch}",
        f"population  {s.population}",
        f"generation  {s.generation}",
    ]
    if s.zbl:
        lines.append(f"zbl         {s.zbl:g}")
    return "\n".join(lines) + "\n"


def nep_frame(atoms, energy_key: str = "REF_energy", forces_key: str = "REF_forces",
              stress_key: str = "REF_stress") -> str:  # fmt: skip
    """One structure in GPUMD's training format. The virial is -V times the stress
    (ASE's sign: positive stretched), so it is positive when compressed."""
    cell = atoms.cell.array
    comment = [f"energy={float(atoms.info[energy_key]):.10f}",
               'lattice="' + " ".join(f"{x:.10f}" for x in cell.ravel()) + '"']  # fmt: skip
    if stress_key in atoms.info:
        stress = np.asarray(atoms.info[stress_key], float).reshape(3, 3)
        virial = -atoms.get_volume() * stress
        comment.append('virial="' + " ".join(f"{x:.10f}" for x in virial.ravel()) + '"')
    if "config_type" in atoms.info:
        comment.append(f"config_type={str(atoms.info['config_type']).replace(' ', '_')}")
    comment.append("properties=species:S:1:pos:R:3:force:R:3")
    forces = np.asarray(atoms.arrays[forces_key], float)
    lines = [str(len(atoms)), " ".join(comment)]
    for symbol, r, f in zip(atoms.get_chemical_symbols(), atoms.positions, forces, strict=True):
        lines.append(f"{symbol} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f} "
                     f"{f[0]:.10f} {f[1]:.10f} {f[2]:.10f}")  # fmt: skip
    return "\n".join(lines) + "\n"


def write_nep(train, test, folder, settings: NepSettings | None = None, job=None,
              energy_key: str = "REF_energy", forces_key: str = "REF_forces",
              stress_key: str = "REF_stress") -> Written:  # fmt: skip
    """train.xyz, test.xyz and nep.in for GPUMD's ``nep``, and train.sh."""
    s = settings or NepSettings()
    notes = []
    isolated = [f for f in train + test if f.info.get("config_type") == "IsolatedAtom"]
    if isolated:
        notes.append(f"{len(isolated)} isolated atoms left out: NEP fits no reference "
                     "energies and a single atom in a box only adds noise")  # fmt: skip
    train = [f for f in train if f not in isolated]
    test = [f for f in test if f not in isolated]
    _need_reference(train + test, energy_key, forces_key)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frames in (("train.xyz", train), ("test.xyz", test)):
        _save((folder / name), "".join(nep_frame(f, energy_key, forces_key, stress_key)
                                           for f in frames))  # fmt: skip
    elements = elements_of(train + test)
    _save((folder / "nep.in"), nep_in(elements, s))
    if s.cutoff[0] < s.cutoff[1]:
        raise TrainingFilesError("the radial cutoff must not be shorter than the angular one")
    body = ["# NEP training with GPUMD (R02): writes nep.txt, loss.out and the",
            "# *_train.out / *_test.out files LumaCryst reads (Dynamics → Model Errors)",
            "nep"]  # fmt: skip
    files = [folder / "train.xyz", folder / "test.xyz", folder / "nep.in"]
    files += _script(folder / "train.sh", body, job, "nep")
    return Written(folder, files, notes)


# --------------------------------------------------------------------- running a model
DUMP_STEPS = 100


def lammps_run(atoms, kind: str, model: str, elements: list[str] | None = None,
               temperature: float = 300.0, steps: int = 10000,
               timestep_fs: float = 1.0) -> tuple[str, str]:  # fmt: skip
    """(in.lammps, data file text) for an NVT run of ``atoms`` with a trained MACE
    (``kind`` "mace", the ``-lammps.pt`` file) or NEP model (``kind`` "nep",
    ``nep.txt``). ``elements`` is the order the model was trained with; LAMMPS types
    follow it."""
    import io

    from ase.io import write

    elements = elements or elements_of([atoms])
    missing = set(atoms.get_chemical_symbols()) - set(elements)
    if missing:
        raise TrainingFilesError(f"the model does not know {', '.join(sorted(missing))}")
    buffer = io.StringIO()
    write(buffer, atoms, format="lammps-data", specorder=elements, masses=True,
          atom_style="atomic")  # fmt: skip
    if kind == "mace":
        pair = ["pair_style    mace no_domain_decomposition",
                f"pair_coeff    * * {model} {' '.join(elements)}"]  # fmt: skip
        head = ["atom_modify   map yes", "newton        on"]
    elif kind == "nep":
        # NEP_CPU's interface: the model file on the pair_coeff line, then the element
        # of each type, named as on the model's first line
        pair = ["pair_style    nep", f"pair_coeff    * * {model} {' '.join(elements)}"]
        head = []
    elif kind == "deepmd":
        files = model.split()
        several = f" out_file model_devi.out out_freq {DUMP_STEPS}" if len(files) > 1 else ""
        pair = ["# DeePMD is a LAMMPS plugin: LAMMPS_PLUGIN_PATH=<deepmd-kit>/lib/deepmd_lmp",
                f"pair_style    deepmd {' '.join(files)}{several}",
                f"pair_coeff    * * {' '.join(elements)}"]  # fmt: skip
        head = []
    else:
        raise TrainingFilesError("kind is 'mace', 'nep' or 'deepmd'")
    seed = 4928459
    script = [
        f"# {kind.upper()} potential, NVT at {temperature:g} K (written by LumaCryst, R02)",
        "units         metal",
        "atom_style    atomic",
        "boundary      p p p",
        *head,
        "read_data     structure.data",
        *pair,
        f"timestep      {timestep_fs / 1000:g}",
        f"velocity      all create {temperature:g} {seed} mom yes rot yes dist gaussian",
        f"fix           nvt all nvt temp {temperature:g} {temperature:g} "
        f"{100 * timestep_fs / 1000:g}",
        "thermo_style  custom step temp pe ke etotal press vol",
        "thermo        100",
        f"dump          traj all custom {DUMP_STEPS} dump.lammpstrj id type element x y z",
        f"dump_modify   traj element {' '.join(elements)}",
        f"run           {steps}",
    ]
    return "\n".join(script) + "\n", buffer.getvalue()


def gpumd_run(atoms, temperature: float = 300.0, steps: int = 10000,
              timestep_fs: float = 1.0) -> tuple[str, str]:  # fmt: skip
    """(run.in, model.xyz) for an NVT run with nep.txt in GPUMD: the NVT task of the
    GPUMD writer (R57), which replaced the run written here before (its dump_exyz is
    no longer a GPUMD keyword)."""
    from lumacryst.io import gpumd_inputs
    from lumacryst.io.lammps_inputs import LammpsSettings

    settings = LammpsSettings(task="nvt", pair_style="nep", potential="nep.txt",
                              program="gpumd", temperature=float(temperature),
                              timestep_fs=float(timestep_fs),
                              run_time=int(steps) * float(timestep_fs) / 1000.0,
                              dump_every=1000 * float(timestep_fs) / 1000.0,
                              keep_velocities=False)  # fmt: skip
    keep = False
    return gpumd_inputs.script(atoms, settings), gpumd_inputs.model_text(atoms, keep)


def write_run(atoms, folder, kind: str, model: str, elements=None, job=None,
              **run) -> Written:  # fmt: skip
    """The files that run a trained model on ``atoms``: LAMMPS for "mace", "nep" and
    "deepmd" (several models, separated by spaces, give their deviation), GPUMD for
    "gpumd"."""
    from dataclasses import replace

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    if kind == "gpumd":
        run_in, model_xyz = gpumd_run(atoms, **run)
        _save((folder / "run.in"), run_in)
        _save((folder / "model.xyz"), model_xyz)
        files += [folder / "run.in", folder / "model.xyz"]
        command = "gpumd"
    else:
        script, data = lammps_run(atoms, kind, model, elements, **run)
        _save((folder / "in.lammps"), script)
        _save((folder / "structure.data"), data)
        files += [folder / "in.lammps", folder / "structure.data"]
        command = ("lmp -k on g 1 -sf kk -in in.lammps" if kind == "mace"
                   else "lmp -in in.lammps")  # fmt: skip
    if job is not None:
        from lumacryst.io.jobscripts import render

        spec = replace(job, code="custom", command=command)
        if kind == "gpumd":  # one process; GPUMD uses the node's GPUs itself
            spec = replace(spec, nodes=1, tasks_per_node=1)
        _save((folder / "job.sh"), render(spec))
        files.append(folder / "job.sh")
    return Written(folder, files, [])
