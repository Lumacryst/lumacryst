"""Training files for DeePMD-kit's Deep Potential models (R58).

From a collected training set (R01) this writes what ``dp train`` reads, laid out as
DeePMD-kit's documentation describes (read 30 Dec 2026, version 3.2):

* ``data/train`` and ``data/test``: a *system* is a folder of frames with the same atoms in
  the same order, so the set is sorted into one folder per composition: ``type_map.raw``,
  ``type.raw`` and ``set.000`` with ``box``, ``coord``, ``energy``, ``force`` and, where every
  frame has a stress, ``virial`` (.npy; Å, eV, eV/Å). The virial is −V times the stress in
  ASE's sign, positive when compressed;
* ``model_1`` … ``model_N``: ``input.json`` for each, the same but for the random seeds, and
  ``train.sh``, which trains, freezes and tests. Several models that differ only in their seed
  disagree where none of them knows the answer, and that is how new training structures are
  found (:mod:`lumacryst.analysis.new_structures`).

**Settings.** ``standard`` is DeePMD-kit's own water example's shape (se_e2_a, 25/50/100
embedding, 3 × 240 fitting net) with a 6 Å cut-off. ``ito2025`` has the settings of Ito et al.,
Commun. Mater. 6, 195 (2025), for hydrogen in fcc alloys: se_e2_a, 6.5 Å, 20/40/80, 3 × 240.
The number of neighbours is left to DeePMD-kit (``"sel": "auto"``), which counts them.

Isolated atoms are left out: a Deep Potential fits its energy shifts to the set by least
squares, and an atom with no neighbours has no descriptor to learn from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lumacryst.io.ml_training import (
    TrainingFilesError,
    Written,
    _need_reference,
    _save,
    _script,
    elements_of,
)

PRESETS = {"standard": "Standard", "ito2025": "Ito et al. 2025 (H in fcc alloys)"}


@dataclass
class DeepmdSettings:
    rcut: float = 6.0  # Å
    rcut_smth: float = 0.5  # Å: where the switching starts
    embedding: tuple[int, ...] = (25, 50, 100)
    axis_neuron: int = 16
    fitting: tuple[int, ...] = (240, 240, 240)
    steps: int = 1_000_000
    start_lr: float = 1.0e-3
    stop_lr: float = 3.51e-8
    models: int = 4
    seed: int = 1
    backend: str = "pt"  # "pt" (PyTorch) or "tf" (TensorFlow)
    batch: str | int = "auto"

    @property
    def suffix(self) -> str:
        return ".pth" if self.backend == "pt" else ".pb"


def preset(name: str, **changes) -> DeepmdSettings:
    """The settings of a preset, with changes."""
    if name not in PRESETS:
        raise TrainingFilesError(f"the preset is one of {', '.join(PRESETS)}")
    own = {} if name == "standard" else {"rcut": 6.5, "embedding": (20, 40, 80)}
    return DeepmdSettings(**{**own, **changes})


def input_json(elements: list[str], s: DeepmdSettings, train: list[str], test: list[str],
               virial: bool, model: int = 1) -> dict:  # fmt: skip
    """``input.json`` as a dictionary, for the ``model``-th of the committee."""
    seed = 1000 * int(s.seed) + 10 * model
    decay = max(1, min(5000, int(s.steps) // 200))
    training = {
        "training_data": {"systems": train, "batch_size": s.batch},
        "numb_steps": int(s.steps), "seed": seed + 3, "disp_file": "lcurve.out",
        "disp_freq": max(1, min(1000, int(s.steps) // 100)),
        "save_freq": max(1, min(10000, int(s.steps) // 10)),
    }  # fmt: skip
    if test:
        training["validation_data"] = {"systems": test, "batch_size": 1, "numb_btch": 3}
    return {
        "model": {
            "type_map": list(elements),
            "descriptor": {
                "type": "se_e2_a", "sel": "auto", "rcut": s.rcut, "rcut_smth": s.rcut_smth,
                "neuron": list(s.embedding), "axis_neuron": s.axis_neuron, "resnet_dt": False,
                "seed": seed + 1,
            },
            "fitting_net": {"neuron": list(s.fitting), "resnet_dt": True, "seed": seed + 2},
        },
        "learning_rate": {"type": "exp", "start_lr": s.start_lr, "stop_lr": s.stop_lr,
                          "decay_steps": decay},
        "loss": {
            "type": "ener", "start_pref_e": 0.02, "limit_pref_e": 1, "start_pref_f": 1000,
            "limit_pref_f": 1, "start_pref_v": 0.02 if virial else 0,
            "limit_pref_v": 1 if virial else 0,
        },
        "training": training,
    }  # fmt: skip


# ------------------------------------------------------------------------------- the data
def write_systems(frames, folder, elements: list[str], energy_key: str = "REF_energy",
                  forces_key: str = "REF_forces",
                  stress_key: str = "REF_stress") -> tuple[list[str], bool]:  # fmt: skip
    """``frames`` as DeePMD systems in ``folder``. Returns (their names, whether any has a
    virial)."""
    from lumacryst.core.cancel import tracked

    folder = Path(folder)
    index = {e: k for k, e in enumerate(elements)}
    groups: dict[tuple, list] = {}
    for f in frames:
        types = np.array([index[s] for s in f.get_chemical_symbols()])
        order = np.argsort(types, kind="stable")
        key = (tuple(types[order].tolist()), stress_key in f.info)
        groups.setdefault(key, []).append((f, order))
    names, any_virial = [], False
    for (types, has_virial), members in tracked(groups.items(), lambda item: "data"):
        counts = np.bincount(types, minlength=len(elements))
        label = "".join(f"{e}{n}" for e, n in zip(elements, counts, strict=True) if n)
        name = label if has_virial else f"{label}_no_virial"
        where = folder / name / "set.000"
        where.mkdir(parents=True, exist_ok=True)
        _save(folder / name / "type_map.raw", "\n".join(elements) + "\n")
        _save(folder / name / "type.raw", "\n".join(str(t) for t in types) + "\n")
        n = len(members)
        np.save(where / "box.npy", np.array([f.cell.array.ravel() for f, _ in members]))
        np.save(where / "coord.npy", np.array([f.positions[o].ravel() for f, o in members]))
        energies = np.array([float(f.info[energy_key]) for f, _ in members])
        np.save(where / "energy.npy", energies.reshape(n, 1))
        np.save(where / "force.npy", np.array(
            [np.asarray(f.arrays[forces_key], float)[o].ravel() for f, o in members]))  # fmt: skip
        if has_virial:
            any_virial = True
            np.save(where / "virial.npy", np.array(
                [(-f.get_volume() * np.asarray(f.info[stress_key], float).reshape(3, 3)).ravel()
                 for f, _ in members]))  # fmt: skip
        # where each frame came from, for the errors by config type (R03)
        kinds = [str(f.info.get("config_type", "Default")) for f, _ in members]
        _save(folder / name / "config_types.txt", "\n".join(kinds) + "\n")
        names.append(name)
    return names, any_virial


def _lower_triangular(atoms):
    """DeePMD reads any cell, but LAMMPS and its neighbour search want c upwards; a
    left-handed cell has no such form, so it is turned into a right-handed one."""
    if np.linalg.det(atoms.cell.array) > 0:
        return atoms
    out = atoms.copy()
    out.set_cell(atoms.cell.array[[1, 0, 2]], scale_atoms=False)
    return out


def write_deepmd(train, test, folder, settings: DeepmdSettings | None = None, job=None,
                 energy_key: str = "REF_energy", forces_key: str = "REF_forces",
                 stress_key: str = "REF_stress") -> Written:  # fmt: skip
    """The data, an ``input.json`` per model and the scripts that train them."""
    s = settings or DeepmdSettings()
    if s.backend not in ("pt", "tf"):
        raise TrainingFilesError("the backend is pt (PyTorch) or tf (TensorFlow)")
    if not 0 < s.rcut_smth < s.rcut:
        raise TrainingFilesError("the switching must start inside the cut-off")
    if not 1 <= int(s.models) <= 20:
        raise TrainingFilesError("between 1 and 20 models")
    notes = []
    alone = [f for f in [*train, *test] if len(f) == 1
             and f.info.get("config_type") == "IsolatedAtom"]  # fmt: skip
    if alone:
        notes.append(f"{len(alone)} isolated atoms left out: a Deep Potential finds its energy "
                     "shifts from the rest of the set")  # fmt: skip
    train = [_lower_triangular(f) for f in train if not any(f is a for a in alone)]
    test = [_lower_triangular(f) for f in test if not any(f is a for a in alone)]
    if not train:
        raise TrainingFilesError("there is no structure to train on")
    _need_reference(train + test, energy_key, forces_key)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    elements = elements_of(train + test)
    keys = (energy_key, forces_key, stress_key)
    own, virial = write_systems(train, folder / "data" / "train", elements, *keys)
    held, _ = (
        write_systems(test, folder / "data" / "test", elements, *keys) if test else ([], False)
    )
    if any(n.endswith("_no_virial") for n in own):
        notes.append("Some structures have no stress; they train on energy and forces only")
    files = [folder / "data"]
    dp = f"dp --{s.backend}"
    names = []
    for k in range(1, int(s.models) + 1):
        where = folder / f"model_{k}"
        where.mkdir(exist_ok=True)
        data = input_json(elements, s, [f"../data/train/{n}" for n in own],
                          [f"../data/test/{n}" for n in held], virial, k)  # fmt: skip
        _save(where / "input.json", json.dumps(data, indent=2) + "\n")
        model = f"model_{k}{s.suffix}"
        body = [
            f"# DeePMD-kit, model {k} of {s.models} (R58). Needs DeePMD-kit 3: dp --version",
            f"{dp} train input.json",
            f"{dp} freeze -o ../{model}",
        ]
        if held:
            body += [
                "",
                "# predictions on the test set, read back by LumaCryst (Dynamics → Model Errors)",
                f"{dp} test -m ../{model} -s ../data/test -n 0 -d test",
            ]
        files += [where / "input.json", *_script(where / "train.sh", body, job, f"dp{k}")]
        names.append(where.name)
    if job is not None:
        from lumacryst.io.jobscripts import submit_command

        lines = ["#!/bin/bash", "# One job per model", 'cd "$(dirname "$0")"',
                 *(f"(cd {n} && {submit_command(job)} job.sh)" for n in names)]  # fmt: skip
        script = folder / "submit_all.sh"
    else:
        lines = ["#!/bin/bash", "set -eo pipefail", 'cd "$(dirname "$0")"',
                 *(f"(cd {n} && bash train.sh)" for n in names)]  # fmt: skip
        script = folder / "train_all.sh"
    _save(script, "\n".join(lines) + "\n")
    script.chmod(0o755)
    files.append(script)
    if s.models > 1:
        notes.append(f"{s.models} models that differ only in their seed: give them all to LAMMPS "
                     "and it writes where they disagree (model_devi.out)")  # fmt: skip
    return Written(folder, files, notes)
