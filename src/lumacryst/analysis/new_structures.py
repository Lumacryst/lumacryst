"""New training structures where a committee of models disagrees (R58).

Models trained on the same data from different seeds agree where the data taught them and
part where it did not, so the largest difference of their forces on any atom,

    ε = maxᵢ √( ⟨ |Fᵢ − ⟨Fᵢ⟩|² ⟩ ),

says how far a frame of an MD run lies outside the training set. DP-GEN's window (Zhang et
al., Comput. Phys. Commun. 253, 107206 (2020)) sorts the frames:

* ε < low: **known**, nothing to learn;
* low ≤ ε < high: **candidates**, new and still physical: these are worth a DFT run;
* ε ≥ high: **failed**, the models may have driven the atoms somewhere absurd.

ε comes from ``model_devi.out``, which LAMMPS writes beside its frames when ``pair_style
deepmd`` is given several models, or is computed here for any calculators. From the
candidates as many as asked are taken, spread over the runs and over ε, and never two
within ``gap`` frames of one run, because neighbours in time are nearly the same structure.
A structure with two atoms closer than ``closest`` × the sum of their covalent radii is
counted as failed whatever ε says. The chosen frames are single points for R01's DFT inputs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEVIATION = "model_devi.out"
LOW, HIGH = 0.05, 0.20  # eV/Å


class SelectionFailed(ValueError):
    """No structure can be chosen."""


@dataclass
class Deviation:
    """ε of the frames of one run."""

    run: str
    frames: np.ndarray  # frame numbers in the trajectory
    largest: np.ndarray  # ε, eV/Å
    path: Path | None = None  # the trajectory


@dataclass
class Choice:
    frames: list  # ase.Atoms, each with info: run, frame, deviation
    known: int
    candidates: int
    failed: int
    values: np.ndarray  # every ε
    low: float
    high: float
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        n = max(1, self.known + self.candidates + self.failed)
        lines = [
            f"{n} frames: {self.known} known ({100 * self.known / n:.1f} %), {self.candidates} "
            f"candidates ({100 * self.candidates / n:.1f} %), {self.failed} failed "
            f"({100 * self.failed / n:.1f} %)",
            f"window {self.low:g} to {self.high:g} eV/Å; largest deviation "
            f"{self.values.max():.3g} eV/Å",
            f"{len(self.frames)} structures chosen",
        ]
        if self.known / n > 0.99:
            lines.append("More than 99 % is known: the models are converged for these conditions")
        return "\n".join(lines + self.notes)


def read_deviation(path) -> tuple[np.ndarray, np.ndarray]:
    """(MD steps, ε) of a ``model_devi.out``: columns by the names on its first line, or
    the first two where it has none."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    names = lines[0].lstrip("# ").split() if lines and lines[0].startswith("#") else []
    at = names.index("max_devi_f") if "max_devi_f" in names else 1
    rows = []
    for line in lines:
        cells = line.split()
        if not cells or line.startswith("#") or len(cells) <= at:
            continue
        try:
            rows.append((float(cells[0]), float(cells[at])))
        except ValueError:
            continue  # a run that was killed ends in half a line
    if not rows:
        raise SelectionFailed(f"{path.parent.name}/{path.name} holds no numbers")
    data = np.array(rows)
    return data[:, 0].astype(int), data[:, 1]


def _steps_of_frames(path: Path) -> np.ndarray:
    """The MD step of every frame of a LAMMPS dump."""
    steps, following = [], False
    with open(path, "rb") as f:
        for line in f:
            if following:
                steps.append(int(line))
                following = False
            elif line.startswith(b"ITEM: TIMESTEP"):
                following = True
    return np.array(steps, int)


def read_runs(folder) -> list[Deviation]:
    """Every run under ``folder`` that has a ``model_devi.out`` and a LAMMPS dump."""
    from lumacryst.core.cancel import tracked

    folder = Path(folder)
    found = sorted(folder.rglob(DEVIATION))
    if not found:
        raise SelectionFailed(f"no {DEVIATION} in {folder.name}: LAMMPS writes it when pair_style "
                              "deepmd is given several models")  # fmt: skip
    out = []
    for file in tracked(found, lambda p: p.parent.name):
        dumps = sorted([*file.parent.glob("*.lammpstrj"), *file.parent.glob("dump.*")])
        dumps = [d for d in dict.fromkeys(dumps) if d.name != "final.dump"]
        if not dumps:
            continue
        steps, largest = read_deviation(file)
        at = {int(s): k for k, s in enumerate(steps)}
        frames = _steps_of_frames(dumps[0])
        pairs = [(k, at[int(s)]) for k, s in enumerate(frames) if int(s) in at]
        if pairs:
            k, m = np.array(pairs).T
            label = str(file.parent.relative_to(folder)) if file.parent != folder else folder.name
            out.append(Deviation(label, k, largest[m], dumps[0]))
    if not out:
        raise SelectionFailed("no frame was written at a step whose deviation is known: write both "
                              "at the same interval (dump and out_freq)")  # fmt: skip
    return out


def deviation(frames, calculators) -> np.ndarray:
    """ε of each frame for two or more ASE calculators (eV/Å)."""
    from lumacryst.analysis.calculators import plain_info
    from lumacryst.core.cancel import tracked

    calculators = list(calculators)
    if len(calculators) < 2:
        raise SelectionFailed("a committee needs at least two models")
    out = []
    for frame in tracked(list(frames)):
        forces = []
        for calc in calculators:
            atoms = frame.copy()
            plain_info(atoms)
            atoms.calc = calc
            forces.append(atoms.get_forces())
        f = np.array(forces)
        out.append(np.sqrt(((f - f.mean(axis=0)) ** 2).sum(axis=2).mean(axis=0)).max())
    return np.array(out)


def too_close(atoms, closest: float) -> bool:
    from ase.data import covalent_radii

    from lumacryst.core.neighbors import neighbor_list

    radii = covalent_radii[atoms.numbers]
    i, j, d = neighbor_list("ijd", atoms, max(0.1, closest * 2 * float(radii.max())))
    return bool(len(d) and (d < closest * (radii[i] + radii[j])).any())


def choose(runs: list[Deviation], count: int = 50, low: float = LOW, high: float = HIGH,
           gap: int = 5, closest: float = 0.6, seed: int = 0) -> Choice:  # fmt: skip
    """At most ``count`` candidates of the runs, read from their trajectories."""
    from lumacryst.core.cancel import tracked
    from lumacryst.io.trajectory import TrajectoryReader

    if not 0 <= low < high:
        raise SelectionFailed("the window needs 0 ≤ low < high")
    if count < 1:
        raise SelectionFailed("choose at least one structure")
    values = np.concatenate([r.largest for r in runs])
    known = int((values < low).sum())
    failed = int((values >= high).sum() + np.isnan(values).sum())
    candidates = [(k, int(f), float(e)) for k, r in enumerate(runs)
                  for f, e in zip(r.frames, r.largest, strict=True) if low <= e < high]  # fmt: skip
    notes: list[str] = []
    result = Choice([], known, len(candidates), failed, values, low, high, notes)
    if not candidates:
        notes.append("Nothing lies in the window")
        return result
    # equal shares of the window's ε, so that the many mild frames do not crowd out the few
    # strong ones; within a share, runs in turn
    rng = np.random.default_rng(seed)
    edges = np.linspace(low, high, 6)
    bins: list[list] = [[] for _ in range(5)]
    for c in rng.permutation(len(candidates)):
        k, f, e = candidates[c]
        bins[min(4, int(np.searchsorted(edges, e, side="right")) - 1)].append((k, f, e))
    taken: list[tuple[int, int, float]] = []
    used: dict[int, list[int]] = {}
    while len(taken) < count and any(bins):
        for part in bins:
            part.sort(key=lambda c: len(used.get(c[0], [])))  # stable: random within a run
            while part:
                k, f, e = part.pop(0)
                if all(abs(f - other) >= gap for other in used.get(k, [])):
                    used.setdefault(k, []).append(f)
                    taken.append((k, f, e))
                    break
            if len(taken) == count:
                break
    readers: dict[int, object] = {}
    close = 0
    try:
        for k, f, e in tracked(sorted(taken), lambda c: runs[c[0]].run):
            if k not in readers:
                readers[k] = TrajectoryReader(runs[k].path)
            atoms = readers[k][f].copy()
            if too_close(atoms, closest):
                close += 1
                continue
            atoms.calc = None
            atoms.info = {"config_type": "new", "run": runs[k].run, "frame": f,
                          "deviation": round(e, 5)}  # fmt: skip
            result.frames.append(atoms)
    finally:
        for reader in readers.values():
            reader.close()
    if close:
        notes.append(f"{close} chosen frame(s) had atoms nearly on top of each other and were "
                     "left out")  # fmt: skip
    if len(taken) < min(count, len(candidates)):
        notes.append(f"The rest of the candidates lie within {gap} frames of one chosen")
    return result


def as_training_set(choice: Choice):
    """The chosen structures as a set whose DFT inputs R01 writes."""
    from lumacryst.builders.training_set import TrainingSet

    if not choice.frames:
        raise SelectionFailed("no structure was chosen")
    return TrainingSet(list(choice.frames), (1, 1, 1),
                       [f"chosen where the models disagree by {choice.low:g} to {choice.high:g} "
                        "eV/Å"])  # fmt: skip
