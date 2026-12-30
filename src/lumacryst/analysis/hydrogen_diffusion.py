"""Diffusion coefficient against temperature, and the activation energy with its
uncertainty, from MD runs (R59).

**D at one temperature.** The hydrogens' positions are unwrapped frame by frame and the
drift of the host lattice (its centre of mass, not the whole cell's) is taken off. After
the equilibration is dropped, each run is cut into blocks, and in each block each
hydrogen's mean squared displacement, averaged over time origins, gives a slope:
MSD = 6 D τ + c over 10–50 % of the block. D is the mean of these slopes, and its error
the standard error of that mean over hydrogens, blocks and copies. That scatter is the real
uncertainty; the error of a straight-line fit through one MSD curve is not, because its
points are all made of the same few hops.

**Activation energy.** ln D = ln D₀ − E_a / k_B T, fitted by least squares weighted with
the error of each ln D. If the points scatter more than their errors allow (reduced χ² above
1), the errors of E_a and D₀ are scaled up by its root. A temperature is left out, and named,
when the hydrogens moved less than 3 Å (root mean square) in the whole run or when its D
is not twice its error: too few hops to count.

The runs are those of :mod:`lumacryst.builders.hydrogen_diffusion`, or any folders with a
temperature in their names (``800K``, ``T800K_2``) and a trajectory inside.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KB = 8.617333262e-5  # eV/K
A2_PS_TO_CM2_S = 1e-4
KJ_MOL = 96.48533212
#: Root mean square distance (Å) a hydrogen must have gone for its run to count.
MOVED = 3.0
FRAMES = ("dump.lammpstrj", "movie.xyz", "XDATCAR", "vasprun.xml")


class DiffusionError(ValueError):
    """No diffusion coefficient can be given."""


@dataclass
class Point:
    """D at one temperature."""

    temperature: float  # K
    d: float  # Å²/ps
    error: float  # standard error, Å²/ps
    samples: int  # hydrogens × blocks × copies
    moved: float  # rms displacement over a whole run, Å
    runs: list[str] = field(default_factory=list)
    lag: np.ndarray | None = None  # ps
    msd: np.ndarray | None = None  # Å², averaged over hydrogens and copies

    @property
    def cm2_s(self) -> float:
        return self.d * A2_PS_TO_CM2_S

    @property
    def usable(self) -> bool:
        return self.moved >= MOVED and self.d > 2 * self.error > 0


@dataclass
class Arrhenius:
    barrier: float  # eV
    barrier_error: float
    prefactor: float  # Å²/ps
    log_error: float  # standard error of ln D0
    covariance: np.ndarray  # of (ln D0, Ea)
    chi2: float  # reduced; nan with two points

    def d(self, temperature) -> np.ndarray:
        """D at a temperature, Å²/ps."""
        t = np.asarray(temperature, float)
        return self.prefactor * np.exp(-self.barrier / (KB * t))

    def spread(self, temperature) -> np.ndarray:
        """The factor D is uncertain by there (one standard error of ln D, exponentiated)."""
        x = -1.0 / (KB * np.atleast_1d(np.asarray(temperature, float)))
        a = np.vstack([np.ones_like(x), x])
        return np.exp(np.sqrt(np.einsum("ik,ij,jk->k", a, self.covariance, a)))


@dataclass
class HydrogenDiffusion:
    points: list[Point]
    fit: Arrhenius | None
    solute: str = "H"
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{'T (K)':>7} {'D (cm²/s)':>11} {'± ':>9} {'moved (Å)':>10}  samples"]
        for p in self.points:
            mark = "" if p.usable else "  left out: too few hops"
            lines.append(f"{p.temperature:7.0f} {p.cm2_s:11.3e} {p.error * A2_PS_TO_CM2_S:9.1e} "
                         f"{p.moved:10.1f}  {p.samples}{mark}")  # fmt: skip
        if self.fit is not None:
            f = self.fit
            d0 = f.prefactor * A2_PS_TO_CM2_S
            lines += [
                "",
                f"Activation energy  {f.barrier:.3f} ± {f.barrier_error:.3f} eV "
                f"({f.barrier * KJ_MOL:.1f} ± {f.barrier_error * KJ_MOL:.1f} kJ/mol)",
                f"D0  {d0:.2e} cm²/s (within a factor {np.exp(f.log_error):.2f})",
                f"At 300 K the line gives {float(f.d(300.0)) * A2_PS_TO_CM2_S:.1e} cm²/s, within a "
                f"factor {float(f.spread(300.0)[0]):.1f}: an extrapolation",
            ]
        return "\n".join(lines + [""] * bool(self.notes) + self.notes)

    def table(self) -> str:
        rows = ["temperature_K,D_cm2_s,standard_error_cm2_s,rms_displacement_A,samples,used"]
        rows += [f"{p.temperature:g},{p.cm2_s:.6e},{p.error * A2_PS_TO_CM2_S:.6e},{p.moved:.3f},"
                 f"{p.samples},{int(p.usable)}" for p in self.points]  # fmt: skip
        return "\n".join(rows) + "\n"


# ------------------------------------------------------------------------ one trajectory
class Tracker:
    """Unwraps the solutes and the host's centre of mass while frames go by, so that a long
    trajectory is never held whole."""

    def __init__(self, symbols, masses, solute: str = "H"):
        symbols = np.asarray(symbols)
        self.own = np.flatnonzero(symbols == solute)
        self.host = np.flatnonzero(symbols != solute)
        if not len(self.own):
            raise DiffusionError(f"there is no {solute} in the trajectory")
        self.masses = np.asarray(masses, float)[self.host]
        self._last = None
        self._path = None
        self._drift = np.zeros(3)
        self.frames: list[np.ndarray] = []

    def add(self, positions, cell, pbc=(True, True, True)) -> None:
        positions, cell = np.asarray(positions, float), np.asarray(cell, float)
        if self._last is None:
            self._path = positions[self.own].copy()
        else:
            f = (positions - self._last) @ np.linalg.inv(cell)
            f[:, np.asarray(pbc, bool)] -= np.round(f[:, np.asarray(pbc, bool)])
            step = f @ cell
            self._path = self._path + step[self.own]
            if len(self.host):
                self._drift = self._drift + self.masses @ step[self.host] / self.masses.sum()
        self._last = positions.copy()
        self.frames.append(self._path - self._drift)

    def paths(self) -> np.ndarray:
        """(frames, solutes, 3), Å, in the host's frame."""
        return np.array(self.frames)


def slopes(paths: np.ndarray, frame_ps: float, blocks: int = 4,
           window: tuple[float, float] = (0.1, 0.5)) -> np.ndarray:  # fmt: skip
    """D (Å²/ps) of each block and solute: (blocks, solutes)."""
    from lumacryst.analysis.md import msd_fft

    size = len(paths) // blocks
    if size < 10:
        raise DiffusionError(f"{len(paths)} frames are too few for {blocks} blocks")
    first, last = max(1, int(window[0] * (size - 1))), max(3, int(window[1] * (size - 1)))
    t = np.arange(first, last + 1) * frame_ps
    a = np.vstack([t, np.ones_like(t)]).T
    out = []
    for b in range(blocks):
        curve = msd_fft(paths[b * size : (b + 1) * size])[first : last + 1]
        coefficients, *_ = np.linalg.lstsq(a, curve, rcond=None)
        out.append(coefficients[0] / 6.0)
    return np.array(out)


def point(temperature: float, runs: dict[str, np.ndarray], frame_ps: float,
          blocks: int = 4) -> Point:  # fmt: skip
    """D at one temperature from the paths of its runs, equilibration already dropped."""
    from lumacryst.analysis.md import msd_fft

    values = np.concatenate([slopes(p, frame_ps, blocks).ravel() for p in runs.values()])
    shortest = min(len(p) for p in runs.values())
    curve = np.mean([msd_fft(p[:shortest]).mean(axis=1) for p in runs.values()], axis=0)
    half = max(2, shortest // 2)
    d = float(values.mean())
    error = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.inf
    length = float(np.mean([len(p) for p in runs.values()])) * frame_ps
    moved = float(np.sqrt(6 * max(d, 0.0) * length))
    return Point(float(temperature), d, error, len(values), moved, list(runs),
                 np.arange(half) * frame_ps, curve[:half])  # fmt: skip


# --------------------------------------------------------------------------- Arrhenius
def arrhenius(temperatures, d, errors) -> Arrhenius:
    """Weighted straight line through ln D against 1/T."""
    t, d, e = (np.asarray(v, float) for v in (temperatures, d, errors))
    if len(t) < 2 or len(set(t.tolist())) < 2:
        raise DiffusionError("an activation energy needs at least two temperatures")
    if np.any(d <= 0) or np.any(e <= 0):
        raise DiffusionError("the diffusion coefficients and their errors must be positive")
    y, sigma = np.log(d), e / d
    a = np.vstack([np.ones_like(t), -1.0 / (KB * t)]).T
    w = a / sigma[:, None]
    covariance = np.linalg.inv(w.T @ w)
    log_d0, barrier = covariance @ (w.T @ (y / sigma))
    free = len(t) - 2
    chi2 = float("nan")
    if free > 0:
        chi2 = float((((y - a @ np.array([log_d0, barrier])) / sigma) ** 2).sum() / free)
        covariance = covariance * max(1.0, chi2)
    return Arrhenius(float(barrier), float(np.sqrt(covariance[1, 1])), float(np.exp(log_d0)),
                     float(np.sqrt(covariance[0, 0])), covariance, chi2)  # fmt: skip


def from_paths(paths: dict[float, dict[str, np.ndarray]], frame_ps: float, blocks: int = 4,
               solute: str = "H", notes=()) -> HydrogenDiffusion:  # fmt: skip
    """The whole analysis from unwrapped paths, by temperature and run name."""
    points = [point(t, paths[t], frame_ps, blocks) for t in sorted(paths)]
    notes = list(notes)
    good = [p for p in points if p.usable]
    fit = None
    if len(good) >= 2:
        fit = arrhenius([p.temperature for p in good], [p.d for p in good],
                        [p.error for p in good])  # fmt: skip
        if len(good) == 2:
            notes.append("Two temperatures give a line but no check of it: run more")
        elif fit.chi2 > 3:
            notes.append(f"The points scatter more than their errors (χ² {fit.chi2:.1f} per degree "
                         "of freedom): the errors of the fit are scaled up, and the line may "
                         "not be straight")  # fmt: skip
    else:
        notes.append("Fewer than two temperatures with enough hops: run longer or hotter")
    return HydrogenDiffusion(points, fit, solute, notes)


# ----------------------------------------------------------------------------- folders
def _trajectory(folder: Path) -> Path | None:
    for name in FRAMES:
        if (folder / name).is_file():
            return folder / name
    from lumacryst.io.trajectory import trajectory_format

    skip = ("model.xyz", "final.xyz")  # GPUMD's start and end, one frame each
    for path in sorted(p for p in folder.iterdir() if p.is_file() and p.name not in skip):
        if path.suffix in (".xyz", ".extxyz", ".lammpstrj", ".traj") and trajectory_format(path):
            return path
    return None


def follow(path, solute: str = "H", every: int = 1) -> np.ndarray:
    """The solutes' unwrapped paths in a trajectory file."""
    from lumacryst.core.cancel import tracked
    from lumacryst.io.trajectory import TrajectoryReader

    reader = TrajectoryReader(path)
    try:
        first = reader[0]
        tracker = Tracker(first.get_chemical_symbols(), first.get_masses(), solute)
        for k in tracked(range(0, len(reader), max(1, int(every)))):
            atoms = reader[k]
            tracker.add(atoms.positions, atoms.cell.array, atoms.pbc)
        return tracker.paths()
    finally:
        reader.close()


def read(folder, frame_ps: float | None = None, skip: float | None = None, blocks: int = 4,
         solute: str | None = None, every: int = 1) -> HydrogenDiffusion:  # fmt: skip
    """D(T) and the activation energy from the runs in ``folder``. ``frame_ps`` and ``skip``
    default to what the inputs were written with."""
    from lumacryst.builders.hydrogen_diffusion import MANIFEST
    from lumacryst.core.cancel import tracked
    from lumacryst.io.trajectory import TrajectoryError

    folder = Path(folder)
    manifest: dict = {}
    if (folder / MANIFEST).is_file():
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        runs = [(r["name"], float(r["temperature_K"])) for r in manifest["runs"]]
    else:
        runs = []
        for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
            match = re.search(r"(\d+(?:\.\d+)?)\s*K(?![a-zA-Z])", sub.name)
            if match:
                runs.append((sub.name, float(match.group(1))))
        if not runs:
            raise DiffusionError(f"{folder.name}: no {MANIFEST}, and no folder with a "
                                 "temperature in its name, such as 800K")  # fmt: skip
    frame_ps = frame_ps or manifest.get("frame_ps")
    if not frame_ps:
        raise DiffusionError("give the time between frames: these runs were not written here")
    frame_ps = float(frame_ps) * max(1, int(every))
    skip = float(manifest.get("skip", 0.2) if skip is None else skip)
    if not 0 <= skip < 0.9:
        raise DiffusionError("drop between 0 and 90 % of each run as equilibration")
    solute = solute or manifest.get("solute", "H")
    paths: dict[float, dict[str, np.ndarray]] = {}
    notes, missing, lengths = [], [], set()
    for name, temperature in tracked(runs, lambda run: run[0]):
        where = _trajectory(folder / name) if (folder / name).is_dir() else None
        if where is None:
            missing.append(name)
            continue
        try:
            track = follow(where, solute, every)
        except (TrajectoryError, OSError) as error:
            notes.append(f"{name}: {error}")
            continue
        track = track[int(skip * len(track)) :]
        if len(track) < 10 * blocks:
            notes.append(f"{name}: only {len(track)} frames after the equilibration; left out")
            continue
        lengths.add(len(track))
        paths.setdefault(temperature, {})[name] = track
    if missing:
        notes.append("No frames yet in " + ", ".join(missing))
    if not paths:
        raise DiffusionError("no run has enough frames\n" + "\n".join(notes))
    if len(lengths) > 1:
        notes.append("The runs differ in length: some may not have finished")
    return from_paths(paths, frame_ps, blocks, solute, notes)
