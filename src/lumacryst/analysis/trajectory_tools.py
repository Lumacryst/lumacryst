"""Cleaning up a trajectory before anything is measured from it (M07).

Four corrections, which sound like housekeeping and are not: each of them changes the
answer to a question people ask of a trajectory.

* **Unwrap.** An atom that leaves the cell reappears on the other side, so its
  displacement over one frame looks like the width of the box. Any mean-square
  displacement, diffusion coefficient or trajectory line computed from wrapped
  coordinates is wrong, usually by orders of magnitude. Unwrapping follows each atom
  continuously by removing the jump whenever it exceeds half a cell vector.
* **Centre-of-mass correction.** A cell with no momentum constraint drifts, and the
  drift adds a spurious linear term to every displacement. Subtracting the centre of
  mass each frame removes it. It matters most for exactly the quantity people want:
  a diffusion coefficient fitted through a drifting system is too large.
* **Smoothing.** Thermal noise swamps a structural change over a few frames. A moving
  average over a window shows the change; it also flattens real fast motion, so the
  window is the user's to choose and the report says what it was.
* **Time averaging.** The mean structure over a run is what a diffraction experiment
  sees and what a "where do the atoms sit on average" question means. It is not a
  snapshot: averaging a diffusing atom gives a position no atom ever occupied, so the
  report says when the spread is large enough for the average to be misleading.

The order is not arbitrary: unwrapping must come before any averaging or smoothing, or
the jumps are averaged in; the centre-of-mass correction must come after unwrapping,
or the drift is computed from wrapped coordinates. :func:`process` applies them in the
order that is correct rather than the order they are asked for.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Smoothing windows are odd, so a frame's average is centred on it.
DEFAULT_WINDOW = 5
#: Above this root-mean-square spread, a time-averaged position is not a position any
#: atom held, and the report says so.
SPREAD_WARNING = 0.5


class TrajectoryToolError(Exception):
    """Raised when a trajectory cannot be processed, with the reason in words."""


@dataclass
class ProcessReport:
    """What was done to the trajectory, and what it changed."""

    frames: int = 0
    atoms: int = 0
    unwrapped: bool = False
    #: Largest single-frame jump removed by unwrapping, in Å.
    largest_jump: float = 0.0
    centred: bool = False
    #: How far the centre of mass drifted over the run, in Å.
    drift: float = 0.0
    smoothed: int = 0
    averaged: bool = False
    #: Root-mean-square spread of each atom about its time average, in Å.
    spread: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = [f"{self.frames} frames, {self.atoms} atoms"]
        if self.unwrapped:
            parts.append(f"unwrapped (largest jump removed {self.largest_jump:.2f} Å)")
        if self.centred:
            parts.append(f"centre of mass held still (it had drifted {self.drift:.2f} Å)")
        if self.smoothed:
            parts.append(f"smoothed over {self.smoothed} frames")
        if self.averaged:
            parts.append(f"time-averaged (spread {self.spread:.3f} Å)")
        return "; ".join(parts)


def unwrap(positions, cells, pbc=(True, True, True)) -> np.ndarray:
    """Follow each atom continuously across the periodic boundaries.

    Thin wrapper on :func:`lumacryst.analysis.md.unwrap`, kept here so the whole
    pipeline reads in one place.
    """
    from lumacryst.analysis.md import unwrap as _unwrap

    return _unwrap(np.asarray(positions, float), np.asarray(cells, float), pbc)


def remove_drift(positions, masses=None) -> tuple[np.ndarray, float]:
    """Hold the centre of mass still. Returns the positions and how far it had drifted.

    Mass-weighted, because an unweighted centroid is not the centre of mass and a
    system of two species drifts differently in the two pictures.
    """
    positions = np.asarray(positions, float)
    if positions.ndim != 3:
        raise TrajectoryToolError("positions must be (frames, atoms, 3)")
    if masses is None:
        weights = np.ones(positions.shape[1])
    else:
        weights = np.asarray(masses, float).reshape(-1)
        if len(weights) != positions.shape[1]:
            raise TrajectoryToolError("one mass per atom is needed")
        if weights.sum() <= 0:
            raise TrajectoryToolError("the masses add up to nothing")
    centre = (positions * weights[None, :, None]).sum(axis=1) / weights.sum()
    drift = float(np.linalg.norm(centre - centre[0], axis=1).max())
    return positions - centre[:, None, :] + centre[0][None, None, :], drift


def smooth(positions, window: int = DEFAULT_WINDOW) -> np.ndarray:
    """A centred moving average over ``window`` frames.

    The ends are averaged over what there is, rather than padded with zeros or with
    the first frame: a padded end bends the trajectory towards the pad, which looks
    like a real drift.
    """
    positions = np.asarray(positions, float)
    if positions.ndim != 3:
        raise TrajectoryToolError("positions must be (frames, atoms, 3)")
    window = int(window)
    if window < 1:
        raise TrajectoryToolError("the smoothing window must be at least one frame")
    if window == 1 or len(positions) < 2:
        return positions.copy()
    if window % 2 == 0:
        window += 1  # a centred average needs an odd window
    half = window // 2
    out = np.empty_like(positions)
    total = np.cumsum(positions, axis=0)
    for frame in range(len(positions)):
        low = max(0, frame - half)
        high = min(len(positions) - 1, frame + half)
        upper = total[high]
        lower = total[low - 1] if low > 0 else 0.0
        out[frame] = (upper - lower) / (high - low + 1)
    return out


def time_average(positions) -> tuple[np.ndarray, float]:
    """The mean position of each atom, and the root-mean-square spread about it."""
    positions = np.asarray(positions, float)
    if positions.ndim != 3 or len(positions) == 0:
        raise TrajectoryToolError("positions must be (frames, atoms, 3) with at least one frame")
    mean = positions.mean(axis=0)
    spread = float(np.sqrt(((positions - mean[None]) ** 2).sum(axis=2).mean()))
    return mean, spread


def process(positions, cells, *, pbc=(True, True, True), masses=None, unwrap_jumps: bool = True,
            centre: bool = False, window: int = 1, average: bool = False):  # fmt: skip
    """Apply the corrections in the order that is correct. Returns ``(positions, report)``.

    When ``average`` is on the result is one frame: the mean structure.
    """
    positions = np.asarray(positions, float)
    if positions.ndim != 3:
        raise TrajectoryToolError("positions must be (frames, atoms, 3)")
    cells = np.asarray(cells, float)
    report = ProcessReport(frames=len(positions), atoms=positions.shape[1])

    if unwrap_jumps and len(positions) > 1:
        before = np.linalg.norm(np.diff(positions, axis=0), axis=2).max()
        positions = unwrap(positions, cells, pbc)
        after = np.linalg.norm(np.diff(positions, axis=0), axis=2).max()
        report.unwrapped = True
        report.largest_jump = float(max(before - after, 0.0))
    if centre:
        positions, drift = remove_drift(positions, masses)
        report.centred = True
        report.drift = drift
    if window and int(window) > 1:
        positions = smooth(positions, int(window))
        report.smoothed = int(window) + (1 if int(window) % 2 == 0 else 0)
    if average:
        mean, spread = time_average(positions)
        positions = mean[None]
        report.averaged = True
        report.spread = spread
        if spread > SPREAD_WARNING:
            report.warnings.append(
                f"The atoms move {spread:.2f} Å about their average positions, so the "
                "average is not a structure any frame held — for a diffusing system it "
                "is a smear rather than a snapshot."
            )
    return positions, report


# ------------------------------------------------------------------ the trails
@dataclass
class Trails:
    """The path each atom took, ready to draw as lines (E15)."""

    #: (atoms, frames, 3) — one polyline per atom.
    paths: np.ndarray
    #: Which atoms these are, by index into the structure.
    atoms: np.ndarray
    frames: int = 0

    def segments(self) -> np.ndarray:
        """The paths as (2M, 3) line-segment endpoints, which is what the scene wants."""
        if self.paths.shape[1] < 2:
            return np.zeros((0, 3))
        starts = self.paths[:, :-1, :]
        ends = self.paths[:, 1:, :]
        return np.stack([starts, ends], axis=2).reshape(-1, 3)

    def __len__(self) -> int:
        return len(self.paths)


def trails(positions, cells, *, pbc=(True, True, True), atoms=None, window: int = 0,
           unwrap_jumps: bool = True) -> Trails:  # fmt: skip
    """The paths atoms took over a run, for drawing in the viewport (E15).

    Unwrapped by default: a wrapped trail draws a line straight across the cell every
    time an atom crosses a boundary, which is the one thing a trail must not do.
    """
    positions = np.asarray(positions, float)
    if positions.ndim != 3:
        raise TrajectoryToolError("positions must be (frames, atoms, 3)")
    if len(positions) < 2:
        raise TrajectoryToolError("a trail needs at least two frames")
    if unwrap_jumps:
        positions = unwrap(positions, np.asarray(cells, float), pbc)
    if window and int(window) > 1:
        positions = smooth(positions, int(window))
    chosen = np.arange(positions.shape[1]) if atoms is None else np.asarray(atoms, int).reshape(-1)
    if len(chosen) and (chosen.min() < 0 or chosen.max() >= positions.shape[1]):
        raise TrajectoryToolError("an atom index is outside the trajectory")
    paths = np.ascontiguousarray(positions[:, chosen, :].transpose(1, 0, 2))
    return Trails(paths=paths, atoms=chosen, frames=len(positions))
