"""Histograms, scatter plots and spatial profiles of per-atom data (M08).

Bond lengths and angles have their own module (``analysis.distributions``, M06);
this one is about the per-atom columns a structure carries — a charge, a
coordination number, a height, a force, a speed.

Four ways of looking at a column of numbers, one per atom — a charge, a coordination
number, a displacement, a force, a height. The point of having them in one place is
that each answers a question the others cannot:

* **a histogram** shows whether a property is one population or several. Two peaks in
  a charge distribution mean two chemical environments, which a mean hides completely.
* **a scatter plot** of two properties shows whether they are related: coordination
  against charge, displacement against height.
* **a spatial profile** bins a property along a direction, which is how a slab's
  structure is read — a density profile across an interface, a charge profile through
  a depletion layer, where the vacuum really starts.
* **a time series** over a trajectory shows whether any of it is still changing.

Everything here takes plain arrays and returns plain arrays, so it stays testable and
the window does nothing but draw.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: How many bins to use when nobody says.
DEFAULT_BINS = 40
#: Ways of reducing the values in one spatial bin.
REDUCTIONS = {
    "mean": "Mean",
    "sum": "Sum",
    "count": "How many atoms",
    "density": "Number density",
    "min": "Smallest",
    "max": "Largest",
}


class DistributionError(Exception):
    """Raised when a plot cannot be made, with the reason in words."""


@dataclass
class Histogram:
    """Counts in bins, with the edges they fall between."""

    counts: np.ndarray
    edges: np.ndarray
    name: str = ""
    units: str = ""
    #: Statistics worth printing beside the plot.
    mean: float = 0.0
    deviation: float = 0.0
    smallest: float = 0.0
    largest: float = 0.0
    atoms: int = 0

    @property
    def centres(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    def describe(self) -> str:
        unit = f" {self.units}" if self.units else ""
        return (
            f"{self.name or 'value'}: mean {self.mean:.4g}{unit}, spread "
            f"{self.deviation:.4g}, range {self.smallest:.4g} to {self.largest:.4g}, "
            f"{self.atoms} atoms in {len(self.counts)} bins"
        )


@dataclass
class Profile:
    """A property reduced in bins along one direction."""

    positions: np.ndarray
    values: np.ndarray
    counts: np.ndarray
    axis: int = 2
    reduction: str = "mean"
    name: str = ""
    units: str = ""
    empty_bins: int = 0
    warnings: list[str] = field(default_factory=list)

    def describe(self) -> str:
        label = REDUCTIONS.get(self.reduction, self.reduction)
        text = (
            f"{label} of {self.name or 'value'} along {'abc'[self.axis]} in {len(self.values)} bins"
        )
        if self.empty_bins:
            text += f"; {self.empty_bins} bin(s) hold no atoms"
        return text


def histogram(values, bins: int = DEFAULT_BINS, name: str = "", units: str = "",
              low: float | None = None, high: float | None = None) -> Histogram:  # fmt: skip
    """A histogram of per-atom values, with the statistics that go beside it."""
    values = np.asarray(values, float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise DistributionError("there are no finite values to histogram")
    if int(bins) < 1:
        raise DistributionError("a histogram needs at least one bin")
    span = (float(values.min()) if low is None else float(low),
            float(values.max()) if high is None else float(high))  # fmt: skip
    if span[1] <= span[0]:
        # every atom has the same value: one bin around it, rather than an error
        span = (span[0] - 0.5, span[0] + 0.5)
    counts, edges = np.histogram(values, bins=int(bins), range=span)
    return Histogram(
        counts=counts, edges=edges, name=name, units=units,
        mean=float(values.mean()), deviation=float(values.std()),
        smallest=float(values.min()), largest=float(values.max()), atoms=int(values.size),
    )  # fmt: skip


def profile(positions, values=None, axis: int = 2, bins: int = DEFAULT_BINS,
            reduction: str = "mean", cell=None, name: str = "",
            units: str = "") -> Profile:  # fmt: skip
    """Bin a per-atom property along one direction (spatial binning).

    With ``values`` omitted the profile counts atoms, which is the number-density
    profile people use to find where a slab ends and the vacuum begins. ``cell`` makes
    the bins span the cell rather than only the atoms, so an empty region of vacuum
    shows as empty rather than being squeezed out.
    """
    positions = np.asarray(positions, float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise DistributionError("positions must be (atoms, 3)")
    if axis not in (0, 1, 2):
        raise DistributionError("the axis is 0, 1 or 2")
    if reduction not in REDUCTIONS:
        raise DistributionError(
            f"unknown reduction {reduction!r}; try one of {', '.join(REDUCTIONS)}"
        )
    if int(bins) < 1:
        raise DistributionError("a profile needs at least one bin")
    if not len(positions):
        raise DistributionError("there are no atoms to bin")

    if cell is not None:
        cell = np.asarray(cell, float).reshape(3, 3)
        vector = cell[axis]
        length = float(np.linalg.norm(vector))
        if length <= 0:
            raise DistributionError(f"the cell has no {'abc'[axis]} vector to bin along")
        unit = vector / length
        along = positions @ unit
        span = (0.0, length)
    else:
        along = positions[:, axis]
        span = (float(along.min()), float(along.max()))
        if span[1] <= span[0]:
            span = (span[0] - 0.5, span[0] + 0.5)

    edges = np.linspace(span[0], span[1], int(bins) + 1)
    index = np.clip(np.digitize(along, edges) - 1, 0, int(bins) - 1)
    counts = np.bincount(index, minlength=int(bins)).astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])

    if reduction in ("count", "density"):
        out = counts.copy()
        if reduction == "density":
            width = float(edges[1] - edges[0])
            area = 1.0
            if cell is not None:
                others = [i for i in (0, 1, 2) if i != axis]
                area = float(np.linalg.norm(np.cross(cell[others[0]], cell[others[1]])))
            out = counts / max(width * area, 1e-12)
        result = Profile(positions=centres, values=out, counts=counts, axis=axis,
                         reduction=reduction, name=name or "atoms",
                         units="atoms/Å³" if reduction == "density" else "atoms")  # fmt: skip
    else:
        if values is None:
            raise DistributionError(f"the {reduction} of what? Choose a property to bin.")
        values = np.asarray(values, float).reshape(-1)
        if len(values) != len(positions):
            raise DistributionError("one value per atom is needed")
        out = np.full(int(bins), np.nan)
        for bin_index in range(int(bins)):
            picked = values[index == bin_index]
            picked = picked[np.isfinite(picked)]
            if not picked.size:
                continue
            out[bin_index] = {
                "mean": picked.mean, "sum": picked.sum,
                "min": picked.min, "max": picked.max,
            }[reduction]()  # fmt: skip
        result = Profile(positions=centres, values=out, counts=counts, axis=axis,
                         reduction=reduction, name=name, units=units)  # fmt: skip

    result.empty_bins = int((counts == 0).sum())
    if result.empty_bins and reduction not in ("count", "density"):
        result.warnings.append(
            f"{result.empty_bins} of {int(bins)} bins hold no atoms, so the line breaks "
            "there. Fewer bins, or a profile of the atom count, may read better."
        )
    return result


def time_series(frames, reduce: str = "mean"):
    """Reduce a per-frame array of values to one number a frame.

    ``frames`` is (frames, atoms) or a list of arrays of any lengths — a trajectory
    whose frames hold different numbers of atoms is allowed, because one often does.
    """
    if reduce not in ("mean", "sum", "min", "max"):
        raise DistributionError(f"unknown reduction {reduce!r}")
    out = []
    for frame in frames:
        values = np.asarray(frame, float).reshape(-1)
        values = values[np.isfinite(values)]
        out.append(float(getattr(values, reduce)()) if values.size else float("nan"))
    if not out:
        raise DistributionError("there are no frames to reduce")
    return np.asarray(out, float)


def correlation(first, second) -> float:
    """Pearson's r between two per-atom properties, for a scatter plot's caption."""
    first = np.asarray(first, float).reshape(-1)
    second = np.asarray(second, float).reshape(-1)
    if len(first) != len(second):
        raise DistributionError("the two properties must have one value per atom each")
    good = np.isfinite(first) & np.isfinite(second)
    if good.sum() < 2:
        return float("nan")
    first, second = first[good], second[good]
    if first.std() == 0 or second.std() == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])
