"""Bond-length and bond-angle distributions (M06).

What the bonds in a structure — or across the frames of a run — actually measure.
A bond length is |r_j + offset·cell − r_i| over the bonds the viewer draws, so what
is counted here is what is on screen. A bond angle is the angle at an atom between
two of its bonds, which is the quantity a tetrahedral or octahedral site is judged
by; every pair of bonds at an atom counts once.

Both come back as histograms *and* as the numbers people quote: how many, the mean,
the spread, the smallest and the largest. Rows are per element pair (A–B, unordered)
and per element triple (A–B–C with B in the middle, the outer two unordered), with a
total row over everything.

Over a trajectory the frames are counted together, so the histogram is the
distribution over the whole run and the mean is the mean over the whole run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import Bonds, Structure

#: Bins used when the caller does not say.
LENGTH_BINS = 120
ANGLE_BINS = 120
#: Angles are reported over the whole range two bonds can make.
ANGLE_RANGE = (0.0, 180.0)


class DistributionError(Exception):
    """There is nothing to make a distribution from."""


@dataclass(frozen=True)
class Series:
    """One row of a distribution: a population and its histogram."""

    key: tuple[str, ...]
    values: np.ndarray
    counts: np.ndarray
    edges: np.ndarray

    @property
    def label(self) -> str:
        return "–".join(self.key) if self.key else "all"

    @property
    def centres(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    @property
    def n(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float:
        return float(self.values.mean()) if self.n else float("nan")

    @property
    def spread(self) -> float:
        """Standard deviation of the population."""
        return float(self.values.std()) if self.n else float("nan")

    @property
    def smallest(self) -> float:
        return float(self.values.min()) if self.n else float("nan")

    @property
    def largest(self) -> float:
        return float(self.values.max()) if self.n else float("nan")

    def peak(self) -> float:
        """Where the histogram is highest — the most common value."""
        if not self.counts.any():
            return float("nan")
        return float(self.centres[int(np.argmax(self.counts))])

    def row(self) -> tuple:
        return (self.label, self.n, self.mean, self.spread, self.smallest, self.largest,
                self.peak())  # fmt: skip


@dataclass(frozen=True)
class Distribution:
    """Bond lengths or bond angles, in total and per element combination."""

    kind: str  # "length" or "angle"
    unit: str
    total: Series
    series: list[Series] = field(default_factory=list)
    frames: int = 1

    COLUMNS = ("Group", "Count", "Mean", "Std", "Min", "Max", "Peak")

    def table(self) -> list[tuple]:
        """The total first, then each group by how many it holds."""
        rows = [self.total.row()]
        rows += [s.row() for s in sorted(self.series, key=lambda s: -s.n)]
        return rows

    def text(self) -> str:
        what = "bond lengths" if self.kind == "length" else "bond angles"
        over = f" over {self.frames} frames" if self.frames > 1 else ""
        if not self.total.n:
            return f"No {what} to report{over}."
        return (f"{self.total.n} {what}{over}: mean {self.total.mean:.3f} {self.unit}, "
                f"spread {self.total.spread:.3f}, from {self.total.smallest:.3f} to "
                f"{self.total.largest:.3f}")  # fmt: skip


def bond_vectors(structure: Structure, bonds: Bonds | None = None) -> tuple:
    """(i, j, vector) for every bond, following the periodic image it connects to."""
    bonds = bonds if bonds is not None else detect_bonds(structure, max_atoms=None)
    if bonds is None or len(bonds) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    pairs = np.asarray(bonds.pairs, int)
    offsets = np.asarray(bonds.offsets, int)
    positions = np.asarray(structure.positions, float)
    cell = np.asarray(structure.cell, float) if structure.has_cell else np.zeros((3, 3))
    vectors = positions[pairs[:, 1]] + offsets @ cell - positions[pairs[:, 0]]
    return pairs[:, 0], pairs[:, 1], vectors


def _histogram(values: np.ndarray, bins: int, span: tuple[float, float]):
    counts, edges = np.histogram(values, bins=bins, range=span)
    return counts, edges


def _grouped(
    keys: list[tuple[str, ...]],
    values: np.ndarray,
    bins: int,
    span: tuple[float, float],
    minimum: int,
) -> list[Series]:
    """One series per element combination, in the same bins as the total."""
    buckets: dict[tuple[str, ...], list[int]] = {}
    for index, key in enumerate(keys):
        buckets.setdefault(key, []).append(index)
    series: list[Series] = []
    for key in sorted(buckets):
        picked = buckets[key]
        if len(picked) < minimum:
            continue
        chosen = values[np.asarray(picked, int)]
        counts, edges = _histogram(chosen, bins, span)
        series.append(Series(key, chosen, counts, edges))
    return series


def lengths(structures, bonds=None, bins: int = LENGTH_BINS, span=None,
            minimum: int = 1) -> Distribution:  # fmt: skip
    """Bond-length distribution of one structure or a sequence of frames (M06).

    ``bonds`` may be the bonds already worked out for a single structure; over
    several frames they are found again for each frame, because bonds break and form.
    """
    frames = _frames(structures)
    every: list[np.ndarray] = []
    keys: list[tuple[str, ...]] = []
    for k, structure in enumerate(frames):
        i, j, vectors = bond_vectors(structure, bonds if len(frames) == 1 else None)
        if not len(i):
            continue
        symbols = np.array(structure.to_ase().get_chemical_symbols())
        every.append(np.linalg.norm(vectors, axis=1))
        keys += [tuple(sorted((symbols[a], symbols[b]))) for a, b in zip(i, j, strict=True)]
        del k
    if not every:
        raise DistributionError(
            "No bonds to measure. Bonds are not worked out automatically for very "
            "large structures; Bond Rules will find them."
        )
    values = np.concatenate(every)
    span = span or (float(values.min()) * 0.95, float(values.max()) * 1.05)
    counts, edges = _histogram(values, bins, span)
    return Distribution("length", "Å", Series((), values, counts, edges),
                        _grouped(keys, values, bins, span, minimum), len(frames))  # fmt: skip


def angles(structures, bonds=None, bins: int = ANGLE_BINS, span=ANGLE_RANGE,
           minimum: int = 1) -> Distribution:  # fmt: skip
    """Bond-angle distribution: the angle at each atom between every pair of its bonds."""
    frames = _frames(structures)
    every: list[np.ndarray] = []
    keys: list[tuple[str, ...]] = []
    for structure in frames:
        i, j, vectors = bond_vectors(structure, bonds if len(frames) == 1 else None)
        if not len(i):
            continue
        symbols = np.array(structure.to_ase().get_chemical_symbols())
        found, triples = _angles_at_atoms(i, j, vectors, symbols, len(structure))
        if len(found):
            every.append(found)
            keys += triples
    if not every:
        raise DistributionError(
            "No bond angles to measure: that needs at least one atom with two bonds."
        )
    values = np.concatenate(every)
    counts, edges = _histogram(values, bins, span)
    return Distribution("angle", "°", Series((), values, counts, edges),
                        _grouped(keys, values, bins, span, minimum), len(frames))  # fmt: skip


def _angles_at_atoms(i, j, vectors, symbols, n_atoms: int):
    """Every angle between two bonds meeting at the same atom, with its A–B–C key."""
    # each bond is stored once, so list it from both of its ends
    centre = np.concatenate([i, j])
    other = np.concatenate([j, i])
    arms = np.concatenate([vectors, -vectors])
    lengths_ = np.linalg.norm(arms, axis=1)
    keep = lengths_ > 1e-9
    centre, other, arms, lengths_ = centre[keep], other[keep], arms[keep], lengths_[keep]
    units = arms / lengths_[:, None]

    order = np.argsort(centre, kind="stable")
    centre, other, units = centre[order], other[order], units[order]
    starts = np.searchsorted(centre, np.arange(n_atoms + 1))

    found: list[np.ndarray] = []
    triples: list[tuple[str, ...]] = []
    for atom in range(n_atoms):
        lo, hi = starts[atom], starts[atom + 1]
        if hi - lo < 2:
            continue
        here = units[lo:hi]
        ends = other[lo:hi]
        a, b = np.triu_indices(len(here), k=1)
        cosines = np.clip(np.einsum("ij,ij->i", here[a], here[b]), -1.0, 1.0)
        found.append(np.degrees(np.arccos(cosines)))
        middle = symbols[atom]
        for x, y in zip(ends[a], ends[b], strict=True):
            outer = sorted((symbols[x], symbols[y]))
            triples.append((outer[0], middle, outer[1]))
    if not found:
        return np.zeros(0), []
    return np.concatenate(found), triples


def _frames(structures) -> list[Structure]:
    if isinstance(structures, Structure):
        return [structures]
    frames = [s if isinstance(s, Structure) else Structure.from_ase(s) for s in structures]
    if not frames:
        raise DistributionError("No frames to measure.")
    return frames
