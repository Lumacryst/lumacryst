"""Cluster analysis (M09): which atoms belong together.

Two atoms are in the same cluster when they are closer than a cutoff, directly or
through a chain of such neighbours (connected components of the cutoff graph,
across periodic boundaries). Restricted to some elements, this finds precipitates
in an alloy, droplets in a vapour, or the ions of a salt that have paired up; with
every element, it splits a structure into its molecules.

For each cluster: its size and composition, its centre of mass and radius of
gyration with the cluster made whole across the boundaries first, and whether it
**percolates** — is joined to its own periodic image, so that it has no centre and
no size, only a direction in which it is infinite. A cluster that wraps the cell is
the commonest way for a cluster analysis to report nonsense (a centre of mass in
the middle of the cell for a sheet that touches both faces), so it is detected by
following the image offsets round every loop, not guessed at.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


class ClusterError(ValueError):
    """The clusters cannot be found as asked."""


@dataclass
class Cluster:
    index: int
    atoms: np.ndarray  # atom indices
    composition: dict[str, int]
    centre: np.ndarray  # centre of mass, Å (NaN when it percolates)
    radius_of_gyration: float  # Å (NaN when it percolates)
    percolates: tuple[bool, bool, bool] = (False, False, False)  # along a, b, c

    @property
    def size(self) -> int:
        return len(self.atoms)

    @property
    def formula(self) -> str:
        return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(self.composition.items()))

    @property
    def infinite(self) -> bool:
        return any(self.percolates)


@dataclass
class ClusterResult:
    clusters: list[Cluster]
    labels: np.ndarray  # per atom: cluster index, -1 for atoms not considered
    cutoff: float
    elements: tuple[str, ...] = ()
    min_size: int = 1
    notes: list[str] = field(default_factory=list)

    @property
    def sizes(self) -> np.ndarray:
        return np.array([c.size for c in self.clusters], int)

    def histogram(self) -> dict[int, int]:
        """Number of clusters of each size."""
        return dict(sorted(Counter(self.sizes.tolist()).items()))

    def summary(self) -> str:
        n_atoms = int((self.labels >= 0).sum())
        what = ", ".join(self.elements) if self.elements else "all atoms"
        lines = [f"{len(self.clusters)} cluster(s) of {what} within {self.cutoff:g} Å, "
                 f"{n_atoms} atom(s) in them"]  # fmt: skip
        if self.clusters:
            big = self.clusters[0]
            lines.append(
                f"largest: {big.size} atoms ({big.formula})"
                + (" — joined to its own image, so infinite" if big.infinite else "")
            )
            sizes = self.sizes
            lines.append(f"mean size {sizes.mean():.2f}; weight-average size "
                         f"{(sizes ** 2).sum() / sizes.sum():.2f}")  # fmt: skip
        return "\n".join(lines + self.notes)


def find_clusters(structure, cutoff: float, elements=(), min_size: int = 1,
                  pair_cutoffs: dict | None = None) -> ClusterResult:  # fmt: skip
    """Clusters of ``structure`` (an ASE Atoms or LumaCryst Structure).

    ``elements``: only these atoms take part (none: all). ``pair_cutoffs``: a
    cutoff per element pair, {("Cu", "Cu"): 3.0}, replacing ``cutoff`` for that pair.
    Clusters smaller than ``min_size`` are dropped (their atoms get label −1). The
    clusters are numbered from the largest.
    """
    from lumacryst.core.neighbors import neighbor_list

    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    n = len(atoms)
    if cutoff <= 0:
        raise ClusterError("the cutoff must be positive")
    symbols = np.array(atoms.get_chemical_symbols())
    chosen = np.ones(n, bool)
    if elements:
        unknown = sorted(set(elements) - set(symbols))
        if len(unknown) == len(set(elements)):
            raise ClusterError(f"there are no {', '.join(unknown)} atoms here")
        chosen = np.isin(symbols, list(elements))
    reach = max([cutoff, *(pair_cutoffs or {}).values()])
    i, j, shift = neighbor_list("ijS", atoms, reach) if n else (np.empty(0, int),) * 3
    d = np.linalg.norm(atoms.positions[j] - atoms.positions[i] + shift @ atoms.cell.array, axis=1)
    keep = chosen[i] & chosen[j]
    if pair_cutoffs:
        limit = np.full(len(i), cutoff)
        for (a, b), value in pair_cutoffs.items():
            hit = ((symbols[i] == a) & (symbols[j] == b)) | ((symbols[i] == b) & (symbols[j] == a))
            limit[hit] = float(value)
        keep &= d <= limit
    else:
        keep &= d <= cutoff
    i, j, shift = i[keep], j[keep], shift[keep]

    # breadth-first walk: label each atom and record its image offset in the cluster
    order = np.argsort(i, kind="stable")
    i, j, shift = i[order], j[order], shift[order]
    starts = np.searchsorted(i, np.arange(n + 1))
    label = np.full(n, -1)
    image = np.zeros((n, 3), int)
    perc: list[np.ndarray] = []
    groups: list[list[int]] = []
    for seed in np.flatnonzero(chosen):
        if label[seed] >= 0:
            continue
        k = len(groups)
        label[seed] = k
        members, wrap = [seed], np.zeros(3, bool)
        queue = [seed]
        while queue:
            a = queue.pop()
            for p in range(starts[a], starts[a + 1]):
                b = j[p]
                want = image[a] + shift[p]
                if label[b] < 0:
                    label[b] = k
                    image[b] = want
                    members.append(b)
                    queue.append(b)
                elif not np.array_equal(image[b], want):
                    wrap |= image[b] != want  # a loop that closes through an image
        groups.append(members)
        perc.append(wrap)

    masses = atoms.get_masses()
    clusters = []
    for members, wrap in zip(groups, perc, strict=True):
        idx = np.array(sorted(members), int)
        if len(idx) < min_size:
            continue
        pos = atoms.positions[idx] + image[idx] @ atoms.cell.array
        if wrap.any():
            centre, rg = np.full(3, np.nan), float("nan")
        else:
            m = masses[idx]
            centre = (pos * m[:, None]).sum(0) / m.sum()
            rg = float(np.sqrt((m * ((pos - centre) ** 2).sum(1)).sum() / m.sum()))
            if atoms.pbc.any():  # report the centre inside the cell
                frac = np.linalg.solve(atoms.cell.array.T, centre)
                frac = np.where(atoms.pbc, frac % 1.0, frac)
                centre = frac @ atoms.cell.array
        comp = dict(Counter(symbols[idx].tolist()))
        clusters.append(Cluster(0, idx, comp, centre, rg, tuple(bool(w) for w in wrap)))
    clusters.sort(key=lambda c: (-c.size, int(c.atoms[0])))
    labels = np.full(n, -1)
    for k, c in enumerate(clusters):
        c.index = k
        labels[c.atoms] = k
    result = ClusterResult(clusters, labels, float(cutoff), tuple(elements), int(min_size))
    if any(c.infinite for c in clusters):
        result.notes.append("a cluster joined to its own periodic image has no centre or "
                            "size of its own; it is a network along the marked axes")  # fmt: skip
    return result


def largest_over_frames(frames, cutoff: float, elements=(), min_size: int = 1) -> dict:
    """Number of clusters and size of the largest, frame by frame."""
    counts, largest, mean = [], [], []
    for frame in frames:
        r = find_clusters(frame, cutoff, elements, min_size)
        counts.append(len(r.clusters))
        largest.append(r.clusters[0].size if r.clusters else 0)
        mean.append(float(r.sizes.mean()) if r.clusters else 0.0)
    return {"clusters": np.array(counts), "largest": np.array(largest), "mean": np.array(mean)}
