"""Coordination polyhedron metrics (H03).

Clean-room implementations of the published measures of polyhedral distortion, from
the papers that define them:

* **Volume** — the convex hull of the ligands (the polyhedron VESTA draws).
* **Distortion index** *D* — Baur, *Acta Cryst.* B30, 1195 (1974): the mean relative
  deviation of the bond lengths, ``mean(|l_i − l_av|) / l_av``.
* **Quadratic elongation** ⟨λ⟩ and **bond angle variance** σ² — Robinson, Gibbs &
  Ribbe, *Science* 172, 567 (1971). ⟨λ⟩ = mean((l_i/l_0)²) with ``l_0`` the
  centre-to-vertex distance of the *regular* polyhedron of the same volume; σ² is the
  variance of the bond angles about the ideal angle. Both are defined for
  tetrahedra and octahedra, so they are only reported for four- and six-fold sites
  (for an octahedron the twelve cis angles are used, as is conventional).
* **Effective coordination number** ECoN — Hoppe, *Z. Kristallogr.* 150, 23 (1979):
  neighbours weighted by ``exp(1 − (l_i/l_min)^6)``, so a far neighbour counts for
  little.

The bonds are the ones the structure already has (E04), so the numbers match what the
viewport draws: change the bond rules and these change with them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Bonds, DataCollection, Structure

#: Ideal bond angle of a regular polyhedron, by coordination number.
IDEAL_ANGLE = {4: 109.47122063449069, 6: 90.0}
#: How many angles the variance uses (tetrahedron: all six; octahedron: the cis ones).
N_ANGLES = {4: 6, 6: 12}


@dataclass(frozen=True)
class Polyhedron:
    """One coordination polyhedron."""

    center: int  # index of the central atom
    element: str
    ligands: tuple[str, ...]
    lengths: np.ndarray  # centre-to-ligand distances (Å)
    volume: float  # convex hull of the ligands (Å³)
    distortion: float  # Baur's distortion index D
    elongation: float | None  # quadratic elongation ⟨λ⟩ (tetrahedra, octahedra)
    angle_variance: float | None  # bond angle variance σ² (deg²)
    econ: float  # effective coordination number

    @property
    def cn(self) -> int:
        return len(self.lengths)

    @property
    def mean_length(self) -> float:
        return float(self.lengths.mean()) if self.cn else 0.0

    @property
    def formula(self) -> str:
        counts: dict[str, int] = {}
        for el in self.ligands:
            counts[el] = counts.get(el, 0) + 1
        return "".join(f"{el}{n}" if n > 1 else el for el, n in sorted(counts.items()))

    @property
    def kind(self) -> str:
        names = {3: "triangle", 4: "tetrahedron", 5: "bipyramid", 6: "octahedron",
                 8: "cube or antiprism", 12: "icosahedron"}  # fmt: skip
        return names.get(self.cn, f"{self.cn}-fold")


def _regular_center_to_vertex(volume: float, cn: int) -> float | None:
    """Centre-to-vertex distance of the regular polyhedron of this volume."""
    if volume <= 0:
        return None
    if cn == 4:  # tetrahedron: V = a³/(6√2), r = a√(3/8)
        edge = (6 * np.sqrt(2) * volume) ** (1 / 3)
        return float(edge * np.sqrt(3 / 8))
    if cn == 6:  # octahedron: V = a³√2/3, r = a/√2
        edge = (3 * volume / np.sqrt(2)) ** (1 / 3)
        return float(edge / np.sqrt(2))
    return None


def _angles(vectors: np.ndarray, cn: int) -> np.ndarray:
    """Ligand-centre-ligand angles in degrees, smallest first."""
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    i, j = np.triu_indices(len(unit), k=1)
    cos = np.clip(np.einsum("ij,ij->i", unit[i], unit[j]), -1.0, 1.0)
    return np.sort(np.degrees(np.arccos(cos)))


def _econ(lengths: np.ndarray) -> float:
    """Hoppe's effective coordination number."""
    if not len(lengths):
        return 0.0
    weights = np.exp(1.0 - (lengths / lengths.min()) ** 6)
    return float(weights.sum())


def metrics_from_vectors(center: int, element: str, ligands, vectors: np.ndarray) -> Polyhedron:
    """Metrics for one site from the vectors to its ligands."""
    from lumacryst.visual.decorations import hull

    vectors = np.asarray(vectors, float).reshape(-1, 3)
    lengths = np.linalg.norm(vectors, axis=1)
    mean = float(lengths.mean()) if len(lengths) else 0.0
    distortion = float(np.abs(lengths - mean).mean() / mean) if mean else 0.0
    volume = 0.0
    shape = hull(vectors) if len(vectors) >= 4 else None
    if shape is not None:
        from scipy.spatial import ConvexHull, QhullError

        try:
            volume = float(ConvexHull(vectors).volume)
        except (QhullError, ValueError):
            volume = 0.0
    cn = len(lengths)
    elongation = angle_variance = None
    l0 = _regular_center_to_vertex(volume, cn)
    if l0:
        elongation = float(np.mean((lengths / l0) ** 2))
    if cn in IDEAL_ANGLE and cn > 1:
        angles = _angles(vectors, cn)[: N_ANGLES[cn]]
        ideal = IDEAL_ANGLE[cn]
        angle_variance = float(((angles - ideal) ** 2).sum() / (len(angles) - 1))
    return Polyhedron(int(center), element, tuple(ligands), lengths, volume, distortion,
                      elongation, angle_variance, _econ(lengths))  # fmt: skip


def polyhedra(data: DataCollection | Structure, bonds: Bonds | None = None,
              centers: tuple[str, ...] = (), min_cn: int = 3) -> list[Polyhedron]:  # fmt: skip
    """Metrics for every coordination polyhedron (H03). ``centers`` limits the central
    elements; empty means the automatic choice used for drawing (cations)."""
    from lumacryst.visual.decorations import auto_centers, neighbour_vectors

    structure = data.structure if isinstance(data, DataCollection) else data
    if bonds is None and isinstance(data, DataCollection):
        bonds = data.bonds
    if structure is None or bonds is None or len(bonds) == 0:
        return []
    wanted = tuple(centers) or auto_centers(structure, bonds)
    if not wanted:
        return []
    symbols = structure.symbols
    vectors = neighbour_vectors(structure, bonds)
    out = []
    for k, element in enumerate(symbols):
        if element not in wanted or len(vectors[k]) < min_cn:
            continue
        ligands = _ligand_symbols(structure, bonds, k)
        out.append(metrics_from_vectors(k, element, ligands, vectors[k]))
    return out


def _ligand_symbols(structure: Structure, bonds: Bonds, atom: int) -> list[str]:
    symbols = structure.symbols
    out = []
    for a, b in bonds.pairs:
        if a == atom:
            out.append(symbols[b])
        elif b == atom:
            out.append(symbols[a])
    return out


@dataclass(frozen=True)
class SiteGroup:
    """Polyhedra of one central element, averaged."""

    element: str
    n_sites: int
    cn: str
    mean_length: float
    volume: float
    distortion: float
    elongation: float | None
    angle_variance: float | None
    econ: float


def grouped(result: list[Polyhedron]) -> list[SiteGroup]:
    """One row per central element, averaged over its sites."""
    out = []
    for element in sorted({p.element for p in result}):
        group = [p for p in result if p.element == element]
        cns = sorted({p.cn for p in group})
        cn_text = str(cns[0]) if len(cns) == 1 else f"{cns[0]}–{cns[-1]}"

        def mean(values):
            kept = [v for v in values if v is not None]
            return float(np.mean(kept)) if kept else None

        out.append(SiteGroup(
            element, len(group), cn_text,
            mean([p.mean_length for p in group]) or 0.0,
            mean([p.volume for p in group]) or 0.0,
            mean([p.distortion for p in group]) or 0.0,
            mean([p.elongation for p in group]),
            mean([p.angle_variance for p in group]),
            mean([p.econ for p in group]) or 0.0,
        ))  # fmt: skip
    return out


def table(result: list[Polyhedron]) -> str:
    """A plain-text table, as the report and the clipboard use it."""
    if not result:
        return "No coordination polyhedra found."
    head = (f"{'Element':<8}{'Sites':>6}{'CN':>6}{'Mean d (Å)':>12}{'Volume (Å³)':>13}"
            f"{'D':>9}{'⟨λ⟩':>9}{'σ² (deg²)':>12}{'ECoN':>7}")  # fmt: skip
    lines = [head, "-" * len(head)]
    for g in grouped(result):
        lam = "—" if g.elongation is None else f"{g.elongation:.4f}"
        var = "—" if g.angle_variance is None else f"{g.angle_variance:.2f}"
        lines.append(f"{g.element:<8}{g.n_sites:>6}{g.cn:>6}{g.mean_length:>12.4f}"
                     f"{g.volume:>13.4f}{g.distortion:>9.5f}{lam:>9}{var:>12}"
                     f"{g.econ:>7.2f}")  # fmt: skip
    return "\n".join(lines)
