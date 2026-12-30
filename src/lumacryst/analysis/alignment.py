"""Potential alignment for defects and band offsets (F13).

Three things, all built on the electrostatic potential a calculation writes out
(LOCPOT in VASP):

* **Site-averaged potentials** — the potential averaged over a small sphere around
  each atom. Averaging kills the sharp core region and leaves a number per site that
  can be compared between two calculations (Kumagai & Oba, *Phys. Rev. B* 89, 195205
  (2014), use atomic site potentials this way).
* **Defect alignment** — a charged defect shifts the whole potential of its
  supercell. Comparing the site potentials far from the defect with the same sites in
  the perfect supercell gives ΔV, and the formation energy of a defect of charge q
  gains the term qΔV (Lany & Zunger, *Phys. Rev. B* 78, 235104 (2008)).
* **Band offsets** — at an interface or between two slabs, a band edge is only
  meaningful next to a reference level. The offset is
  ``(E_VBM,A − V̄_A) − (E_VBM,B − V̄_B) + (V̄_A − V̄_B)`` with V̄ the macroscopic
  average deep inside each side (Van de Walle & Martin, *Phys. Rev. B* 35, 8154 (1987)).

Everything here is clean-room from those papers. The potentials come from our own
grid reader, so any code's LOCPOT-like file works.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Structure, VolumetricGrid

#: Default radius of the sphere a site potential is averaged over (Å).
DEFAULT_RADIUS = 1.0
#: Atoms closer than this (as a fraction of the cell's smallest width) are "near" a defect.
DEFAULT_FAR_FRACTION = 0.25


class AlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class SitePotentials:
    """The potential averaged around every atom."""

    values: np.ndarray  # eV, one per atom
    radius: float  # Å
    counts: np.ndarray  # grid points averaged per atom
    channel: str = ""

    @property
    def mean(self) -> float:
        return float(self.values.mean()) if len(self.values) else 0.0


def site_potentials(structure: Structure, grid: VolumetricGrid, channel: str | None = None,
                    radius: float = DEFAULT_RADIUS) -> SitePotentials:  # fmt: skip
    """Average the potential in a sphere of ``radius`` around each atom (F13)."""
    if structure is None or len(structure) == 0:
        raise AlignmentError("there are no atoms to average around")
    if grid is None:
        raise AlignmentError("there is no potential grid")
    if radius <= 0:
        raise AlignmentError("the averaging radius must be positive")
    name = channel or grid.names[0]
    if name not in grid.channels:
        raise AlignmentError(f"this grid has no field called {name}")
    data = np.asarray(grid[name], float)
    shape = np.array(data.shape)
    cell = np.asarray(grid.cell, float)
    inverse = np.linalg.inv(cell)

    # grid points within the sphere, found on the index lattice around each atom
    steps = np.linalg.norm(cell, axis=1) / shape  # Å per index step along each axis
    span = np.maximum(np.ceil(radius / steps).astype(int), 1)
    offsets = np.stack(np.meshgrid(*[np.arange(-s, s + 1) for s in span], indexing="ij"), -1)
    offsets = offsets.reshape(-1, 3)
    local = (offsets / shape) @ cell  # Cartesian offset of each candidate point
    inside = np.linalg.norm(local, axis=1) <= radius
    offsets = offsets[inside]
    if not len(offsets):
        raise AlignmentError("the averaging sphere is smaller than one grid point")

    values = np.empty(len(structure))
    counts = np.full(len(structure), len(offsets), int)
    fractional = (structure.positions - np.asarray(grid.origin, float)) @ inverse
    for k, frac in enumerate(fractional):
        base = np.rint(frac * shape).astype(int)
        index = (base + offsets) % shape  # periodic, as the grid is
        values[k] = data[index[:, 0], index[:, 1], index[:, 2]].mean()
    return SitePotentials(values, float(radius), counts, name)


@dataclass(frozen=True)
class DefectAlignment:
    """How far a defect supercell's potential sits from the perfect one."""

    shift: float  # ΔV in eV, from the sites far from the defect
    spread: float  # standard deviation of those sites (how flat the far region is)
    differences: np.ndarray  # per matched site, defect − bulk (eV)
    distances: np.ndarray  # distance of each matched site from the defect (Å)
    far: np.ndarray  # which matched sites counted as far
    unmatched: int  # defect-cell atoms with no partner in the perfect cell
    radius: float

    def correction(self, charge: float) -> float:
        """The term ``qΔV`` that the formation energy of a defect of this charge gains."""
        return float(charge) * self.shift

    @property
    def text(self) -> str:
        n = int(self.far.sum())
        lines = [f"Potential alignment ΔV = {self.shift:+.4f} eV",
                 f"from {n} of {len(self.differences)} sites, spread {self.spread:.4f} eV",
                 f"spheres of {self.radius:.2f} Å"]  # fmt: skip
        if self.unmatched:
            lines.append(f"{self.unmatched} site(s) had no partner in the perfect cell")
        if self.spread > 0.05:
            lines.append("The far region is not flat: a larger supercell may be needed.")
        return "\n".join(lines)


def defect_alignment(
    defect: Structure, defect_grid: VolumetricGrid, bulk: Structure,
    bulk_grid: VolumetricGrid, channel: str | None = None, radius: float = DEFAULT_RADIUS,
    defect_position=None, far: float | None = None, tolerance: float = 0.75,
) -> DefectAlignment:  # fmt: skip
    """ΔV between a defect supercell and the perfect one, from the sites far from the
    defect (F13). ``far`` is the distance beyond which a site counts as far; without
    it, a quarter of the cell's smallest width is used."""
    if defect is None or bulk is None:
        raise AlignmentError("both the defect and the perfect structure are needed")
    if not defect.has_cell or not bulk.has_cell:
        raise AlignmentError("potential alignment needs periodic cells")
    if not np.allclose(defect.cell, bulk.cell, atol=0.1):
        raise AlignmentError("the defect and perfect cells differ; run both in the same cell")
    defect_sites = site_potentials(defect, defect_grid, channel, radius)
    bulk_sites = site_potentials(bulk, bulk_grid, channel, radius)

    centre = (np.asarray(defect_position, float) if defect_position is not None
              else _defect_centre(defect, bulk))  # fmt: skip
    cell = np.asarray(defect.cell, float)
    matched, differences, distances = [], [], []
    bulk_positions = bulk.positions
    for k, position in enumerate(defect.positions):
        j = _nearest(position, bulk_positions, cell, tolerance)
        if j is None:
            continue
        matched.append(k)
        differences.append(defect_sites.values[k] - bulk_sites.values[j])
        distances.append(_distance(position, centre, cell))
    if not matched:
        raise AlignmentError("no site of the defect cell matched one in the perfect cell")
    differences = np.asarray(differences, float)
    distances = np.asarray(distances, float)
    # far enough to be out of the defect's reach, and never fewer than half the sites
    cutoff = far if far is not None else max(DEFAULT_FAR_FRACTION * _smallest_width(cell),
                                             float(np.median(distances)))  # fmt: skip
    mask = distances >= cutoff
    if mask.sum() < 2:  # a tiny cell: keep the farthest sites there are
        mask = distances >= np.median(distances)
    return DefectAlignment(
        shift=float(differences[mask].mean()),
        spread=float(differences[mask].std()),
        differences=differences, distances=distances, far=mask,
        unmatched=len(defect) - len(matched), radius=float(radius),
    )  # fmt: skip


def _defect_centre(defect: Structure, bulk: Structure) -> np.ndarray:
    """Where the defect is: the missing, added or swapped site, else the cell centre."""
    cell = np.asarray(defect.cell, float)
    for source, other in ((bulk, defect), (defect, bulk)):
        for position in source.positions:
            if _nearest(position, other.positions, cell, 0.75) is None:
                return np.asarray(position, float)
    defect_symbols, bulk_symbols = defect.symbols, bulk.symbols
    for k, position in enumerate(defect.positions):
        j = _nearest(position, bulk.positions, cell, 0.75)
        if j is not None and defect_symbols[k] != bulk_symbols[j]:
            return np.asarray(position, float)  # a substitution
    return cell.sum(axis=0) / 2.0


def _nearest(position, others, cell, tolerance: float) -> int | None:
    if not len(others):
        return None
    delta = np.asarray(others, float) - np.asarray(position, float)
    fractional = delta @ np.linalg.inv(cell)
    fractional -= np.rint(fractional)
    distances = np.linalg.norm(fractional @ cell, axis=1)
    k = int(np.argmin(distances))
    return k if distances[k] <= tolerance else None


def _distance(a, b, cell) -> float:
    delta = np.asarray(a, float) - np.asarray(b, float)
    fractional = delta @ np.linalg.inv(cell)
    fractional -= np.rint(fractional)
    return float(np.linalg.norm(fractional @ cell))


def _smallest_width(cell: np.ndarray) -> float:
    volume = abs(np.linalg.det(cell))
    widths = [volume / np.linalg.norm(np.cross(cell[(i + 1) % 3], cell[(i + 2) % 3]))
              for i in range(3)]  # fmt: skip
    return float(min(widths))


@dataclass(frozen=True)
class BandOffset:
    """A valence or conduction band offset between two materials."""

    offset: float  # eV; positive means side A sits higher
    lineup: float  # the difference of the reference levels, V̄_A − V̄_B
    a_edge: float  # E_edge,A − V̄_A in its own bulk calculation
    b_edge: float
    kind: str = "valence"

    @property
    def text(self) -> str:
        return (f"{self.kind.capitalize()}-band offset {self.offset:+.3f} eV\n"
                f"lineup {self.lineup:+.3f} eV, A {self.a_edge:+.3f} eV, "
                f"B {self.b_edge:+.3f} eV above its reference")  # fmt: skip


def band_offset(a_edge: float, a_reference: float, b_edge: float, b_reference: float,
                lineup: float, kind: str = "valence") -> BandOffset:  # fmt: skip
    """Band offset from bulk band edges and the potential lineup across an interface
    (F13). ``a_edge`` and ``a_reference`` come from the same bulk calculation (the band
    edge and the average potential there); ``lineup`` is the difference of the
    macroscopic averages deep inside each side of the interface, V̄_A − V̄_B."""
    a = float(a_edge) - float(a_reference)
    b = float(b_edge) - float(b_reference)
    return BandOffset(offset=a - b + float(lineup), lineup=float(lineup),
                      a_edge=a, b_edge=b, kind=str(kind))  # fmt: skip


# ------------------------------------------------------------- deformation potentials
@dataclass(frozen=True)
class DeformationPotential:
    """How fast a band edge moves with strain (J11).

    The deformation potential is ``a = dE / d(strain)``, the slope of a band edge
    against strain, in eV per unit strain. It is what tells you how much a band gap
    shifts under pressure or in a strained film, and it is measured here the way it is
    measured in practice: run the same calculation at several strains and fit a line.

    The fit's quality is reported because it decides whether the number means
    anything. A band edge is linear in strain only over a small range — a few per cent
    for most semiconductors — so a poor fit is the signal that the range is too wide
    or that a band crossing has happened partway through, not a reason to quote the
    slope anyway.
    """

    slope: float  # eV per unit strain
    intercept: float  # eV at zero strain
    #: Coefficient of determination of the straight-line fit, 0 to 1.
    quality: float = 0.0
    #: Curvature from a quadratic fit, in eV per unit strain squared.
    curvature: float = 0.0
    points: int = 0
    kind: str = "band edge"
    warnings: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return (
            f"{self.kind}: deformation potential {self.slope:+.3f} eV per unit strain "
            f"({self.slope / 100.0:+.4f} eV per %), from {self.points} points, "
            f"R² = {self.quality:.4f}"
        )


#: Below this R² the band edge is not linear in strain over the range given.
GOOD_FIT = 0.98


def deformation_potential(strains, energies, kind: str = "band edge") -> DeformationPotential:
    """Fit ``dE/d(strain)`` through band edges computed at several strains (J11).

    ``strains`` are dimensionless (0.01 for 1%), ``energies`` in eV and already
    referenced to whatever level the calculations share — an absolute deformation
    potential needs the potential lineup of F13, a relative one (the gap's) does not.
    """
    strain = np.asarray(strains, float).reshape(-1)
    energy = np.asarray(energies, float).reshape(-1)
    if strain.size != energy.size:
        raise AlignmentError("give one energy per strain")
    if strain.size < 2:
        raise AlignmentError("a slope needs at least two strains")
    if float(np.ptp(strain)) <= 0:
        raise AlignmentError("the strains are all the same, so there is no slope to fit")

    slope, intercept = (float(v) for v in np.polyfit(strain, energy, 1))
    predicted = slope * strain + intercept
    spread = float(((energy - energy.mean()) ** 2).sum())
    residual = float(((energy - predicted) ** 2).sum())
    quality = 1.0 - residual / spread if spread > 0 else 1.0
    curvature = 0.0
    if strain.size >= 3:
        curvature = float(np.polyfit(strain, energy, 2)[0])

    notes: list[str] = []
    if strain.size < 3:
        notes.append(
            "Two points give a slope but say nothing about whether the band edge is "
            "linear over this range. Three or more let the fit be judged."
        )
    elif quality < GOOD_FIT:
        notes.append(
            f"The straight-line fit is poor (R² = {quality:.3f}): the band edge is not "
            "linear in strain over this range. Narrow the range, or check for a band "
            "crossing partway through."
        )
    if float(np.abs(strain).max()) > 0.05:
        notes.append(
            f"The strains reach {100 * float(np.abs(strain).max()):.1f}%. Deformation "
            "potentials are defined in the linear regime, which for most "
            "semiconductors is a few per cent."
        )
    return DeformationPotential(
        slope=slope, intercept=intercept, quality=quality, curvature=curvature,
        points=int(strain.size), kind=str(kind), warnings=tuple(notes),
    )  # fmt: skip


def plateau_level(average, start: float, end: float) -> float:
    """The mean of a planar or macroscopic average between two positions (Å), which is
    the reference level deep inside one side of an interface."""
    z = np.asarray(average.z if hasattr(average, "z") else average[0], float)
    v = np.asarray(average.values if hasattr(average, "values") else average[1], float)
    mask = (z >= float(start)) & (z <= float(end))
    if not mask.any():
        raise AlignmentError("that range holds no points of the average")
    return float(v[mask].mean())
