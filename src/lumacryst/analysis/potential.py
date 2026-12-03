"""Planar and macroscopic averages of volumetric data (F05) and the work function (D17).

**Planar average.** The grid is averaged over each plane of points with the same index
along one lattice axis: these are the lattice planes parallel to the other two axes. The
position of a plane is its distance along their normal, ``z = f * d`` (``f`` the
fractional coordinate, ``d`` the spacing between the cell's faces, V / |a_j x a_k|); for
a slab with c perpendicular to the surface, d = c.

**Macroscopic average** (Baldereschi, Baroni and Resta, Phys. Rev. Lett. 61, 734
(1988)): the planar average convolved with a box as wide as the period of the bulk
layers, which removes the atomic oscillations; a second box (for interfaces between two
materials with different periods) is optional. The convolution integrates the linear
interpolation of the planar average exactly, with the cell's periodicity.

**Work function** Φ = V_vac - E_F: the vacuum level is the plateau of the planar
average of the electrostatic potential (LOCPOT) in the vacuum gap, the widest gap
between atoms along the axis. Plateaus are the stretches of at least 2 Å where the
planar average changes by less than 0.01 eV/Å. One plateau (or several at one level)
gives one vacuum level. With a dipole correction the potential steps inside the vacuum,
so there are two plateaus at different levels and the two surfaces have different work
functions (top: the vacuum above the highest atom, bottom: below the lowest). When
nothing in the gap is flat, the middle third is used and the result is flagged: the
vacuum is too thin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Structure, VolumetricGrid

DIPOLE_STEP = 0.02  # eV: plateaus further apart than this are reported separately
FLAT = 0.05  # eV: plateau spread above which the vacuum is called too thin
FLAT_SLOPE = 0.01  # eV/Å: the planar average counts as flat below this slope
MIN_PLATEAU = 2.0  # Å: shortest flat stretch that counts as a vacuum plateau
MIN_GAP = 5.0  # Å: narrower gaps are not vacuum


@dataclass(frozen=True)
class PlanarAverage:
    z: np.ndarray  # Å, distance of each plane along the normal, from the cell origin
    values: np.ndarray
    axis: int
    period: float  # Å, d: the cell repeats after this distance
    channel: str
    unit: str


def face_spacing(cell: np.ndarray, axis: int) -> float:
    """Distance between the two cell faces spanned by the other two axes."""
    j, k = (i for i in range(3) if i != axis)
    return float(abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[j], cell[k])))


def planar_average(grid: VolumetricGrid, channel: str | None = None,
                   axis: int = 2) -> PlanarAverage:  # fmt: skip
    if not grid.periodic:
        raise ValueError("planar averages need a periodic grid (VASP files, periodic cubes)")
    channel = channel or grid.names[0]
    data = np.asarray(grid[channel], float)
    others = tuple(i for i in range(3) if i != axis)
    values = data.mean(axis=others)
    n = data.shape[axis]
    d = face_spacing(grid.cell, axis)
    return PlanarAverage(np.arange(n) * d / n, values, axis, d, channel,
                         grid.units.get(channel, ""))  # fmt: skip


def macroscopic_average(avg: PlanarAverage, window: float,
                        window2: float | None = None) -> np.ndarray:  # fmt: skip
    """The planar average convolved with a box of ``window`` Å (and then ``window2``)."""
    out = _box(avg.z, avg.values, avg.period, window)
    if window2:
        out = _box(avg.z, out, avg.period, window2)
    return out


def _box(z, v, period, width):
    if width <= 0:
        return v.copy()
    if width >= period:
        return np.full_like(v, _mean_periodic(v))
    # cumulative integral of the periodic linear interpolant on [0, period]
    zz = np.append(z, period)
    vv = np.append(v, v[0])
    cum = np.concatenate([[0.0], np.cumsum(np.diff(zz) * (vv[:-1] + vv[1:]) / 2)])
    total = cum[-1]

    def integral(x):  # ∫_0^x, any x
        turns = np.floor(x / period)
        r = x - turns * period
        i = np.clip(np.searchsorted(zz, r, side="right") - 1, 0, len(zz) - 2)
        t = r - zz[i]
        slope = (vv[i + 1] - vv[i]) / (zz[i + 1] - zz[i])
        return turns * total + cum[i] + t * (vv[i] + 0.5 * slope * t)

    return (integral(z + width / 2) - integral(z - width / 2)) / width


def _mean_periodic(v):
    return float(np.mean(v))


def layer_spacing(structure: Structure, axis: int, tol: float = 0.3) -> float | None:
    """The commonest distance between successive atomic layers along the normal of
    ``axis`` (a guess for the macroscopic-average window), or None."""
    d = face_spacing(structure.cell, axis)
    frac = structure.positions @ np.linalg.inv(structure.cell)
    s = np.sort((frac[:, axis] % 1.0) * d)
    layers = [s[0]]
    for x in s[1:]:
        if x - layers[-1] > tol:
            layers.append(x)
    gaps = np.diff(layers)
    gaps = gaps[gaps < 4.0]  # vacuum is not a layer spacing
    if not len(gaps):
        return None
    hist = np.round(gaps, 1)
    values, counts = np.unique(hist, return_counts=True)
    common = values[np.argmax(counts)]
    return float(gaps[np.abs(gaps - common) <= 0.11].mean())


@dataclass(frozen=True)
class Plateau:
    level: float  # eV, mean of the planar average over the window
    spread: float  # eV, max - min over the window
    start: float  # Å
    end: float  # Å

    @property
    def flat(self) -> bool:
        return self.spread <= FLAT


@dataclass(frozen=True)
class WorkFunction:
    efermi: float | None
    top: Plateau  # vacuum above the highest atom
    bottom: Plateau  # vacuum below the lowest atom
    gap: tuple[float, float]  # Å, start and end of the vacuum (end may exceed the period)
    dipole: bool  # the two plateaus differ (dipole correction, or an asymmetric slab)

    @property
    def vacuum_level(self) -> float:
        return self.top.level if self.dipole else (self.top.level + self.bottom.level) / 2

    @property
    def phi_top(self) -> float | None:
        return None if self.efermi is None else self.top.level - self.efermi

    @property
    def phi_bottom(self) -> float | None:
        return None if self.efermi is None else self.bottom.level - self.efermi

    @property
    def phi(self) -> float | None:
        return None if self.efermi is None else self.vacuum_level - self.efermi

    @property
    def text(self) -> str:
        if self.efermi is None:
            levels = (f"top {self.top.level:.3f} eV, bottom {self.bottom.level:.3f} eV"
                      if self.dipole else f"{self.vacuum_level:.3f} eV")  # fmt: skip
            return f"Vacuum level {levels} (no Fermi level: open the OUTCAR/vasprun.xml)"
        if self.dipole:
            step = self.top.level - self.bottom.level
            text = (f"Φ = {self.phi_top:.3f} eV (top surface), {self.phi_bottom:.3f} eV "
                    f"(bottom surface); step {step:+.3f} eV")  # fmt: skip
        else:
            text = f"Φ = {self.phi:.3f} eV"
        text += f"  (E_F = {self.efermi:.4f} eV, vacuum {self.vacuum_level:.4f} eV)"
        if not (self.top.flat and self.bottom.flat):
            text += "; the vacuum potential is not flat: thicker vacuum needed"
        return text


def vacuum_gap(structure: Structure, axis: int) -> tuple[float, float] | None:
    """(start, end) in Å along the normal of the widest gap between atoms; ``end`` may
    exceed the period (the gap wraps across the cell boundary). None if no gap is wider
    than :data:`MIN_GAP`."""
    d = face_spacing(structure.cell, axis)
    frac = structure.positions @ np.linalg.inv(structure.cell)
    s = np.sort((frac[:, axis] % 1.0) * d)
    gaps = np.diff(np.append(s, s[0] + d))
    k = int(np.argmax(gaps))
    if gaps[k] < MIN_GAP:
        return None
    return float(s[k]), float(s[k] + gaps[k])


def work_function(avg: PlanarAverage, structure: Structure,
                  efermi: float | None) -> WorkFunction:  # fmt: skip
    """Vacuum levels from the flat parts of the planar average inside the vacuum gap."""
    gap = vacuum_gap(structure, avg.axis)
    if gap is None:
        raise ValueError(f"no vacuum wider than {MIN_GAP:g} Å along axis "
                         f"{'abc'[avg.axis]}: not a slab along this axis")  # fmt: skip
    start, end = gap
    n = len(avg.z)
    dz = avg.period / n
    # grid planes inside the gap, in order from the top surface across the vacuum
    first = int(np.ceil(start / dz))
    last = int(np.floor(end / dz))
    idx = np.arange(first, last + 1) % n
    z = np.arange(first, last + 1) * dz
    v = avg.values[idx]
    if len(v) < 5:
        raise ValueError("the vacuum is too thin to sample (too few grid planes in it)")
    slope = np.abs(np.gradient(v, dz))
    flat = slope < FLAT_SLOPE
    runs = _runs(flat, min_len=max(2, int(np.ceil(MIN_PLATEAU / dz))))
    if not runs:  # nothing flat: use the middle third and say so
        k = len(v)
        runs = [(k // 3, 2 * k // 3)]
    plateaus = [Plateau(float(v[a:b].mean()), float(np.ptp(v[a:b])), float(z[a]), float(z[b - 1]))
                for a, b in runs]  # fmt: skip
    levels = np.array([p.level for p in plateaus])
    if np.ptp(levels) <= DIPOLE_STEP:
        sel = np.concatenate([np.arange(a, b) for a, b in runs])
        one = Plateau(float(v[sel].mean()), float(np.ptp(v[sel])), plateaus[0].start,
                      plateaus[-1].end)  # fmt: skip
        return WorkFunction(efermi, one, one, gap, False)
    # a step in the vacuum (dipole correction): the plateau next to each surface
    return WorkFunction(efermi, plateaus[0], plateaus[-1], gap, True)


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """[start, end) of the runs of True at least ``min_len`` long."""
    out, k = [], 0
    while k < len(mask):
        if mask[k]:
            j = k
            while j < len(mask) and mask[j]:
                j += 1
            if j - k >= min_len:
                out.append((k, j))
            k = j
        else:
            k += 1
    return out
