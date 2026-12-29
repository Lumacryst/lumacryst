"""Spin spirals: cycloids and helices from a propagation vector (L05).

A spiral is described the way a neutron refinement describes it: a propagation vector
``k`` in reciprocal-lattice units of the given cell, and two perpendicular directions
``e1`` and ``e2`` in which the moment turns. The moment of an atom at fractional
position ``x`` (in the given cell, lattice translation included) is

    m(x) = A1 e1 cos(2 pi k.x + phi) + A2 e2 sin(2 pi k.x + phi)

with ``A1 = A2`` for a circular spiral and ``A1 != A2`` for an elliptical one, as
refined for CeSiI (Okuma et al., Phys. Rev. Materials 5, L121401, 2021).

The kind of spiral fixes the plane the moments turn in:

* **cycloid**: the plane holds ``k`` and a chosen axis (by default c). ``e1`` is that
  axis and ``e2`` the part of ``k`` across it.
* **helix**: the plane is perpendicular to ``k``; ``e1`` is the part of the chosen axis
  across ``k``.
* **plane**: the plane is perpendicular to a chosen direction ``[u v w]``, whatever
  ``k`` is.

An incommensurate ``k`` has no finite cell, so each component is replaced by the
nearest fraction ``p/q`` with ``q`` up to ``max_repeat``, and the cell is repeated ``q``
times along that axis. The spiral is then exactly periodic in the supercell, and the
difference between the measured and the used ``k`` is reported.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from lumacryst.core.data import Structure

KINDS = ("cycloid", "helix", "plane")
MOMENTS = "initial_magmoms"  # ASE's per-atom array; (N, 3) for non-collinear moments


class SpiralError(ValueError):
    """A spiral that cannot be built as asked."""


@dataclass(frozen=True)
class Approximant:
    """The commensurate stand-in for a propagation vector."""

    k: tuple[float, float, float]  # as asked, reduced to [0, 1)
    used: tuple[Fraction, Fraction, Fraction]
    repeats: tuple[int, int, int]

    @property
    def k_used(self) -> np.ndarray:
        return np.array([float(f) for f in self.used])

    @property
    def error(self) -> float:
        """Largest difference between a component asked for and the one used (r.l.u.)."""
        diff = np.abs(np.asarray(self.k) - self.k_used)
        return float(np.max(np.minimum(diff, 1 - diff)))

    def describe(self) -> str:
        used = ", ".join(_fraction(f) for f in self.used)
        cells = "×".join(str(n) for n in self.repeats)
        return f"k = ({used}) in a {cells} supercell"


def _fraction(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def approximant(k, max_repeat: int = 8) -> Approximant:
    """Nearest commensurate ``k``: each component a fraction with denominator up to
    ``max_repeat``, which is also how often the cell is repeated along that axis."""
    k = np.asarray(k, dtype=float)
    if k.shape != (3,) or not np.isfinite(k).all():
        raise SpiralError("k needs three finite components")
    if int(max_repeat) < 1:
        raise SpiralError("the largest repeat must be at least 1")
    reduced = np.mod(k, 1.0)
    used, repeats = [], []
    for x in reduced:
        f = Fraction(float(x)).limit_denominator(int(max_repeat))
        if f >= 1:
            f = Fraction(0)
        used.append(f)
        repeats.append(f.denominator)
    if all(f == 0 for f in used):
        raise SpiralError("k is zero (or rounds to zero): that is a ferromagnet, not a spiral")
    return Approximant(tuple(float(x) for x in reduced), tuple(used), tuple(repeats))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def spin_basis(cell, k, kind: str = "cycloid", axis=(0, 0, 1)) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal Cartesian ``(e1, e2)`` of the plane the moments turn in.

    ``axis`` is a lattice direction ``[u v w]`` of ``cell``: the second direction of a
    cycloid's plane, the reference of a helix's ``e1``, or the normal of a "plane"
    spiral.
    """
    if kind not in KINDS:
        raise SpiralError(f"unknown kind of spiral {kind!r}; choose from {', '.join(KINDS)}")
    cell = np.asarray(cell, dtype=float)
    k_cart = np.asarray(k, dtype=float) @ np.linalg.inv(cell).T  # without 2 pi
    u = np.asarray(axis, dtype=float) @ cell
    if np.linalg.norm(u) < 1e-9:
        raise SpiralError("the axis [u v w] is zero")
    if np.linalg.norm(k_cart) < 1e-12:
        raise SpiralError("k is zero")
    k_hat, u = _unit(k_cart), _unit(u)
    if kind == "plane":
        normal = u
        reference = np.array([0.0, 0.0, 1.0])
        if abs(reference @ normal) > 0.99:
            reference = np.array([1.0, 0.0, 0.0])
        e1 = _unit(reference - (reference @ normal) * normal)
        return e1, np.cross(normal, e1)
    if kind == "cycloid":
        across = k_hat - (k_hat @ u) * u  # the part of k across the axis
        if np.linalg.norm(across) < 1e-6:
            raise SpiralError("k lies along the axis: a cycloid needs an axis away from k "
                              "(or choose a helix)")  # fmt: skip
        return u, _unit(across)
    # helix: the moments turn about k
    e1 = u - (u @ k_hat) * k_hat
    if np.linalg.norm(e1) < 1e-6:  # the axis is along k: any perpendicular direction
        trial = np.array([1.0, 0.0, 0.0]) if abs(k_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = trial - (trial @ k_hat) * k_hat
    e1 = _unit(e1)
    return e1, np.cross(k_hat, e1)


def moments_at(frac, k, e1, e2, major: float, minor: float, phase: float = 0.0) -> np.ndarray:
    """Moments (μB) at fractional positions ``frac`` (N, 3); ``phase`` in degrees."""
    angle = 2 * np.pi * (np.asarray(frac, float) @ np.asarray(k, float)) + np.radians(phase)
    return (major * np.cos(angle))[:, None] * e1 + (minor * np.sin(angle))[:, None] * e2


@dataclass(frozen=True)
class SpiralResult:
    structure: Structure
    approximant: Approximant
    e1: np.ndarray
    e2: np.ndarray
    magnetic: tuple[int, ...]  # indices in the new structure

    def describe(self) -> str:
        n = len(self.magnetic)
        error = self.approximant.error
        return (f"{self.approximant.describe()}, {len(self.structure)} atoms, {n} moments; "
                f"k differs from the one asked for by up to {error:.4f} r.l.u.")  # fmt: skip


def build_spiral(structure: Structure, k, kind: str = "cycloid", axis=(0, 0, 1),
                 major: float = 1.0, minor: float | None = None, phase: float = 0.0,
                 elements=None, max_repeat: int = 8) -> SpiralResult:  # fmt: skip
    """The supercell that carries the spiral, with its moments as ``initial_magmoms``.

    ``elements``: which elements carry a moment (default: the usual magnetic ones in
    the structure). ``minor``: the amplitude along ``e2`` (default: ``major``).
    """
    from lumacryst.analysis.magnetic_order import MAGNETIC

    if structure is None or len(structure) == 0:
        raise SpiralError("there is no structure")
    if not structure.has_cell:
        raise SpiralError("a spiral needs a periodic cell")
    if major < 0 or (minor is not None and minor < 0):
        raise SpiralError("the moments must not be negative")
    minor = major if minor is None else minor
    if major == 0 and minor == 0:
        raise SpiralError("the moments are zero")
    chosen = set(elements) if elements else {el for el in structure.symbols if el in MAGNETIC}
    if not chosen & set(structure.symbols):
        raise SpiralError("no atom carries a moment: name the magnetic elements")

    fit = approximant(k, max_repeat)
    atoms = structure.to_ase()
    cell = atoms.cell[:].copy()
    e1, e2 = spin_basis(cell, fit.k_used, kind, axis)

    big = atoms.repeat(fit.repeats)
    # each atom's position in fractions of the original cell, its translation included
    # (repeat adds whole lattice vectors and wraps nothing)
    positions = big.positions @ np.linalg.inv(cell)
    symbols = np.array(big.get_chemical_symbols())
    magnetic = np.flatnonzero(np.isin(symbols, sorted(chosen)))

    m = np.zeros((len(big), 3))
    m[magnetic] = moments_at(positions[magnetic], fit.k_used, e1, e2, major, minor, phase)
    if MOMENTS in big.arrays:
        del big.arrays[MOMENTS]
    big.set_initial_magnetic_moments(m)
    return SpiralResult(Structure.from_ase(big), fit, e1, e2, tuple(int(i) for i in magnetic))


def moment_vectors(structure: Structure) -> tuple[np.ndarray, bool] | None:
    """The structure's initial moments as (N, 3) vectors, and whether they are
    collinear (one number per atom, along z); None when there are none."""
    m = structure.get_property(MOMENTS) if structure is not None else None
    if m is None:
        return None
    m = np.asarray(m, dtype=float)
    if not np.any(np.abs(m) > 1e-8):
        return None
    if m.ndim == 2 and m.shape[1] == 3:
        return m, False
    vec = np.zeros((len(m), 3))
    vec[:, 2] = m.reshape(len(m), -1)[:, -1]
    return vec, True


def arrow_length(structure: Structure, magnetic) -> float:
    """A length (Å) for the largest moment's arrow that reads at a glance: 0.9 of the
    shortest distance between two magnetic atoms, kept between 1.5 and 4.5 Å."""
    from lumacryst.core.neighbors import neighbor_list

    magnetic = np.asarray(list(magnetic), dtype=int)
    if len(magnetic) < 2:
        return 3.0
    atoms = structure.to_ase()[magnetic]
    d = neighbor_list("d", atoms, 8.0)
    d = d[d > 1e-6]
    return float(np.clip(0.9 * d.min(), 1.5, 4.5)) if len(d) else 3.0
