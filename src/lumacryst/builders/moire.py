"""Twisted bilayers and moiré superlattices (B23).

Two copies of a two-dimensional layer, one turned by an angle, only fit in a common
cell at special *commensurate* angles. This module finds those angles for any 2D
lattice and builds the cell, without assuming the layer is graphene.

How the search works (clean-room, from the geometry): rotating the second layer by θ
maps its lattice onto itself only for θ in the layer's point group, but the two
lattices still share a sublattice whenever a lattice vector of one lands exactly on a
lattice vector of the other. So

* candidate angles come from pairs of lattice vectors of *equal length* — the angle
  between them turns one into the other;
* for each candidate, the coincidence lattice is the set of lattice vectors whose
  coordinates in the rotated basis are integers too, reduced to its two shortest
  independent vectors;
* the moiré cell is that coincidence cell, holding ``n_cells`` primitive cells of each
  layer, so ``2 × n_cells × atoms per layer`` atoms in all.

For a hexagonal lattice this reproduces the textbook series (21.787°, 13.174°,
9.430°, …) with 28, 76, 148 … atoms per bilayer cell, which is what
``validation/moire.py`` checks. Angles that are not commensurate are reported with
the strain it would take to force the fit, so nothing is strained silently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ase import Atoms

from lumacryst.builders.crystals import BuildError

#: How close coordinates must come to integers for a vector to count as shared.
TOLERANCE = 1e-6
#: Largest number of primitive cells a moiré cell may hold before we refuse to build.
MAX_CELLS = 20000


@dataclass(frozen=True)
class Commensurate:
    """One angle at which the two layers share a cell."""

    angle: float  # degrees
    first: tuple[tuple[int, int], tuple[int, int]]  # supercell of the bottom layer
    second: tuple[tuple[int, int], tuple[int, int]]  # supercell of the rotated layer
    n_cells: int  # primitive cells of each layer in the moiré cell

    def atoms(self, per_layer: int, layers: int = 2) -> int:
        return int(self.n_cells * per_layer * layers)

    @property
    def text(self) -> str:
        return (f"{self.angle:.4f}°, {self.n_cells} cells per layer, "
                f"({self.first[0][0]} {self.first[0][1]}) × "
                f"({self.first[1][0]} {self.first[1][1]})")  # fmt: skip


def in_plane(cell) -> np.ndarray:
    """The two in-plane lattice vectors as 2×2 Cartesian rows."""
    cell = np.asarray(cell, float)
    if cell.shape != (3, 3):
        raise BuildError("a moiré cell needs a 3×3 lattice")
    if abs(cell[2, 0]) > 1e-6 or abs(cell[2, 1]) > 1e-6:
        raise BuildError("the stacking axis c must be perpendicular to the layer")
    plane = cell[:2, :2]
    if abs(np.linalg.det(plane)) < 1e-9:
        raise BuildError("the two in-plane lattice vectors are parallel")
    return plane


def rotation(angle_deg: float) -> np.ndarray:
    t = np.radians(float(angle_deg))
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def coincidence(plane: np.ndarray, angle: float, max_index: int = 40,
                tolerance: float = TOLERANCE):  # fmt: skip
    """The shared cell of a lattice and its copy turned by ``angle``.

    Returns ``(first, second, n_cells)`` with integer 2×2 matrices for each layer, or
    None when the two lattices share nothing within ``max_index``.
    """
    rotated = rotation(angle) @ plane.T  # columns: rotated lattice vectors
    rotated = rotated.T
    inverse = np.linalg.inv(rotated)
    span = np.arange(-int(max_index), int(max_index) + 1)
    i, j = np.meshgrid(span, span, indexing="ij")
    integers = np.stack([i.ravel(), j.ravel()], axis=1)
    integers = integers[np.any(integers != 0, axis=1)]
    points = integers @ plane  # Cartesian lattice points of the bottom layer
    second = points @ inverse  # their coordinates in the rotated lattice
    shared = np.all(np.abs(second - np.rint(second)) < tolerance * np.maximum(
        1.0, np.abs(second)), axis=1)  # fmt: skip
    if not shared.any():
        return None
    first_int = integers[shared]
    second_int = np.rint(second[shared]).astype(int)
    lengths = np.linalg.norm(points[shared], axis=1)
    order = np.argsort(lengths)
    a_index = order[0]
    b_index = None
    for k in order[1:]:
        if abs(_cross2(points[shared][a_index], points[shared][k])) > 1e-8:
            b_index = k
            break
    if b_index is None:
        return None
    first = np.array([first_int[a_index], first_int[b_index]], int)
    second_matrix = np.array([second_int[a_index], second_int[b_index]], int)
    first, second_matrix = _reduce(first, second_matrix, plane)
    n_cells = round(abs(float(np.linalg.det(first))))
    if n_cells < 1:
        return None
    return (tuple(map(tuple, first)), tuple(map(tuple, second_matrix)), n_cells)


def _cross2(a, b) -> float:
    """The scalar cross product of two in-plane vectors (twice the triangle area)."""
    return float(a[0] * b[1] - a[1] * b[0])


def _reduce(first: np.ndarray, second: np.ndarray, plane: np.ndarray):
    """Gauss-reduce the pair so the moiré cell is as square as the lattice allows."""
    for _ in range(50):
        a = first[0] @ plane
        b = first[1] @ plane
        if np.dot(a, a) > np.dot(b, b):
            first = first[::-1].copy()
            second = second[::-1].copy()
            continue
        a = first[0] @ plane
        b = first[1] @ plane
        step = round(float(np.dot(a, b) / np.dot(a, a)))
        if step == 0:
            break
        first[1] -= step * first[0]
        second[1] -= step * second[0]
    if np.linalg.det(first) < 0:
        first = first[::-1].copy()
        second = second[::-1].copy()
    return first, second


def equal_length_angles(plane: np.ndarray, max_index: int = 8,
                        max_angle: float = 90.0) -> list[float]:  # fmt: skip
    """Candidate twist angles: the angles between lattice vectors of equal length."""
    span = np.arange(-int(max_index), int(max_index) + 1)
    i, j = np.meshgrid(span, span, indexing="ij")
    integers = np.stack([i.ravel(), j.ravel()], axis=1)
    integers = integers[np.any(integers != 0, axis=1)]
    points = integers @ plane
    lengths = np.linalg.norm(points, axis=1)
    order = np.argsort(lengths)
    points, lengths = points[order], lengths[order]
    angles: list[float] = []
    for k, length in enumerate(lengths):
        same = np.abs(lengths[k + 1 :] - length) < 1e-9 * max(length, 1.0)
        for other in points[k + 1 :][same]:
            cosine = float(np.clip(np.dot(points[k], other) / length**2, -1.0, 1.0))
            angle = float(np.degrees(np.arccos(cosine)))
            if 1e-6 < angle <= max_angle:
                angles.append(round(angle, 9))
    return sorted(set(angles))


def commensurate_angles(
    cell, max_index: int = 6, max_cells: int = 2000, max_angle: float = 90.0,
    limit: int = 40,
) -> list[Commensurate]:  # fmt: skip
    """Every angle at which the layer and its twisted copy share a cell (B23),
    smallest cell first."""
    plane = in_plane(cell)
    out: dict[float, Commensurate] = {}
    for angle in equal_length_angles(plane, max_index, max_angle):
        found = coincidence(plane, angle, max_index=max(12, 4 * max_index))
        if found is None:
            continue
        first, second, n_cells = found
        if n_cells > max_cells:
            continue
        key = round(angle, 6)
        if key not in out or n_cells < out[key].n_cells:
            out[key] = Commensurate(angle, first, second, n_cells)
    ordered = sorted(out.values(), key=lambda c: (c.n_cells, c.angle))
    return ordered[:limit]


def nearest_commensurate(cell, angle: float, max_index: int = 8, max_cells: int = 20000,
                         tolerance: float = 0.0) -> Commensurate:  # fmt: skip
    """The commensurate angle closest to the one asked for (B23). With a ``tolerance``
    in degrees, the smallest cell within that much of the target is chosen instead —
    exact angles near a small twist need very large cells."""
    options = commensurate_angles(cell, max_index=max_index, max_cells=max_cells, limit=10_000)
    if not options:
        raise BuildError("this lattice has no commensurate twist angles in range")
    target = float(angle)
    if tolerance > 0:
        close = [c for c in options if abs(c.angle - target) <= tolerance]
        if close:
            return min(close, key=lambda c: (c.n_cells, abs(c.angle - target)))
    return min(options, key=lambda c: (abs(c.angle - target), c.n_cells))


@dataclass(frozen=True)
class MoireReport:
    """What was built, and at what cost."""

    requested: float
    angle: float
    n_cells: int
    n_atoms: int
    strain: float  # largest principal strain forced on the second layer (fraction)
    a: float  # moiré lattice constant (Å)

    @property
    def text(self) -> str:
        lines = [f"Twist {self.angle:.4f}° (asked for {self.requested:.4f}°)",
                 f"{self.n_cells} cells per layer, {self.n_atoms} atoms, "
                 f"moiré period {self.a:.3f} Å"]  # fmt: skip
        if self.strain > 1e-9:
            lines.append(f"second layer strained by {100 * self.strain:.3f} %")
        else:
            lines.append("no strain: the layers share this cell exactly")
        drift = abs(self.angle - self.requested)
        if drift > 0.5:
            lines.append(f"{drift:.2f}° from the angle asked for: the nearest angle that "
                         "fits in this many atoms. Allow more atoms to get closer.")  # fmt: skip
        return "\n".join(lines)


def build_moire(
    layer: Atoms, angle: float, spacing: float = 3.35, vacuum: float = 15.0,
    max_index: int = 8, max_cells: int = MAX_CELLS, tolerance: float = 0.0,
    second_layer: Atoms | None = None,
) -> tuple[Atoms, MoireReport]:  # fmt: skip
    """Stack ``layer`` on itself with the top copy turned by ``angle`` (B23).

    The angle is snapped to a commensurate one, because only there do the two layers
    share a cell; ``tolerance`` lets a nearby angle with a much smaller cell be used
    instead of the closest one. The report says which angle the finished structure
    really has.
    """
    if layer is None or len(layer) == 0:
        raise BuildError("there is no layer to twist")
    in_plane(layer.cell.array)  # refuses a layer whose c is not perpendicular
    best = nearest_commensurate(layer.cell.array, angle, max_index=max_index,
                                max_cells=max_cells, tolerance=tolerance)  # fmt: skip
    used = best.angle
    if best.n_cells > max_cells:
        raise BuildError(f"that angle needs {best.n_cells} cells per layer; "
                         f"the limit is {max_cells}")  # fmt: skip

    bottom = _supercell(layer, best.first)
    top_source = second_layer if second_layer is not None else layer
    top = _supercell(top_source, best.second)
    top.rotate(used, "z", rotate_cell=True)
    target = np.asarray(bottom.cell.array[:2, :2], float)
    got = np.asarray(top.cell.array[:2, :2], float)
    transform = np.linalg.solve(got, target)  # maps the top layer onto the bottom cell
    # split it into a rotation and a strain: the rotation only adds to the twist, the
    # symmetric part is the strain the top layer really takes
    u, singular, vt = np.linalg.svd(transform)
    strain = float(np.abs(singular - 1.0).max())
    extra = u @ vt
    used += float(np.degrees(np.arctan2(extra[1, 0], extra[0, 0])))
    positions = top.get_positions()
    positions[:, :2] = positions[:, :2] @ transform
    top.set_positions(positions)
    top.set_cell(bottom.cell.array, scale_atoms=False)

    top.positions[:, 2] += float(spacing)
    stacked = bottom + top
    stacked.set_cell(bottom.cell.array)
    stacked.pbc = (True, True, True)
    stacked.center(axis=2, vacuum=float(vacuum) / 2 if vacuum else None)
    stacked.wrap()
    period = float(np.linalg.norm(bottom.cell.array[0]))
    report = MoireReport(float(angle), float(used), best.n_cells, len(stacked),
                         max(strain, 0.0), period)  # fmt: skip
    return stacked, report


def _supercell(layer: Atoms, matrix) -> Atoms:
    """The layer repeated by a 2×2 integer matrix, keeping c as it is."""
    from ase.build import make_supercell

    m = np.eye(3)
    m[:2, :2] = np.asarray(matrix, float)
    out = make_supercell(layer, m, order="atom-major")
    return out


def graphene_layer(a: float = 2.46) -> Atoms:
    """A one-layer graphene cell, the usual starting point for a twisted bilayer."""
    from ase.build import graphene

    return graphene(a=a, vacuum=None)


#: Layers the builder offers without a file.
LAYERS = {
    "graphene": "Graphene (C, a = 2.46 Å)",
    "hBN": "Hexagonal boron nitride (a = 2.50 Å)",
    "MoS2": "MoS₂ (a = 3.16 Å)",
    "WSe2": "WSe₂ (a = 3.28 Å)",
}


def standard_layer(name: str) -> Atoms:
    """One of the layers the builder offers by name."""
    from ase.build import graphene, mx2

    if name == "graphene":
        return graphene(a=2.46, vacuum=None)
    if name == "hBN":
        return graphene(formula="BN", a=2.50, vacuum=None)
    if name == "MoS2":
        return mx2(formula="MoS2", kind="2H", a=3.16, thickness=3.19, vacuum=None)
    if name == "WSe2":
        return mx2(formula="WSe2", kind="2H", a=3.28, thickness=3.36, vacuum=None)
    raise BuildError(f"unknown layer {name!r}")


def build_from_params(layer: str = "graphene", angle: float = 21.7868, spacing: float = 3.35,
                      vacuum: float = 15.0, tolerance: float = 0.0,
                      max_cells: int = MAX_CELLS) -> Atoms:  # fmt: skip
    """A twisted bilayer from plain parameters, so it can be a saved builder source."""
    atoms, _report = build_moire(
        standard_layer(layer),
        angle,
        spacing=spacing,
        vacuum=vacuum,
        tolerance=tolerance,
        max_cells=max_cells,
    )
    return atoms
