"""Polycrystals by Voronoi tessellation (B26).

A polycrystal is grains of the same crystal in different orientations, meeting at
boundaries. The standard way to build one is a Voronoi tessellation: scatter seed
points, give each a random orientation, and let every point in the box belong to the
grain whose seed is nearest. The boundaries that fall out are general — not the
coincidence boundaries of B18, which are the special ones — and that is the point: a
real polycrystal is mostly general boundaries.

Three things decide whether such a cell is usable, and all three are handled here
rather than left to the user to discover:

* **periodicity.** The seeds must be tessellated with their periodic images, or the
  grains are cut off flat at the box faces and the cell is a block of six free
  surfaces rather than a periodic polycrystal. Using the 27 nearest images makes every
  boundary continue across the faces.
* **the boundaries.** Two grains meeting at an arbitrary angle put some atoms almost
  on top of each other. Those have to go, or no force field and no DFT code will take
  the structure: atoms closer than a cutoff are merged, one of each pair kept.
* **what the result is not.** Voronoi grains are convex polyhedra with flat
  boundaries and no triple-junction relaxation, and the orientations are random rather
  than textured. It is a starting structure for a relaxation, not a microstructure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Atoms closer than this fraction of the bulk nearest-neighbour distance are merged.
#: A boundary between two arbitrarily oriented grains always leaves some pairs too
#: close, and there is no cutoff that both keeps the density and removes every short
#: contact — so this is a middle default and the report gives both numbers, rather
#: than a choice presented as if it were free.
MERGE_FRACTION = 0.7
#: Above this many atoms the build is refused rather than filling memory.
MAX_ATOMS = 2_000_000
#: Grains beyond this many are more likely a typo than an intention.
MAX_GRAINS = 200


class PolycrystalError(Exception):
    """Raised when a polycrystal cannot be built, with the reason in words."""


@dataclass
class PolycrystalReport:
    """What was built: the grains, and what the boundaries cost."""

    grains: int = 0
    atoms: int = 0
    merged: int = 0
    #: Box side lengths in Å.
    box: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Mean grain volume in Å³, and the equivalent sphere diameter.
    grain_volume: float = 0.0
    grain_size: float = 0.0
    closest: float = 0.0
    #: Number density, and what fraction of the bulk's it is.
    density: float = 0.0
    density_fraction: float = 0.0
    seed: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        text = (
            f"{self.grains} grains, {self.atoms} atoms in a "
            f"{self.box[0]:.1f} × {self.box[1]:.1f} × {self.box[2]:.1f} Å box; "
            f"mean grain about {self.grain_size:.1f} Å across"
        )
        if self.density_fraction:
            text += f"; {100 * self.density_fraction:.0f}% of the bulk density"
        if self.merged:
            text += f"; {self.merged} atom(s) merged"
        if self.closest:
            text += f"; closest pair {self.closest:.3f} Å"
        return text


def _random_rotation(generator) -> np.ndarray:
    """A uniformly random rotation matrix, from a random unit quaternion.

    Drawing three Euler angles uniformly does *not* give uniformly random
    orientations — it clusters them near the poles — and for a polycrystal that would
    be a texture nobody asked for.
    """
    first, second, third = generator.random(3)
    root, complement = np.sqrt(1.0 - first), np.sqrt(first)
    quaternion = np.array([
        root * np.sin(2 * np.pi * second),
        root * np.cos(2 * np.pi * second),
        complement * np.sin(2 * np.pi * third),
        complement * np.cos(2 * np.pi * third),
    ])  # fmt: skip
    x, y, z, w = quaternion
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def _nearest_neighbour(atoms) -> float:
    """The shortest interatomic distance in the bulk cell, for the merge cutoff."""
    if len(atoms) < 2:
        cell = np.asarray(atoms.cell, float)
        return float(min(np.linalg.norm(row) for row in cell if np.linalg.norm(row) > 0))
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


def polycrystal(structure, size: float = 40.0, grains: int = 8, seed: int = 0,
                rotations=None, merge: float | None = None, box=None, seeds=None,
                offsets=None):  # fmt: skip
    """Build a periodic polycrystal by Voronoi tessellation (B26).

    ``size`` is the side of a cubic box in Å (or give ``box`` for three sides).
    ``rotations`` may be a list of 3×3 matrices, one per grain, to set the
    orientations instead of drawing them at random, and ``seeds`` the grains'
    centres in Å instead of random points (:func:`bicrystal` gives both).
    ``offsets`` shifts each grain's lattice (Å) without moving its region.
    """
    from ase import Atoms

    source = structure.to_ase() if hasattr(structure, "to_ase") else structure
    cell = np.asarray(source.cell, float)
    if np.linalg.matrix_rank(cell) < 3:
        raise PolycrystalError("a polycrystal is built from a periodic crystal")
    if not len(source):
        raise PolycrystalError("there are no atoms to fill the grains with")
    if grains < 1:
        raise PolycrystalError("a polycrystal needs at least one grain")
    if grains > MAX_GRAINS:
        raise PolycrystalError(f"{grains} grains is more than the {MAX_GRAINS} allowed here")
    sides = np.full(3, float(size)) if box is None else np.asarray(box, float).reshape(3)
    if np.any(sides <= 0):
        raise PolycrystalError("the box must have three positive sides")
    if rotations is not None and len(rotations) != grains:
        raise PolycrystalError("give one rotation per grain, or none at all")

    generator = np.random.default_rng(int(seed))
    if seeds is None:
        seeds = generator.random((int(grains), 3)) * sides
    else:
        seeds = np.asarray(seeds, float).reshape(-1, 3)
        if len(seeds) != grains:
            raise PolycrystalError("give one centre per grain, or none at all")
    if offsets is None:
        offsets = np.zeros((int(grains), 3))
    else:
        offsets = np.asarray(offsets, float).reshape(-1, 3)
        if len(offsets) != grains:
            raise PolycrystalError("give one lattice shift per grain, or none at all")
    orientations = [
        _random_rotation(generator) if rotations is None else np.asarray(rotations[index], float)
        for index in range(int(grains))
    ]

    # how far a grain's filling has to reach: the whole box, since a Voronoi cell can
    # touch any face through the periodic images
    reach = float(np.linalg.norm(sides))
    repeats = [max(1, int(np.ceil(reach / float(np.linalg.norm(row)))) + 2) for row in cell]
    per_grain = int(np.prod(repeats)) * len(source)
    if per_grain * grains > MAX_ATOMS * 4:
        raise PolycrystalError(
            f"filling {grains} grains in a {sides[0]:.0f} Å box would need about "
            f"{per_grain * grains:,} atoms before carving; ask for a smaller box"
        )

    # the 27 periodic images of every seed, so a boundary continues across the faces
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    images = (seeds[None, :, :] + (shifts[:, None, :] * sides[None, None, :])).reshape(-1, 3)
    home_image = int(np.flatnonzero((shifts == 0).all(axis=1))[0]) * int(grains)

    symbols: list[str] = []
    positions: list[np.ndarray] = []
    labels: list[int] = []
    block = source.repeat(repeats)
    base = block.get_positions()
    base = base - base.mean(axis=0)
    block_symbols = block.get_chemical_symbols()
    for index, rotation in enumerate(orientations):
        # One lattice per grain, anchored at its seed, and the grain is the seed's
        # own Voronoi cell among all the images; atoms of it that lie outside the box
        # are then wrapped in. (Filling the box from the seed's lattice and letting
        # the seed's *images* claim atoms, as this did, puts the far side of a grain
        # on a lattice that is not shifted by the box: a seam through every grain
        # that crosses a face, which structure identification showed as a wall of
        # unidentified atoms on all six faces.)
        turned = base @ rotation.T + seeds[index] + offsets[index]
        inside = np.all(np.abs(turned - seeds[index]) <= sides[None, :] / 2 + 1e-9, axis=1)
        if not inside.any():
            continue
        candidates = turned[inside]
        nearest = np.empty(len(candidates), dtype=np.int64)
        for start in range(0, len(candidates), 20000):  # the distance table in pieces
            part = candidates[start : start + 20000]
            distances = np.linalg.norm(part[:, None, :] - images[None, :, :], axis=2)
            nearest[start : start + 20000] = np.argmin(distances, axis=1)
        mine = nearest == home_image + index
        picked = np.flatnonzero(inside)[mine]
        symbols.extend(block_symbols[i] for i in picked)
        positions.append(np.mod(candidates[mine], sides[None, :]))
        labels.extend([index] * int(mine.sum()))
    if not positions:
        raise PolycrystalError("no atoms ended up in the box; ask for a larger one")

    atoms = Atoms(symbols=symbols, positions=np.vstack(positions), cell=np.diag(sides), pbc=True)
    atoms.set_array("grain", np.asarray(labels, dtype=np.int32))
    cutoff = float(merge) if merge is not None else MERGE_FRACTION * _nearest_neighbour(source)
    atoms, removed = _merge_close(atoms, cutoff)

    volume = float(np.prod(sides)) / int(grains)
    report = PolycrystalReport(
        grains=int(grains), atoms=len(atoms), merged=removed,
        box=tuple(float(v) for v in sides), grain_volume=volume,
        grain_size=float(2.0 * (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)),
        seed=int(seed),
    )  # fmt: skip
    if len(atoms) > 1:
        report.closest = _closest(atoms)
    report.density = len(atoms) / float(np.prod(sides))
    bulk_density = len(source) / abs(float(np.linalg.det(cell)))
    report.density_fraction = report.density / bulk_density if bulk_density > 0 else 0.0
    if report.density_fraction < 0.85:
        report.warnings.append(
            f"The cell is at {100 * report.density_fraction:.0f}% of the bulk density: "
            "small grains have a lot of boundary, and merging thins it further. Larger "
            "grains, or a smaller merge distance plus a relaxation, give a denser cell."
        )
    report.warnings.append(
        "Voronoi grains are convex with flat boundaries and random orientations: this "
        "is a starting structure for a relaxation, not a measured microstructure."
    )
    if report.closest and report.closest < 0.75 * _nearest_neighbour(source):
        report.warnings.append(
            f"The closest pair is {report.closest:.2f} Å, well inside the bulk "
            f"{_nearest_neighbour(source):.2f} Å: raise the merge distance, or relax "
            "the boundaries before using this."
        )
    return atoms, report


AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class BicrystalReport:
    """What :func:`bicrystal` built."""

    kind: str = "tilt"
    angle: float = 0.0
    axis: str = "z"
    normal: str = "x"
    atoms: int = 0
    per_grain: tuple[int, int] = (0, 0)
    merged: int = 0
    box: tuple[float, float, float] = (0.0, 0.0, 0.0)
    closest: float = 0.0
    density_fraction: float = 0.0
    #: The crystal's repeat distance along the rotation axis (0: none found).
    period: float = 0.0
    #: The lattice directions put along the rotation axis and along ``across``
    #: before the grains are turned (None: the crystal as it was oriented).
    direction: tuple[int, int, int] | None = None
    reference: tuple[int, int, int] | None = None
    across: str = ""
    #: How far the second grain's lattice was moved (Å, box axes).
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        text = (
            f"{self.kind.capitalize()} bicrystal, {self.angle:g}° about {self.axis}, boundaries "
            f"normal to {self.normal}: {self.atoms} atoms ({self.per_grain[0]} + "
            f"{self.per_grain[1]}) in a {self.box[0]:.2f} × {self.box[1]:.2f} × "
            f"{self.box[2]:.2f} Å box"
        )
        if self.direction is not None:
            u, v, w = self.direction
            h, k, l_ = self.reference
            text += f"; [{u} {v} {w}] along {self.axis}, [{h} {k} {l_}] along {self.across}"
        if any(abs(v) > 1e-9 for v in self.shift):
            text += "; second grain shifted by ({:.3f}, {:.3f}, {:.3f}) Å".format(*self.shift)
        if self.density_fraction:
            text += f"; {100 * self.density_fraction:.0f}% of the bulk density"
        if self.merged:
            text += f"; {self.merged} atom(s) merged"
        if self.closest:
            text += f"; closest pair {self.closest:.3f} Å"
        return text


def across_axis(axis: str, normal: str) -> str:
    """The box axis the reference direction is put along: the boundary normal for a
    tilt boundary, the next axis round for a twist boundary."""
    return normal if axis != normal else "xyz"[(AXES[axis] + 1) % 3]


def orientation(cell, direction, axis: str, across: str, reference=None):
    """The rotation that puts the lattice direction [u v w] along the box axis ``axis``
    and ``reference`` (a lattice direction perpendicular to it) along ``across``.

    Returns (matrix, reference): without a reference the shortest lattice vector
    perpendicular to the direction is taken, and returned so it can be reported.
    In a cubic crystal [u v w] is also the normal of the plane (u v w), so the
    reference of a tilt boundary is the plane the two grains are turned away from.
    """
    cell = np.asarray(cell, float).reshape(3, 3)
    uvw = np.asarray(direction, float).reshape(3)
    if not np.any(uvw) or not np.allclose(uvw, np.round(uvw)):
        raise PolycrystalError("the direction is three whole numbers [u v w], not all zero")
    along = uvw @ cell
    along /= np.linalg.norm(along)
    if reference is None:
        best = None
        span = range(-3, 4)
        for i in span:
            for j in span:
                for k in span:
                    if (i, j, k) == (0, 0, 0):
                        continue
                    vector = np.array([i, j, k], float) @ cell
                    length = float(np.linalg.norm(vector))
                    if abs(float(vector @ along)) > 1e-6 * length:
                        continue
                    # the shortest; of equals, the one with the tidiest indices
                    key = (round(length, 6), -sum(v > 0 for v in (i, j, k)), abs(i), abs(j))
                    if best is None or key < best[0]:
                        best = (key, (i, j, k))
        if best is None:
            raise PolycrystalError(
                "no lattice direction perpendicular to that one was found: give the second "
                "direction yourself"
            )
        reference = best[1]
    ref = np.asarray(reference, float).reshape(3)
    if not np.any(ref) or not np.allclose(ref, np.round(ref)):
        raise PolycrystalError("the second direction is three whole numbers, not all zero")
    side = ref @ cell
    side /= np.linalg.norm(side)
    if abs(float(side @ along)) > 1e-6:
        raise PolycrystalError(
            "the second direction must be perpendicular to the first: "
            f"they are {np.degrees(np.arccos(np.clip(side @ along, -1, 1))):.2f}° apart"
        )
    crystal = np.array([along, side, np.cross(along, side)])
    e1, e2 = np.eye(3)[AXES[axis]], np.eye(3)[AXES[across]]
    box = np.array([e1, e2, np.cross(e1, e2)])
    return box.T @ crystal, tuple(round(float(v)) for v in ref)


def rotation_about(axis: str, degrees: float) -> np.ndarray:
    """The matrix that turns vectors by ``degrees`` about the Cartesian axis."""
    if axis not in AXES:
        raise PolycrystalError("the axis is x, y or z")
    angle = np.radians(float(degrees))
    c, s = float(np.cos(angle)), float(np.sin(angle))
    i, j = [k for k in range(3) if k != AXES[axis]]
    if AXES[axis] == 1:
        i, j = j, i  # keep the right-handed sense about y
    matrix = np.eye(3)
    matrix[i, i], matrix[i, j], matrix[j, i], matrix[j, j] = c, -s, s, c
    return matrix


def period_along(cell, axis: str, reach: int = 4) -> float:
    """The shortest lattice vector lying along the Cartesian axis (its length in Å),
    or 0 when the crystal, as it is oriented, has none within ``reach`` cells."""
    cell = np.asarray(cell, float).reshape(3, 3)
    span = range(-reach, reach + 1)
    best = 0.0
    for i in span:
        for j in span:
            for k in span:
                if (i, j, k) == (0, 0, 0):
                    continue
                vector = np.array([i, j, k], float) @ cell
                length = float(np.linalg.norm(vector))
                across = np.delete(vector, AXES[axis])
                if float(np.linalg.norm(across)) < 1e-6 * length and (not best or length < best):
                    best = length
    return best


def bicrystal(structure, box=(80.0, 40.0, 40.0), normal: str = "x", axis: str = "z",
              angle: float = 20.0, symmetric: bool = True, fit: bool = True,
              merge: float | None = None, shift=(0.0, 0.0, 0.0), direction=None,
              reference=None):  # fmt: skip
    """Two grains of the open crystal with flat boundaries between them.

    The box (three sides in Å, periodic) is halved across ``normal``; one grain fills
    each half, so there are two boundaries, at the face of the box and at its middle.
    The grains are the crystal as it is oriented now, turned about the Cartesian
    ``axis`` by ``angle`` in all: +angle/2 and -angle/2 when ``symmetric``, else the
    first grain is left as it is and the second turned by the whole angle. An axis
    in the boundary plane makes a tilt boundary, the normal itself a twist boundary.
    **Any** angle can be asked for, which is the difference from the coincidence
    boundaries of ``builders.boundaries`` (Build → Grain Boundary): those are
    periodic along the boundary, and this in general is not. A turned lattice does
    not repeat with the box, so where a grain meets its own image at a side face
    there is a seam, unless the direction is the rotation axis and the side is a
    whole number of the crystal's repeats along it: ``fit`` rounds that side so.

    ``direction`` = [u v w] puts that lattice direction along the rotation axis first
    (a tilt about [1 1 0] without re-cutting the cell), with ``reference`` along the
    boundary normal (tilt) or the next box axis (twist): see :func:`orientation`.
    ``shift`` moves the second grain's lattice rigidly by that many Å along the box
    axes: the energy of a boundary depends on it, and it is usually scanned
    (:func:`write_shift_grid`).
    """
    if normal not in AXES or axis not in AXES:
        raise PolycrystalError("the boundary normal and the rotation axis are x, y or z")
    sides = np.asarray(box, float).reshape(3).copy()
    if np.any(sides <= 0):
        raise PolycrystalError("the box must have three positive sides")
    source = structure.to_ase() if hasattr(structure, "to_ase") else structure
    cell = np.asarray(source.cell, float)
    across = across_axis(axis, normal)
    first = np.eye(3)
    if direction is not None:
        first, reference = orientation(cell, direction, axis, across, reference)
        direction = tuple(round(float(v)) for v in direction)
    elif reference is not None:
        raise PolycrystalError("a second direction needs the first: give [u v w] for the axis")
    period = period_along(cell @ first.T, axis)
    if fit and period > 0:
        sides[AXES[axis]] = max(1, round(sides[AXES[axis]] / period)) * period
    if symmetric:
        turns = [rotation_about(axis, angle / 2.0), rotation_about(axis, -angle / 2.0)]
    else:
        turns = [np.eye(3), rotation_about(axis, angle)]
    turns = [turn @ first for turn in turns]
    moved = np.asarray(shift, float).reshape(3)
    centres = np.tile(sides / 2.0, (2, 1))
    centres[0, AXES[normal]] = sides[AXES[normal]] / 4.0
    centres[1, AXES[normal]] = 3.0 * sides[AXES[normal]] / 4.0
    atoms, built = polycrystal(
        structure, grains=2, rotations=turns, merge=merge, box=sides, seeds=centres,
        offsets=np.array([np.zeros(3), moved]),
    )  # fmt: skip
    grain = atoms.get_array("grain")
    report = BicrystalReport(
        kind="twist" if axis == normal else "tilt", angle=float(angle), axis=axis,
        normal=normal, atoms=len(atoms),
        per_grain=(int((grain == 0).sum()), int((grain == 1).sum())), merged=built.merged,
        box=tuple(float(v) for v in sides), closest=built.closest,
        density_fraction=built.density_fraction, period=period, direction=direction,
        reference=reference if direction is not None else None, across=across,
        shift=tuple(float(v) for v in moved),
    )  # fmt: skip
    seams = [name for name in AXES if name != normal]
    if axis != normal and period > 0 and fit:
        seams.remove(axis)
    if abs(float(angle)) > 1e-9 and seams:
        report.warnings.append(
            "The turned lattices do not repeat with the box along "
            + " and ".join(seams)
            + ": where a grain meets its own image at those faces there is a seam, unless "
            "the box happens to be a whole number of the boundary's own repeats there. Relax "
            "the structure, keep the region of interest away from those faces, or use "
            "Build → Grain Boundary for a boundary that is periodic (a coincidence lattice)."
        )
    if period <= 0:
        report.warnings.append(
            f"The crystal as it is oriented has no lattice vector along {axis}, so the "
            "box cannot be fitted to it: give the lattice direction [u v w] that is to lie "
            f"along {axis}."
        )
    if built.closest and built.closest < 0.69 * _nearest_neighbour(source):
        report.warnings.append(
            f"The closest pair is {built.closest:.2f} Å: raise the merge distance, or "
            "relax the boundaries before using this."
        )
    return atoms, report


def write_shift_grid(structure, folder, counts=(5, 5), spans=None, fmt: str = "vasp",
                     **params):  # fmt: skip
    """Write the bicrystal at a grid of rigid shifts of its second grain along the
    two box axes in the boundary, for finding the shift of lowest energy.

    ``counts`` shifts along each (the first is zero), over ``spans`` Å (default: the
    crystal's repeat along that axis as the first grain has it, else its nearest
    neighbour distance); a shift already in ``params`` is the starting point. Files
    are ``shift_i_j`` with ``fmt``'s suffix, and ``shifts.csv`` lists them. Returns
    the paths.
    """
    from pathlib import Path

    from ase.io import write

    suffixes = {"vasp": ".vasp", "extxyz": ".extxyz", "lammps-data": ".lmp"}
    if fmt not in suffixes:
        raise PolycrystalError(f"the format is one of {', '.join(suffixes)}")
    normal = params.get("normal", "x")
    if normal not in AXES:
        raise PolycrystalError("the boundary normal is x, y or z")
    plane = [name for name in "xyz" if name != normal]
    counts = tuple(int(c) for c in counts)
    if len(counts) != 2 or min(counts) < 1 or counts[0] * counts[1] > 400:
        raise PolycrystalError("give two counts of at least 1, at most 400 structures in all")
    source = structure.to_ase() if hasattr(structure, "to_ase") else structure
    if spans is None:
        _, plain = bicrystal(structure, **{**params, "box": (30.0, 30.0, 30.0), "fit": False})
        turn = rotation_about(plain.axis, plain.angle / 2.0 if params.get("symmetric", True) else 0)
        first = np.eye(3)
        if plain.direction is not None:
            first, _ = orientation(source.cell, plain.direction, plain.axis, plain.across,
                                   plain.reference)  # fmt: skip
        cell = np.asarray(source.cell, float) @ (turn @ first).T
        spans = [period_along(cell, name) or _nearest_neighbour(source) for name in plane]
    spans = tuple(float(v) for v in spans)
    start = np.asarray(params.pop("shift", (0.0, 0.0, 0.0)), float).reshape(3)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths, lines = [], [f"file,shift_{plane[0]}_A,shift_{plane[1]}_A,atoms"]
    for i in range(counts[0]):
        for j in range(counts[1]):
            shift = start.copy()
            shift[AXES[plane[0]]] += spans[0] * i / counts[0]
            shift[AXES[plane[1]]] += spans[1] * j / counts[1]
            atoms, _ = bicrystal(structure, shift=tuple(shift), **params)
            path = folder / f"shift_{i}_{j}{suffixes[fmt]}"
            order = np.argsort(atoms.get_chemical_symbols(), kind="stable")
            extra = (
                {"specorder": sorted(set(atoms.get_chemical_symbols()))}
                if fmt == "lammps-data"
                else {}
            )
            write(str(path), atoms[order], format=fmt, **extra)
            paths.append(path)
            lines.append(
                f"{path.name},{shift[AXES[plane[0]]]:.6f},{shift[AXES[plane[1]]]:.6f},{len(atoms)}"
            )
    (folder / "shifts.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths


def _merge_close(atoms, cutoff: float):
    """Drop one atom of every pair closer than ``cutoff``. Returns (atoms, how many)."""
    if cutoff <= 0 or len(atoms) < 2:
        return atoms, 0
    from ase.neighborlist import neighbor_list

    first, second = neighbor_list("ij", atoms, float(cutoff))
    if not len(first):
        return atoms, 0
    doomed: set[int] = set()
    for a, b in zip(first, second, strict=True):
        if a < b and a not in doomed and b not in doomed:
            doomed.add(int(b))
    if not doomed:
        return atoms, 0
    keep = np.array([index not in doomed for index in range(len(atoms))])
    return atoms[keep], len(doomed)


def _closest(atoms) -> float:
    from ase.neighborlist import neighbor_list

    found = neighbor_list("d", atoms, 4.0)
    return float(found.min()) if len(found) else 0.0


def build_from_params(**params):
    """Entry point for the builder registry."""
    from lumacryst.core.data import Structure

    source = params.pop("structure", None)
    if source is None:
        raise PolycrystalError("a polycrystal is built from an open crystal")
    structure = source if hasattr(source, "to_ase") else Structure.from_ase(source)
    atoms, _report = polycrystal(structure, **params)
    return atoms
