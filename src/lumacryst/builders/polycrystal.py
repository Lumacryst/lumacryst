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

import copy
import logging
from dataclasses import dataclass, field

import numpy as np

from lumacryst.core.cancel import tracked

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
    if len(atoms) > 500:  # a table of all pairs would take gigabytes
        from lumacryst.core.neighbors import closest_distance

        return closest_distance(atoms, 12.0)
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


#: The last few polycrystals built, so that one built in the background with a
#: progress bar (the Wulff window) is not built again when its step is applied.
_RECENT: dict = {}
_RECENT_SIZE = 2


def _recent_key(source, size, grains, seed, merge, box):
    cell = np.ascontiguousarray(np.asarray(source.cell, float))
    positions = np.ascontiguousarray(source.get_positions())
    numbers = np.ascontiguousarray(source.numbers)
    return (cell.tobytes(), positions.tobytes(), numbers.tobytes(), float(size), int(grains),
            int(seed), None if merge is None else float(merge),
            None if box is None else tuple(float(v) for v in np.ravel(box)))  # fmt: skip


def polycrystal(structure, size: float = 40.0, grains: int = 8, seed: int = 0,
                rotations=None, merge: float | None = None, box=None, seeds=None,
                offsets=None, sources=None, progress=None):  # fmt: skip
    """Build a periodic polycrystal by Voronoi tessellation (B26).

    ``size`` is the side of a cubic box in Å (or give ``box`` for three sides).
    ``rotations`` may be a list of 3×3 matrices, one per grain, to set the
    orientations instead of drawing them at random, and ``seeds`` the grains'
    centres in Å instead of random points (:func:`bicrystal` gives both).
    ``offsets`` shifts each grain's lattice (Å) without moving its region.
    ``sources`` gives each grain its own crystal (a list as long as ``grains``);
    by default every grain is ``structure``.
    ``progress(done, total)`` is called as the grains are filled.

    The last few results of the plain form (no rotations, seeds, offsets or sources)
    are kept, so the same polycrystal asked for twice is built once.
    """
    from ase import Atoms

    source = structure.to_ase() if hasattr(structure, "to_ase") else structure
    key = None
    if rotations is None and seeds is None and offsets is None and sources is None:
        key = _recent_key(source, size, grains, seed, merge, box)
        if key in _RECENT:
            atoms, report = _RECENT[key]
            if progress is not None:
                progress(int(grains), int(grains))
            return atoms.copy(), copy.deepcopy(report)
    crystals = [source] * int(grains) if sources is None else [
        s.to_ase() if hasattr(s, "to_ase") else s for s in sources
    ]  # fmt: skip
    if len(crystals) != grains:
        raise PolycrystalError("give one crystal per grain, or none at all")
    for crystal in crystals:
        if np.linalg.matrix_rank(np.asarray(crystal.cell, float)) < 3 or not len(crystal):
            raise PolycrystalError("every grain needs a periodic crystal with atoms")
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

    def repeats_of(crystal) -> list[int]:
        return [max(1, int(np.ceil(reach / float(np.linalg.norm(row))))) + 2
                for row in np.asarray(crystal.cell, float)]  # fmt: skip

    per_grain = max(int(np.prod(repeats_of(c))) * len(c) for c in crystals)
    if per_grain * grains > MAX_ATOMS * 4:
        raise PolycrystalError(
            f"filling {grains} grains in a {sides[0]:.0f} Å box would need about "
            f"{per_grain * grains:,} atoms before carving; ask for a smaller box"
        )

    # the 27 periodic images of every seed, so a boundary continues across the faces
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    images = (seeds[None, :, :] + (shifts[:, None, :] * sides[None, None, :])).reshape(-1, 3)
    home_image = int(np.flatnonzero((shifts == 0).all(axis=1))[0]) * int(grains)
    from scipy.spatial import cKDTree

    seed_tree = cKDTree(images)

    symbols: list[str] = []
    positions: list[np.ndarray] = []
    labels: list[int] = []
    blocks: dict[int, tuple[np.ndarray, list[str]]] = {}
    for index, rotation in enumerate(orientations):
        crystal = crystals[index]
        if id(crystal) not in blocks:
            block = crystal.repeat(repeats_of(crystal))
            centred = block.get_positions()
            blocks[id(crystal)] = (centred - centred.mean(axis=0), block.get_chemical_symbols())
        base, block_symbols = blocks[id(crystal)]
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
        # the nearest seed image; a point equally far from two (on a boundary plane of
        # a bicrystal, exactly) goes to the lower index, as an argmin over all would
        found, which = seed_tree.query(candidates, k=2)
        tie = np.abs(found[:, 1] - found[:, 0]) <= 1e-9
        nearest = np.where(tie, np.minimum(which[:, 0], which[:, 1]), which[:, 0])
        mine = nearest == home_image + index
        picked = np.flatnonzero(inside)[mine]
        symbols.extend(block_symbols[i] for i in picked)
        positions.append(np.mod(candidates[mine], sides[None, :]))
        labels.extend([index] * int(mine.sum()))
        if progress is not None:
            progress(index + 1, len(orientations))
    if not positions:
        raise PolycrystalError("no atoms ended up in the box; ask for a larger one")

    atoms = Atoms(symbols=symbols, positions=np.vstack(positions), cell=np.diag(sides), pbc=True)
    atoms.set_array("grain", np.asarray(labels, dtype=np.int32))
    nearest = min(_nearest_neighbour(c) for c in {id(c): c for c in crystals}.values())
    cutoff = float(merge) if merge is not None else MERGE_FRACTION * nearest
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
    bulk_density = float(np.mean([len(c) / abs(float(np.linalg.det(np.asarray(c.cell, float))))
                                  for c in crystals]))  # fmt: skip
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
    if report.closest and report.closest < 0.75 * nearest:
        report.warnings.append(
            f"The closest pair is {report.closest:.2f} Å, well inside the bulk "
            f"{nearest:.2f} Å: raise the merge distance, or relax "
            "the boundaries before using this."
        )
    if key is not None:
        while len(_RECENT) >= _RECENT_SIZE:
            _RECENT.pop(next(iter(_RECENT)))
        _RECENT[key] = (atoms.copy(), copy.deepcopy(report))
    return atoms, report


# ------------------------------------------------------------------ R55: phases
#: Orientation relationships between fcc and bcc grains: the fcc plane and direction
#: that lie parallel to the bcc plane and direction (Kurdjumov and Sachs, Z. Phys. 64,
#: 325 (1930); Nishiyama, Sci. Rep. Tohoku Univ. 23, 637 (1934); Wassermann, Arch.
#: Eisenhüttenwes. 6, 347 (1933)).
RELATIONSHIPS = {
    "KS": (((1, 1, 1), (-1, 0, 1)), ((0, 1, 1), (-1, -1, 1))),  # {111}∥{110}, <110>∥<111>
    "NW": (((1, 1, 1), (1, 1, -2)), ((0, 1, 1), (0, 1, -1))),  # {111}∥{110}, <112>∥<110>
}
RELATIONSHIP_NAMES = {"random": "Random", "KS": "Kurdjumov–Sachs", "NW": "Nishiyama–Wassermann"}


@dataclass
class PhaseReport:
    """What a multi-phase polycrystal holds."""

    names: list[str]
    asked: list[float]  # volume fractions asked for
    got: list[float]  # volume fractions of the grains given to each phase
    grains: list[int]  # grains of each phase
    relationship: str
    parents: dict[int, int] = field(default_factory=dict)  # grain -> fcc neighbour
    base: PolycrystalReport | None = None

    def summary(self) -> str:
        parts = [f"{name} {100 * g:.0f} % ({n} grains, {100 * a:.0f} % asked)"
                 for name, a, g, n in zip(self.names, self.asked, self.got, self.grains,
                                          strict=True)]  # fmt: skip
        text = "Phases: " + ", ".join(parts)
        if self.relationship != "random":
            text += f"; {RELATIONSHIP_NAMES[self.relationship]} to an fcc neighbour"
        if self.base is not None:
            text += f". {self.base.summary()}"
        return text


def _cubic_kind(crystal) -> str | None:
    """ "fcc" or "bcc" (space groups 225, 229 with one atom per primitive cell)."""
    import warnings

    import spglib

    from lumacryst.core.unit_cell import for_symmetry

    crystal = for_symmetry(crystal)
    if crystal is None:
        return None
    cell = (np.asarray(crystal.cell, float), crystal.get_scaled_positions(), crystal.numbers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data = spglib.get_symmetry_dataset(cell, symprec=1e-3)
        primitive = spglib.find_primitive(cell, symprec=1e-3)
    if data is None or primitive is None or len(primitive[1]) != 1:
        return None
    return {225: "fcc", 229: "bcc"}.get(int(data.number))


def _to_cubic_axes(crystal) -> np.ndarray:
    """The rotation taking the crystal's own Cartesian frame to its standard cubic
    axes (spglib's, so that [1 0 0] there is a cube edge)."""
    import warnings

    import spglib

    from lumacryst.core.unit_cell import reduced

    crystal = reduced(crystal)
    cell = (np.asarray(crystal.cell, float), crystal.get_scaled_positions(), crystal.numbers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data = spglib.get_symmetry_dataset(cell, symprec=1e-3)
    return np.asarray(data.std_rotation_matrix, float)


def _frame(plane, direction) -> np.ndarray:
    n = np.asarray(plane, float) / np.linalg.norm(plane)
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return np.column_stack([n, d, np.cross(n, d)])


def _cubic_symmetry() -> np.ndarray:
    """The 24 proper rotations of the cube."""
    from itertools import permutations, product

    out = []
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(order, signs, strict=True)):
                m[row, col] = sign
            if np.linalg.det(m) > 0:
                out.append(m)
    return np.asarray(out)


def phase_polycrystal(structure, phases=(), fraction: float | None = None, size: float = 40.0,
                      grains: int = 8, seed: int = 0, relationship: str = "random",
                      merge: float | None = None, box=None, progress=None):  # fmt: skip
    """A polycrystal whose grains are shared among phases by volume (R55).

    ``structure`` is the first phase; ``phases`` the others, each (crystal, volume
    fraction), the crystal an ASE Atoms or a spec (name, crystal structure, a). The
    first phase takes what is left (or ``fraction``). Grains are given to phases,
    largest first, by whichever phase is furthest short of its share. With
    ``relationship`` "KS" or "NW", each bcc grain takes that orientation relationship
    to its nearest fcc grain, as one of its variants at random; otherwise every grain
    is turned at random. Atoms too close at the boundaries are merged as in
    :func:`polycrystal`, and each atom's phase (0, 1, …) is kept as the array "phase".
    Returns (atoms, PhaseReport)."""
    from scipy.spatial import cKDTree

    from lumacryst.builders.crystals import BuildError, build_bulk

    first = structure.to_ase() if hasattr(structure, "to_ase") else structure
    crystals, asked = [first], []
    for spec, share in phases:
        if isinstance(spec, (tuple, list)):
            name, kind, a = spec[:3]
            try:
                spec = build_bulk(str(name), str(kind), a=float(a) if a else None, cubic=True)
            except BuildError as error:
                raise PolycrystalError(str(error)) from error
        crystals.append(spec.to_ase() if hasattr(spec, "to_ase") else spec)
        asked.append(float(share))
    if not asked:
        raise PolycrystalError("give at least one more phase, with its volume fraction")
    rest = 1.0 - sum(asked) if fraction is None else float(fraction)
    asked = [rest, *asked]
    if min(asked) <= 0 or abs(sum(asked) - 1) > 1e-6:
        raise PolycrystalError("the volume fractions must be positive and add up to one")
    if grains < len(crystals):
        raise PolycrystalError("give at least one grain per phase")
    if relationship not in RELATIONSHIP_NAMES:
        raise PolycrystalError(f"unknown orientation relationship {relationship!r}")
    kinds = [_cubic_kind(c) for c in crystals]
    if relationship != "random" and not ({"fcc", "bcc"} <= set(kinds)):
        raise PolycrystalError("an orientation relationship needs an fcc phase and a bcc phase")
    sides = np.full(3, float(size)) if box is None else np.asarray(box, float).reshape(3)
    generator = np.random.default_rng(int(seed))
    seeds = generator.random((int(grains), 3)) * sides
    # each grain's volume, from points scattered through the box and given to the
    # nearest seed among the periodic images
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    images = (seeds[None, :, :] + shifts[:, None, :] * sides[None, None, :]).reshape(-1, 3)
    probes = generator.random((60_000, 3)) * sides
    owner = cKDTree(images).query(probes)[1] % int(grains)
    volumes = np.bincount(owner, minlength=int(grains)) / len(probes)
    phase_of = np.full(int(grains), -1)
    have = np.zeros(len(crystals))
    for p in range(len(crystals)):  # one grain each first, the largest to the largest share
        free = [g for g in np.argsort(-volumes) if phase_of[g] < 0]
        target = int(np.argsort(-np.asarray(asked))[p])
        phase_of[free[0]] = target
        have[target] += volumes[free[0]]
    for g in np.argsort(-volumes):
        if phase_of[g] >= 0:
            continue
        p = int(np.argmax(np.asarray(asked) - have))
        phase_of[g] = p
        have[p] += volumes[g]
    rotations = [_random_rotation(generator) for _ in range(int(grains))]
    parents: dict[int, int] = {}
    if relationship != "random":
        fcc = kinds.index("fcc")
        bcc = kinds.index("bcc")
        (n_f, d_f), (n_b, d_b) = RELATIONSHIPS[relationship]
        axes_f, axes_b = _to_cubic_axes(crystals[fcc]), _to_cubic_axes(crystals[bcc])
        # crystal-frame vectors of each phase: the standard cubic directions turned back
        frame_f = axes_f.T @ _frame(n_f, d_f)
        frame_b = axes_b.T @ _frame(n_b, d_b)
        symmetry = _cubic_symmetry()
        parent_seeds = [g for g in range(int(grains)) if phase_of[g] == fcc]
        tree = cKDTree(np.vstack([seeds[parent_seeds] + s * sides for s in shifts]))
        for g in range(int(grains)):
            if phase_of[g] != bcc:
                continue
            parent = parent_seeds[tree.query(seeds[g])[1] % len(parent_seeds)]
            variant = symmetry[generator.integers(len(symmetry))]
            # lab = R_f · (axes_f^T · variant · axes_f) · frame_f · frame_b^T
            turn = axes_f.T @ variant @ axes_f
            rotations[g] = rotations[parent] @ turn @ frame_f @ frame_b.T
            parents[g] = parent
    sources = [crystals[phase_of[g]] for g in range(int(grains))]
    atoms, base = polycrystal(first, grains=int(grains), seed=int(seed), rotations=rotations,
                              merge=merge, box=sides, seeds=seeds, sources=sources,
                              progress=progress)  # fmt: skip
    grain = atoms.get_array("grain")
    atoms.set_array("phase", phase_of[grain].astype(np.int32))
    got = [float(volumes[phase_of == p].sum()) for p in range(len(crystals))]
    names = [c.get_chemical_formula("metal", empirical=True) + (f" ({k})" if k else "")
             for c, k in zip(crystals, kinds, strict=True)]  # fmt: skip
    report = PhaseReport(names, asked, got, [int((phase_of == p).sum())
                                             for p in range(len(crystals))],
                         relationship, parents, base)  # fmt: skip
    if max(abs(a - g) for a, g in zip(asked, got, strict=True)) > 0.1:
        base.warnings.append("With this few grains the phases come out far from the "
                             "fractions asked for: ask for more grains")  # fmt: skip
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


def common_period(periods, longest: float = 400.0, tol: float = 0.01) -> float:
    """The shortest length that is (within ``tol`` Å) a whole number of each period,
    up to ``longest``; 0 if there is none."""
    periods = [float(p) for p in periods]
    if not periods or min(periods) <= 0:
        return 0.0
    first = periods[0]
    for n in range(1, int(longest / first) + 1):
        length = n * first
        if all(abs(length - round(length / p) * p) < tol for p in periods[1:]):
            return length
    return 0.0


def _translation_period(crystal, turn: np.ndarray, axis: str, reach: int = 10) -> float:
    """Repeat of a turned crystal along a box axis, over all its translations (the
    primitive cell's, so a conventional cell is not penalised for its centring)."""
    from lumacryst.builders.stacking_fault import _primitive

    primitive = _primitive(crystal)
    return period_along(np.asarray(primitive.cell, float) @ turn.T, axis, reach)


def _fit_side(requested: float, period: float) -> float:
    return max(1, round(requested / period)) * period


@dataclass
class BicrystalPlan:
    """The box and the grains' orientations, worked out before any atom is placed."""

    sides: np.ndarray
    turns: list
    grains: list
    period: float
    across: str
    direction: tuple | None
    reference: tuple | None
    fitted: list[str]
    notes: list[str]


def bicrystal_plan(structure, box=(80.0, 40.0, 40.0), normal: str = "x", axis: str = "z",
                   angle: float = 20.0, symmetric: bool = True, fit: bool = True,
                   direction=None, reference=None, coincident: bool = False,
                   second=None) -> BicrystalPlan:  # fmt: skip
    """What :func:`bicrystal` will build: the fitted box and the two orientations."""
    if normal not in AXES or axis not in AXES:
        raise PolycrystalError("the boundary normal and the rotation axis are x, y or z")
    sides = np.asarray(box, float).reshape(3).copy()
    if np.any(sides <= 0):
        raise PolycrystalError("the box must have three positive sides")
    source = structure.to_ase() if hasattr(structure, "to_ase") else structure
    other = None if second is None else (second.to_ase() if hasattr(second, "to_ase")
                                         else second)  # fmt: skip
    cell = np.asarray(source.cell, float)
    across = across_axis(axis, normal)
    first = np.eye(3)
    first2 = np.eye(3)
    if direction is not None:
        first, reference = orientation(cell, direction, axis, across, reference)
        direction = tuple(round(float(v)) for v in direction)
        if other is not None:
            first2, _ = orientation(np.asarray(other.cell, float), direction, axis, across,
                                    reference)  # fmt: skip
    elif reference is not None:
        raise PolycrystalError("a second direction needs the first: give [u v w] for the axis")
    if symmetric:
        turns = [rotation_about(axis, angle / 2.0), rotation_about(axis, -angle / 2.0)]
    else:
        turns = [np.eye(3), rotation_about(axis, angle)]
    turns = [turns[0] @ first, turns[1] @ (first2 if other is not None else first)]
    grains = [source, other if other is not None else source]
    period = period_along(cell @ first.T, axis)
    notes: list[str] = []
    if fit:
        periods = [_translation_period(g, t, axis) for g, t in zip(grains, turns, strict=True)]
        common = common_period(periods) if min(periods) > 0 else 0.0
        if common > 0:
            sides[AXES[axis]] = _fit_side(sides[AXES[axis]], common)
            period = common
        elif other is not None and min(periods) > 0:
            notes.append(f"The two crystals have no common repeat along {axis} within 400 Å; "
                         "the box was left as asked.")  # fmt: skip
    fitted = []
    if coincident:
        plane = [name for name in "xyz" if name != normal and name != axis]
        if axis == normal:
            plane = [name for name in "xyz" if name != normal]
        for name in plane:
            periods = [_translation_period(g, t, name) for g, t in zip(grains, turns, strict=True)]
            common = common_period(periods) if min(periods) > 0 else 0.0
            if common > 0:
                sides[AXES[name]] = _fit_side(sides[AXES[name]], common)
                fitted.append(name)
            else:
                notes.append(
                    f"The grains have no common repeat along {name} within 400 Å at "
                    f"{float(angle):g}°: that is not a coincidence angle for this axis, so "
                    f"the seams at the {name} faces remain."
                )
    return BicrystalPlan(sides, turns, grains, period, across, direction,
                         reference if direction is not None else None, fitted, notes)  # fmt: skip


def bicrystal(structure, box=(80.0, 40.0, 40.0), normal: str = "x", axis: str = "z",
              angle: float = 20.0, symmetric: bool = True, fit: bool = True,
              merge: float | None = None, shift=(0.0, 0.0, 0.0), direction=None,
              reference=None, coincident: bool = False, second=None):  # fmt: skip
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
    ``coincident`` fits the other sides in the boundary plane as well, to a length
    both grains repeat over: for a coincidence angle (a Σ boundary) that removes the
    seams; for any other angle no such length exists and the report says so.

    ``direction`` = [u v w] puts that lattice direction along the rotation axis first
    (a tilt about [1 1 0] without re-cutting the cell), with ``reference`` along the
    boundary normal (tilt) or the next box axis (twist): see :func:`orientation`.
    ``shift`` moves the second grain's lattice rigidly by that many Å along the box
    axes: the energy of a boundary depends on it, and it is usually scanned
    (:func:`write_shift_grid`). ``second`` is another crystal for the second grain (a
    heterophase boundary); [u v w] and the reference then mean the same indices in
    its own lattice.
    """
    plan = bicrystal_plan(structure, box, normal, axis, angle, symmetric, fit, direction,
                          reference, coincident, second)  # fmt: skip
    sides, turns, grains, period = plan.sides, plan.turns, plan.grains, plan.period
    across, direction, reference = plan.across, plan.direction, plan.reference
    fitted, notes = plan.fitted, plan.notes
    moved = np.asarray(shift, float).reshape(3)
    centres = np.tile(sides / 2.0, (2, 1))
    centres[0, AXES[normal]] = sides[AXES[normal]] / 4.0
    centres[1, AXES[normal]] = 3.0 * sides[AXES[normal]] / 4.0
    atoms, built = polycrystal(
        structure, grains=2, rotations=turns, merge=merge, box=sides, seeds=centres,
        offsets=np.array([np.zeros(3), moved]), sources=grains,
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
    report.warnings.extend(notes)
    seams = [name for name in AXES if name != normal and name not in fitted]
    if axis != normal and period > 0 and fit:
        seams = [name for name in seams if name != axis]
    if abs(float(angle)) > 1e-9 and seams and not (coincident and notes):
        report.warnings.append(
            "The turned lattices do not repeat with the box along "
            + " and ".join(seams)
            + ": where a grain meets its own image at those faces there is a seam, unless "
            "the box happens to be a whole number of the boundary's own repeats there. Tick "
            "Fit the box to a coincidence of the grains (for a Σ angle), relax the "
            "structure, or use Build → Grain Boundary for a coincidence boundary."
        )
    if period <= 0:
        report.warnings.append(
            f"The crystal as it is oriented has no lattice vector along {axis}, so the "
            "box cannot be fitted to it: give the lattice direction [u v w] that is to lie "
            f"along {axis}."
        )
    nearest = min(_nearest_neighbour(g) for g in grains)
    if built.closest and built.closest < 0.69 * nearest:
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
    grid = [(i, j) for i in range(counts[0]) for j in range(counts[1])]
    for i, j in tracked(grid, lambda ij: f"shift_{ij[0]}_{ij[1]}"):
        shift = start.copy()
        shift[AXES[plane[0]]] += spans[0] * i / counts[0]
        shift[AXES[plane[1]]] += spans[1] * j / counts[1]
        atoms, _ = bicrystal(structure, shift=tuple(shift), **params)
        path = folder / f"shift_{i}_{j}{suffixes[fmt]}"
        order = np.argsort(atoms.get_chemical_symbols(), kind="stable")
        extra = (
            {"specorder": sorted(set(atoms.get_chemical_symbols()))} if fmt == "lammps-data" else {}
        )
        write(str(path), atoms[order], format=fmt, **extra)
        paths.append(path)
        lines.append(
            f"{path.name},{shift[AXES[plane[0]]]:.6f},{shift[AXES[plane[1]]]:.6f},{len(atoms)}"
        )
    (folder / "shifts.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return paths


def _periodic_tree(atoms):
    """A k-d tree of the atoms that knows the periodic box, when the cell is an
    orthogonal box (as a polycrystal's is); None otherwise. Twenty times quicker than
    ASE's neighbour list on a polycrystal of 40,000 atoms."""
    from scipy.spatial import cKDTree

    cell = np.asarray(atoms.cell, float)
    if not (atoms.pbc.all() and np.allclose(cell, np.diag(np.diag(cell)))):
        return None
    sides = np.diag(cell).copy()
    if np.any(sides <= 0):
        return None
    positions = np.mod(atoms.get_positions(), sides)
    positions[positions >= sides] = 0.0  # mod can return the side itself by rounding
    return cKDTree(positions, boxsize=sides)


def _merge_close(atoms, cutoff: float):
    """Drop one atom of every pair closer than ``cutoff``. Returns (atoms, how many)."""
    if cutoff <= 0 or len(atoms) < 2:
        return atoms, 0
    tree = _periodic_tree(atoms)
    if tree is not None:
        pairs = tree.query_pairs(float(cutoff), output_type="ndarray")
        first, second = (pairs[:, 0], pairs[:, 1]) if len(pairs) else ((), ())
        order = np.lexsort((second, first)) if len(pairs) else ()
        first = np.asarray(first)[order] if len(pairs) else first
        second = np.asarray(second)[order] if len(pairs) else second
    else:
        from lumacryst.core.neighbors import neighbor_list

        first, second = neighbor_list("ij", atoms, float(cutoff))
    if not len(first):
        return atoms, 0
    doomed: set[int] = set()
    for a, b in zip(first, second, strict=True):
        a, b = (int(a), int(b)) if a < b else (int(b), int(a))
        if a not in doomed and b not in doomed:
            doomed.add(b)
    if not doomed:
        return atoms, 0
    keep = np.ones(len(atoms), dtype=bool)
    keep[list(doomed)] = False
    return atoms[keep], len(doomed)


def _closest(atoms) -> float:
    tree = _periodic_tree(atoms)
    if tree is not None:
        distances, _ = tree.query(tree.data, k=2)
        return float(distances[:, 1].min())
    from lumacryst.core.neighbors import neighbor_list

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
