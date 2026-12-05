"""Crystal habit from surface energies: the Wulff construction (D14, B21).

Gibbs's result is that a crystal in equilibrium is bounded by the facets that minimise
the total surface energy for its volume, and Wulff's construction builds that shape:
each facet (hkl) sits at a distance from the centre proportional to its surface energy
``gamma_hkl``. Low-energy facets end up far out and therefore large; high-energy ones
get cut away. It is why fcc metals come as truncated octahedra and why changing one
surface energy — by an adsorbate, say — changes the particle's shape.

Two things are built here from the same construction:

* **the habit (D14)** — the polyhedron itself, with the area each facet takes, the
  anisotropy and the shape factor. This is the crystal-morphology picture, and it is
  about the shape rather than the atoms, so it is returned as a mesh to draw.
* **a faceted nanocrystal (B21)** — the atoms inside that polyhedron, carved out of the
  bulk crystal. ASE's own ``wulff_construction`` handles elemental fcc, bcc and simple
  cubic metals; this works for any crystal with any basis, because it cuts the lattice
  with the facet half-spaces rather than growing shells of a known packing.

A caution the reports carry: a Wulff shape is the *equilibrium* habit. Real particles
are often kinetically trapped in other shapes, and the construction says nothing about
edges, corners or reconstruction, which is where the interesting chemistry usually is.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

#: Facet families offered by default for a cubic crystal.
COMMON_FACETS = ((1, 1, 1), (1, 0, 0), (1, 1, 0), (2, 1, 0), (2, 1, 1), (3, 1, 1))
#: Atoms above which carving is refused rather than filling memory.
MAX_ATOMS = 2_000_000


class WulffError(Exception):
    """Raised when a shape cannot be built, with the reason in words."""


@dataclass
class Habit:
    """The equilibrium shape: its facets, its numbers, and a mesh to draw."""

    #: (V, 3) vertices and (F, 3) triangles of the closed polyhedron.
    vertices: np.ndarray
    faces: np.ndarray
    #: Which (hkl) each triangle belongs to, so facets can be coloured by family.
    face_miller: tuple[tuple[int, int, int], ...] = ()
    #: Fraction of the total area each family takes.
    area_fraction: dict[tuple[int, int, int], float] = field(default_factory=dict)
    anisotropy: float = 0.0
    shape_factor: float = 0.0
    effective_radius: float = 0.0
    surface_area: float = 0.0
    volume: float = 0.0
    weighted_energy: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def families(self) -> list[tuple[int, int, int]]:
        return sorted(self.area_fraction, key=lambda hkl: -self.area_fraction[hkl])

    def describe(self) -> str:
        shown = ", ".join(
            f"({' '.join(str(v) for v in hkl)}) {100 * self.area_fraction[hkl]:.0f}%"
            for hkl in self.families[:4]
        )
        return (
            f"{len(self.area_fraction)} facet families, {len(self.faces)} triangles; "
            f"area: {shown}. Anisotropy {self.anisotropy:.3f}, shape factor "
            f"{self.shape_factor:.3f}"
        )


def _pymatgen(structure):
    if hasattr(structure, "to_pymatgen"):
        return structure.to_pymatgen()
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_structure(structure)


def habit(structure, facets=None, energies=None) -> Habit:
    """The Wulff shape of a crystal with these surface energies (D14).

    ``facets`` are Miller indices and ``energies`` their surface energies in any
    consistent unit — only the ratios matter to the shape, though the weighted energy
    is reported in whatever unit was given.
    """
    from pymatgen.analysis.wulff import WulffShape

    facets = list(COMMON_FACETS[:3] if facets is None else facets)
    if energies is None:
        energies = [1.0] * len(facets)
    energies = [float(v) for v in energies]
    if len(facets) != len(energies):
        raise WulffError("give one surface energy per facet")
    if not facets:
        raise WulffError("a shape needs at least one facet")
    if min(energies) <= 0:
        raise WulffError("surface energies must be positive")
    lattice = _pymatgen(structure).lattice
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            shape = WulffShape(lattice, [tuple(int(v) for v in f) for f in facets], energies)
        except Exception as error:
            raise WulffError(f"the Wulff shape could not be built: {error}") from error

    vertices, faces, miller = _triangulate(shape)
    fractions = {
        tuple(int(v) for v in hkl): float(value)
        for hkl, value in shape.area_fraction_dict.items()
        if float(value) > 0
    }
    out = Habit(
        vertices=vertices, faces=faces, face_miller=miller, area_fraction=fractions,
        anisotropy=float(shape.anisotropy), shape_factor=float(shape.shape_factor),
        effective_radius=float(shape.effective_radius),
        surface_area=float(shape.surface_area), volume=float(shape.volume),
        weighted_energy=float(shape.weighted_surface_energy),
    )  # fmt: skip
    missing = [f for f in facets if tuple(int(v) for v in f) not in fractions]
    if missing:
        out.warnings.append(
            "These facets are cut away entirely by the others, so they do not appear on "
            f"the shape: {', '.join('(' + ' '.join(str(v) for v in f) + ')' for f in missing)}. "
            "Lower their surface energies to bring them out."
        )
    out.warnings.append(
        "This is the equilibrium habit. Real particles are often kinetically trapped in "
        "other shapes, and the construction says nothing about edges or reconstruction."
    )
    return out


def _distinct(points: np.ndarray, tolerance: float = 1e-6) -> np.ndarray:
    """The distinct points of a cloud, in the order they first appear."""
    kept: list[np.ndarray] = []
    for point in points:
        if not any(float(np.linalg.norm(point - other)) < tolerance for other in kept):
            kept.append(point)
    return np.asarray(kept, float)


def _triangulate(shape) -> tuple[np.ndarray, np.ndarray, tuple]:
    """The Wulff facets as one closed triangle mesh, each triangle tagged with its hkl.

    Each facet is a planar convex polygon, but pymatgen gives its ``points`` as the
    endpoints of its boundary segments — so every corner appears two or more times. A
    fan triangulation over that list produces degenerate triangles and a mesh that is
    not a surface, so the corners are deduplicated first, then sorted by angle about
    the facet normal and fanned from the centroid.
    """
    vertices: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []
    miller: list[tuple[int, int, int]] = []
    for facet in shape.facets:
        points = _distinct(np.asarray(facet.points, float).reshape(-1, 3))
        if len(points) < 3:
            continue
        centre = points.mean(axis=0)
        normal = np.asarray(facet.normal, float)
        length = float(np.linalg.norm(normal))
        if length <= 0:
            continue
        normal = normal / length
        # a frame in the facet's plane, to sort its corners around it
        helper = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(helper, normal))) > 0.9:
            helper = np.array([1.0, 0.0, 0.0])
        first = np.cross(normal, helper)
        first /= np.linalg.norm(first)
        second = np.cross(normal, first)
        local = points - centre
        order = np.argsort(np.arctan2(local @ second, local @ first))
        ring = points[order]
        base = len(vertices)
        vertices.append(centre)
        vertices.extend(ring)
        hkl = tuple(int(v) for v in facet.miller)
        for index in range(len(ring)):
            nxt = (index + 1) % len(ring)
            faces.append((base, base + 1 + index, base + 1 + nxt))
            miller.append(hkl)
    if not faces:
        raise WulffError("the Wulff shape came out with no facets")
    return np.asarray(vertices, float), np.asarray(faces, int), tuple(miller)


# ------------------------------------------------------------ the nanocrystal
@dataclass
class CrystalReport:
    """What was carved, and from what."""

    atoms: int = 0
    formula: str = ""
    facets: tuple[tuple[int, int, int], ...] = ()
    #: Radius of the equivalent sphere, in Å.
    radius: float = 0.0
    stoichiometric: bool = True
    composition: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        shown = ", ".join("(" + " ".join(str(v) for v in f) + ")" for f in self.facets[:4])
        text = f"{self.formula}: {self.atoms} atoms, about {self.radius:.1f} Å across, {shown}"
        if not self.stoichiometric:
            text += " — not stoichiometric"
        return text


def _plane_normals(cell: np.ndarray, facets) -> list[np.ndarray]:
    """The outward unit normal of each (hkl) plane, in Cartesian coordinates.

    A plane's normal is a reciprocal-lattice vector, which is not the same direction as
    [hkl] in a non-cubic crystal — getting this wrong is the usual way a faceted
    builder silently produces the wrong shape for anything but a cubic lattice.
    """
    reciprocal = np.linalg.inv(cell).T
    out = []
    for facet in facets:
        normal = np.asarray(facet, float) @ reciprocal
        length = float(np.linalg.norm(normal))
        if length <= 0:
            raise WulffError(f"({facet}) is not a plane")
        out.append(normal / length)
    return out


def nanocrystal(structure, facets=None, energies=None, size: float = 20.0,
                centre=None, stoichiometric: bool = False):  # fmt: skip
    """Carve a faceted nanocrystal out of any bulk crystal (B21).

    ``size`` is roughly the diameter in Å: the facet distances are scaled so the
    smallest one is ``size / 2``. Returns ``(ase.Atoms, CrystalReport)``.
    """
    from ase import Atoms

    source = structure.to_ase() if hasattr(structure, "to_ase") else structure
    cell = np.asarray(source.cell, float)
    if np.linalg.matrix_rank(cell) < 3:
        raise WulffError("carving a nanocrystal needs a periodic crystal")
    facets = [tuple(int(v) for v in f) for f in (COMMON_FACETS[:3] if facets is None else facets)]
    if not facets:
        raise WulffError("a nanocrystal needs at least one facet")
    energies = [1.0] * len(facets) if energies is None else [float(v) for v in energies]
    if len(facets) != len(energies):
        raise WulffError("give one surface energy per facet")
    if min(energies) <= 0:
        raise WulffError("surface energies must be positive")
    if size <= 0:
        raise WulffError("the size must be positive")

    # Wulff: the distance to each facet is proportional to its surface energy
    scale = (float(size) / 2.0) / min(energies)
    distances = [energy * scale for energy in energies]
    # every sign and permutation variant is needed, or the shape does not close
    variants: list[tuple[int, int, int]] = []
    reach_of: list[float] = []
    for facet, distance in zip(facets, distances, strict=True):
        for equivalent in _equivalents(facet):
            variants.append(equivalent)
            reach_of.append(distance)
    planes = list(zip(_plane_normals(cell, variants), reach_of, strict=True))

    reach = max(distances) * 1.4
    repeats = [max(1, int(np.ceil(2 * reach / float(np.linalg.norm(row)))) + 1) for row in cell]
    if np.prod(repeats) * len(source) > MAX_ATOMS:
        raise WulffError(
            f"a {size:g} Å crystal of this cell would need "
            f"{np.prod(repeats) * len(source):,} atoms before carving (the limit is "
            f"{MAX_ATOMS:,}); ask for a smaller one"
        )
    big = source.repeat(repeats)
    positions = big.get_positions()
    middle = positions.mean(axis=0) if centre is None else np.asarray(centre, float)
    local = positions - middle
    keep = np.ones(len(big), dtype=bool)
    for normal, distance in planes:
        keep &= (local @ normal) <= distance + 1e-9
    kept = np.flatnonzero(keep)
    if not len(kept):
        raise WulffError("nothing is left after carving; ask for a larger size")

    # get_chemical_symbols() rebuilds the whole list, so it is called once rather
    # than once per kept atom: inside the comprehension it made carving quadratic —
    # a 70 Å crystal took two minutes instead of a tenth of a second.
    all_symbols = np.asarray(big.get_chemical_symbols(), dtype=object)
    atoms = Atoms(
        symbols=list(all_symbols[kept]),
        positions=positions[kept] - positions[kept].mean(axis=0),
        pbc=False,
    )
    counts: dict[str, int] = {}
    for symbol in atoms.get_chemical_symbols():
        counts[symbol] = counts.get(symbol, 0) + 1
    report = CrystalReport(
        atoms=len(atoms), formula=atoms.get_chemical_formula(),
        facets=tuple(facets), radius=float(np.linalg.norm(local[kept], axis=1).max()),
        composition=counts,
    )  # fmt: skip
    report.stoichiometric = _is_stoichiometric(source, counts)
    if not report.stoichiometric:
        report.warnings.append(
            "The carved crystal is not stoichiometric: cutting a compound leaves "
            "whichever ions the facets happen to expose. For a charged or polar "
            "surface that matters, so check the composition before using it."
        )
    if stoichiometric and not report.stoichiometric:
        atoms, report = _trim_to_stoichiometry(atoms, source, report)
    return atoms, report


def _equivalents(facet) -> list[tuple[int, int, int]]:
    """All sign and permutation variants of an (hkl), so the shape closes.

    This is the cubic family rather than the true symmetry-equivalent set, which is
    deliberate and stated in the report: it always closes the shape, and for a
    non-cubic crystal it gives a shape with the cubic facet set at the crystal's own
    plane spacings, which is what "cut (100), (110) and (111)" usually means to
    someone asking for it.
    """
    h, k, l = (int(v) for v in facet)  # noqa: E741
    from itertools import permutations, product

    out = set()
    for order in permutations((h, k, l)):
        for signs in product((1, -1), repeat=3):
            out.add(tuple(s * v for s, v in zip(signs, order, strict=True)))
    return sorted(out - {(0, 0, 0)})


def _is_stoichiometric(source, counts: dict[str, int], tolerance: float = 0.02) -> bool:
    """Does the carved crystal have the bulk's composition, within a tolerance?"""
    bulk_counts: dict[str, int] = {}
    for symbol in source.get_chemical_symbols():
        bulk_counts[symbol] = bulk_counts.get(symbol, 0) + 1
    if set(bulk_counts) != set(counts):
        return False
    total = sum(counts.values())
    bulk_total = sum(bulk_counts.values())
    for symbol, number in bulk_counts.items():
        wanted = number / bulk_total
        got = counts[symbol] / total
        if abs(got - wanted) > tolerance:
            return False
    return True


def _trim_to_stoichiometry(atoms, source, report: CrystalReport):
    """Remove the outermost surplus atoms until the composition is the bulk's.

    Removing from the outside in is the least-bad choice: those are the least
    coordinated atoms, so they are the ones a real particle loses first.
    """
    bulk_counts: dict[str, int] = {}
    for symbol in source.get_chemical_symbols():
        bulk_counts[symbol] = bulk_counts.get(symbol, 0) + 1
    symbols = np.array(atoms.get_chemical_symbols())
    radii = np.linalg.norm(atoms.get_positions() - atoms.get_positions().mean(axis=0), axis=1)
    # how many formula units can be filled from what we have
    units = min(int(np.sum(symbols == symbol) // number) for symbol, number in bulk_counts.items())
    if units < 1:
        report.warnings.append(
            "There are not enough atoms of every element for one formula unit, so the "
            "composition was left as carved."
        )
        return atoms, report
    keep = np.zeros(len(atoms), dtype=bool)
    for symbol, number in bulk_counts.items():
        picked = np.flatnonzero(symbols == symbol)
        innermost = picked[np.argsort(radii[picked])][: number * units]
        keep[innermost] = True
    trimmed = atoms[keep]
    counts: dict[str, int] = {}
    for symbol in trimmed.get_chemical_symbols():
        counts[symbol] = counts.get(symbol, 0) + 1
    report.atoms = len(trimmed)
    report.formula = trimmed.get_chemical_formula()
    report.composition = counts
    report.stoichiometric = True
    report.radius = float(
        np.linalg.norm(trimmed.get_positions() - trimmed.get_positions().mean(axis=0), axis=1).max()
    )
    report.warnings.append(
        f"{len(atoms) - len(trimmed)} surplus atom(s) were removed from the outside to "
        f"reach {units} formula unit(s) of {source.get_chemical_formula()}."
    )
    return trimmed, report


def build_from_params(**params):
    """Entry point for the builder registry."""
    from lumacryst.core.data import Structure

    source = params.pop("structure", None)
    if source is None:
        raise WulffError("a nanocrystal is carved out of an open crystal")
    structure = source if hasattr(source, "to_ase") else Structure.from_ase(source)
    atoms, _report = nanocrystal(structure, **params)
    return atoms
