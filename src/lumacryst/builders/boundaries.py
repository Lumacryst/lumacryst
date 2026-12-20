"""Grain boundaries from coincidence-site lattices (B18).

A coincidence-site lattice boundary is the one case in grain-boundary modelling where
the structure is decided rather than chosen: for a given rotation axis there is a
discrete set of rotation angles at which the two grains share a sublattice, each
labelled by Σ — how many lattice sites of the crystal there are per coincident site.
Σ3 about [111] is the coherent twin; Σ5 about [001] at 36.87° is the one every
textbook draws. Picking the angle freely gives an incommensurate boundary that cannot
be put in a periodic cell at all.

pymatgen does the hard part (``pymatgen.core.interface.GrainBoundaryGenerator``) and
this module is the wrapper, which is the project's standing rule. What the wrapper
adds is the part a user needs and pymatgen does not provide:

* **the exact angle.** This is the trap in the whole business. pymatgen's generator
  derives Σ from the angle it is given, so a *rounded* angle — 36.87° rather than
  36.86989764584402° — yields a spurious Σ in the billions and the build fails. So an
  angle is never taken from a text box here: it comes from the enumeration, and the
  dialog offers Σ values to choose from rather than degrees to type.
* **the lattice type.** Each crystal system has its own enumerator and its own
  axis-ratio argument; :func:`sigma_values` picks the right one from the structure.
* **which plane.** For one Σ there are many boundary planes, and the distinction
  between a twist, a symmetric tilt, a normal tilt and a mixed boundary *is* the
  physics. They are listed by kind.
* **which grain each atom belongs to**, as a per-atom property. pymatgen tags its
  sites but loses the tag when it merges atoms that end up too close across the
  boundary — its own ``top_grain`` raises ``TypeError`` afterwards — so the labels are
  rebuilt here from the positions.
* **working vacuum.** pymatgen's ``vacuum_thickness`` adds its gap along the outward
  normal of the a-b plane without checking which way the c axis points. When c runs
  *against* that normal — which it does for the ordinary Σ5 [001] (1 2 0) boundary of
  copper — the gap is subtracted instead: asking for 8 Å of vacuum shortens a 32.3 Å
  cell to 16.3 Å and leaves atoms 0.08 Å apart. So the vacuum is never passed down;
  :func:`_insert_vacuum` opens the gap here, along the cell's own c axis.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

import numpy as np

log = logging.getLogger(__name__)

#: Σ values above this are not offered: the cell grows roughly as Σ, and a Σ101
#: boundary of a metal is tens of thousands of atoms.
MAX_SIGMA = 50
#: How far to search for boundary planes (Miller index bound).
PLANE_CUTOFF = 4
#: Crystal systems we can enumerate, and the letter pymatgen wants for each.
LATTICE_TYPES = {"cubic": "c", "hexagonal": "h", "rhombohedral": "r",
                 "tetragonal": "t", "orthorhombic": "o"}  # fmt: skip
#: The kinds of boundary a plane can give, in the order a user thinks about them.
PLANE_KINDS = ("Twist", "Symmetric tilt", "Normal tilt", "Mixed")


class BoundaryError(Exception):
    """Raised when a boundary cannot be built, with the reason in words."""


@dataclass(frozen=True)
class Sigma:
    """One coincidence relationship: a Σ and the exact angles that give it."""

    sigma: int
    angles: tuple[float, ...]

    def describe(self) -> str:
        shown = ", ".join(f"{a:.3f}°" for a in self.angles)
        return f"Σ{self.sigma} at {shown}"


@dataclass(frozen=True)
class Plane:
    """One boundary plane for a Σ, and what kind of boundary it makes."""

    plane: tuple[int, int, int]
    kind: str

    def describe(self) -> str:
        h, k, l = self.plane  # noqa: E741 - hkl is the name in the field
        family = (abs(h), abs(k), abs(l))
        same = family == (h, k, l)
        name = (
            f"({h} {k} {l})" if same else f"({h} {k} {l}), a {{{' '.join(map(str, family))}}} plane"
        )
        return f"{name} — {self.kind.lower()}"


@dataclass
class BoundaryReport:
    """What was built, in the words a methods section would use."""

    sigma: int
    angle: float
    axis: tuple[int, int, int]
    plane: tuple[int, int, int]
    kind: str = ""
    atoms: int = 0
    vacuum: float = 0.0
    #: Atoms pymatgen merged because the two grains put them on top of each other.
    merged: int = 0
    warnings: list[str] = field(default_factory=list)

    def describe(self) -> str:
        axis = "".join(str(int(v)) for v in self.axis)
        plane = " ".join(str(int(v)) for v in self.plane)
        text = f"Σ{self.sigma} [{axis}] {self.angle:.3f}° ({plane})"
        if self.kind:
            text += f", {self.kind.lower()}"
        return text

    def summary(self) -> str:
        text = f"{self.describe()}: {self.atoms} atoms"
        if self.vacuum:
            text += f", {self.vacuum:g} Å vacuum"
        if self.merged:
            text += f", {self.merged} atom(s) merged at the boundary"
        return text


# --------------------------------------------------------------------- the lattice
def _pymatgen(structure):
    """Our structure as pymatgen's, which is what the generator wants."""
    if hasattr(structure, "to_pymatgen"):
        return structure.to_pymatgen()
    from pymatgen.io.ase import AseAtomsAdaptor

    return AseAtomsAdaptor.get_structure(structure)


def lattice_type(structure) -> str:
    """The crystal system of a structure, as one of :data:`LATTICE_TYPES`."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        system = SpacegroupAnalyzer(_pymatgen(structure), symprec=0.1).get_crystal_system()
    except Exception as error:  # a structure spglib cannot make sense of
        raise BoundaryError(f"could not work out the crystal system: {error}") from error
    if system not in LATTICE_TYPES:
        raise BoundaryError(
            f"grain boundaries are enumerated for "
            f"{', '.join(sorted(LATTICE_TYPES))} lattices; this one is {system}"
        )
    return system


def _ratio(structure, system: str):
    """The axis ratio pymatgen's enumerator wants, as small integers.

    Every system but cubic needs its c/a (and b/a) as a rational number, because the
    coincidence condition is exact arithmetic rather than floating point.
    """
    cell = np.asarray(_pymatgen(structure).lattice.matrix, float)
    a, b, c = (float(np.linalg.norm(row)) for row in cell)
    if system == "cubic":
        return None

    def rational(value: float, limit: int = 12) -> tuple[int, int]:
        fraction = Fraction(value).limit_denominator(limit)
        return (fraction.numerator, fraction.denominator)

    if system in ("hexagonal", "tetragonal"):
        num, den = rational((c * c) / (a * a))
        return (num, den)
    if system == "rhombohedral":
        cosine = float(np.dot(cell[0], cell[1]) / (a * b))
        num, den = rational(cosine)
        return (num, den)
    num_c, den = rational((c * c) / (a * a))
    num_b, den_b = rational((b * b) / (a * a))
    return (num_c * den_b, num_b * den, den * den_b)


# --------------------------------------------------------------------- enumeration
def sigma_values(structure, axis=(0, 0, 1), cutoff: int = MAX_SIGMA) -> list[Sigma]:
    """Every Σ up to ``cutoff`` for a rotation about ``axis``, with its exact angles.

    The angles are the ones to build with. They are irrational in general, and a
    rounded one does not describe a coincidence lattice at all.
    """
    system = lattice_type(structure)
    axis = tuple(int(v) for v in axis)
    if not any(axis):
        raise BoundaryError("the rotation axis cannot be [0 0 0]")
    ratio = _ratio(structure, system)
    return list(_sigmas(system, ratio, axis, int(cutoff)))


@lru_cache(maxsize=128)
def _sigmas(system: str, ratio, axis: tuple[int, int, int], cutoff: int) -> tuple[Sigma, ...]:
    """:func:`sigma_values` for one lattice type, axial ratio and axis, kept."""
    from pymatgen.core.interface import GrainBoundaryGenerator as Generator

    try:
        if system == "cubic":
            found = Generator.enum_sigma_cubic(cutoff=int(cutoff), r_axis=axis)
        elif system == "hexagonal":
            found = Generator.enum_sigma_hex(int(cutoff), axis, ratio)
        elif system == "tetragonal":
            found = Generator.enum_sigma_tet(int(cutoff), axis, ratio)
        elif system == "rhombohedral":
            found = Generator.enum_sigma_rho(int(cutoff), axis, ratio)
        else:
            found = Generator.enum_sigma_ort(int(cutoff), axis, ratio)
    except Exception as error:
        raise BoundaryError(f"could not enumerate Σ for [{axis}]: {error}") from error
    return tuple(
        Sigma(int(sigma), tuple(float(a) for a in sorted(angles)))
        for sigma, angles in sorted(found.items())
    )


def planes_for(axis, angle: float, cutoff: int = PLANE_CUTOFF) -> list[Plane]:
    """The boundary planes available for one rotation, grouped by kind.

    Only cubic lattices are enumerated by pymatgen; for the others the caller gives a
    plane itself, which is why this returns an empty list rather than raising.
    """

    return list(_planes(tuple(int(v) for v in axis), round(float(angle), 9), int(cutoff)))


@lru_cache(maxsize=512)
def _planes(axis: tuple[int, int, int], angle: float, cutoff: int) -> tuple[Plane, ...]:
    """:func:`planes_for`, kept: pymatgen's enumeration takes about 0.2 s, and the dialog
    and :func:`grain_boundary` ask for the same rotation again and again."""
    from pymatgen.core.interface import GrainBoundaryGenerator as Generator

    try:
        # pymatgen enumerates the planes for a rotation in the opposite sense to the one
        # ``gb_from_parameters`` applies: a plane it lists as a symmetric tilt at +θ is
        # the symmetric tilt at -θ when built (Σ5 (2 1 0) is listed at 36.87° and built
        # at 53.13°; listed at 36.87° and built there it is a Σ20 cell). Ask for -θ, so
        # that what is listed is what is built. Checked by building every listed plane
        # up to Σ13 about [001], [110] and [111] (tests/test_boundaries.py).
        found = Generator.enum_possible_plane_cubic(int(cutoff), axis, -float(angle))
    except Exception as error:
        log.info("no plane enumeration for [%s] at %.4f°: %s", axis, angle, error)
        return ()
    out: list[Plane] = []
    for kind in PLANE_KINDS:
        for entry in found.get(kind, []):
            plane = entry[1] if len(entry) > 1 else entry[0]
            out.append(Plane(tuple(int(v) for v in plane), kind))
    return tuple(out)


def angles_for(structure, axis, sigma: int) -> tuple[float, ...]:
    """The exact angles that give this Σ about this axis."""
    for entry in sigma_values(structure, axis, cutoff=max(int(sigma), 2)):
        if entry.sigma == int(sigma):
            return entry.angles
    raise BoundaryError(f"Σ{sigma} does not occur about that axis")


# --------------------------------------------------------------------- building
def grain_boundary(structure, axis=(0, 0, 1), sigma: int | None = None,
                   angle: float | None = None, plane=None, expand_times: int = 2,
                   vacuum: float = 0.0, ab_shift=(0.0, 0.0), normal: bool = False,
                   quick: bool = True, max_search: int = 20):  # fmt: skip
    """Build a CSL grain boundary. Returns ``(ase.Atoms, BoundaryReport)``.

    Give either ``sigma`` (the angle is then looked up exactly) or ``angle``. A plane
    is needed: :func:`planes_for` lists the ones that make each kind of boundary.
    """
    from pymatgen.core.interface import GrainBoundaryGenerator
    from pymatgen.io.ase import AseAtomsAdaptor

    axis = tuple(int(v) for v in axis)
    if sigma is None and angle is None:
        raise BoundaryError("give a Σ or a rotation angle")
    if sigma is not None:
        angles = angles_for(structure, axis, int(sigma))
        if angle is None:
            angle = angles[0]
        elif not any(abs(angle - a) < 1e-6 for a in angles):
            # a rounded angle yields a spurious Σ, so snap to the exact one
            angle = min(angles, key=lambda a: abs(a - angle))
    if plane is None:
        raise BoundaryError("choose a boundary plane")
    plane = tuple(int(v) for v in plane)
    if not any(plane):
        raise BoundaryError("the boundary plane cannot be (0 0 0)")
    if expand_times < 1 or expand_times > 8:
        raise BoundaryError("expand the grains between 1 and 8 times")
    if not 0 <= vacuum <= 100:
        raise BoundaryError("vacuum must be between 0 and 100 Å")

    kinds = {p.plane: p.kind for p in planes_for(axis, float(angle))}
    notes: list[str] = []
    if sigma is not None and kinds.get(plane) != "Symmetric tilt":
        # The same Σ has other angles (θ and 180° - θ about a two-fold axis, say), and a
        # plane is often the symmetric tilt under one of them only: Σ11 (1 1 3) about
        # [1 -1 0] is the symmetric tilt at 129.52°, the angle papers quote being 50.48°.
        # A paper that names a plane for a Σ almost always means that boundary.
        others = angles_for(structure, axis, int(sigma))
        tables = [(other, {p.plane: p.kind for p in planes_for(axis, other)}) for other in others]
        wanted = [(o, t) for o, t in tables if t.get(plane) == "Symmetric tilt"]
        if not wanted and plane not in kinds:
            wanted = [(o, t) for o, t in tables if plane in t]
        for other, listed in wanted:
            if abs(other - float(angle)) > 1e-6:
                notes.append(f"({' '.join(map(str, plane))}) belongs to Σ{sigma} at "
                             f"{other:.4f}°, so that angle was used instead of {angle:.4f}°; "
                             "both describe the same misorientation.")  # fmt: skip
                angle, kinds = other, listed
                break
    generator = GrainBoundaryGenerator(_pymatgen(structure))
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        try:
            gb = generator.gb_from_parameters(
                rotation_axis=axis,
                rotation_angle=float(angle),
                expand_times=int(expand_times),
                vacuum_thickness=0.0,  # inserted below: see the module docstring
                ab_shift=tuple(float(v) for v in ab_shift),
                normal=bool(normal),
                plane=plane,
                max_search=int(max_search),
                quick_gen=bool(quick),
            )
        except Exception as error:
            raise BoundaryError(_explain(error, axis, angle, plane)) from error
        caught = [str(w.message) for w in raised]

    atoms = AseAtomsAdaptor.get_atoms(gb)
    merged = sum(1 for text in caught if "merge" in text.lower())
    report = BoundaryReport(
        sigma=int(gb.sigma),
        angle=float(gb.rotation_angle),
        axis=axis,
        plane=tuple(int(v) for v in gb.gb_plane),
        kind=kinds.get(plane, ""),
        atoms=len(atoms),
        vacuum=float(vacuum),
        merged=merged,
    )
    report.warnings.extend(notes)
    if sigma is not None and report.sigma != int(sigma) and report.kind != "Twist":
        # pymatgen's twist cells of a conventional cell are a whole multiple of the
        # smallest one; that is cell size, not a different boundary
        report.warnings.append(
            f"The cell built repeats as Σ{report.sigma}, larger than a Σ{sigma} boundary "
            "needs: with this plane the boundary is not the simple one. Check the plane "
            "against the paper you follow; the symmetric tilt planes in the list give the "
            "smallest cell."
        )
    if merged:
        report.warnings.append(
            "Atoms that the two grains put on top of each other were merged. "
            "That is what a real boundary does, but check the result near the plane."
        )
    _label_grains(atoms, gb)
    if vacuum:
        _insert_vacuum(atoms, float(vacuum))
    return atoms, report


def _explain(error: Exception, axis, angle: float, plane) -> str:
    """Turn pymatgen's failure into something a user can act on."""
    text = str(error)
    if "Sigma" in text and ">" in text:
        return (
            f"{angle:.6f}° about [{''.join(str(v) for v in axis)}] is not a coincidence "
            "angle. Pick a Σ from the list rather than typing an angle: a rounded "
            "angle describes no coincidence lattice at all."
        )
    if "plane" in text.lower():
        return f"({' '.join(str(v) for v in plane)}) is not a usable boundary plane: {text}"
    return f"could not build that boundary: {text}"


def _label_grains(atoms, gb) -> None:
    """Mark each atom with the grain it belongs to, as a per-atom property.

    pymatgen tags its sites, then merges atoms that end up too close across the
    boundary and loses the tags — its own ``top_grain`` raises ``TypeError``
    afterwards — so the labels are taken where they survive and worked out from the
    position along the boundary normal where they do not.
    """
    labels = []
    for site in gb.sites:
        tag = site.properties.get("grain_label") if hasattr(site, "properties") else None
        labels.append(1 if (isinstance(tag, str) and "top" in tag) else (0 if tag else None))
    if any(label is None for label in labels):
        # the boundary is at the middle of c in pymatgen's construction
        fractional = atoms.get_scaled_positions(wrap=True)[:, 2]
        labels = [1 if f >= 0.5 else 0 for f in fractional]
    atoms.set_array("grain", np.asarray(labels, dtype=np.int32))


def _insert_vacuum(atoms, vacuum: float) -> None:
    """Open a gap of ``vacuum`` at both boundaries, in place.

    The cell is periodic and holds two boundaries, so the two grains are separated at
    each of them: that is the separated reference state a boundary energy is measured
    against. The gap is opened along the cell's own c axis, whichever way it points,
    which is the part pymatgen gets wrong.
    """
    cell = np.asarray(atoms.cell, float)
    c = cell[2]
    length = float(np.linalg.norm(c))
    if length <= 0:
        raise BoundaryError("the boundary cell has no c axis to open")
    direction = c / length
    top = atoms.get_scaled_positions(wrap=True)[:, 2] >= 0.5
    positions = atoms.get_positions()
    positions[top] += direction * vacuum
    cell[2] = direction * (length + 2.0 * vacuum)
    atoms.set_cell(cell)
    atoms.set_positions(positions)


def build_from_params(**params):
    """Entry point for the pipeline's builder registry (``BuildSource``)."""
    from lumacryst.core.data import Structure

    source = params.pop("structure", None)
    if source is None:
        raise BoundaryError("a grain boundary is built from an open crystal")
    structure = source if hasattr(source, "to_pymatgen") else Structure.from_ase(source)
    atoms, _report = grain_boundary(structure, **params)
    return atoms
