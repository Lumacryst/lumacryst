"""Is this slab polar, and are its two faces the same? (D03)

Two questions decide whether a slab calculation means anything:

* **Polar** — a dipole across the slab makes the two vacuum levels differ, so the
  total energy depends on the slab's thickness and the work function is not defined
  on either side. The dipole is Σ qᵢ (rᵢ − r̄)·n̂ over formal charges, which is what
  pymatgen's :class:`~pymatgen.core.surface.Slab` reports, divided by the surface
  area so the number does not grow with the cell.
* **Symmetric** — the two faces are related by a symmetry operation (an inversion, a
  mirror on the surface plane, or a screw along the normal). A symmetric slab has one
  surface energy; an asymmetric one has two that cannot be separated from one
  calculation.

The charges are formal oxidation states, guessed from the composition (or from bond
valences when that fails), because a dipole needs charges and a DFT run has not
happened yet. A metal has no formal charges, so it is reported as not polar, which is
the right answer for the wrong reason — and the report says so.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.dimensionality import VACUUM_GAP, classify, vacuum_gaps
from lumacryst.core.data import Structure

log = logging.getLogger(__name__)

#: A dipole per unit area above this counts as polar (e/Å), as pymatgen has it.
POLAR_TOLERANCE = 1e-3
#: Symmetry precision for the two-faces-alike test (Å).
SYMPREC = 0.1
#: Above this many atoms the symmetry test is skipped: it is a spglib search, which
#: has no time limit of its own and can take tens of seconds on a large cell.
MAX_ATOMS_FOR_SYMMETRY = 3000
#: Atoms within this of the outermost one are counted as the surface layer (Å).
LAYER = 0.6


class PolarityError(Exception):
    """The structure is not a slab, so the question does not apply."""


@dataclass(frozen=True)
class SlabReport:
    """What the two faces of a slab look like."""

    axis: int
    vacuum: float
    polar: bool
    dipole: float
    dipole_per_area: float
    area: float
    symmetric: bool | None
    charges: str
    top: tuple[str, ...] = ()
    bottom: tuple[str, ...] = ()
    notes: list[str] = field(default_factory=list)
    advice: list[str] = field(default_factory=list)

    @property
    def axis_name(self) -> str:
        return "abc"[self.axis]

    def summary(self) -> str:
        polar = "polar" if self.polar else "not polar"
        if self.symmetric is None:
            faces = "faces not checked"
        else:
            faces = "faces alike" if self.symmetric else "faces differ"
        return (f"Slab along {self.axis_name}: {polar} "
                f"({self.dipole_per_area:+.3g} e/Å), {faces}")  # fmt: skip


def slab_axis(structure: Structure) -> int:
    """Which lattice vector crosses the vacuum, i.e. the surface normal direction.

    Raises :class:`PolarityError` for anything that is not a slab: the question only
    means something for a structure with two surfaces facing each other.
    """
    if not structure.has_cell:
        raise PolarityError("This structure has no cell, so it has no surfaces to compare.")
    kind, _dims = classify(structure)
    if kind == "bulk":
        raise PolarityError(
            "This is a bulk cell, with no vacuum in any direction, so it has no "
            "surfaces. Cleave a slab first (Surface → Cleave Slab)."
        )
    if kind not in ("slab",):
        raise PolarityError(
            f"The polarity check is for slabs; this looks like a {kind}. A "
            f"{kind} has no pair of faces to compare."
        )
    free = [k for k in range(3) if not structure.pbc[k]]
    if len(free) == 1:
        return free[0]
    gaps = vacuum_gaps(structure)
    axis = int(np.argmax(gaps))
    if gaps[axis] < VACUUM_GAP:
        raise PolarityError("No vacuum in any direction: this is not a slab.")
    return axis


#: Bond-valence assignment is tried up to this many atoms, with this many permutations.
#: Past either it is skipped: its search grows steeply when the cell is not balanced.
BV_MAX_ATOMS = 400
BV_PERMUTATIONS = 5000
#: A formula is "simple" when it has at most this many atoms in all (Fe2O3 has 5).
SIMPLE_FORMULA_ATOMS = 30
#: How far a slab's composition may be from the compound it is taken for. A thin slab
#: with one layer taken off is a long way from its formula (Na12 Cl10 for NaCl).
FORMULA_TOLERANCE = 0.35


def simple_formulas(counts: dict[str, int], denominator: int = 6) -> list[tuple[dict, float]]:
    """Formulas in small whole numbers near these atom counts, nearest first.

    Each is given with how far it is from the counts (the largest relative change of
    an element's share). Si108 C107 gives SiC first; Fe70 O108 gives Fe2O3; Na12 Cl10
    gives Na6Cl5, Na5Cl4 ... and NaCl. A slab cut from a compound is that compound
    give or take a termination, which is why its formula is looked for this way.
    """
    from fractions import Fraction
    from math import lcm

    largest = max(counts.values())
    share = {k: v / largest for k, v in counts.items()}
    found: dict[tuple, tuple[dict, float]] = {}
    for d in range(1, denominator + 1):
        parts = {k: Fraction(round(r * d), d) for k, r in share.items()}
        if any(f <= 0 for f in parts.values()):
            continue
        scale = lcm(*(f.denominator for f in parts.values()))
        formula = {k: int(f * scale) for k, f in parts.items()}
        off = max(abs(float(parts[k]) - share[k]) / share[k] for k in share)
        key = tuple(sorted(formula.items()))
        if key not in found or off < found[key][1]:
            found[key] = (formula, off)
    return sorted(found.values(), key=lambda item: (item[1], sum(item[0].values())))


def parent_charges(counts: dict[str, int]) -> tuple[dict[str, float], str] | None:
    """Charges of the compound these atom counts are nearest to, and its formula.

    The nearest simple formula that balances with one ordinary whole charge per
    element (no mixed valence: that would be a guess about which atoms carry what).
    """
    from pymatgen.core import Composition

    for formula, off in simple_formulas(counts):
        if off > FORMULA_TOLERANCE or sum(formula.values()) > SIMPLE_FORMULA_ATOMS:
            continue
        try:
            guesses = Composition(formula).oxi_state_guesses()
        except Exception:
            continue
        for table in guesses:
            values = [float(table.get(k, 0.0)) for k in formula]
            if any(values) and all(abs(v - round(v)) < 1e-9 for v in values):
                name = Composition(formula).reduced_formula
                return {k: float(round(table[k])) for k in formula}, name
    return None


def oxidation_states(structure: Structure) -> tuple[np.ndarray, str]:
    """Formal charges for the dipole, and where they came from.

    A slab that is polar is usually not charge balanced (that is the point of it),
    and that is exactly the case the general guessers are slow on: pymatgen's
    ``Composition.oxi_state_guesses`` tries every way of sharing charges over the
    atoms as counted, which for Si108 C107 took 25 minutes. So nothing here works on
    the atom counts as they are:

    1. bond valences from the geometry, with a bounded search (it settles a
       balanced cell at once and gives up quickly on one that is not);
    2. the charges of the compound the slab was cut from, guessed for the nearest
       simple formula that balances (:func:`parent_charges`): a handful of atoms;
    3. each element's ordinary charge (Na+, O2-).

    A structure with no anion in it is a metal or an alloy, where formal charges
    mean nothing, and keeps zeros.
    """
    from collections import Counter

    symbols = [str(s) for s in structure.to_ase().get_chemical_symbols()]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(symbols) <= BV_MAX_ATOMS and len(set(symbols)) > 1:
            from pymatgen.analysis.bond_valence import BVAnalyzer

            try:
                analyzer = BVAnalyzer(max_permutations=BV_PERMUTATIONS)
                decorated = analyzer.get_oxi_state_decorated_structure(structure.to_pymatgen())
                states = np.array([float(site.specie.oxi_state) for site in decorated])
                if np.any(states != 0):
                    return states, "bond valences"
            except Exception:  # not an ordered ionic compound, or not balanced
                pass
        parent = parent_charges(dict(Counter(symbols))) if len(set(symbols)) > 1 else None
    if parent is not None:
        table, name = parent
        return np.array([table[s] for s in symbols]), f"the charges of {name}"
    usual = _usual_states(set(symbols))
    if usual:
        return np.array([usual[s] for s in symbols]), "usual charges"
    return np.zeros(len(structure)), "none"


#: Elements that take the negative charge in a compound, with the charge they take.
ANIONS = {"O": -2, "S": -2, "Se": -2, "Te": -2, "N": -3, "P": -3, "As": -3,
          "F": -1, "Cl": -1, "Br": -1, "I": -1}  # fmt: skip


def _usual_states(symbols: set[str]) -> dict[str, float] | None:
    """The ordinary charge of each element, or None when this is not a compound of
    cations and anions (a metal, an alloy, a molecule of one element)."""
    from pymatgen.core.periodic_table import Element

    anions = symbols & set(ANIONS)
    others = symbols - anions
    if not anions or not others:
        return None
    states: dict[str, float] = {s: float(ANIONS[s]) for s in anions}
    for symbol in others:
        try:
            positive = [s for s in Element(symbol).common_oxidation_states if s > 0]
        except Exception:
            positive = []
        if not positive:
            return None  # an element with no ordinary charge: do not invent one
        states[symbol] = float(positive[0])
    return states


def dipole(structure: Structure, axis: int, charges: np.ndarray) -> float:
    """Σ qᵢ (rᵢ − r̄)·n̂ along the surface normal, in e·Å."""
    positions = np.asarray(structure.positions, float)
    centroid = positions.mean(axis=0)
    normal = _normal(structure, axis)
    return float(np.dot(charges, (positions - centroid) @ normal))


def _normal(structure: Structure, axis: int) -> np.ndarray:
    """Unit vector normal to the surface: across the other two lattice vectors."""
    cell = np.asarray(structure.cell, float)
    other = [k for k in range(3) if k != axis]
    normal = np.cross(cell[other[0]], cell[other[1]])
    length = np.linalg.norm(normal)
    if length == 0:
        raise PolarityError("The cell is flat: its lattice vectors do not span a volume.")
    normal = normal / length
    return normal if np.dot(normal, cell[axis]) >= 0 else -normal


def surface_area(structure: Structure, axis: int) -> float:
    cell = np.asarray(structure.cell, float)
    other = [k for k in range(3) if k != axis]
    return float(np.linalg.norm(np.cross(cell[other[0]], cell[other[1]])))


def is_symmetric(structure: Structure, symprec: float = SYMPREC) -> bool | None:
    """Whether a symmetry operation maps one face onto the other. None if not checked.

    This is pymatgen's test on a :class:`~pymatgen.core.surface.Slab`, which is a
    spglib search underneath, so it is only run when asked and only up to
    :data:`MAX_ATOMS_FOR_SYMMETRY`.
    """
    if len(structure) > MAX_ATOMS_FOR_SYMMETRY:
        return None
    from pymatgen.core.surface import Slab

    pmg = structure.to_pymatgen()
    try:
        slab = Slab(pmg.lattice, pmg.species, pmg.frac_coords, miller_index=(0, 0, 1),
                    oriented_unit_cell=pmg, shift=0.0, scale_factor=np.eye(3, dtype=int),
                    reorient_lattice=False)  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return bool(slab.is_symmetric(symprec=symprec))
    except Exception as e:  # pragma: no cover - pymatgen refusing an odd cell
        log.info("symmetry of the two faces could not be decided (%s)", e)
        return None


def terminations(structure: Structure, axis: int, layer: float = LAYER) -> tuple[tuple, tuple]:
    """Which elements sit on the bottom face and on the top face."""
    normal = _normal(structure, axis)
    height = np.asarray(structure.positions, float) @ normal
    symbols = np.array(structure.to_ase().get_chemical_symbols())
    bottom = sorted({str(s) for s in symbols[height <= height.min() + layer]})
    top = sorted({str(s) for s in symbols[height >= height.max() - layer]})
    return tuple(bottom), tuple(top)


def check(structure: Structure, symprec: float = SYMPREC) -> SlabReport:
    """Report on a slab's polarity and the likeness of its two faces (D03)."""
    if len(structure) == 0:
        raise PolarityError("There are no atoms to look at.")
    axis = slab_axis(structure)
    gaps = vacuum_gaps(structure)
    charges, source = oxidation_states(structure)
    area = surface_area(structure, axis)
    moment = dipole(structure, axis, charges)
    per_area = moment / area if area else 0.0
    polar = bool(abs(per_area) > POLAR_TOLERANCE)
    symmetric = is_symmetric(structure, symprec)
    bottom, top = terminations(structure, axis)

    notes, advice = [], []
    if source == "none":
        notes.append(
            "No formal charges could be assigned (a metal, an alloy or an unusual "
            "composition), so the dipole is zero by construction rather than by "
            "cancellation. For a metal that is the right answer: it has no polarity "
            "to worry about."
        )
    elif source == "usual charges":
        symbols = {str(s) for s in structure.to_ase().get_chemical_symbols()}
        usual = _usual_states(symbols) or {}
        spelled = ", ".join(f"{s}{c:+.0f}" for s, c in sorted(usual.items()))
        notes.append(
            "The composition does not balance, which is usual for a polar slab, so "
            f"each element was given its ordinary charge ({spelled})."
        )
    else:
        notes.append(f"Formal charges from {source}.")
    if symmetric is None and len(structure) > MAX_ATOMS_FOR_SYMMETRY:
        notes.append(
            f"The two faces were not compared: that is a symmetry search, and this "
            f"slab has {len(structure)} atoms (the limit is {MAX_ATOMS_FOR_SYMMETRY})."
        )
    if set(bottom) != set(top):
        notes.append(
            f"The faces end in different elements: {'/'.join(bottom)} and {'/'.join(top)}."
        )

    if polar:
        advice.append(
            "A dipole across the slab shifts the two vacuum levels apart, so the "
            "energy depends on the thickness and the work function is not defined."
        )
        advice.append(
            "Either build a symmetric slab (the same termination on both faces), move "
            "atoms from one face to the other to cancel the charge, or switch on the "
            "dipole correction in the VASP inputs (Electronic → VASP Inputs → Dipole)."
        )
    if symmetric is False:
        advice.append(
            "With two different faces the surface energy of one of them cannot be "
            "taken from this calculation alone: use a symmetric slab, or a reference "
            "calculation for the other face."
        )
    return SlabReport(axis, float(gaps[axis]), polar, moment, per_area, area, symmetric,
                      source, top, bottom, notes, advice)  # fmt: skip
