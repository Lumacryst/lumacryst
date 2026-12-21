"""Bulk crystals (B01), standard surfaces (D02) and cleaving slabs (D01)."""

from __future__ import annotations

import contextlib
import inspect
from dataclasses import dataclass

import numpy as np


class BuildError(ValueError):
    """The requested structure cannot be built."""


# ------------------------------------------------------------------------- bulk (B01)
CRYSTAL_STRUCTURES = (
    "fcc", "bcc", "hcp", "sc", "diamond", "zincblende", "rocksalt", "cesiumchloride",
    "fluorite", "wurtzite", "perovskite",
)  # fmt: skip
CRYSTAL_LABELS = {
    "fcc": "fcc (face-centred cubic)",
    "bcc": "bcc (body-centred cubic)",
    "hcp": "hcp (hexagonal close-packed)",
    "sc": "Simple cubic",
    "diamond": "Diamond",
    "zincblende": "Zinc blende (AB)",
    "rocksalt": "Rock salt (AB)",
    "cesiumchloride": "Caesium chloride (AB)",
    "fluorite": "Fluorite (AB2)",
    "wurtzite": "Wurtzite (AB)",
    "perovskite": "Cubic perovskite (ABO3)",
}


def reference_lattice(symbol: str) -> tuple[str | None, float | None, float | None]:
    """(structure, a, c) from ASE's reference data for an element, or Nones."""
    from ase.data import atomic_numbers, reference_states

    z = atomic_numbers.get(symbol)
    ref = reference_states[z] if z is not None else None
    if not ref or "a" not in ref:
        return None, None, None
    a = float(ref["a"])
    c = float(ref["c/a"]) * a if "c/a" in ref else None
    return ref.get("symmetry"), a, c


def build_bulk(
    name: str,
    crystalstructure: str | None = None,
    a: float | None = None,
    c: float | None = None,
    cubic: bool = False,
):
    """Bulk crystal. ``name`` is an element (``Pt``) or formula (``NaCl``, ``SrTiO3``)."""
    from ase.build import bulk

    name = name.strip()
    if not name:
        raise BuildError("enter an element or formula")
    if crystalstructure == "perovskite":
        return _perovskite(name, a or 3.9)
    if crystalstructure and crystalstructure not in CRYSTAL_STRUCTURES:
        raise BuildError(f"unknown crystal structure {crystalstructure!r}")
    try:
        atoms = bulk(name, crystalstructure, a=a, c=c, cubic=cubic and crystalstructure != "hcp")
    except Exception as e:
        raise BuildError(
            f"cannot build {name} as {crystalstructure or 'its reference state'}: {e}"
        ) from e
    atoms.pbc = True
    _antiferromagnet(atoms)
    return atoms


#: Elemental antiferromagnets with a commensurate model in their conventional cell:
#: element → (crystal structure, moment in μB). ASE gives starting moments to the
#: ferromagnets Fe, Co and Ni only. Chromium's real order is an incommensurate spin
#: density wave of about 0.6 μB at most; the commensurate B2 order (corner up, body
#: centre down) is the usual model for it in DFT, and its starting moment here.
ANTIFERROMAGNETS = {"Cr": ("bcc", 0.6)}


def _antiferromagnet(atoms) -> None:
    """Give an elemental antiferromagnet up and down starting moments when its cell
    can hold the order: the conventional bcc cell of Cr (two atoms), not the
    primitive one (one atom), where a note says so instead."""
    symbols = set(atoms.get_chemical_symbols())
    if len(symbols) != 1:
        return
    element = symbols.pop()
    if element not in ANTIFERROMAGNETS or atoms.get_initial_magnetic_moments().any():
        return
    structure, moment = ANTIFERROMAGNETS[element]
    cell = np.asarray(atoms.cell, float)
    if len(atoms) != 2 or not np.allclose(cell, np.diag(np.diag(cell))):
        atoms.info["magnetism_note"] = (
            f"{element} is antiferromagnetic: build the conventional cubic cell (two "
            "atoms) to give it up and down starting moments"
        )
        return
    fractional = atoms.get_scaled_positions(wrap=True)
    at_edge = np.isclose(fractional, 0.0, atol=1e-6) | np.isclose(fractional, 1.0, atol=1e-6)
    corner = np.all(at_edge, axis=1)
    atoms.set_initial_magnetic_moments(np.where(corner, moment, -moment))
    atoms.info["magnetism_note"] = (
        f"{element}: antiferromagnetic starting moments ±{moment} μB (the commensurate "
        f"order of its {structure} cell)"
    )


def _perovskite(name: str, a: float):
    from ase import Atoms
    from ase.formula import Formula

    try:
        counts = Formula(name).count()
    except Exception as e:
        raise BuildError(f"cannot read formula {name!r}") from e
    elems = list(counts)
    if counts.get("O") != 3 or len(elems) != 3 or any(counts[e] != 1 for e in elems if e != "O"):
        raise BuildError("a cubic perovskite needs a formula like SrTiO3 (A, B, O3)")
    a_site, b_site = [e for e in elems if e != "O"]
    return Atoms(
        f"{a_site}{b_site}O3",
        scaled_positions=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)],
        cell=[a, a, a],
        pbc=True,
    )


# ------------------------------------------------------------------------- standard surfaces (D02)
STANDARD_SURFACES = (
    "fcc111", "fcc100", "fcc110", "fcc211", "bcc110", "bcc100", "bcc111",
    "hcp0001", "hcp10m10", "diamond111", "diamond100",
)  # fmt: skip
SURFACE_LABELS = {
    "fcc111": "fcc(111)", "fcc100": "fcc(100)", "fcc110": "fcc(110)", "fcc211": "fcc(211) step",
    "bcc110": "bcc(110)", "bcc100": "bcc(100)", "bcc111": "bcc(111)",
    "hcp0001": "hcp(0001)", "hcp10m10": "hcp(10-10)",
    "diamond111": "diamond(111)", "diamond100": "diamond(100)",
}  # fmt: skip


def build_standard_surface(
    surface: str,
    symbol: str,
    size: tuple[int, int, int] = (3, 3, 4),
    vacuum: float = 15.0,
    a: float | None = None,
    c: float | None = None,
    orthogonal: bool = False,
    position: str = "centre",
):
    """A standard metal surface. ``vacuum`` is the total gap between periodic images (Å).
    ``position``: where the slab sits in the cell, see :func:`place_slab`."""
    import ase.build

    if surface not in STANDARD_SURFACES:
        raise BuildError(f"unknown surface {surface!r}")
    if surface == "fcc211" and size[0] % 3:
        raise BuildError("fcc(211) needs a multiple of 3 along a (the step period)")
    if len(size) != 3 or min(size) < 1:
        raise BuildError("size must be three positive integers")
    if vacuum < 0:
        raise BuildError("vacuum cannot be negative")
    fn = getattr(ase.build, surface)
    params = inspect.signature(fn).parameters
    kwargs = {"a": a, "vacuum": vacuum / 2}
    if "c" in params:
        kwargs["c"] = c
    # Builders whose default is orthogonal=True can only make orthogonal cells.
    if "orthogonal" in params and params["orthogonal"].default is False:
        kwargs["orthogonal"] = orthogonal
    if "periodic" in params:
        kwargs["periodic"] = False
    try:
        atoms = fn(symbol.strip(), tuple(int(x) for x in size), **kwargs)
    except Exception as e:
        raise BuildError(f"cannot build {SURFACE_LABELS[surface]} for {symbol}: {e}") from e
    atoms.pbc = True  # periodic in z too, as plane-wave codes expect
    return _positioned(atoms, position)


# ------------------------------------------------------------------------- cleave (D01, D03)
@dataclass(frozen=True)
class Termination:
    index: int
    formula: str
    n_atoms: int
    polar: bool
    symmetric: bool

    @property
    def label(self) -> str:
        parts = [f"#{self.index}", self.formula, f"{self.n_atoms} atoms"]
        parts.append("polar" if self.polar else "non-polar")
        parts.append("symmetric" if self.symmetric else "asymmetric")
        return " · ".join(parts)


#: Up to this many atoms pymatgen's own guess is used; it is quick there and knows
#: mixed valence. Past it the guess is combinatorial in the atom counts.
GUESS_CHARGES_UP_TO = 40


def _add_charges(structure) -> None:
    """Put formal charges on a pymatgen structure, quickly whatever its size.

    ``add_oxidation_state_by_guess`` tries every way of sharing charges over the
    atoms as counted: instant for a unit cell, 30 s for a 143-atom supercell with a
    vacancy, and minutes soon after. A larger cell takes the charges of the compound
    it is nearest to instead (see ``analysis.polarity.parent_charges``).
    """
    if len(structure) <= GUESS_CHARGES_UP_TO:
        structure.add_oxidation_state_by_guess()
        return
    from collections import Counter

    from lumacryst.analysis.polarity import parent_charges

    counts = Counter(site.specie.symbol for site in structure)
    parent = parent_charges(dict(counts)) if len(counts) > 1 else None
    if parent is not None:
        structure.add_oxidation_state_by_element(parent[0])


def _slab_generator(atoms, miller, thickness, vacuum, conventional):
    from pymatgen.core.surface import SlabGenerator
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    miller = tuple(int(x) for x in miller)
    if len(miller) != 3 or not any(miller):
        raise BuildError("Miller indices must be three integers, not all zero")
    if thickness <= 0 or vacuum < 0:
        raise BuildError("thickness must be positive and vacuum non-negative")
    structure = AseAtomsAdaptor.get_structure(atoms)
    if conventional:
        structure = SpacegroupAnalyzer(structure).get_conventional_standard_structure()
    # Polarity is judged from ionic charges, so guess oxidation states (metals stay 0).
    with contextlib.suppress(Exception):
        _add_charges(structure)
    return SlabGenerator(
        structure,
        miller,
        min_slab_size=float(thickness),
        min_vacuum_size=float(vacuum),
        center_slab=True,
        lll_reduce=True,
        max_normal_search=max(abs(x) for x in miller),
    )


def slab_terminations(atoms, miller, thickness=10.0, vacuum=15.0, conventional=True):
    """Distinct surface terminations for (hkl): list of (Termination, pymatgen Slab)."""
    try:
        slabs = _slab_generator(atoms, miller, thickness, vacuum, conventional).get_slabs()
    except BuildError:
        raise
    except Exception as e:
        raise BuildError(f"cannot cleave ({' '.join(map(str, miller))}): {e}") from e
    if not slabs:
        raise BuildError("no slab found for these Miller indices")
    out = []
    for k, slab in enumerate(slabs):
        try:
            polar = bool(slab.is_polar())
        except Exception:
            polar = False
        out.append(
            (Termination(k, slab.composition.reduced_formula, len(slab), polar,
                         bool(slab.is_symmetric())), slab)
        )  # fmt: skip
    return out


def cleave(
    atoms,
    miller,
    thickness: float = 10.0,
    vacuum: float = 15.0,
    termination: int = 0,
    repeat: tuple[int, int] = (1, 1),
    conventional: bool = True,
    position: str = "centre",
    exact_vacuum: bool = False,
):
    """Cut a slab (surface normal along c) from bulk ``atoms``. ``position``: where
    the slab sits in the cell, see :func:`place_slab`. ``exact_vacuum``: make the
    gap the ``vacuum`` asked for, see :func:`set_slab_vacuum`."""
    from pymatgen.io.ase import AseAtomsAdaptor

    terms = slab_terminations(atoms, miller, thickness, vacuum, conventional)
    if not 0 <= termination < len(terms):
        raise BuildError(f"termination must be between 0 and {len(terms) - 1}")
    slab = terms[termination][1].copy()
    slab.remove_oxidation_states()
    out = AseAtomsAdaptor.get_atoms(slab)
    out.pbc = True
    out = reduce_in_plane(out)
    nx, ny = (int(x) for x in repeat)
    if nx < 1 or ny < 1:
        raise BuildError("in-plane repeats must be positive")
    out = out.repeat((nx, ny, 1))
    out.calc = None
    for key in list(out.arrays):  # drop pymatgen bookkeeping arrays
        if key not in ("numbers", "positions", "tags", "momenta", "initial_magmoms"):
            del out.arrays[key]
    if exact_vacuum and vacuum > 0:
        out = set_slab_vacuum(out, vacuum)
    return _positioned(out, position)


def set_slab_vacuum(atoms, vacuum: float):
    """Make the empty space above the slab exactly ``vacuum`` Å, measured along the
    surface normal from the top atom to the bottom atom of the next image, and
    centre the slab in it.

    The slab generator only promises *at least* the vacuum asked for: it adds whole
    stacking periods of the crystal, so 15 Å on Pt(111) comes back as 22.6 Å. The
    c vector is rescaled, keeping its direction, so the in-plane cell and the atoms
    of the slab are untouched.
    """
    out = atoms.copy()
    cell = out.cell.array.copy()
    normal = np.cross(cell[0], cell[1])
    normal = normal / np.linalg.norm(normal)
    span = float(cell[2] @ normal)
    if len(out) == 0 or abs(span) < 1e-9:
        return out
    heights = out.positions @ normal
    cell[2] *= (float(np.ptp(heights)) + float(vacuum)) / span
    out.set_cell(cell, scale_atoms=False)
    return place_slab(out, "centre")


def _positioned(atoms, position: str):
    """The builders centre a slab already, so "centre" leaves the atoms exactly as
    they were built (older projects rebuild to the same numbers)."""
    if position not in SLAB_POSITIONS:
        raise BuildError(f"slab position must be one of {', '.join(SLAB_POSITIONS)}")
    return atoms if position == "centre" else place_slab(atoms, position)


#: Where a slab sits along c: in the middle with half the vacuum on each side, or
#: with its bottom layer at the bottom of the cell and all the vacuum above it.
SLAB_POSITIONS = ("centre", "bottom")


def place_slab(atoms, position: str = "centre"):
    """Move a slab along c to ``position`` ("centre" or "bottom"); the cell, and so
    the vacuum, is unchanged. Heights are measured along the surface normal, and
    the shift is along c, so a tilted c axis is handled.

    "bottom" puts the lowest atom at height exactly 0, the layout many DFT set-ups
    expect (fixed layers at the bottom, dipole correction in the vacuum above).
    """
    if position not in SLAB_POSITIONS:
        raise BuildError(f"slab position must be one of {', '.join(SLAB_POSITIONS)}")
    out = atoms.copy()
    if len(out) == 0:
        return out
    cell = out.cell.array
    normal = np.cross(cell[0], cell[1])
    normal = normal / np.linalg.norm(normal)
    span = float(cell[2] @ normal)  # height of the cell along the normal
    if abs(span) < 1e-9:
        raise BuildError("the cell has no height along the surface normal")
    heights = out.positions @ normal
    low, high = float(heights.min()), float(heights.max())
    target = 0.0 if position == "bottom" else (span - (high - low)) / 2
    out.positions += (target - low) / span * cell[2]
    if position == "bottom" and abs(cell[0, 2]) < 1e-9 and abs(cell[1, 2]) < 1e-9:
        # The usual slab cell, a and b in the xy plane: make the bottom layer exactly
        # zero, so that no atom is wrapped to the top of the cell by a rounding error.
        z = out.positions[:, 2]
        z[np.abs(z) < 1e-9] = 0.0
        out.positions[:, 2] = z
    return out


def reduce_in_plane(atoms):
    """Gauss-reduce the surface lattice (a, b): shortest vectors, angle between 60° and
    120°, normal still along +c. Atoms are unchanged apart from wrapping into the cell."""
    cell = atoms.cell.array.copy()
    a, b, c = cell
    for _ in range(100):
        if np.dot(a, a) > np.dot(b, b):
            a, b = b, a
        mu = round(float(np.dot(a, b) / np.dot(a, a)))
        if mu == 0:
            break
        b = b - mu * a
    if np.dot(a, b) > 0.5 * np.dot(a, a) + 1e-9:  # keep the angle at most 120°
        b = b - a
    if np.dot(np.cross(a, b), c) < 0:  # right-handed, normal towards +c
        b = -b
        if np.dot(a, b) > 0.5 * np.dot(a, a) + 1e-9:
            b = b - a
    out = atoms.copy()
    out.set_cell([a, b, c], scale_atoms=False)
    out.wrap()
    return out


# ------------------------------------------------------------------------- layers (B13)
def layer_index(atoms, tol: float = 0.5) -> np.ndarray:
    """Layer number of every atom along the surface normal, 0 = bottom layer.
    Atoms within ``tol`` Å of each other in height share a layer."""
    cell = atoms.cell.array
    n = np.cross(cell[0], cell[1])
    norm = np.linalg.norm(n)
    n = n / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])
    if n @ cell[2] < 0:
        n = -n
    h = atoms.positions @ n
    order = np.argsort(h)
    layers = np.zeros(len(h), int)
    current, last = 0, None
    for i in order:
        if last is not None and h[i] - last > tol:
            current += 1
        layers[i] = current
        last = h[i]
    return layers
