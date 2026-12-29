"""Crystals from a space group, lattice parameters and Wyckoff positions (B02).

Wraps ``ase.spacegroup.crystal``: one representative position per orbit is
expanded with the group's operations into the conventional cell. This module
adds what a form-based editor needs: the lattice-parameter constraints of each
crystal system, the meaning of the two settings some groups have, fractions such
as ``1/3`` in coordinates, the multiplicity of each entered site, checks for
atoms that end up too close, and a few worked examples.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from lumacryst.builders.crystals import BuildError

# Groups with two settings in ASE's database (and in the International Tables).
RHOMBOHEDRAL = (146, 148, 155, 160, 161, 166, 167)
ORIGIN_CHOICES = (48, 50, 59, 68, 70, 85, 86, 88, 125, 126, 129, 130, 133, 134, 137, 138,
                  141, 142, 201, 203, 222, 224, 227, 228)  # fmt: skip
MIN_DISTANCE = 0.5  # Å; closer atoms are almost certainly a typing mistake


def crystal_system(number: int, setting: int = 1) -> str:
    """Lattice system that decides which cell parameters are free."""
    if not 1 <= number <= 230:
        raise BuildError("the space group number must be between 1 and 230")
    if number <= 2:
        return "triclinic"
    if number <= 15:
        return "monoclinic"
    if number <= 74:
        return "orthorhombic"
    if number <= 142:
        return "tetragonal"
    if number <= 167:
        return "rhombohedral" if number in RHOMBOHEDRAL and setting == 2 else "trigonal"
    if number <= 194:
        return "hexagonal"
    return "cubic"


# Which of (a, b, c, alpha, beta, gamma) can be typed for each system; the rest follow.
FREE = {
    "triclinic": (True, True, True, True, True, True),
    "monoclinic": (True, True, True, False, True, False),  # unique axis b
    "orthorhombic": (True, True, True, False, False, False),
    "tetragonal": (True, False, True, False, False, False),
    "trigonal": (True, False, True, False, False, False),  # hexagonal axes
    "hexagonal": (True, False, True, False, False, False),
    "rhombohedral": (True, False, False, True, False, False),
    "cubic": (True, False, False, False, False, False),
}


def settings(number: int) -> dict[int, str]:
    """The settings a group can be built in, with names for the user."""
    if number in RHOMBOHEDRAL:
        return {1: "Hexagonal axes", 2: "Rhombohedral axes"}
    if number in ORIGIN_CHOICES:
        return {1: "Origin choice 1", 2: "Origin choice 2"}
    return {1: "Standard"}


def constrain(system: str, cellpar) -> tuple[float, ...]:
    """Lattice parameters made consistent with the crystal system."""
    a, b, c, al, be, ga = (float(x) for x in cellpar)
    match system:
        case "monoclinic":
            al = ga = 90.0
        case "orthorhombic":
            al = be = ga = 90.0
        case "tetragonal":
            b, al, be, ga = a, 90.0, 90.0, 90.0
        case "trigonal" | "hexagonal":
            b, al, be, ga = a, 90.0, 90.0, 120.0
        case "rhombohedral":
            b = c = a
            be = ga = al
        case "cubic":
            b = c = a
            al = be = ga = 90.0
    return a, b, c, al, be, ga


def parse_coordinate(text: str | float) -> float:
    """``0.25``, ``1/3``, ``-2/3`` or ``1 / 4`` as a float."""
    if isinstance(text, int | float):
        return float(text)
    t = str(text).strip().replace(" ", "")
    if not t:
        raise BuildError("a coordinate is empty")
    try:
        return float(Fraction(t)) if "/" in t else float(t)
    except (ValueError, ZeroDivisionError):
        raise BuildError(f"{text!r} is not a number or a fraction such as 1/3") from None


def _spacegroup(number: int, setting: int):
    from ase.spacegroup import Spacegroup

    crystal_system(number)
    if setting not in settings(number):
        raise BuildError(f"space group {number} has no setting {setting}")
    return Spacegroup(int(number), int(setting))


def symbol(number: int, setting: int = 1) -> str:
    return _spacegroup(number, setting).symbol


def multiplicity(number: int, frac, setting: int = 1) -> int:
    """Number of equivalent positions in the conventional cell (the Wyckoff multiplicity)."""
    sites, _ = _spacegroup(number, setting).equivalent_sites([tuple(frac)], symprec=1e-3)
    return len(sites)


@dataclass(frozen=True)
class Site:
    element: str
    frac: tuple[float, float, float]


def _sites(sites) -> list[Site]:
    from ase.data import atomic_numbers

    out = []
    for row in sites:
        if len(row) != 4:
            raise BuildError("each site needs an element and three coordinates")
        el = str(row[0]).strip()
        if el not in atomic_numbers or el == "X":
            raise BuildError(f"{el!r} is not an element")
        frac = tuple(parse_coordinate(x) for x in row[1:])
        out.append(Site(el, frac))  # type: ignore[arg-type]
    if not out:
        raise BuildError("add at least one site")
    return out


def build_from_spacegroup(spacegroup: int, sites, a: float, b: float = 0.0, c: float = 0.0,
                          alpha: float = 90.0, beta: float = 90.0, gamma: float = 90.0,
                          setting: int = 1):  # fmt: skip
    """The conventional cell with every site expanded by the group's operations.

    ``sites`` is a sequence of ``(element, x, y, z)``; coordinates may be fractions
    given as text. Parameters that the crystal system fixes are ignored.
    """
    from ase.spacegroup import crystal
    from ase.spacegroup.spacegroup import SpacegroupValueError

    system = crystal_system(int(spacegroup), int(setting))
    sg = _spacegroup(int(spacegroup), int(setting))
    cellpar = constrain(system, (a, b or a, c or a, alpha, beta, gamma))
    if min(cellpar[:3]) <= 0:
        raise BuildError("lattice parameters must be positive")
    if not all(0 < x < 180 for x in cellpar[3:]):
        raise BuildError("angles must be between 0° and 180°")
    ca, cb, cg = np.cos(np.radians(cellpar[3:]))
    if 1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg <= 1e-8:
        raise BuildError("these three angles do not make a cell (no such parallelepiped)")
    parsed = _sites(sites)
    try:
        atoms = crystal(
            [s.element for s in parsed],
            basis=[s.frac for s in parsed],
            spacegroup=sg,
            cellpar=list(cellpar),
            onduplicates="error",
        )
    except SpacegroupValueError as e:
        msg = str(e)
        if "equivalent" in msg:
            i, j = (int(x) for x in msg.split("scaled_positions")[1].split()[0::2][:2])
            raise BuildError(f"sites {i + 1} and {j + 1} are equivalent under {sg.symbol}; "
                             "enter each orbit once") from None  # fmt: skip
        raise BuildError(msg) from None
    except (ValueError, AssertionError) as e:
        raise BuildError(f"cannot build this cell: {e or type(e).__name__}") from None
    _check_distances(atoms, parsed)
    atoms.info["spacegroup_number"] = int(spacegroup)
    return atoms


def _check_distances(atoms, parsed: list[Site]) -> None:
    from lumacryst.core.neighbors import neighbor_list

    if len(atoms) < 2 and min(atoms.cell.lengths()) >= MIN_DISTANCE:
        return
    i, j, d = neighbor_list("ijd", atoms, MIN_DISTANCE, self_interaction=False)
    if len(d):
        tags = atoms.get_array("spacegroup_kinds")
        k = int(np.argmin(d))
        si, sj = int(tags[i[k]]) + 1, int(tags[j[k]]) + 1
        what = (f"site {si} comes {d[k]:.2f} Å from an equivalent copy of itself"
                if si == sj else f"sites {si} and {sj} come {d[k]:.2f} Å apart")  # fmt: skip
        raise BuildError(f"{what}; check the coordinates (a special position typed with "
                         "too few digits?)")  # fmt: skip


@dataclass(frozen=True)
class Example:
    name: str
    spacegroup: int
    setting: int
    cellpar: tuple[float, float, float, float, float, float]
    sites: tuple[tuple[str, str, str, str], ...]


EXAMPLES = (
    Example("NaCl (rock salt)", 225, 1, (5.64, 5.64, 5.64, 90, 90, 90),
            (("Na", "0", "0", "0"), ("Cl", "1/2", "1/2", "1/2"))),
    Example("Si (diamond)", 227, 1, (5.431, 5.431, 5.431, 90, 90, 90), (("Si", "0", "0", "0"),)),
    Example("TiO2 (rutile)", 136, 1, (4.594, 4.594, 2.959, 90, 90, 90),
            (("Ti", "0", "0", "0"), ("O", "0.3049", "0.3049", "0"))),
    Example("ZnO (wurtzite)", 186, 1, (3.25, 3.25, 5.207, 90, 90, 120),
            (("Zn", "1/3", "2/3", "0"), ("O", "1/3", "2/3", "0.3819"))),
    Example("SrTiO3 (cubic perovskite)", 221, 1, (3.905, 3.905, 3.905, 90, 90, 90),
            (("Sr", "0", "0", "0"), ("Ti", "1/2", "1/2", "1/2"), ("O", "1/2", "1/2", "0"))),
    Example("MgAl2O4 (spinel)", 227, 2, (8.083, 8.083, 8.083, 90, 90, 90),
            (("Mg", "1/8", "1/8", "1/8"), ("Al", "1/2", "1/2", "1/2"),
             ("O", "0.2624", "0.2624", "0.2624"))),
    Example("Al2O3 (corundum)", 167, 1, (4.759, 4.759, 12.991, 90, 90, 120),
            (("Al", "0", "0", "0.35216"), ("O", "0.30624", "0", "1/4"))),
    Example("SiO2 (alpha-quartz)", 154, 1, (4.913, 4.913, 5.405, 90, 90, 120),
            (("Si", "0.4697", "0", "2/3"), ("O", "0.4135", "0.2669", "0.7857"))),
    Example("Mg (hcp)", 194, 1, (3.209, 3.209, 5.211, 90, 90, 120),
            (("Mg", "1/3", "2/3", "1/4"),)),
    # Okuma et al., Phys. Rev. Materials 5, L121401 (2021): neutron data at 19.4 K
    Example("CeSiI (van der Waals)", 164, 1, (4.1697, 4.1697, 11.6581, 90, 90, 120),
            (("Ce", "0", "0", "0.1751"), ("I", "1/3", "2/3", "0.3548"),
             ("Si", "1/3", "2/3", "0.9924"))),
)  # fmt: skip


def example(name: str) -> dict:
    """Builder parameters of a named example."""
    ex = next((e for e in EXAMPLES if e.name == name), None)
    if ex is None:
        raise KeyError(name)
    a, b, c, al, be, ga = ex.cellpar
    return dict(spacegroup=ex.spacegroup, setting=ex.setting, a=a, b=b, c=c,
                alpha=al, beta=be, gamma=ga, sites=[list(s) for s in ex.sites])  # fmt: skip
