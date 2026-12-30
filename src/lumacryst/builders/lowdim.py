"""Tubes, ribbons and wires (B08, B22, B20), and hydrogen on their edges (B25).

Three ways of taking a structure down a dimension:

* a **nanotube** — a sheet rolled up, named by the (n, m) that say which direction
  of the sheet goes round the circumference. ASE builds the carbon case; other
  elements are the same geometry with a different bond length.
* a **nanoribbon** — a strip of a sheet, zigzag or armchair, cut from graphene by
  ASE or from any 2D sheet of your own by cutting it here.
* a **nanowire** — a rod cut out of a bulk crystal along [uvw], with a round,
  hexagonal or square cross-section, periodic along its length.

What they share is the dangling bonds left at the surface, so
:func:`passivate` (B25) puts hydrogen on them: for every atom short of its usual
neighbours, an H is placed along the direction the missing neighbours would have
been, at a sensible bond length.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from ase import Atoms

#: Cross-sections a wire can be cut with.
SECTIONS = ("round", "hexagonal", "square")
#: Edges a ribbon can be cut along.
EDGES = ("zigzag", "armchair")
#: Bond length to use for a tube of each element, where it is not carbon (Å).
TUBE_BONDS = {"C": 1.42, "Si": 2.22, "Ge": 2.33, "B": 1.60, "N": 1.45}
#: X–H bond lengths used when capping (Å); anything else gets the default.
H_BONDS = {"C": 1.09, "Si": 1.48, "Ge": 1.53, "O": 0.97, "N": 1.01, "S": 1.34}
DEFAULT_H_BOND = 1.2
#: How much further than the sum of covalent radii two atoms may be and still count
#: as neighbours when looking for dangling bonds.
BOND_SLACK = 0.45


class BuildError(Exception):
    """Something about the request does not make a structure."""


@dataclass(frozen=True)
class WireReport:
    """What came out of cutting a wire."""

    atoms: int
    #: The periodic repeat along the wire (Å), not the span of the atoms in it.
    length: float
    diameter: float
    direction: tuple[int, int, int]

    def text(self) -> str:
        u, v, w = self.direction
        return (f"{self.atoms} atoms, {self.diameter:.2f} Å across and {self.length:.2f} Å "
                f"long along [{u}{v}{w}]")  # fmt: skip


def nanotube(n: int = 6, m: int = 6, length: int = 1, symbol: str = "C",
             bond: float | None = None, vacuum: float = 10.0) -> Atoms:  # fmt: skip
    """A single-walled (n, m) nanotube (B08).

    (n, 0) is zigzag, (n, n) is armchair, anything else is chiral.
    """
    from ase.build import nanotube as ase_nanotube

    if n < 1 or m < 0:
        raise BuildError("a tube needs n ≥ 1 and m ≥ 0")
    if length < 1:
        raise BuildError("a tube needs at least one unit along its length")
    made = ase_nanotube(
        n, m, length=length, symbol=symbol,
        bond=bond or TUBE_BONDS.get(symbol, 1.42), vacuum=vacuum or None,
    )  # fmt: skip
    made.pbc = (False, False, True)
    return made


#: Spacing between the walls of a multi-walled tube (Å): graphite's interlayer
#: distance for carbon; about 3.3 Å for boron nitride and the default for the rest.
WALL_SPACING = {"C": 3.4}
DEFAULT_WALL_SPACING = 3.3


@dataclass(frozen=True)
class WallsReport:
    """What a multi-walled tube was made of."""

    walls: tuple[tuple[int, int], ...]
    radii: tuple[float, ...]  # Å, of each wall as built
    length: float  # the periodic repeat along the axis, Å
    repeats: tuple[int, ...]  # unit cells of each wall along that repeat
    strains: tuple[float, ...]  # axial strain of each wall, to fit the common repeat

    def text(self) -> str:
        names = " @ ".join(f"({n},{m})" for n, m in self.walls)
        gaps = np.diff(self.radii)
        spacing = f", walls {gaps.min():.2f}–{gaps.max():.2f} Å apart" if len(gaps) else ""
        worst = max((abs(e) for e in self.strains), default=0.0)
        strain = f", axial strain up to {100 * worst:.2f} %" if worst > 1e-9 else ", no strain"
        return f"{names}: {self.length:.2f} Å repeat{spacing}{strain}"


def tube_radius(n: int, m: int, bond: float) -> float:
    """The radius (Å) of an (n, m) tube of a honeycomb sheet with this bond length."""
    return float(np.sqrt(3.0) * bond * np.sqrt(n * n + n * m + m * m) / (2 * np.pi))


def tube_period(n: int, m: int, bond: float) -> float:
    """The length (Å) of one unit cell of an (n, m) tube along its axis."""
    from math import gcd

    d_r = gcd(2 * m + n, 2 * n + m)
    return float(3.0 * bond * np.sqrt(n * n + n * m + m * m) / d_r)


def choose_walls(n: int, m: int, count: int, spacing: float, bond: float) -> list[tuple[int, int]]:
    """``count`` walls of the inner tube's family (armchair or zigzag), each as close
    to ``spacing`` outside the last as whole n allow. One family keeps one period."""
    if count < 1:
        raise BuildError("a tube has at least one wall")
    if m not in (0, n):
        raise BuildError("walls chosen for you keep the inner tube's family, so it must be "
                         "armchair (n = m) or zigzag (m = 0); for a chiral tube, type the "
                         "walls")  # fmt: skip
    if spacing <= 0:
        raise BuildError("the spacing between walls must be positive")
    walls = [(n, m)]
    for _ in range(count - 1):
        last = walls[-1][0]
        per_n = tube_radius(1, 1 if m else 0, bond)  # radius gained per step of n
        nxt = max(last + 1, round(last + spacing / per_n))
        walls.append((nxt, nxt if m else 0))
    return walls


def _common_repeat(periods: list[float], max_length: float = 60.0):
    """Whole numbers of unit cells of each wall that come closest to one length."""
    best = None
    for p0 in range(1, int(max_length / periods[0]) + 1):
        target = p0 * periods[0]
        counts = [max(1, round(target / p)) for p in periods]
        length = float(np.mean([c * p for c, p in zip(counts, periods, strict=True)]))
        strains = [length / (c * p) - 1 for c, p in zip(counts, periods, strict=True)]
        worst = max(abs(e) for e in strains)
        if best is None or worst < best[0] - 1e-9:
            best = (worst, counts, length, strains)
        if worst < 1e-6:
            break
    return best


def multiwall_nanotube(walls, length: int = 1, symbol: str = "C", bond: float | None = None,
                       vacuum: float = 10.0, max_strain: float = 0.03):  # fmt: skip
    """Concentric walls (n, m), inside out, about one axis (z): a multi-walled tube.

    Walls of one family share a period and stack without strain. Walls with different
    periods are each stretched or squeezed along the axis to the common repeat that
    needs the least strain (at most ``max_strain``), and the report says how much.
    ``length`` repeats the whole along the axis. Returns (atoms, report)."""
    walls = [(int(n), int(m)) for n, m in walls]
    if not walls:
        raise BuildError("give at least one wall")
    if any(n < 1 or m < 0 for n, m in walls):
        raise BuildError("every wall needs n ≥ 1 and m ≥ 0")
    if length < 1:
        raise BuildError("a tube needs at least one unit along its length")
    bond = bond or TUBE_BONDS.get(symbol, 1.42)
    radii = [tube_radius(n, m, bond) for n, m in walls]
    if any(b <= a + 1.0 for a, b in pairwise(radii)):
        raise BuildError("each wall must be wider than the one inside it (list them inside out)")
    periods = [tube_period(n, m, bond) for n, m in walls]
    worst, counts, repeat, strains = _common_repeat(periods)
    if worst > max_strain:
        raise BuildError(f"these walls do not share a repeat along the axis within "
                         f"{100 * max_strain:.0f} % strain (the best is {100 * worst:.1f} %); "
                         "choose walls of one family")  # fmt: skip
    parts = []
    for (n, m), cells in zip(walls, counts, strict=True):
        tube = nanotube(n, m, length=cells, symbol=symbol, bond=bond, vacuum=0.0)
        positions = tube.positions.copy()
        positions[:, :2] -= positions[:, :2].mean(axis=0)
        positions[:, 2] *= repeat / tube.cell[2, 2]
        parts.append(positions)
    positions = np.vstack(parts)
    outer = radii[-1]
    side = 2 * outer + 2 * float(vacuum or 0.0) + 2 * bond
    positions[:, :2] += side / 2
    made = Atoms(symbols=[symbol] * len(positions), positions=positions,
                 cell=[side, side, repeat], pbc=(False, False, True))  # fmt: skip
    if length > 1:
        made = made.repeat((1, 1, int(length)))
    report = WallsReport(tuple(walls), tuple(radii), repeat * int(length),
                         tuple(counts), tuple(strains))  # fmt: skip
    return made, report


# --------------------------------------------------------------------- mixed walls (R52)
#: h-BN's in-plane lattice constant (Å), from bulk hexagonal boron nitride.
BN_A = 2.504
#: MoS2 as ASE's ``mx2`` builds it: a = 3.18 Å, 3.19 Å from sulfur to sulfur.
MOS2_A, MOS2_THICKNESS = 3.18, 3.19
#: The sheets a wall can be made of besides the honeycomb elements of TUBE_BONDS.
SHEET_NAMES = ("BN", "MoS2")


@dataclass(frozen=True)
class Sheet:
    """A flat hexagonal sheet to roll into a wall.

    ``a`` is the lattice constant; the basis is given in the 60° cell (a1, a2 at 60°),
    the one (n, m) is written in, as fractions (u, v) and heights ``z`` (Å) above the
    sheet's middle plane: zero for graphene, ± half the thickness for the sulfur layers
    of MoS2.
    """

    name: str
    a: float
    symbols: tuple[str, ...]
    uv: tuple[tuple[float, float], ...]
    z: tuple[float, ...]

    @property
    def outer(self) -> float:
        """How far the sheet reaches above its middle plane (Å)."""
        return float(max(self.z))

    @property
    def inner(self) -> float:
        """How far it reaches below (Å)."""
        return float(-min(self.z))

    def to_dict(self) -> dict:
        return {"name": self.name, "a": self.a, "symbols": list(self.symbols),
                "uv": [list(p) for p in self.uv], "z": list(self.z)}  # fmt: skip

    @staticmethod
    def from_dict(d: dict) -> Sheet:
        return Sheet(str(d["name"]), float(d["a"]), tuple(d["symbols"]),
                     tuple(tuple(float(x) for x in p) for p in d["uv"]),
                     tuple(float(x) for x in d["z"]))  # fmt: skip


def honeycomb_sheet(first: str, second: str | None = None, a: float | None = None) -> Sheet:
    """A one-atom-thick honeycomb: an element (C, Si, Ge) or two alternating (BN)."""
    second = second or first
    if a is None:
        bond = TUBE_BONDS.get(first, 1.42)
        a = float(np.sqrt(3.0) * bond)
    name = first if second == first else first + second
    return Sheet(name, float(a), (first, second), ((1 / 3, 1 / 3), (2 / 3, 2 / 3)), (0.0, 0.0))


def sheet_from_atoms(atoms: Atoms, name: str | None = None) -> Sheet:
    """A sheet from a 2D cell: a = b and 120° (or 60°) between them in the plane, the
    third cell vector across it. Anything else cannot be rolled by (n, m) here."""
    cell = np.asarray(atoms.cell[:], float)
    a1, a2, a3 = cell
    la, lb = np.linalg.norm(a1), np.linalg.norm(a2)
    if la < 1e-6 or abs(la - lb) > 1e-3 * la:
        raise BuildError("a wall's sheet needs a hexagonal cell: its first two cell "
                         "vectors must be the same length")  # fmt: skip
    cos = float(a1 @ a2 / (la * lb))
    normal = np.cross(a1, a2)
    normal /= np.linalg.norm(normal)
    if abs(abs(a3 @ normal) - np.linalg.norm(a3)) > 1e-3 * max(np.linalg.norm(a3), 1.0):
        raise BuildError("a wall's sheet needs its third cell vector across the sheet")
    frac = atoms.get_scaled_positions(wrap=True)
    if abs(cos + 0.5) < 1e-3:  # 120°: in the 60° cell (a1, a1 + a2), (u, v) -> (u - v, v)
        uv = np.column_stack([frac[:, 0] - frac[:, 1], frac[:, 1]])
    elif abs(cos - 0.5) < 1e-3:
        uv = frac[:, :2]
    else:
        raise BuildError("a wall's sheet needs 60° or 120° between its first two cell "
                         "vectors (a hexagonal sheet)")  # fmt: skip
    uv = np.mod(uv, 1.0)
    height = atoms.positions @ normal
    middle = 0.5 * (height.max() + height.min())
    symbols = tuple(atoms.get_chemical_symbols())
    return Sheet(name or atoms.get_chemical_formula(), float(la), symbols,
                 tuple(tuple(float(x) for x in p) for p in uv),
                 tuple(float(x) for x in height - middle))  # fmt: skip


def wall_sheet(material, sheets: dict | None = None, bond: float | None = None) -> Sheet:
    """The sheet a wall is rolled from: a honeycomb element (C, Si, Ge, ...), "BN",
    "MoS2", a name in ``sheets`` (saved sheets, e.g. the structure that was open), a
    :class:`Sheet`, its dict, or a 2D cell as ``ase.Atoms``."""
    if isinstance(material, Sheet):
        return material
    if isinstance(material, Atoms):
        return sheet_from_atoms(material)
    if isinstance(material, dict):
        return Sheet.from_dict(material)
    name = str(material).strip()
    if sheets and name in sheets:
        found = sheets[name]
        return found if isinstance(found, Sheet) else Sheet.from_dict(found)
    if name == "BN":
        return honeycomb_sheet("B", "N", BN_A)
    if name == "MoS2":
        from ase.build import mx2

        return sheet_from_atoms(mx2("MoS2", "2H", a=MOS2_A, thickness=MOS2_THICKNESS,
                                    vacuum=5.0), "MoS2")  # fmt: skip
    if name in TUBE_BONDS:
        return honeycomb_sheet(name, a=np.sqrt(3.0) * bond if bond else None)
    raise BuildError(f"no sheet called {name!r}: use C, Si, Ge, B, N, BN, MoS2 or a "
                     "hexagonal sheet that is open")  # fmt: skip


def chiral_vectors(n: int, m: int) -> tuple[tuple[int, int], tuple[int, int], int]:
    """C = (n, m) and the shortest lattice vector T along the tube, in the 60° cell,
    and the number of sheet cells in the tube's unit cell."""
    from math import gcd

    d_r = gcd(2 * m + n, 2 * n + m)
    t = ((2 * m + n) // d_r, -(2 * n + m) // d_r)
    cells = 2 * (n * n + n * m + m * m) // d_r
    return (n, m), t, cells


def roll_sheet(sheet: Sheet, n: int, m: int) -> tuple[np.ndarray, list[str], float, float]:
    """One unit cell of the (n, m) tube of ``sheet`` about the z axis.

    Each atom keeps its angle round the tube and its height above the middle plane, so
    a thick sheet is rolled with each layer at its own radius (the outer one stretched,
    the inner one squeezed, as when a real sheet bends). Returns positions (centred on
    the axis), symbols, the middle plane's radius and the period along the axis (Å).
    """
    if n < 1 or m < 0:
        raise BuildError("every wall needs n ≥ 1 and m ≥ 0")
    (cn, cm), (t1, t2), cells = chiral_vectors(n, m)
    a1 = sheet.a * np.array([1.0, 0.0])
    a2 = sheet.a * np.array([0.5, np.sqrt(3.0) / 2])
    c_vec = cn * a1 + cm * a2
    t_vec = t1 * a1 + t2 * a2
    to_ct = np.linalg.inv(np.column_stack([c_vec, t_vec]))
    corners = np.array([[0, 0], [cn, cm], [t1, t2], [cn + t1, cm + t2]])
    lo, hi = corners.min(axis=0) - 1, corners.max(axis=0) + 2
    ii, jj = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
    lattice = np.column_stack([ii.ravel(), jj.ravel()]).astype(float)
    symbols: list[str] = []
    st: list[np.ndarray] = []
    heights: list[np.ndarray] = []
    for symbol, (u, v), z in zip(sheet.symbols, sheet.uv, sheet.z, strict=True):
        points = (lattice[:, :1] + u) * a1 + (lattice[:, 1:] + v) * a2
        coords = points @ to_ct.T
        coords = np.round(coords, 10)
        inside = np.all((coords >= 0.0) & (coords < 1.0), axis=1)
        st.append(coords[inside])
        heights.append(np.full(int(inside.sum()), z))
        symbols += [symbol] * int(inside.sum())
    st_all = np.vstack(st)
    z_all = np.concatenate(heights)
    if len(st_all) != cells * len(sheet.symbols):
        raise BuildError(f"rolling ({n},{m}) gave {len(st_all)} atoms where "
                         f"{cells * len(sheet.symbols)} were expected")  # fmt: skip
    radius = float(np.linalg.norm(c_vec) / (2 * np.pi))
    period = float(np.linalg.norm(t_vec))
    angle = 2 * np.pi * st_all[:, 0]
    r = radius + z_all
    positions = np.column_stack([r * np.cos(angle), r * np.sin(angle), st_all[:, 1] * period])
    return positions, symbols, radius, period


@dataclass(frozen=True)
class MixedWallsReport(WallsReport):
    """A multi-walled tube whose walls may be of different sheets."""

    materials: tuple[str, ...] = ()
    gaps: tuple[float, ...] = ()  # Å, from the outer atoms of a wall to the inner ones of the next

    def text(self) -> str:
        names = " @ ".join(f"{name} ({n},{m})" for name, (n, m)
                           in zip(self.materials, self.walls, strict=True))  # fmt: skip
        gaps = f", gaps {min(self.gaps):.2f}–{max(self.gaps):.2f} Å" if self.gaps else ""
        strains = ", ".join(f"{name} {100 * e:+.2f} %" for name, e
                            in zip(self.materials, self.strains, strict=True))  # fmt: skip
        return f"{names}: {self.length:.2f} Å repeat{gaps}; axial strain {strains}"


def _as_wall(wall, default):
    wall = list(wall)
    if len(wall) == 2:
        return default, int(wall[0]), int(wall[1])
    if len(wall) == 3:
        return wall[0], int(wall[1]), int(wall[2])
    raise BuildError("give each wall as (n, m) or (material, n, m)")


def mixed_walls(walls, length: int = 1, symbol: str = "C", bond: float | None = None,
                vacuum: float = 10.0, max_strain: float = 0.03, max_length: float = 60.0,
                sheets: dict | None = None, min_gap: float = 1.0):  # fmt: skip
    """Concentric walls, each (material, n, m), inside out: e.g. carbon in boron
    nitride in MoS2. Each wall is rolled from its sheet (:func:`roll_sheet`); walls
    whose periods along the axis differ are stretched or squeezed to the common
    repeat, no longer than ``max_length``, that needs the least strain (at most
    ``max_strain``). Neighbouring walls must leave ``min_gap`` (Å) between the outer
    atoms of one and the inner atoms of the next. Returns (atoms, report)."""
    walls = [_as_wall(w, symbol) for w in walls]
    if not walls:
        raise BuildError("give at least one wall")
    if length < 1:
        raise BuildError("a tube needs at least one unit along its length")
    sheet_of = [wall_sheet(mat, sheets, bond if mat == symbol else None) for mat, _, _ in walls]
    rolled = [roll_sheet(sh, n, m) for sh, (_, n, m) in zip(sheet_of, walls, strict=True)]
    radii = [r[2] for r in rolled]
    gaps = [(radii[i + 1] - sheet_of[i + 1].inner) - (radii[i] + sheet_of[i].outer)
            for i in range(len(walls) - 1)]  # fmt: skip
    for i, gap in enumerate(gaps):
        if gap < min_gap:
            raise BuildError(f"wall {i + 2} does not clear wall {i + 1} (gap {gap:.2f} Å): "
                             "list the walls inside out, each wider than the last")  # fmt: skip
    periods = [r[3] for r in rolled]
    worst, counts, repeat, strains = _common_repeat(periods, max_length)
    if worst > max_strain:
        raise BuildError(f"these walls do not share a repeat along the axis within "
                         f"{100 * max_strain:.0f} % strain in {max_length:g} Å (the best is "
                         f"{100 * worst:.1f} %): allow a longer repeat or more strain, or "
                         "choose other (n, m)")  # fmt: skip
    parts, names = [], []
    for (positions, symbols, _r, period), cells in zip(rolled, counts, strict=True):
        shifts = np.arange(cells)[:, None] * np.array([0.0, 0.0, period])
        block = (positions[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        block[:, 2] *= repeat / (cells * period)
        parts.append(block)
        names += symbols * cells
    positions = np.vstack(parts)
    reach = radii[-1] + sheet_of[-1].outer
    side = 2 * reach + 2 * float(vacuum or 0.0) + 3.0
    positions[:, :2] += side / 2
    made = Atoms(symbols=names, positions=positions, cell=[side, side, repeat],
                 pbc=(False, False, True))  # fmt: skip
    if length > 1:
        made = made.repeat((1, 1, int(length)))
    report = MixedWallsReport(tuple((n, m) for _, n, m in walls), tuple(radii),
                              repeat * int(length), tuple(counts), tuple(strains),
                              tuple(sh.name for sh in sheet_of), tuple(gaps))  # fmt: skip
    return made, report


def choose_mixed_walls(n: int, m: int, materials, spacing: float, sheets: dict | None = None,
                       bond: float | None = None) -> list[tuple[str, int, int]]:  # fmt: skip
    """Walls of the given materials, inside out: the first is (n, m); each next one is
    of the inner tube's family (armchair or zigzag) with the whole n whose gap to the
    wall inside, outer atoms to inner atoms, comes closest to ``spacing``."""
    materials = [str(x).strip() for x in materials if str(x).strip()]
    if not materials:
        raise BuildError("name at least one material")
    if len(materials) > 1 and m not in (0, n):
        raise BuildError("walls chosen for you keep the inner tube's family, so it must be "
                         "armchair (n = m) or zigzag (m = 0); for a chiral tube, type the "
                         "walls")  # fmt: skip
    if spacing <= 0:
        raise BuildError("the spacing between walls must be positive")
    sheet_of = [wall_sheet(x, sheets, bond) for x in materials]
    walls = [(materials[0], n, m)]
    outside = roll_radius(sheet_of[0], n, m) + sheet_of[0].outer
    for name, sheet in zip(materials[1:], sheet_of[1:], strict=True):
        best = None
        for k in range(1, 400):
            kn, km = (k, k) if m else (k, 0)
            r = roll_radius(sheet, kn, km)
            gap = r - sheet.inner - outside
            if gap <= 0:
                continue
            if best is None or abs(gap - spacing) < abs(best[0] - spacing):
                best = (gap, kn, km, r)
            if gap > spacing + 5.0:
                break
        _gap, kn, km, r = best
        walls.append((name, kn, km))
        outside = r + sheet.outer
    return walls


def roll_radius(sheet: Sheet, n: int, m: int) -> float:
    """The middle plane's radius (Å) of the (n, m) tube of ``sheet``."""
    return float(sheet.a * np.sqrt(n * n + n * m + m * m) / (2 * np.pi))


def is_mixed(walls, symbol: str = "C", sheets=None, max_length=None) -> bool:
    """Whether these walls need :func:`mixed_walls`: a material named for a wall, a
    saved sheet or a longest repeat. Walls of one element keep the original builder,
    so projects saved before keep their atoms in the same order."""
    return bool(sheets) or max_length is not None or any(len(list(w)) == 3 for w in walls)


def walls_tube(walls, sheets=None, max_length=None, **params):
    """The pipeline's entry for multi-walled tubes: the original builder for walls of
    one element, :func:`mixed_walls` for walls of several materials."""
    if is_mixed(walls, params.get("symbol", "C"), sheets, max_length):
        extra = {"max_length": float(max_length)} if max_length is not None else {}
        return mixed_walls(walls, sheets=sheets, **extra, **params)
    return multiwall_nanotube(walls, **params)


def tube_diameter(atoms: Atoms, axis: int = 2) -> float:
    """The diameter of a tube, across the two directions it is not periodic in."""
    others = [k for k in range(3) if k != axis]
    middle = atoms.positions[:, others].mean(axis=0)
    radius = np.linalg.norm(atoms.positions[:, others] - middle, axis=1)
    return float(2 * radius.mean())


def nanoribbon(n: int = 4, m: int = 6, edge: str = "zigzag", symbol: str = "C",
               bond: float | None = None, saturated: bool = False,
               vacuum: float = 10.0) -> Atoms:  # fmt: skip
    """A ribbon of a honeycomb sheet, ``n`` wide and ``m`` long (B22).

    ``edge`` is how the long edges are cut: zigzag or armchair.
    """
    from ase.build import graphene_nanoribbon

    if edge not in EDGES:
        raise BuildError(f"an edge is {' or '.join(EDGES)}, not {edge!r}")
    if n < 1 or m < 1:
        raise BuildError("a ribbon needs at least one unit each way")
    made = graphene_nanoribbon(n, m, type=edge, saturated=saturated,
                               C_C=bond or TUBE_BONDS.get(symbol, 1.42),
                               vacuum=vacuum or None, main_element=symbol)  # fmt: skip
    # ASE lays a ribbon in the xz plane; keep its long axis along z and the vacuum
    # across the other two, so it plays by the same rules as a tube
    made.pbc = (False, False, True)
    return made


def ribbon_from_sheet(sheet: Atoms, width: int = 4, length: int = 1, axis: int = 0,
                      vacuum: float = 10.0) -> Atoms:  # fmt: skip
    """A ribbon cut from any 2D sheet (B22): ``width`` cells across, ``length`` along.

    The sheet must be periodic in two directions; the ribbon keeps the periodicity
    of the one it is cut along and loses the other.
    """
    periodic = [k for k in range(3) if sheet.pbc[k]]
    if len(periodic) != 2:
        raise BuildError("a ribbon is cut from a sheet that is periodic two ways")
    if axis not in periodic:
        raise BuildError(f"the sheet is not periodic along {'abc'[axis]}")
    along = next(k for k in periodic if k != axis)
    counts = [1, 1, 1]
    counts[axis] = max(1, int(width))
    counts[along] = max(1, int(length))
    made = sheet.repeat(tuple(counts))
    pbc = [False, False, False]
    pbc[along] = True
    made.pbc = tuple(pbc)
    if vacuum:
        for k in range(3):
            if not made.pbc[k]:
                made.center(vacuum=vacuum, axis=k)
    return made


#: A gap this wide along one cell vector makes a periodic structure a sheet.
SHEET_GAP = 6.0


def as_sheet(atoms: Atoms) -> Atoms | None:
    """``atoms`` as a 2D sheet (periodic two ways), or None when it is not one.

    A sheet read from a file is usually periodic all three ways, with vacuum along
    the third: it counts as a sheet when exactly one cell direction has an empty
    gap of ``SHEET_GAP`` or more."""
    if atoms is None or not len(atoms):
        return None
    pbc = np.asarray(atoms.pbc, bool)
    if pbc.sum() == 2:
        return atoms.copy()
    if pbc.sum() != 3:
        return None
    cell = np.asarray(atoms.cell, float)
    if abs(np.linalg.det(cell)) < 1e-9:
        return None
    scaled = atoms.get_scaled_positions(wrap=True)
    gaps = []
    for k in range(3):
        f = np.sort(scaled[:, k])
        widest = float(np.max(np.diff(np.concatenate([f, [f[0] + 1.0]]))))
        normal = np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])
        height = abs(cell[k] @ normal) / np.linalg.norm(normal)
        gaps.append(widest * height)
    open_ways = [k for k in range(3) if gaps[k] >= SHEET_GAP]
    if len(open_ways) != 1:
        return None
    sheet = atoms.copy()
    flags = [True, True, True]
    flags[open_ways[0]] = False
    sheet.pbc = tuple(flags)
    return sheet


def wire_from(crystal: Atoms, direction=(0, 0, 1), diameter: float = 10.0, length: int = 1,
              section: str = "round", vacuum: float = 10.0,
              saturate: bool = False) -> Atoms:  # fmt: skip
    """A wire cut from any crystal that is open, a compound as well as an element
    (R34): :func:`nanowire` on the structure itself."""
    if crystal is None or not len(crystal) or not all(crystal.pbc):
        raise BuildError("a wire is cut from a crystal that is periodic in all three "
                         "directions")  # fmt: skip
    made, _report = nanowire(crystal, direction=direction, diameter=diameter, length=length,
                             section=section, vacuum=vacuum)  # fmt: skip
    return passivate(made) if saturate else made


def ribbon_from(structure: Atoms, width: int = 4, length: int = 1, axis: int = 0,
                vacuum: float = 10.0, saturate: bool = False) -> Atoms:  # fmt: skip
    """A ribbon cut from the open sheet, whatever it is made of (R34). ``axis`` is
    the in-plane cell vector the ribbon is ``width`` cells wide along (0 or 1 of the
    sheet's two periodic directions)."""
    sheet = as_sheet(structure)
    if sheet is None:
        raise BuildError("a ribbon is cut from a sheet: a structure periodic two ways, "
                         "or with vacuum along one cell direction")  # fmt: skip
    periodic = [k for k in range(3) if sheet.pbc[k]]
    made = ribbon_from_sheet(sheet, width=width, length=length, axis=periodic[int(axis) % 2],
                             vacuum=vacuum)  # fmt: skip
    return passivate(made) if saturate else made


def _along_z(bulk: Atoms, direction, max_index: int = 6) -> Atoms:
    """``bulk`` re-cut so that the lattice direction ``direction`` runs along z.

    The other two axes are as close to perpendicular as the lattice allows, so the
    cross-section of the wire is cut in a plane rather than a shear.
    """
    from lumacryst.builders.orient import orthogonal_cell, recut

    found = orthogonal_cell(np.asarray(bulk.cell, float), direction, max_index)
    if found is None:
        raise BuildError(
            f"No cell with c along {tuple(int(x) for x in direction)} and the other two "
            f"axes perpendicular, up to index {max_index}. Try a simpler direction."
        )
    a, b, c = found
    rod = recut(bulk, a, b, c)
    # stand it up: the third cell vector along z, the first along x
    rod.rotate(np.asarray(rod.cell, float)[2], "z", rotate_cell=True)
    rod.rotate(np.asarray(rod.cell, float)[0], "x", rotate_cell=True)
    rod.wrap()
    return rod


def nanowire(bulk: Atoms, direction=(0, 0, 1), diameter: float = 10.0, length: int = 1,
             section: str = "round", vacuum: float = 10.0) -> tuple[Atoms, WireReport]:  # fmt: skip
    """A wire cut out of a bulk crystal along ``direction`` (B20).

    The crystal is first oriented so that ``direction`` runs along z, then repeated
    far enough to cover the cross-section, and everything outside it is removed.
    """
    if section not in SECTIONS:
        raise BuildError(f"a cross-section is {', '.join(SECTIONS)}, not {section!r}")
    if diameter <= 0:
        raise BuildError("a wire needs a diameter greater than zero")
    if not any(int(x) for x in direction):
        raise BuildError("a direction of [000] points nowhere")

    rod = _along_z(bulk, direction)
    cell = np.asarray(rod.cell, float)
    across = [np.linalg.norm(cell[0]), np.linalg.norm(cell[1])]
    repeats = [int(np.ceil(diameter / max(a, 1e-6))) + 2 for a in across]
    rod = rod.repeat((repeats[0], repeats[1], max(1, int(length))))

    middle = rod.positions[:, :2].mean(axis=0)
    offset = rod.positions[:, :2] - middle
    radius = diameter / 2
    if section == "round":
        keep = np.linalg.norm(offset, axis=1) <= radius
    elif section == "square":
        keep = np.all(np.abs(offset) <= radius, axis=1)
    else:
        x, y = np.abs(offset[:, 0]), np.abs(offset[:, 1])
        keep = (y <= radius * np.sqrt(3) / 2) & (x <= radius - y / np.sqrt(3))
    if not keep.any():
        raise BuildError(
            f"nothing is left: {diameter:.1f} Å across is smaller than one cell "
            f"({max(across):.1f} Å). Ask for a wider wire."
        )
    wire = rod[keep]
    wire.pbc = (False, False, True)
    if vacuum:
        wire.center(vacuum=vacuum, axis=(0, 1))
    spread = wire.positions[:, :2] - wire.positions[:, :2].mean(axis=0)
    # the length that matters is the periodic repeat, not the span of the atoms
    report = WireReport(len(wire), float(np.linalg.norm(np.asarray(wire.cell, float)[2])),
                        float(2 * np.linalg.norm(spread, axis=1).max()),
                        tuple(int(x) for x in direction))  # fmt: skip
    return wire, report


# ----------------------------------------------------------------------- capping
def passivate(atoms: Atoms, element: str = "H", bond: float | None = None,
              slack: float = BOND_SLACK) -> Atoms:  # fmt: skip
    """Cap the dangling bonds of a wire, ribbon, slab or cluster with H (B25).

    An atom is short of neighbours when it has fewer than the same element has in
    the thick of the structure. The cap goes where the missing neighbours are not:
    along the direction opposite the sum of the bonds the atom does have.
    """
    from ase.data import atomic_numbers, covalent_radii

    if len(atoms) == 0:
        return atoms.copy()
    neighbours = _neighbours(atoms, slack)
    symbols = atoms.get_chemical_symbols()
    usual: dict[str, int] = {}
    for symbol in set(symbols):
        counts = [len(neighbours[k]) for k in range(len(atoms)) if symbols[k] == symbol]
        usual[symbol] = int(max(counts)) if counts else 0

    capped = atoms.copy()
    added: list[tuple[str, np.ndarray]] = []
    cap_radius = covalent_radii[atomic_numbers[element]]
    inverse = np.linalg.pinv(np.asarray(atoms.cell, float)) if any(atoms.pbc) else None
    for k, symbol in enumerate(symbols):
        missing = usual[symbol] - len(neighbours[k])
        if missing <= 0:
            continue
        arms = [_arm(atoms, k, j, inverse) for j in neighbours[k]]
        if not arms:
            continue
        away = -np.sum(arms, axis=0)
        size = np.linalg.norm(away)
        if size < 1e-6:
            continue
        away = away / size
        distance = bond or H_BONDS.get(symbol, DEFAULT_H_BOND)
        if bond is None and symbol not in H_BONDS:
            distance = covalent_radii[atomic_numbers[symbol]] + cap_radius
        for cap in _cap_directions(away, arms, missing):
            added.append((element, atoms.positions[k] + cap * distance))
    if added:  # all at once: atom by atom copies everything each time
        capped += Atoms([symbol for symbol, _p in added], positions=[p for _s, p in added])
    return capped


def _cap_directions(away: np.ndarray, arms: list[np.ndarray], missing: int) -> list[np.ndarray]:
    """Where the missing neighbours would have been: one cap straight out, two
    spread about the plane of the bonds that are there."""
    if missing == 1 or len(arms) < 2:
        return [away]
    # spread the caps either side of the opening, in the plane the bonds make
    normal = np.cross(arms[0], arms[-1])
    if np.linalg.norm(normal) < 1e-6:
        normal = np.cross(away, [0.0, 0.0, 1.0])
    if np.linalg.norm(normal) < 1e-6:
        normal = np.array([1.0, 0.0, 0.0])
    normal = normal / np.linalg.norm(normal)
    out = []
    for sign in (1, -1):
        angle = np.radians(54.75) * sign
        c, s = np.cos(angle), np.sin(angle)
        turned = away * c + np.cross(normal, away) * s + normal * np.dot(normal, away) * (1 - c)
        out.append(turned / np.linalg.norm(turned))
    return out[:missing]


def _arm(atoms: Atoms, i: int, j: int, inverse=None) -> np.ndarray:
    """The unit vector from atom i to its neighbour j, by the shortest image
    (``inverse``: the cell's, when it is known)."""
    delta = atoms.positions[j] - atoms.positions[i]
    if any(atoms.pbc):
        cell = np.asarray(atoms.cell, float)
        fractional = delta @ (np.linalg.pinv(cell) if inverse is None else inverse)
        shift = np.where(np.asarray(atoms.pbc, bool), np.round(fractional), 0.0)
        delta = (fractional - shift) @ cell
    size = np.linalg.norm(delta)
    return delta / size if size > 1e-9 else delta


def _neighbours(atoms: Atoms, slack: float) -> list[list[int]]:
    from ase.data import covalent_radii
    from ase.neighborlist import NeighborList

    from lumacryst.core.neighbors import enclosed

    radii = [covalent_radii[z] + slack / 2 for z in atoms.numbers]
    found = NeighborList(radii, self_interaction=False, bothways=True, skin=0.0)
    found.update(enclosed(atoms))
    return [list(found.get_neighbors(k)[0]) for k in range(len(atoms))]


def wire_elements() -> dict[str, tuple[str, float]]:
    """{element: (structure name, a in Å)} for every element whose usual crystal is
    one a wire can be cut from here (fcc, bcc, hcp, diamond, simple cubic), from
    ASE's table of reference states."""
    from ase.data import chemical_symbols, reference_states

    out = {}
    for z, state in enumerate(reference_states):
        if state and state.get("symmetry") in ("fcc", "bcc", "hcp", "diamond", "sc") and (
            "a" in state
        ):  # fmt: skip
            out[chemical_symbols[z]] = (state["symmetry"], float(state["a"]))
    return out


#: Elements a nanotube or a nanoribbon can be rolled or cut from: the honeycomb
#: sheets whose bond length is known here.
SHEET_ELEMENTS = tuple(TUBE_BONDS)


#: Space groups of the elemental crystals the wire dialog can name, with the number of
#: atoms in their primitive cell (which tells diamond from fcc-derived compounds).
_ELEMENTAL = {225: ("fcc", 1), 229: ("bcc", 1), 221: ("sc", 1), 227: ("diamond", 2),
              194: ("hcp", 2)}  # fmt: skip


def elemental_crystal(atoms: Atoms, max_atoms: int = 128) -> tuple[str, str, float] | None:
    """``(element, structure name, a)`` when ``atoms`` is an fcc, bcc, hcp, diamond or
    simple cubic crystal of one element, else None.

    The wire dialog builds its crystal from those three values. When such a crystal is
    already open, they are read from it, so the wire is cut from the user's material
    at the user's lattice constant, not from the dialog's silicon."""
    if atoms is None or len(atoms) == 0 or len(atoms) > max_atoms or not all(atoms.pbc):
        return None
    symbols = set(atoms.get_chemical_symbols())
    if len(symbols) != 1:
        return None
    try:
        import spglib

        cell = (np.asarray(atoms.cell, float), atoms.get_scaled_positions(), atoms.numbers)
        found = spglib.get_symmetry_dataset(cell, symprec=1e-3)
        primitive = spglib.find_primitive(cell, symprec=1e-3)
    except Exception:
        return None
    if found is None or primitive is None:
        return None
    number = int(found.number if hasattr(found, "number") else found["number"])
    lattice = found.std_lattice if hasattr(found, "std_lattice") else found["std_lattice"]
    kind = _ELEMENTAL.get(number)
    if kind is None or len(primitive[2]) != kind[1]:
        return None
    a = float(np.linalg.norm(np.asarray(lattice, float)[0]))
    return symbols.pop(), kind[0], a


def build_from_params(kind: str = "tube", **params) -> Atoms:
    """One entry point for the pipeline: ``kind`` picks tube, ribbon or wire."""
    saturate = bool(params.pop("passivate", False))
    if kind == "tube":
        made = nanotube(**params)
    elif kind == "walls":
        made, _report = walls_tube(**params)
    elif kind == "ribbon":
        made = nanoribbon(**params)
    elif kind == "wire":
        from lumacryst.builders.crystals import build_bulk

        bulk_params = {k: params.pop(k) for k in list(params) if k.startswith("bulk_")}
        source = build_bulk(**{k[5:]: v for k, v in bulk_params.items()})
        made, _report = nanowire(source, **params)
    else:
        raise BuildError(f"unknown kind {kind!r}: choose tube, walls, ribbon or wire")
    return passivate(made) if saturate else made
