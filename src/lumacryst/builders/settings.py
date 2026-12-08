"""Space-group settings: the same crystal described on other axes or another
origin (C06).

A space group can be written down in several *settings*: a monoclinic crystal with
its unique axis along b or along c, an orthorhombic one with its axes named in any
of six orders (Pnma or Pbnm), a group with two origin choices, a rhombohedral
crystal on hexagonal or rhombohedral axes. Papers and databases do not agree on
which to use, so a structure often has to be moved from one to another.

spglib tabulates 530 settings (Hall symbols) of the 230 groups and finds the change
of basis from a structure to any of them; that is what is listed and applied here.
Any other change of basis can be typed in the notation of *International Tables*:
``c,a,b`` or ``a-b,a+b,c;0,0,1/4`` (new axes in terms of the old; then the shift of
the origin in the old axes).

The atoms are never idealised: every atom keeps its place in space, only the cell
and the origin change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

SYMPREC = 0.01
HALL_COUNT = 530


class SettingError(ValueError):
    """The setting or transformation cannot be used; the message says why."""


@dataclass(frozen=True)
class Setting:
    hall_number: int
    symbol: str  # Hermann–Mauguin, full
    choice: str  # spglib's label: "b1", "-cba", "2", "H", "R" or ""
    hall_symbol: str
    number: int
    current: bool = False

    @property
    def label(self) -> str:
        text = self.symbol + (f"  [{describe_choice(self.choice)}]" if self.choice else "")
        return text + ("  (current)" if self.current else "")


@dataclass
class SettingReport:
    before: str = ""
    after: str = ""
    cell: tuple[float, ...] = ()
    atoms_before: int = 0
    atoms_after: int = 0
    matrix: tuple = ()
    shift: tuple = ()
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{self.before}  →  {self.after}"]
        a, b, c, al, be, ga = self.cell
        lines.append(f"cell {a:.4f} {b:.4f} {c:.4f} Å, {al:.3f} {be:.3f} {ga:.3f}°")
        lines.append(f"{self.atoms_before} → {self.atoms_after} atoms")
        lines.append("new axes: " + format_transformation(self.matrix, self.shift))
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def describe_choice(choice: str) -> str:
    """spglib's short label for a setting, in words."""
    if choice in ("1", "2"):
        return f"origin choice {choice}"
    if choice in ("H", "R"):
        return "hexagonal axes" if choice == "H" else "rhombohedral axes"
    core = choice.replace("-", "")
    if len(core) == 4 and core[0] in "12" and set(core[1:]) <= set("abc"):
        return f"origin choice {choice[0]}, axes {choice[1:]}"
    if len(core) == 3 and set(core) <= set("abc"):
        return f"axes {choice}"
    if core[:1] in ("a", "b", "c") and len(core) <= 2:
        if core[-1].isdigit():
            return f"unique axis {choice[:-1]}, cell choice {core[-1]}"
        return f"unique axis {choice}"
    return choice


def _cell(atoms):
    return (np.asarray(atoms.cell.array, float), atoms.get_scaled_positions(), atoms.numbers)


def _check(atoms) -> None:
    if atoms.cell.rank != 3 or not all(atoms.pbc):
        raise SettingError("a space-group setting needs a crystal: a cell periodic in "
                           "all three directions")  # fmt: skip


def _dataset(atoms, symprec, hall_number=0):
    import spglib

    data = spglib.get_symmetry_dataset(_cell(atoms), symprec=symprec, hall_number=hall_number)
    if data is None:
        raise SettingError("the symmetry of this structure could not be found; try a "
                           "larger tolerance")  # fmt: skip
    return data


def _key(rotations, translations) -> frozenset:
    t = np.round(np.asarray(translations, float) * 24).astype(int) % 24
    return frozenset((tuple(np.asarray(r, int).ravel()), tuple(x)) for r, x in
                     zip(rotations, t, strict=True))  # fmt: skip


def identify(atoms, symprec: float = SYMPREC) -> int:
    """The Hall number of the setting the structure is *in* (its operations, in its
    own cell, equal the tabulated ones), or 0 when it is in none: a primitive cell of
    a centred lattice, or an origin that is not one of the tabulated choices."""
    import spglib

    _check(atoms)
    found = spglib.get_symmetry(_cell(atoms), symprec=symprec)
    if found is None:
        return 0
    mine = _key(found["rotations"], found["translations"])
    number = _dataset(atoms, symprec).number
    for hall in range(1, HALL_COUNT + 1):
        if spglib.get_spacegroup_type(hall).number != number:
            continue
        table = spglib.get_symmetry_from_database(hall)
        if _key(table["rotations"], table["translations"]) == mine:
            return hall
    return 0


def settings(atoms, symprec: float = SYMPREC) -> list[Setting]:
    """Every tabulated setting of the structure's space group."""
    import spglib

    _check(atoms)
    number = _dataset(atoms, symprec).number
    current = identify(atoms, symprec)
    out = []
    for hall in range(1, HALL_COUNT + 1):
        t = spglib.get_spacegroup_type(hall)
        if t.number == number:
            out.append(Setting(hall, t.international_full.replace("_", ""), t.choice,
                               t.hall_symbol, number, hall == current))  # fmt: skip
    return out


def setting_name(atoms, symprec: float = SYMPREC) -> str:
    import spglib

    hall = identify(atoms, symprec)
    data = _dataset(atoms, symprec)
    if not hall:
        return f"{data.international} (No. {data.number}), not in a tabulated setting"
    t = spglib.get_spacegroup_type(hall)
    extra = f", {describe_choice(t.choice)}" if t.choice else ""
    return f"{t.international_full.replace('_', '')} (No. {t.number}{extra})"


# ---------------------------------------------------------------- the change of basis
def apply_basis(atoms, matrix, shift=(0.0, 0.0, 0.0), tolerance: float = 1e-4):
    """Describe the crystal on new axes. Fractional coordinates change as
    x' = ``matrix`` · x + ``shift``; the new cell follows. Atoms keep their places in
    space and their per-atom properties. A cell that is larger or smaller is filled
    or thinned accordingly."""
    m = np.asarray(matrix, float).reshape(3, 3)
    s = np.asarray(shift, float).reshape(3)
    det = float(np.linalg.det(m))
    if abs(det) < 1e-8:
        raise SettingError("the three new axes lie in one plane: that is not a cell")
    if det < 0:
        raise SettingError("these axes are left-handed: the crystal would be described "
                           "as its mirror image. Reverse one axis")  # fmt: skip
    inverse = np.linalg.inv(m)
    expected = len(atoms) / det
    if abs(expected - round(expected)) > 1e-6:
        raise SettingError(f"the new cell would hold {expected:.3f} atoms: it is not a "
                           "cell of this crystal")  # fmt: skip
    for column in inverse.T:  # a new axis that is not a whole lattice vector must
        if np.abs(column - np.rint(column)).max() > 1e-6:  # still be a translation
            _require_translation(atoms, column, tolerance)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    old = (corners - s) @ inverse.T  # where the new cell's corners are, in old axes
    lo = np.floor(old.min(axis=0) - 1e-9).astype(int) - 1
    hi = np.ceil(old.max(axis=0) + 1e-9).astype(int) + 1
    shifts = np.array([[i, j, k] for i in range(lo[0], hi[0] + 1)
                       for j in range(lo[1], hi[1] + 1)
                       for k in range(lo[2], hi[2] + 1)], float)  # fmt: skip
    x = atoms.get_scaled_positions(wrap=False)
    new = ((x[None, :, :] + shifts[:, None, :]) @ m.T + s).reshape(-1, 3)
    source = np.tile(np.arange(len(atoms)), len(shifts))
    eps = tolerance
    inside = ((new > -eps) & (new < 1 - eps)).all(axis=1)
    new, source = new[inside], source[inside]
    if len(new) != round(expected):
        # atoms within the tolerance of a face may have been kept twice or not at all
        keys = np.round(np.mod(new, 1.0) / (10 * eps)).astype(int)
        _u, first = np.unique(np.column_stack([keys, source]), axis=0, return_index=True)
        new, source = new[np.sort(first)], source[np.sort(first)]
    if len(new) != round(expected):
        raise SettingError(
            f"the new cell does not repeat the crystal: {len(new)} atoms were found where "
            f"{round(expected)} were expected. The new axes are not lattice vectors of it"
        )
    order = np.lexsort((np.arange(len(source)), source))
    new, source = new[order], source[order]
    out = atoms[source]
    out.set_cell(inverse.T @ np.asarray(atoms.cell.array, float), scale_atoms=False)
    out.set_scaled_positions(np.clip(new, 0.0, None))
    return out


def _require_translation(atoms, vector, tolerance: float) -> None:
    """Refuse unless moving every atom by ``vector`` (fractional) gives the crystal
    back."""
    from scipy.spatial import cKDTree

    x = np.mod(atoms.get_scaled_positions(), 1.0)
    x[x >= 1.0] = 0.0
    tree = cKDTree(x, boxsize=1.0)
    moved = np.mod(x + vector, 1.0)
    moved[moved >= 1.0] = 0.0
    distance, partner = tree.query(moved)
    if distance.max() > 10 * tolerance or (atoms.numbers[partner] != atoms.numbers).any():
        raise SettingError(
            "one of the new axes is not a lattice vector of this crystal: moving the "
            "atoms along it does not give the crystal back"
        )


def change_setting(atoms, hall_number: int, symprec: float = SYMPREC):
    """Move the structure to a tabulated setting. Returns (atoms, report)."""
    import spglib

    _check(atoms)
    hall_number = int(hall_number)
    if not 1 <= hall_number <= HALL_COUNT:
        raise SettingError(f"settings are numbered 1 to {HALL_COUNT}")
    here = _dataset(atoms, symprec)
    target = spglib.get_spacegroup_type(hall_number)
    if target.number != here.number:
        raise SettingError(
            f"that is a setting of space group {target.number} ({target.international_short}); "
            f"this crystal is {here.international} (No. {here.number})"
        )
    data = _dataset(atoms, symprec, hall_number)
    matrix = np.asarray(data.transformation_matrix, float)
    shift = np.asarray(data.origin_shift, float)
    before = setting_name(atoms, symprec)
    out = apply_basis(atoms, matrix, shift)
    report = _report(atoms, out, before, matrix, shift, symprec)
    if identify(out, symprec) != hall_number:
        report.notes.append("the result could not be confirmed as that setting; check "
                            "the tolerance")  # fmt: skip
    return out, report


def transform(atoms, text: str, symprec: float = SYMPREC):
    """Apply a change of basis typed as in *International Tables*, e.g. ``c,a,b`` or
    ``a-b,a+b,c;0,0,1/4``. Returns (atoms, report)."""
    _check(atoms)
    q, p = parse_transformation(text)
    if abs(float(np.linalg.det(q))) < 1e-8:
        raise SettingError("the three new axes lie in one plane: that is not a cell")
    matrix = np.linalg.inv(q)
    shift = -matrix @ p
    before = setting_name(atoms, symprec)
    out = apply_basis(atoms, matrix, shift)
    return out, _report(atoms, out, before, matrix, shift, symprec)


def _report(atoms, out, before, matrix, shift, symprec) -> SettingReport:
    q = np.linalg.inv(matrix)
    report = SettingReport(before=before, cell=tuple(float(v) for v in out.cell.cellpar()),
                           atoms_before=len(atoms), atoms_after=len(out),
                           matrix=tuple(map(tuple, q)), shift=tuple(-q @ shift))  # fmt: skip
    try:
        report.after = setting_name(out, symprec)
    except SettingError:
        report.after = "symmetry not found"
    if len(out) != len(atoms):
        report.notes.append("the cell changed size, so the number of atoms did too")
    return report


_TERM = re.compile(r"([+-]?)\s*(\d+(?:/\d+)?|\d*\.\d+)?\s*\*?\s*([abc])?")


def _linear(text: str) -> tuple[list[Fraction], Fraction]:
    """'a-b+1/2c' → coefficients of a, b, c and a constant."""
    compact = text.replace(" ", "")
    if not compact:
        raise SettingError("an axis is missing: three are needed, separated by commas")
    coefficients = [Fraction(0)] * 3
    constant = Fraction(0)
    position = 0
    while position < len(compact):
        match = _TERM.match(compact, position)
        if match is None or match.end() == position:
            raise SettingError(f"'{text}' is not understood: write axes like a-b or 1/2a+1/2b")
        sign, number, axis = match.groups()
        if number is None and axis is None:
            raise SettingError(f"'{text}' is not understood: write axes like a-b or 1/2a+1/2b")
        value = Fraction(number).limit_denominator(1000) if number else Fraction(1)
        if sign == "-":
            value = -value
        if axis:
            coefficients["abc".index(axis)] += value
        else:
            constant += value
        position = match.end()
    return coefficients, constant


def parse_transformation(text: str) -> tuple[np.ndarray, np.ndarray]:
    """(Q, p): column i of Q is new axis i in terms of the old; p is the origin shift
    in the old axes."""
    body, _, tail = str(text).strip().lower().partition(";")
    parts = body.split(",")
    if len(parts) != 3:
        raise SettingError("give the three new axes separated by commas, e.g. c,a,b")
    q = np.zeros((3, 3))
    for column, part in enumerate(parts):
        coefficients, constant = _linear(part)
        if constant:
            raise SettingError("an axis is a combination of a, b and c only; put the "
                               "origin shift after a semicolon")  # fmt: skip
        q[:, column] = [float(c) for c in coefficients]
    p = np.zeros(3)
    if tail.strip():
        shifts = tail.split(",")
        if len(shifts) != 3:
            raise SettingError("the origin shift is three numbers, e.g. ;0,0,1/4")
        for i, part in enumerate(shifts):
            coefficients, constant = _linear(part)
            if any(coefficients):
                raise SettingError("the origin shift is three numbers, e.g. ;0,0,1/4")
            p[i] = float(constant)
    return q, p


def _fraction(value: float) -> str:
    f = Fraction(float(value)).limit_denominator(24)
    return str(f) if abs(float(f) - value) < 1e-6 else f"{value:.4f}"


def format_transformation(q, p=(0, 0, 0)) -> str:
    """The inverse of :func:`parse_transformation`."""
    q = np.asarray(q, float).reshape(3, 3)
    axes = []
    for column in range(3):
        text = ""
        for row, name in enumerate("abc"):
            value = q[row, column]
            if abs(value) < 1e-9:
                continue
            size = "" if abs(abs(value) - 1) < 1e-9 else _fraction(abs(value))
            text += ("-" if value < 0 else "+" if text else "") + size + name
        axes.append(text or "0")
    out = ",".join(axes)
    if np.abs(np.asarray(p, float)).max() > 1e-9:
        out += ";" + ",".join(_fraction(v) for v in p)
    return out
