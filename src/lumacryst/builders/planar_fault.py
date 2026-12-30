"""Stacking faults inserted into a crystal by changing its stacking sequence (R54).

Close-packed planes sit in one of three sites, A, B or C, each shifted from the last
by the same in-plane vector s or by -s. Write the stacking as the sign of each step:
fcc {111} is + + + (ABCABC), hcp (0001) is + - + - (ABAB). A plane is fcc-like when
the steps on both sides of it have the same sign and hcp-like when they differ, so a
fault is a change in the signs:

- fcc **intrinsic** fault (a plane taken out, ...ABCA|BCA...): one step reversed;
- fcc **extrinsic** fault (a plane put in, ...ABCACBCA...): two steps reversed;
- fcc **twin boundary**: every step reversed from the fault on (the stacking runs
  the other way); in a periodic cell the reversal must end, so the cell holds two
  twin boundaries, half a cell apart;
- **n layers of hcp stacking** in fcc: n steps alternating from the fault on;
- hcp **I1** (...ABABCBCB...), **I2** (...ABABCACA...) and **E** (...ABABCABAB...):
  one, two and three fcc-like planes, as runs of two, three and four steps of one
  sign.

The atoms of each plane are moved sideways, as a whole, into the site the new
sequence gives them; no plane is added or taken away (an intrinsic fault and a
missing plane are the same stacking). In a periodic cell the top plane must be
followed by the image of the bottom one in the site the stacking calls for, so the
cell's c vector is tilted by the in-plane difference, as the tilted-cell method of
R33 does: every cell then holds exactly the faults asked for and nothing at its
edge. In a slab the cell stays upright and vacuum is added.

The fault energy per area is (E - N e_bulk) / (n A), with n the faults per cell and
A the cell's cross-section. Unrelaxed, the intrinsic fault's is gamma of the R33
gamma line at the stable-fault displacement.

Written from the stacking rules (Hirth and Lothe, *Theory of Dislocations*,
chapters 10 and 11, for fcc and hcp faults), not from another program.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from lumacryst.builders.stacking_fault import FaultError, _primitive, fault_cell

FCC_KINDS = ("intrinsic", "extrinsic", "twin", "hcp")
HCP_KINDS = ("I1", "I2", "E")
LABELS = {
    "intrinsic": "Intrinsic stacking fault",
    "extrinsic": "Extrinsic stacking fault",
    "twin": "Twin boundary",
    "hcp": "Layers of hcp stacking",
    "I1": "I1 (one fcc-like plane)",
    "I2": "I2 (two fcc-like planes)",
    "E": "E, extrinsic (three fcc-like planes)",
}


@dataclass
class StackingReport:
    kind: str
    lattice: str  # "fcc" or "hcp"
    stacking: str  # the sequence of sites, bottom to top
    layers: int
    faults: int  # per cell
    area: float  # Å², the cell's cross-section
    slab: bool
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        where = "a slab" if self.slab else "a periodic cell"
        many = "" if self.faults == 1 else f" ({self.faults} in the cell)"
        return (f"{LABELS[self.kind]}{many} in {where} of {self.layers} {self.lattice} "
                f"planes: {self.stacking}")  # fmt: skip


NEEDS = (
    "stacking faults are built in an fcc crystal (on {111}) or an hcp one (on the "
    "basal plane) of one element. For an alloy, build the fault in the pure crystal, "
    "then set the elements (SQS or Point Defects)"
)


def _lattice_of(crystal) -> tuple[str, tuple[int, int, int]]:
    """fcc (Fm-3m, one atom in the primitive cell) or hcp (P6_3/mmc, two), by spglib.
    bcc and simple cubic also have one atom, and bcc {111} planes also stack ABC, but
    they are not close-packed, so the space group decides."""
    import warnings

    import spglib

    primitive = _primitive(crystal)
    elements = set(primitive.get_chemical_symbols())
    if len(elements) > 1 or len(primitive) > 2:
        raise FaultError(NEEDS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data = spglib.get_symmetry_dataset(
            (primitive.cell.array, primitive.get_scaled_positions(), primitive.numbers),
            symprec=1e-3,
        )  # fmt: skip
    number = getattr(data, "number", None) if data is not None else None
    if len(elements) == 1 and len(primitive) == 1 and number == 225:
        return "fcc", (1, 1, 1)
    if len(elements) == 1 and len(primitive) == 2 and number == 194:
        return "hcp", (0, 0, 1)
    raise FaultError(NEEDS)


def _layers(atoms, spacing_hint: float) -> list[np.ndarray]:
    z = atoms.positions[:, 2]
    order = np.argsort(z, kind="stable")
    groups, current = [], [order[0]]
    for i, j in pairwise(order):
        if z[j] - z[i] > 0.4 * spacing_hint:
            groups.append(np.array(current))
            current = []
        current.append(j)
    groups.append(np.array(current))
    return groups


def _reduce(v: np.ndarray) -> np.ndarray:
    return v - np.round(v)


def _steps(kind: str, lattice: str, n: int, at: int, hcp_layers: int) -> list[int]:
    """The sign of each of the n - 1 steps between n planes, the fault at plane ``at``."""
    if lattice == "fcc":
        sigma = [1] * (n - 1)
        if kind == "intrinsic":
            sigma[at] = -1
        elif kind == "extrinsic":
            sigma[at] = sigma[at + 1] = -1
        elif kind == "twin":
            sigma[at:] = [-1] * (n - 1 - at)
        elif kind == "hcp":
            for k in range(hcp_layers):
                sigma[at + k] = -1 if k % 2 == 0 else 1
            last = sigma[at + hcp_layers - 1]
            sigma[at + hcp_layers :] = [last] * (n - 1 - at - hcp_layers)
        return sigma
    sigma = [1 if k % 2 == 0 else -1 for k in range(n - 1)]  # hcp: + - + -
    run = {"I1": 2, "I2": 3, "E": 4}[kind]
    previous = sigma[at - 1]
    for k in range(run - 1):
        sigma[at + k] = previous
    for k in range(at + run - 1, n - 1):
        sigma[k] = -sigma[k - 1]
    return sigma


def _continues(lattice: str, before: int, after: int) -> bool:
    """Whether a step ``after`` following ``before`` is the perfect crystal's."""
    return after == before if lattice == "fcc" else after == -before


def insert_fault(crystal, kind: str = "intrinsic", layers: int = 12, hcp_layers: int = 2,
                 position: float = 0.5, slab: bool = False, vacuum: float = 15.0,
                 repeat: tuple[int, int] = (1, 1)):  # fmt: skip
    """``crystal`` cut with the close-packed planes normal to z and a stacking fault
    of ``kind`` put into the sequence at the fraction ``position`` of the height.

    fcc kinds: "intrinsic", "extrinsic", "twin", "hcp" (``hcp_layers`` planes of hcp
    stacking); hcp kinds: "I1", "I2", "E". ``layers`` is the least number of planes;
    ``slab`` adds ``vacuum`` instead of tilting the cell. Returns (atoms, report)."""
    lattice, plane = _lattice_of(crystal)
    allowed = FCC_KINDS if lattice == "fcc" else HCP_KINDS
    if kind not in allowed:
        raise FaultError(f"an {lattice} crystal takes these faults: {', '.join(allowed)}")
    if lattice == "fcc" and kind == "hcp" and not 1 <= int(hcp_layers) <= 12:
        raise FaultError("between 1 and 12 planes of hcp stacking")
    run = {"intrinsic": 2, "extrinsic": 3, "twin": 2, "hcp": int(hcp_layers) + 1,
           "I1": 3, "I2": 4, "E": 5}[kind]  # fmt: skip
    least = 2 * run + 4  # perfect crystal on both sides of the fault
    atoms = fault_cell(crystal, plane, max(int(layers), least))
    cell = atoms.cell.array
    a, b, height = cell[0], cell[1], float(cell[2, 2])
    groups = _layers(atoms, height / len(atoms))
    n = len(groups)
    spacing = height / n
    if any(len(g) != len(groups[0]) for g in groups):
        raise FaultError("the planes of this crystal do not all hold the same atoms")
    plane_basis = np.array([a[:2], b[:2]])
    offsets = np.array([np.linalg.solve(plane_basis.T, atoms.positions[g[0], :2]) for g in groups])
    s = _reduce(offsets[1] - offsets[0])
    found = []
    for k in range(n - 1):
        step = _reduce(offsets[k + 1] - offsets[k])
        if np.allclose(step, s, atol=1e-4):
            found.append(1)
        elif np.allclose(step, -s, atol=1e-4):
            found.append(-1)
        else:
            raise FaultError("these planes are not close-packed (three sites A, B, C)")
    at = int(np.clip(round(float(position) * (n - 1)), run, n - 1 - run))
    sigma = _steps(kind, lattice, n, at, int(hcp_layers))
    twins = kind == "twin" or (kind == "hcp" and int(hcp_layers) % 2 == 1)
    keep = n
    if not slab and not twins:
        # the image of the bottom plane must carry on the top's stacking
        for drop in range(0, 3):
            m = n - drop
            wrap = sigma[m - 2] if lattice == "fcc" else -sigma[m - 2]
            if _continues(lattice, wrap, sigma[0]):
                keep = m
                break
        else:
            raise FaultError("no periodic cell found for this fault; try a slab")
    sigma = sigma[: keep - 1]
    groups = groups[:keep]
    atoms = atoms[np.concatenate(groups)]
    sizes = np.cumsum([0] + [len(g) for g in groups])
    target = [offsets[0]]
    for step in sigma:
        target.append(target[-1] + step * s)
    positions = atoms.positions.copy()
    for k in range(keep):
        shift = _reduce(target[k] - offsets[k]) @ np.array([a, b])
        positions[sizes[k] : sizes[k + 1]] += shift
    atoms.set_positions(positions)
    height = spacing * keep
    notes = []
    if slab:
        new = np.array([a, b, [0.0, 0.0, height + float(vacuum)]])
        atoms.set_cell(new, scale_atoms=False)
        atoms.positions[:, 2] += float(vacuum) / 2
        atoms.pbc = (True, True, False)
        faults = 1
    else:
        wrap = sigma[-1] if lattice == "fcc" else -sigma[-1]
        if twins:
            wrap = sigma[-1]
        tilt = _reduce(target[-1] + wrap * s - target[0]) @ np.array([a, b])
        atoms.set_cell(np.array([a, b, [tilt[0], tilt[1], height]]), scale_atoms=False)
        faults = 2 if twins else 1
        if twins:
            notes.append("A periodic cell needs a second boundary where the stacking turns "
                         "back: it sits at the bottom of the cell, half a cell from the first. "
                         "For one boundary, build a slab")  # fmt: skip
        if np.linalg.norm(tilt) > 1e-6:
            notes.append("The cell is tilted so that its periodic image carries on the "
                         "stacking: every cell holds only the faults asked for")  # fmt: skip
    atoms.wrap()
    letters = np.cumsum([0, *sigma]) % 3
    stacking = "".join("ABC"[k] for k in letters)
    rx, ry = (max(1, int(r)) for r in repeat)
    if (rx, ry) != (1, 1):
        atoms = atoms.repeat((rx, ry, 1))
    area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    if keep != n:
        notes.append(f"{n - keep} plane(s) left out so that the cell is periodic")
    report = StackingReport(kind, lattice, stacking, keep, faults, area, slab, notes)
    return atoms, report


def slide_path(crystal, fractions, layers: int = 12) -> tuple[list, str]:
    """Frames of one half of the crystal sliding over the other to a stacking fault (R60).

    The slide is the Shockley partial, the shortest in-plane vector that takes a
    close-packed plane from its site to the third one: 0 of it is the perfect crystal
    and 1 the fault a dislocation leaves behind, the intrinsic one in fcc and I2 in hcp.
    Between them lies the generalised stacking-fault path, whose top is the unstable
    fault. The cell's c vector goes along, so each frame holds that one shifted plane and
    nothing at its edge. Returns (frames, the kind of fault at 1)."""
    lattice, plane = _lattice_of(crystal)
    perfect = fault_cell(crystal, plane, max(int(layers), 6))
    cell = perfect.cell.array
    groups = _layers(perfect, cell[2, 2] / len(perfect))
    at = len(groups) // 2 - 1
    first, second = (perfect.positions[groups[k][0], :2] for k in (at, at + 1))
    # the plane above the cut goes on in the same direction it already stepped: A to B,
    # then B to C, never back over A
    images = [second - first + i * cell[0, :2] + j * cell[1, :2]
              for i in range(-2, 3) for j in range(-2, 3)]  # fmt: skip
    partial = np.append(min(images, key=np.linalg.norm), 0.0)
    above = np.concatenate(groups[at + 1 :])
    frames = []
    for fraction in fractions:
        atoms = perfect.copy()
        atoms.positions[above] += float(fraction) * partial
        tilted = cell.copy()
        tilted[2] += float(fraction) * partial
        atoms.set_cell(tilted, scale_atoms=False)
        atoms.wrap()
        frames.append(atoms)
    return frames, "intrinsic" if lattice == "fcc" else "I2"
