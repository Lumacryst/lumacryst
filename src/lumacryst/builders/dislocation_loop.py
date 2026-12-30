"""Prismatic dislocation loops: a disc of crystal planes taken out or put in (R53).

**fcc: Frank loops.** A disc of one {111} plane is taken out (a vacancy loop) or an
extra disc of one {111} plane is put in (an interstitial loop). The planes either
side close up on it (or open round it) by one plane spacing, so the loop that bounds
the disc is a Frank partial with b = ⅓<111>, normal to the disc. It is sessile, and
the disc is a stacking fault: intrinsic for a vacancy loop (…ABC|BCA…), extrinsic
for an interstitial loop, whose extra plane sits in the third site (…AB C AB…, with
C neither A nor B), the only one that keeps it close-packed.

**bcc: perfect prismatic loops**, ½<111> on {111} and <100> on {100}. Here b is a
lattice vector, so k planes are taken out or put in, with k the number of planes
whose spacings add up to |b| (three {111} planes for ½<111>, two {100} planes for
<100>). The crystal either side then meets in perfect register, and no fault is
left: the loop is the only defect.

The planes round the disc are moved by the displacement of the loop's Volterra
cut, u = b Ω / (4π), with Ω the solid angle the loop subtends at each atom (Hirth
and Lothe, *Theory of Dislocations*, eq. 4-22, its first term). This term carries the
jump of b across the disc, so the disc closes or opens by exactly one Burgers vector
and the field falls off away from it. Heights are measured from the planes that face
the cut, not from the cut itself, so that those planes close up (or open) by the
whole b/2 inside the disc, as the atoms of a real loop do. The other terms of the
isotropic solution, smaller by about 1/(8π(1-nu)) of it, are left to the relaxation.
The loop is built to be relaxed with a potential: the atoms near the rim start close to their
places, not at them. Ω is summed over triangles from the loop's centre (Van
Oosterom and Strackee, *IEEE Trans. Biomed. Eng.* **30**, 125 (1983)), and taken
in a periodic cell by the minimum image from the loop's centre, so the cell should
be several radii across.

Written from those sources, not from another program.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.builders.crystals import BuildError

SEGMENTS = 120


@dataclass
class LoopReport:
    kind: str  # "vacancy" or "interstitial"
    lattice: str  # "fcc" or "bcc"
    burgers: str  # e.g. "⅓[1 1 1]"
    burgers_length: float  # Å
    plane: tuple[int, int, int]
    radius: float
    planes: int  # planes taken out or put in
    removed: int
    added: int
    fault: str  # "intrinsic", "extrinsic" or "" for a perfect loop
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        h, k, l = self.plane  # noqa: E741
        what = "Frank" if self.lattice == "fcc" else "prismatic"
        atoms = f"{self.removed} atoms taken out" if self.removed else f"{self.added} atoms put in"
        fault = f", {self.fault} stacking fault inside" if self.fault else ", no fault inside"
        return (f"{self.kind.capitalize()} {what} loop on ({h} {k} {l}), b = {self.burgers}, "
                f"r = {self.radius:g} Å: {atoms}{fault}")  # fmt: skip


def _crystal_of(atoms) -> tuple[str, float, np.ndarray]:
    """("fcc" or "bcc", conventional a, primitive lattice vectors) by spglib."""
    import warnings

    import spglib

    from lumacryst.core.unit_cell import for_symmetry

    atoms = for_symmetry(atoms)
    data = primitive = None
    if atoms is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
            data = spglib.get_symmetry_dataset(cell, symprec=1e-3)
            primitive = spglib.find_primitive(cell, symprec=1e-3)
    number = getattr(data, "number", None) if data is not None else None
    one = atoms is not None and len(set(atoms.get_chemical_symbols())) == 1
    if primitive is None or not one or number not in (225, 229) or len(primitive[1]) != 1:
        raise BuildError(
            "dislocation loops are built in a perfect fcc or bcc crystal of one element "
            "(a supercell several loop radii across). For an alloy, build the loop in the "
            "pure crystal, then set the elements"
        )
    lattice = primitive[0]
    volume = abs(np.linalg.det(lattice))
    if number == 225:
        return "fcc", float((4 * volume) ** (1 / 3)), lattice
    return "bcc", float((2 * volume) ** (1 / 3)), lattice


def _along(lattice: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """The shortest lattice vector along ``normal`` (either sign), or None."""
    span = np.arange(-6, 7)
    grid = np.stack(np.meshgrid(span, span, span, indexing="ij"), -1).reshape(-1, 3)
    vectors = grid @ lattice
    lengths = np.linalg.norm(vectors, axis=1)
    ok = (lengths > 1e-6) & (np.abs(vectors @ normal) > lengths * (1 - 1e-6))
    if not ok.any():
        return None
    v = vectors[ok][np.argmin(lengths[ok])]
    return v if v @ normal > 0 else -v


def _layers(heights: np.ndarray) -> tuple[np.ndarray, float]:
    """The distinct plane heights (sorted) and their spacing."""
    levels = np.unique(np.round(np.sort(heights), 2))
    merged = [levels[0]]
    for h in levels[1:]:
        if h - merged[-1] > 0.1:
            merged.append(h)
    merged = np.asarray(merged)
    if len(merged) < 3:
        raise BuildError("the crystal is too thin across the loop's plane")
    return merged, float(np.median(np.diff(merged)))


def solid_angle(points: np.ndarray, centre: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """The solid angle the closed polygon ``ring`` (M, 3) subtends at each of
    ``points`` (N, 3), summed over the triangles (centre, ring[i], ring[i+1])."""
    out = np.zeros(len(points))
    nxt = np.roll(ring, -1, axis=0)
    for start in range(0, len(points), 4096):
        p = points[start : start + 4096, None, :]
        a = centre[None, None, :] - p
        b = ring[None, :, :] - p
        c = nxt[None, :, :] - p
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        triple = np.einsum("nmk,nmk->nm", a, np.cross(b, c))
        below = (la * lb * lc + np.einsum("nmk,nmk->nm", a, b) * lc
                 + np.einsum("nmk,nmk->nm", a, c) * lb
                 + np.einsum("nmk,nmk->nm", b, c) * la)  # fmt: skip
        out[start : start + 4096] = 2 * np.arctan2(triple, below).sum(axis=1)
    return out


def closest_pair(atoms, a: float) -> float:
    """The shortest distance between two atoms, from a neighbour list (no N² matrix)."""
    from lumacryst.core.neighbors import neighbor_list

    d = neighbor_list("d", atoms, 0.9 * a)
    return float(d.min()) if len(d) else float("inf")


def build_loop(atoms, plane=(1, 1, 1), radius: float = 10.0, kind: str = "vacancy",
               centre=(0.5, 0.5, 0.5)):  # fmt: skip
    """``atoms`` (a perfect fcc or bcc supercell) with a prismatic loop of ``radius``
    (Å) on ``plane`` (h k l, in the cell's own axes) about ``centre`` (fractional).

    ``kind`` is "vacancy" (planes taken out) or "interstitial" (put in).
    Returns (atoms, report)."""
    from ase import Atoms

    if kind not in ("vacancy", "interstitial"):
        raise BuildError("a loop is a vacancy loop or an interstitial loop")
    hkl = tuple(int(v) for v in plane)
    if hkl == (0, 0, 0):
        raise BuildError("the loop's plane needs a non-zero (h k l)")
    if radius <= 0:
        raise BuildError("the radius must be positive")
    if not atoms.pbc.all():
        raise BuildError("a loop is built in a periodic crystal")
    lattice, a, primitive = _crystal_of(atoms)
    cell = atoms.cell.array
    normal = np.asarray(hkl, float) @ np.linalg.inv(cell).T
    normal /= np.linalg.norm(normal)
    centre_xyz = np.asarray(centre, float) @ cell
    positions = atoms.positions
    offsets = positions - centre_xyz
    frac = np.linalg.solve(cell.T, offsets.T).T
    offsets = (frac - np.round(frac)) @ cell  # minimum image from the centre
    heights = offsets @ normal
    radial = np.linalg.norm(offsets - np.outer(heights, normal), axis=1)
    levels, spacing = _layers(heights[radial < radius + 3 * a])
    vector = _along(primitive, normal)
    if lattice == "fcc":
        if vector is None or not np.isclose(spacing, a / np.sqrt(3), atol=0.05):
            raise BuildError("an fcc Frank loop lies on a {111} plane, e.g. (1 1 1)")
        length, planes, fault = spacing, 1, ("intrinsic" if kind == "vacancy" else "extrinsic")
    else:
        if vector is None:
            raise BuildError("no lattice vector lies along that plane's normal")
        length = float(np.linalg.norm(vector))
        planes = round(length / spacing)
        if not np.isclose(planes * spacing, length, atol=0.05) or planes > 6:
            raise BuildError("the planes there do not add up to a lattice vector")
        fault = ""
    # the cut: a plane through the middle of the planes taken out, or between two
    # planes for planes put in
    nearest = levels[np.argmin(np.abs(levels))]
    if kind == "vacancy" and planes % 2 == 1:
        cut = nearest
    else:
        below = levels[levels <= 0].max() if (levels <= 0).any() else nearest - spacing
        cut = below + spacing / 2 if kind == "interstitial" or planes % 2 == 0 else below
    span = planes * spacing
    rel = heights - cut
    in_disc = radial < radius
    if radius > 0.45 * min(np.linalg.norm(np.cross(cell[i], cell[j])) / np.linalg.norm(cell[k])
                           for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))):  # fmt: skip
        raise BuildError("the loop is too large for the cell: make the supercell bigger "
                         "(several loop radii across)")  # fmt: skip
    removed, added = 0, 0
    keep = np.ones(len(atoms), bool)
    new_positions = np.zeros((0, 3))
    if kind == "vacancy":
        keep = ~(in_disc & (np.abs(rel) < span / 2 - 0.05 * spacing))
        removed = int((~keep).sum())
        sign = -1.0
    else:
        sign = 1.0
        if lattice == "fcc":
            # the extra plane in the third site: X below and Y above give Z = 2X - Y
            lower = in_disc & (np.abs(rel + spacing / 2) < 0.25 * spacing)
            upper = np.abs(rel - spacing / 2) < 0.25 * spacing
            if not lower.any() or not upper.any():
                raise BuildError("could not find the planes either side of the loop")
            x0 = offsets[np.flatnonzero(lower)[0]]
            flat = offsets[upper] - np.outer(heights[upper], normal)
            x_flat = x0 - (x0 @ normal) * normal
            y_flat = flat[np.argmin(np.linalg.norm(flat - x_flat, axis=1))]
            shift = x_flat - y_flat
            new_positions = offsets[lower] + shift + (spacing / 2) * normal
        else:
            # k planes of the crystal above the cut, carried down by b/2 into the gap
            slab = in_disc & (rel > 0) & (rel < span - 0.05 * spacing)
            new_positions = offsets[slab] - (span / 2) * normal
        added = len(new_positions)
    # the Volterra field round the loop
    disc_centre = cut * normal
    e1 = np.cross(normal, [1.0, 0.0, 0.0])
    if np.linalg.norm(e1) < 0.1:
        e1 = np.cross(normal, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    turns = np.linspace(0, 2 * np.pi, SEGMENTS, endpoint=False)
    ring = disc_centre + radius * (np.outer(np.cos(turns), e1) + np.outer(np.sin(turns), e2))
    probe = solid_angle((disc_centre + 0.01 * normal)[None, :], disc_centre, ring)[0]
    burgers = sign * span * np.sign(probe) * normal
    kept = offsets[keep]
    # heights measured from the planes that face the cut, so that those planes close
    # up (or open) by the whole b/2 inside the disc, as the atoms do, rather than by
    # the part of it the continuum field gives one spacing away from the cut
    facing = span / 2 + spacing / 2 if kind == "vacancy" else spacing / 2
    h = rel[keep]
    lifted = np.sign(h) * np.maximum(np.abs(h) - (facing - 0.05 * spacing), 0.025 * spacing)
    lifted[np.abs(h) < 1e-9] = 0.0
    probe_points = kept + np.outer(lifted - h, normal)
    omega = solid_angle(probe_points, disc_centre, ring)
    moved = kept + np.outer(omega / (4 * np.pi), burgers)
    if kind == "interstitial":
        moved = np.vstack([moved, new_positions])
    symbols = [atoms.get_chemical_symbols()[0]] * len(moved)
    out = Atoms(symbols=symbols, positions=moved + centre_xyz, cell=cell, pbc=True)
    out.wrap()
    notes = ["Relax the loop with a potential before analysing it: the atoms at the rim "
             "start near their places, not at them"]  # fmt: skip
    closest = closest_pair(out, a)
    if closest < 0.6 * a / np.sqrt(2):
        notes.append(f"The closest pair is {closest:.2f} Å apart (at the rim)")
    if lattice == "fcc":
        text = "⅓<1 1 1>"
    elif np.isclose(length, a * np.sqrt(3) / 2, atol=0.02):
        text = "½<1 1 1>"
    elif np.isclose(length, a, atol=0.02):
        text = "<1 0 0>"
    else:
        text = f"{length:.3f} Å along the normal"
        notes.append("The usual bcc loops are ½<111> on {111} and <100> on {100}")
    report = LoopReport(kind, lattice, text, length, hkl, float(radius), planes, removed,
                        added, fault, notes)  # fmt: skip
    return out, report
