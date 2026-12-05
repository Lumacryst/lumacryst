"""Periodic display (E03): which atom images to draw and how to draw their bonds.

The structure itself is never changed. A *display instance* is an atom drawn at
``position = p_atom + (w_atom + n) · cell``, where ``w_atom`` wraps the atom into
the unit cell along periodic directions and ``n`` is an integer image offset.

* **Boundary atoms**: atoms on cell faces, edges and corners are also drawn at the
  equivalent positions on the opposite side (as VESTA does).
* **Repeat images**: show ``na × nb × nc`` cells.
* **Bonded neighbours**: add the images bonded to a displayed atom across the
  boundary, then complete molecules along non-metal–non-metal bonds, so
  molecules and adsorbates appear whole while metal lattices do not grow.

Bonds between two displayed instances are drawn as full two-colour cylinders;
bonds to images that are not displayed become half-bonds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.bonding import NON_METALS
from lumacryst.core.data import Bonds, Structure

HOME, IMAGE, NEIGHBOUR = 0, 1, 2
_FRAC_EPS = 1e-3  # boundary tolerance in fractional coordinates
_OFFSET_BASE = 64  # image offsets are encoded in [-32, 31] per axis


@dataclass
class DisplayAtoms:
    atom: np.ndarray  # (M,) index into the structure
    offset: np.ndarray  # (M, 3) image offset n (on top of the wrap shift)
    positions: np.ndarray  # (M, 3) Cartesian
    kind: np.ndarray  # (M,) HOME / IMAGE / NEIGHBOUR


@dataclass
class DisplayBonds:
    full: np.ndarray  # (F, 2) pairs of display indices
    half: np.ndarray  # (H,) display index of the atom with a half-bond
    half_end: np.ndarray  # (H, 3) where the half-bond ends (the bond midpoint)
    #: Kind of each drawn bond (0 covalent, 1 hydrogen bond); empty = all covalent.
    full_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
    half_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))

    def kinds(self, which: str) -> np.ndarray:
        """``full_kind`` or ``half_kind``, zeros when they were not recorded."""
        n = len(self.full) if which == "full" else len(self.half)
        k = self.full_kind if which == "full" else self.half_kind
        return np.asarray(k, np.int8) if len(k) == n else np.zeros(n, np.int8)


def _wrap_shift(structure: Structure) -> tuple[np.ndarray, np.ndarray]:
    """Integer shift that moves each atom into [0, 1) along periodic directions,
    and the wrapped fractional coordinates."""
    n = len(structure)
    if not structure.has_cell:
        return np.zeros((n, 3), np.int64), np.zeros((n, 3))
    frac = np.linalg.solve(structure.cell.T, structure.positions.T).T
    pbc = np.array(structure.pbc)
    w = np.where(pbc, -np.floor(frac + 1e-6), 0.0).astype(np.int64)
    return w, frac + w


def _encode(atom: np.ndarray, offset: np.ndarray) -> np.ndarray:
    o = offset + _OFFSET_BASE // 2
    return (
        (atom.astype(np.int64) * _OFFSET_BASE + o[:, 0]) * _OFFSET_BASE + o[:, 1]
    ) * _OFFSET_BASE + o[:, 2]


def _directed_bonds(bonds: Bonds | None, n_atoms: int):
    """Both directions of every bond, grouped by source atom (CSR layout)."""
    if bonds is None or len(bonds) == 0:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros((0, 3), np.int64), np.zeros(n_atoms + 1, np.int64), z
    i, j = bonds.pairs[:, 0], bonds.pairs[:, 1]
    src = np.concatenate([i, j])
    dst = np.concatenate([j, i])
    shift = np.concatenate([bonds.offsets, -bonds.offsets])
    which = np.tile(np.arange(len(i)), 2)
    order = np.argsort(src, kind="stable")
    src, dst, shift, which = src[order], dst[order], shift[order], which[order]
    starts = np.zeros(n_atoms + 1, np.int64)
    np.cumsum(np.bincount(src, minlength=n_atoms), out=starts[1:])
    return src, dst, shift, starts, which


def _edges(inst_atom, inst_off, w, dst, shift, starts, which):
    """For every displayed instance, every bond: (source instance, partner atom,
    partner offset, index of the bond it comes from)."""
    counts = starts[inst_atom + 1] - starts[inst_atom]
    total = int(counts.sum())
    if total == 0:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros((0, 3), np.int64), z
    src_inst = np.repeat(np.arange(len(inst_atom)), counts)
    first = np.repeat(starts[inst_atom], counts)
    pos_in_list = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    b = first + pos_in_list
    partner = dst[b]
    a = inst_atom[src_inst]
    partner_off = shift[b] + w[a] + inst_off[src_inst] - w[partner]
    return src_inst, partner, partner_off, which[b]


def drawing_range(repeat, lo=None, hi=None, pbc=None) -> tuple[np.ndarray, np.ndarray]:
    """The fractional box to draw, as (lo, hi) in units of the cell (E03).

    Without a range of its own, a structure is drawn from the origin to its repeat
    count, which is what it has always done; a range given by the user replaces that,
    and may be fractional or start before the origin, as VESTA's boundary does.
    """
    pbc = np.ones(3, bool) if pbc is None else np.asarray(pbc, bool)
    reps = np.where(pbc, np.maximum(np.asarray(repeat, int), 1), 1)
    low = np.zeros(3) if lo is None else np.asarray(lo, float)
    high = reps.astype(float) if hi is None else np.asarray(hi, float)
    if lo is None and hi is None:
        return low, high
    high = np.maximum(high, low)
    return np.where(pbc, low, 0.0), np.where(pbc, high, 0.0)


def periodic_display(
    structure: Structure,
    bonds: Bonds | None,
    boundary: bool = True,
    repeat: tuple[int, int, int] = (1, 1, 1),
    complete_bonds: bool = False,
    range_lo=None,
    range_hi=None,
) -> tuple[DisplayAtoms, DisplayBonds]:
    n = len(structure)
    w, fw = _wrap_shift(structure)
    pbc = np.array(structure.pbc) if structure.has_cell else np.zeros(3, bool)
    cell = structure.cell if structure.has_cell else np.eye(3)
    lo, hi_f = drawing_range(repeat, range_lo, range_hi, pbc)

    # --- images inside the drawing range (inclusive of its faces when boundary is on)
    ranges = [range(int(np.floor(a)) - 1, int(np.ceil(b)) + 1) if p else range(0, 1)
              for p, a, b in zip(pbc, lo, hi_f, strict=True)]  # fmt: skip
    atoms, offsets, kinds = [], [], []
    for na in ranges[0]:
        for nb in ranges[1]:
            for nc in ranges[2]:
                off = np.array([na, nb, nc])
                f = fw + off
                # the near face is always included (those are the home atoms); the
                # far face only when boundary atoms are being drawn
                edge = _FRAC_EPS if boundary else -_FRAC_EPS
                inside = np.all(~pbc | ((f >= lo - _FRAC_EPS) & (f <= hi_f + edge)), axis=1)
                idx = np.flatnonzero(inside)
                if len(idx):
                    atoms.append(idx)
                    offsets.append(np.tile(off, (len(idx), 1)))
                    kinds.append(np.full(len(idx), HOME if not off.any() else IMAGE, np.int8))
    inst_atom = np.concatenate(atoms) if atoms else np.zeros(0, np.int64)
    inst_off = np.concatenate(offsets) if offsets else np.zeros((0, 3), np.int64)
    inst_kind = np.concatenate(kinds) if kinds else np.zeros(0, np.int8)
    # Home instances first, so display index == atom index for them when all fit.
    order = np.lexsort((inst_atom, inst_kind))
    inst_atom, inst_off, inst_kind = inst_atom[order], inst_off[order], inst_kind[order]

    _src, dst, shift, starts, which = _directed_bonds(bonds, n)

    # --- bonded neighbours across the boundary: one shell, then whole molecules
    # (keep following bonds between two non-metal atoms, e.g. C–O in CO), without
    # growing metal or ionic lattices outwards.
    if complete_bonds and len(dst):
        nonmetal = np.isin(np.asarray(structure.numbers), list(NON_METALS))
        frontier = np.ones(len(inst_atom), bool)  # instances whose bonds to follow
        for shell in range(64):
            keys = _encode(inst_atom, inst_off)
            s_inst, p_atom, p_off, b_index = _edges(
                inst_atom, inst_off, w, dst, shift, starts, which
            )
            follow = frontier[s_inst]
            if shell > 0:  # beyond the first shell only molecule-internal bonds
                follow &= nonmetal[inst_atom[s_inst]] & nonmetal[p_atom]
            pk = _encode(p_atom, p_off)
            missing = follow & ~np.isin(pk, keys)
            if not missing.any():
                break
            new_keys, first = np.unique(pk[missing], return_index=True)
            inst_atom = np.concatenate([inst_atom, p_atom[missing][first]])
            inst_off = np.concatenate([inst_off, p_off[missing][first]])
            inst_kind = np.concatenate([inst_kind, np.full(len(new_keys), NEIGHBOUR, np.int8)])
            frontier = np.concatenate([np.zeros(len(frontier), bool), np.ones(len(new_keys), bool)])

    positions = structure.positions[inst_atom] + (w[inst_atom] + inst_off) @ cell
    display = DisplayAtoms(inst_atom, inst_off, positions, inst_kind)

    # --- bonds between displayed instances
    keys = _encode(inst_atom, inst_off)
    sorter = np.argsort(keys)
    s_inst, p_atom, p_off, b_index = _edges(inst_atom, inst_off, w, dst, shift, starts, which)
    if len(s_inst) == 0:
        empty = np.zeros((0, 2), np.int64)
        return display, DisplayBonds(empty, np.zeros(0, np.int64), np.zeros((0, 3)))
    pk = _encode(p_atom, p_off)
    loc = np.searchsorted(keys, pk, sorter=sorter)
    loc = np.clip(loc, 0, len(keys) - 1)
    found = keys[sorter[loc]] == pk
    p_inst = np.where(found, sorter[loc], -1)

    full_mask = found & (s_inst < p_inst)
    full = np.stack([s_inst[full_mask], p_inst[full_mask]], axis=1)
    kind = bonds.kind if bonds is not None else np.zeros(0, np.int8)
    # Half-bonds for partners not drawn (neighbour-shell atoms get none, to avoid stubs).
    half_mask = ~found & (inst_kind[s_inst] != NEIGHBOUR)
    half = s_inst[half_mask]
    partner_pos = (
        structure.positions[p_atom[half_mask]] + (w[p_atom[half_mask]] + p_off[half_mask]) @ cell
    )
    half_end = (positions[half] + partner_pos) / 2
    return display, DisplayBonds(full, half, half_end, kind[b_index[full_mask]],
                                 kind[b_index[half_mask]])  # fmt: skip
