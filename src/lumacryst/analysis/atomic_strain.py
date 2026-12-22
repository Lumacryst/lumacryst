"""Atomic strain (M05): the local deformation round each atom between two states.

For atom *i*, the vectors to its neighbours within a cutoff in the reference,
**d₀**, and the same vectors now, **d**, are related by the best-fitting affine map

    F = (Σ d d₀ᵀ)(Σ d₀ d₀ᵀ)⁻¹

(Falk & Langer, Phys. Rev. E 57, 7192 (1998); Shimizu, Ogata & Li, Mater. Trans. 48,
2923 (2007)). From F come the Green–Lagrange strain E = ½(FᵀF − I), its von Mises
shear invariant

    η = √(E_xy² + E_xz² + E_yz² + ((E_xx−E_yy)² + (E_xx−E_zz)² + (E_yy−E_zz)²)/6),

the volumetric strain (E_xx + E_yy + E_zz)/3, and the non-affine residual

    D²_min = Σ |d − F d₀|²,

which is what picks out shear transformation zones in a glass and the core of a
dislocation in a crystal, where no affine map fits.

Neighbours are found once, in the reference, so an atom keeps the same neighbours
however far the structure has moved. Periodic boundaries are followed through the
reference's image offsets carried to the current cell, and atoms that crossed a
boundary between the two states are unwrapped first (a move of more than half a
cell between the two is not something this can follow, and is reported). An atom
with fewer than three neighbours, or with neighbours all in one plane, has no
three-dimensional F; it is marked invalid rather than given a number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Fewer neighbours than this, and F is not determined.
MIN_NEIGHBOURS = 3


class StrainError(ValueError):
    """The two states cannot be compared."""


@dataclass
class AtomicStrain:
    """Per-atom results; arrays have one entry per atom."""

    shear: np.ndarray  # von Mises shear strain η
    volumetric: np.ndarray  # (E_xx + E_yy + E_zz) / 3
    d2min: np.ndarray  # Å²
    strain: np.ndarray  # (N, 3, 3) Green–Lagrange
    deformation: np.ndarray  # (N, 3, 3) F
    neighbours: np.ndarray  # count per atom
    valid: np.ndarray  # bool: F was determined
    cutoff: float = 0.0
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        ok = self.valid
        n_bad = int((~ok).sum())
        lines = [f"cutoff {self.cutoff:g} Å, {int(ok.sum())} atoms with a strain"]
        if n_bad:
            lines[0] += f", {n_bad} without (fewer than {MIN_NEIGHBOURS} neighbours or flat)"
        if ok.any():
            lines += [
                f"shear strain η: mean {self.shear[ok].mean():.4f}, largest "
                f"{self.shear[ok].max():.4f}",
                f"volumetric strain: mean {self.volumetric[ok].mean():+.4f}",
                f"D²min: mean {self.d2min[ok].mean():.4f} Å², "
                f"largest {self.d2min[ok].max():.4f} Å²",
            ]
        return "\n".join(lines + self.notes)


def _arrays(structure):
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    return (np.asarray(atoms.get_positions(), float), np.asarray(atoms.cell.array, float),
            np.asarray(atoms.pbc, bool), list(atoms.get_chemical_symbols()))  # fmt: skip


def atomic_strain(
    reference, current, cutoff: float = 3.0, eliminate_cell_deformation: bool = False
) -> AtomicStrain:
    """Strain of ``current`` relative to ``reference`` (same atoms, same order).

    ``eliminate_cell_deformation``: map the current state back into the reference
    cell first, so a homogeneous deformation of the whole cell does not count and
    only what the atoms did on their own is left (as OVITO's option of that name).
    """
    from lumacryst.core.neighbors import neighbor_list

    x0, c0, pbc0, sym0 = _arrays(reference)
    x1, c1, _pbc1, sym1 = _arrays(current)
    n = len(x0)
    if n != len(x1):
        raise StrainError(f"the two states have {n} and {len(x1)} atoms")
    if sym0 != sym1:
        raise StrainError("the atoms are not the same, or not in the same order")
    if cutoff <= 0:
        raise StrainError("the cutoff must be positive")
    periodic = bool(pbc0.any())
    notes: list[str] = []

    ref_atoms = reference.to_ase() if hasattr(reference, "to_ase") else reference
    i, j, shift = neighbor_list("ijS", ref_atoms, cutoff)
    d0 = x0[j] - x0[i] + shift @ c0

    if periodic:
        # unwrap each atom against its reference position, in fractions of each cell
        s0 = x0 @ np.linalg.pinv(c0)
        s1 = x1 @ np.linalg.pinv(c1)
        ds = s1 - s0
        jump = np.round(ds) * pbc0
        if np.any(np.abs(ds - jump)[:, pbc0] > 0.45):
            notes.append("some atoms moved close to half a cell between the two states; "
                         "their strain may be wrong")  # fmt: skip
        cell = c0 if eliminate_cell_deformation else c1
        xu = (s1 - jump) @ cell
        d = xu[j] - xu[i] + shift @ cell
    else:
        d = x1[j] - x1[i]

    v = np.zeros((n, 3, 3))
    w = np.zeros((n, 3, 3))
    np.add.at(v, i, np.einsum("pa,pb->pab", d0, d0))
    np.add.at(w, i, np.einsum("pa,pb->pab", d, d0))
    count = np.bincount(i, minlength=n)

    f = np.repeat(np.eye(3)[None], n, axis=0)
    valid = count >= MIN_NEIGHBOURS
    cond = np.full(n, np.inf)
    cond[valid] = np.linalg.cond(v[valid])
    valid &= cond < 1e8
    if valid.any():
        f[valid] = w[valid] @ np.linalg.inv(v[valid])
    e = 0.5 * (np.einsum("nki,nkj->nij", f, f) - np.eye(3))
    shear = np.sqrt(
        e[:, 0, 1] ** 2 + e[:, 0, 2] ** 2 + e[:, 1, 2] ** 2
        + ((e[:, 0, 0] - e[:, 1, 1]) ** 2 + (e[:, 0, 0] - e[:, 2, 2]) ** 2
           + (e[:, 1, 1] - e[:, 2, 2]) ** 2) / 6.0
    )  # fmt: skip
    volumetric = np.trace(e, axis1=1, axis2=2) / 3.0
    residual = d - np.einsum("pab,pb->pa", f[i], d0)
    d2 = np.bincount(i, weights=np.einsum("pa,pa->p", residual, residual), minlength=n)
    d2 = d2.astype(float)  # an empty bincount is integer
    for arr in (shear, volumetric, d2):
        arr[~valid] = np.nan
    if (~valid).any():
        notes.append(
            f"{int((~valid).sum())} atom(s) had too few neighbours inside {cutoff:g} Å for "
            "a strain: raise the cutoff to the second shell if that is many"
        )
    return AtomicStrain(shear=shear, volumetric=volumetric, d2min=d2, strain=e, deformation=f,
                        neighbours=count, valid=valid, cutoff=float(cutoff),
                        notes=notes)  # fmt: skip


def suggested_cutoff(structure) -> float:
    """Between the first and second neighbour shells: a little past the first."""
    from lumacryst.core.neighbors import neighbor_list

    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    if len(atoms) < 2:
        return 3.0
    d = neighbor_list("d", atoms, 6.0)
    if not len(d):
        return 3.0
    first = float(np.min(d))
    return round(first * 1.2, 2)
