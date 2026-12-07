"""CHILL+ (N04): which water molecules are in ice, in a clathrate hydrate, or liquid.

After Nguyen & Molinero, *J. Phys. Chem. B* **119**, 9369 (2015), which extends
Moore et al.'s CHILL (2010). Written from the papers.

Each water (its oxygen) has four nearest neighbours. For every one of those bonds
the correlation of the two molecules' local order is

    c(i, j) = Σ_m q3m(i) q3m*(j) / (|q3(i)| |q3(j)|),   q3m(i) = ¼ Σ_k Y3m(r_ik)

and the bond is **staggered** when c ≤ −0.8 and **eclipsed** when −0.35 ≤ c ≤ 0.25.
Counting the two kinds over a molecule's four bonds names it:

=========================  =========  ========
structure                  staggered  eclipsed
=========================  =========  ========
cubic ice                  4          0
hexagonal ice              3          1
interfacial ice            2          any
…                          3          0, or the fourth bond neither
clathrate hydrate          0          4
interfacial clathrate      any        3
=========================  =========  ========

Everything else is liquid ("other"). Only atoms with exactly four neighbours within
the cutoff (3.5 Å between oxygens) can be named.
"""

from __future__ import annotations

import numpy as np

LABELS = ("other", "hexagonal ice", "cubic ice", "interfacial ice", "clathrate hydrate",
          "interfacial clathrate")  # fmt: skip
CUTOFF = 3.5


class ChillError(ValueError):
    """CHILL+ cannot run on this structure."""


def _y3(unit: np.ndarray) -> np.ndarray:
    """The seven l = 3 spherical harmonics of unit vectors (..., 3) → (..., 7), m = −3 … 3."""
    x, y, z = unit[..., 0], unit[..., 1], unit[..., 2]
    xy = x + 1j * y  # sin θ e^{iφ}
    pi = np.pi
    y33 = -np.sqrt(35 / (64 * pi)) * xy**3
    y32 = np.sqrt(105 / (32 * pi)) * xy**2 * z
    y31 = -np.sqrt(21 / (64 * pi)) * xy * (5 * z**2 - 1)
    y30 = np.sqrt(7 / (16 * pi)) * (5 * z**3 - 3 * z)
    # Y_{l,-m} = (-1)^m conj(Y_{l,m})
    return np.stack([-np.conj(y33), np.conj(y32), -np.conj(y31), y30 + 0j, y31, y32, y33],
                    axis=-1)  # fmt: skip


def bond_correlations(atoms, element: str | None = "O", cutoff: float = CUTOFF):
    """(members, neighbours, c): the atoms looked at, each one's four nearest of them
    (index into ``members``, −1 where there are fewer than four within the cutoff),
    and c(i, j) for those bonds."""
    from lumacryst.analysis.ptm_engine import neighbour_table

    symbols = np.array(atoms.get_chemical_symbols())
    members = np.arange(len(atoms)) if element is None else np.flatnonzero(symbols == element)
    if len(members) < 5:
        what = f"{element} atoms" if element else "atoms"
        raise ChillError(f"CHILL+ looks at the {what} and needs at least five of them")
    sub = atoms[members]
    vectors, _found = neighbour_table(sub, 4)
    # which atom each vector points at: the nearest of the members to its end
    from scipy.spatial import cKDTree

    pos = sub.get_positions(wrap=True)
    cell = np.asarray(sub.cell.array, float)
    ends = pos[:, None, :] + vectors
    if sub.pbc.any() and abs(np.linalg.det(cell)) > 1e-9:
        inv = np.linalg.inv(cell)
        frac = ends @ inv
        frac -= np.floor(frac) * np.asarray(sub.pbc, float)
        ends = frac @ cell
    _d, index = cKDTree(pos).query(ends.reshape(-1, 3))
    index = index.reshape(len(sub), 4)
    length = np.linalg.norm(vectors, axis=2)
    near = (length > 1e-6) & (length <= cutoff)
    four = near.all(axis=1)
    unit = vectors / np.maximum(length, 1e-12)[..., None]
    q = np.where(four[:, None], _y3(unit).mean(axis=1), 0)  # (N, 7)
    norm = np.sqrt((np.abs(q) ** 2).sum(axis=1))
    c = np.full((len(sub), 4), np.nan)
    ok = four[:, None] & four[index]
    dots = np.einsum("nm,nkm->nk", q, np.conj(q[index])).real
    scale = norm[:, None] * norm[index]
    c[ok] = dots[ok] / np.maximum(scale[ok], 1e-30)
    neighbours = np.where(near, index, -1)
    return members, neighbours, c


def chill_plus(atoms, element: str | None = "O", cutoff: float = CUTOFF) -> np.ndarray:
    """Per-atom codes into :data:`LABELS` (0 for atoms not looked at or not named)."""
    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    members, neighbours, c = bond_correlations(atoms, element, cutoff)
    four = (neighbours >= 0).all(axis=1)
    staggered = (c <= -0.8).sum(axis=1)
    eclipsed = ((c >= -0.35) & (c <= 0.25)).sum(axis=1)
    kind = np.zeros(len(members), int)
    kind[four & (staggered == 2)] = 3
    kind[four & (staggered == 3) & (eclipsed == 0)] = 3
    kind[four & (eclipsed == 3)] = 5
    kind[four & (staggered == 3) & (eclipsed == 1)] = 1
    kind[four & (staggered == 4)] = 2
    kind[four & (eclipsed == 4)] = 4
    codes = np.zeros(len(atoms), int)
    codes[members] = kind
    return codes
