"""Bands as surfaces over a plane of the Brillouin zone (J07).

For a two-dimensional material the band structure is a function of two wave-vector
components, E_n(k_x, k_y), and a path through it hides what a surface shows at a
glance: the Dirac cones of graphene, the valleys of a dichalcogenide. This takes a
run on a uniform mesh, fills the whole mesh by symmetry (the machinery of the Fermi
surface, J06) and returns the bands on one plane of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.analysis.fermi_surface import FermiSurfaceError, full_mesh


class BandSurfaceError(ValueError):
    """The band surfaces cannot be made."""


@dataclass
class BandSurfaces:
    kx: np.ndarray  # (n1 + 1, n2 + 1) Å⁻¹, in the plane
    ky: np.ndarray
    energies: np.ndarray  # (nspin, n1 + 1, n2 + 1, nbands) eV, relative to ``zero``
    bands: tuple[int, ...]  # band numbers (from 1) of the last axis
    zero: float  # eV, what the energies are measured from
    valence: int | None  # band number of the highest occupied band, if there is a gap
    mesh: tuple[int, int]
    plane: str
    notes: list[str] = field(default_factory=list)

    def extremum(self, band: int, highest: bool, spin: int = 0):
        """(energy, kx, ky) of the top or bottom of a band (band numbers from 1)."""
        e = self.energies[spin, :-1, :-1, self.bands.index(band)]
        at = np.unravel_index(np.argmax(e) if highest else np.argmin(e), e.shape)
        return float(e[at]), float(self.kx[at]), float(self.ky[at])

    def summary(self) -> str:
        lines = [
            f"{len(self.bands)} band(s) on a {self.mesh[0]} × {self.mesh[1]} mesh of the "
            f"{self.plane} plane, energies from {self.zero:.3f} eV"
        ]
        for b in self.bands:
            lo = self.extremum(b, False)
            hi = self.extremum(b, True)
            lines.append(
                f"  band {b}: {lo[0]:+.3f} eV at ({lo[1]:+.3f}, {lo[2]:+.3f}) to "
                f"{hi[0]:+.3f} eV at ({hi[1]:+.3f}, {hi[2]:+.3f}) Å⁻¹"
            )
        if (
            self.valence is not None
            and self.valence in self.bands
            and (self.valence + 1) in self.bands
        ):
            gap = self.extremum(self.valence + 1, False)[0] - self.extremum(self.valence, True)[0]
            lines.append(
                f"Gap between bands {self.valence} and {self.valence + 1} on this "
                f"mesh: {gap:.3f} eV"
            )
        return "\n".join(lines + self.notes)


def band_surfaces(
    structure,
    kpoints,
    eigenvalues,
    efermi: float,
    *,
    bands=None,
    around: int = 1,
    axis: int = 2,
    layer: int = 0,
    occupations=None,
) -> BandSurfaces:
    """Bands on the plane of the mesh perpendicular to reciprocal axis ``axis``.

    ``bands`` are band numbers from 1; by default the ``around`` bands below and above
    the Fermi level. ``layer`` picks the plane along ``axis`` (0 is through Γ for a
    Γ-centred mesh; a 2D material has only that one).
    """
    eig = np.asarray(eigenvalues, float)
    try:
        full, mesh, _shift = full_mesh(structure, kpoints, eig)
    except FermiSurfaceError as e:
        raise BandSurfaceError(str(e)) from e
    if not 0 <= axis <= 2:
        raise BandSurfaceError("the axis is 0, 1 or 2 (b1, b2 or b3)")
    others = [k for k in range(3) if k != axis]
    n1, n2 = mesh[others[0]], mesh[others[1]]
    if min(n1, n2) < 4:
        raise BandSurfaceError(
            f"the mesh is {mesh[0]}×{mesh[1]}×{mesh[2]}: a surface needs at "
            "least 4 points along both in-plane directions"
        )
    if not 0 <= layer < mesh[axis]:
        raise BandSurfaceError(f"there are {mesh[axis]} planes along that axis")
    plane = np.take(full, layer, axis=1 + axis)  # (nspin, n1, n2, nb)
    nb = plane.shape[-1]
    below = (plane <= efermi).reshape(-1, nb).all(axis=0)
    above = (plane > efermi).reshape(-1, nb).all(axis=0)
    crossing = ~(below | above)
    valence = int(np.flatnonzero(below).max()) + 1 if below.any() and not crossing.any() else None
    if bands is None:
        last_below = int(np.flatnonzero((plane <= efermi).reshape(-1, nb).any(axis=0)).max())
        first = max(0, last_below - around + 1)
        bands = tuple(range(first + 1, min(nb, last_below + around + 1) + 1))
    bands = tuple(int(b) for b in bands)
    if not bands or min(bands) < 1 or max(bands) > nb:
        raise BandSurfaceError(f"band numbers run from 1 to {nb}")
    chosen = plane[..., [b - 1 for b in bands]]
    # centre the plane on Γ and close it: fractional coordinates from -1/2 to +1/2
    i = np.arange(n1 + 1) - n1 // 2
    j = np.arange(n2 + 1) - n2 // 2
    chosen = chosen[:, i % n1][:, :, j % n2]
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    recip = 2 * np.pi * np.linalg.inv(atoms.cell.array).T  # rows b1, b2, b3
    b_first, b_second = recip[others[0]], recip[others[1]]
    k = (i[:, None, None] / n1) * b_first + (j[None, :, None] / n2) * b_second
    # in-plane Cartesian axes: x along b_first, y perpendicular to it in the plane
    ex = b_first / np.linalg.norm(b_first)
    normal = np.cross(b_first, b_second)
    ey = np.cross(normal / np.linalg.norm(normal), ex)
    notes = []
    if crossing.any():
        notes.append("Bands cross the Fermi level on this plane: a metal or semimetal.")
    if mesh[axis] > 1:
        notes.append(
            f"The mesh has {mesh[axis]} planes along b{axis + 1}; this is plane "
            f"{layer}. For a layered material they should be alike."
        )
    names = ["b1", "b2", "b3"]
    return BandSurfaces(
        k @ ex,
        k @ ey,
        chosen - efermi,
        bands,
        float(efermi),
        valence,
        (n1, n2),
        f"{names[others[0]]}–{names[others[1]]}",
        notes,
    )
