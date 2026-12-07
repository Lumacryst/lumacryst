"""Fermi surfaces from a calculation on a uniform k-mesh (J06).

The input is the band energies of a run on a uniform mesh (a vasprun.xml from a
static or non-self-consistent run; ISYM may be on). The irreducible k-points the
code wrote are unfolded to the full mesh with the crystal's own symmetry (spglib's
grid mapping, with time reversal), each band is interpolated onto a finer grid by
Fourier interpolation (exact for band energies that are smooth and periodic), and
the surface E_n(k) = E_F is found with marching cubes.

The surface is drawn in the first Brillouin zone: the energies are evaluated over a
Cartesian box that encloses the zone and the cubes outside it are masked off, so
each sheet ends cleanly on the zone faces rather than on the faces of the
reciprocal cell. Points are in Å⁻¹ with the 2π, as the Brillouin Zone window has
them.

A mesh too coarse for the surface gives sheets that are wrong in shape rather than
visibly broken, so the report gives the mesh and says when it is below about 15
points along a direction of a metal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class FermiSurfaceError(ValueError):
    """The surface cannot be built from this data."""


@dataclass
class Sheet:
    band: int
    spin: int
    vertices: np.ndarray  # (N, 3) Å⁻¹
    faces: np.ndarray  # (M, 3)

    @property
    def area(self) -> float:
        v = self.vertices[self.faces]
        return float(0.5 * np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]),
                                          axis=1).sum())  # fmt: skip


@dataclass
class FermiSurface:
    sheets: list[Sheet]
    reciprocal: np.ndarray  # rows b1, b2, b3 (Å⁻¹, with 2π)
    energy: float
    mesh: tuple[int, int, int]
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        bands = sorted({(s.spin, s.band) for s in self.sheets})
        if self.sheets:
            which = ", ".join(f"{b + 1}{'↓' if sp else ''}" for sp, b in bands)
            first = f"{len(self.sheets)} sheet(s) at E = {self.energy:.3f} eV from bands {which}"
        else:
            first = (f"no band crosses E = {self.energy:.3f} eV: an insulator or a "
                     "semiconductor here")  # fmt: skip
        lines = [first, "from a " + "×".join(str(m) for m in self.mesh) + " mesh"]
        return "\n".join(lines + self.notes)


def infer_mesh(kpoints: np.ndarray) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """(mesh, shift) of a uniform mesh from its (irreducible) k-points."""
    k = np.asarray(kpoints, float) % 1.0
    mesh, shift = [], []
    for axis in range(3):
        vals = np.unique(np.round(k[:, axis], 6) % 1.0)
        best = None
        for n in range(1, 97):
            for s in (0, 1):
                grid = (np.arange(n) + 0.5 * s) / n
                if np.all(np.min(np.abs(((vals[:, None] - grid[None, :]) + 0.5) % 1.0 - 0.5),
                                 axis=1) < 1e-4):  # fmt: skip
                    best = (n, s)
                    break
            if best:
                break
        if best is None:
            raise FermiSurfaceError(
                "these k-points are not a uniform mesh; run a static calculation on a "
                "Γ-centred or Monkhorst–Pack mesh"
            )
        mesh.append(best[0])
        shift.append(best[1])
    return tuple(mesh), tuple(shift)


def full_mesh(structure, kpoints: np.ndarray, eigenvalues: np.ndarray, mesh=None, shift=None):
    """Energies on the full mesh, shape (nspin, n1, n2, n3, nbands)."""
    import spglib

    kpoints = np.asarray(kpoints, float)
    eig = np.asarray(eigenvalues, float)
    if mesh is None or shift is None:
        mesh, shift = infer_mesh(kpoints)
    mesh = np.asarray(mesh, int)
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    cell = (atoms.cell.array, atoms.get_scaled_positions(), atoms.numbers)
    mapping, grid = spglib.get_ir_reciprocal_mesh(mesh, cell, is_shift=list(shift))

    # grid point of each k-point the code wrote, and the class it belongs to
    def index_of(k):
        g = np.round(k * mesh - 0.5 * np.asarray(shift)).astype(int) % mesh
        matches = np.flatnonzero(np.all(grid % mesh == g, axis=1))
        return int(matches[0]) if len(matches) else -1

    nspin, _nk, nb = eig.shape
    known: dict[int, np.ndarray] = {}
    for kk, k in enumerate(kpoints):
        for sign in (1, -1):  # time reversal: -k carries the same energies
            g = index_of(sign * k)
            if g >= 0:
                known.setdefault(int(mapping[g]), eig[:, kk, :])
    full = np.empty((nspin, len(grid), nb))
    missing = 0
    for g in range(len(grid)):
        rep = int(mapping[g])
        if rep not in known:
            missing += 1
            continue
        full[:, g, :] = known[rep]
    if missing:
        raise FermiSurfaceError(f"{missing} points of the {mesh.tolist()} mesh could not be "
                                "reached by symmetry from the k-points in the file; was the "
                                "run on a uniform mesh with this structure?")  # fmt: skip
    # spglib orders the grid with the first index fastest
    order = np.lexsort((grid[:, 0] % mesh[0], grid[:, 1] % mesh[1], grid[:, 2] % mesh[2]))
    full = full[:, order, :].reshape(nspin, mesh[2], mesh[1], mesh[0], nb)
    return np.transpose(full, (0, 3, 2, 1, 4)), tuple(int(m) for m in mesh), tuple(shift)


def zone_planes(recip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Half-spaces k·G ≤ |G|²/2 whose intersection is the first Brillouin zone."""
    import itertools

    g = np.array([v for v in itertools.product(range(-2, 3), repeat=3) if any(v)], float)
    g = g @ recip
    return g, 0.5 * np.einsum("ij,ij->i", g, g)


def _fourier_upsample(values: np.ndarray, factor: int) -> np.ndarray:
    """Periodic Fourier interpolation of a 3D grid onto ``factor`` × as many points."""
    n = np.array(values.shape)
    big = n * factor
    spec = np.fft.fftn(values)
    padded = np.zeros(big, complex)
    for idx in np.ndindex(*[2] * 3):
        sl_src, sl_dst = [], []
        for d in range(3):
            half = n[d] // 2 + (n[d] % 2)
            if idx[d] == 0:
                sl_src.append(slice(0, half))
                sl_dst.append(slice(0, half))
            else:
                rest = n[d] - half
                sl_src.append(slice(half, n[d]))
                sl_dst.append(slice(big[d] - rest, big[d]))
        padded[tuple(sl_dst)] = spec[tuple(sl_src)]
    return np.real(np.fft.ifftn(padded)) * (factor**3)


def fermi_surface(
    structure, kpoints, eigenvalues, energy: float, *, mesh=None, shift=None,
    factor: int = 4, resolution: int = 72, window: float = 0.0,
) -> FermiSurface:  # fmt: skip
    """Sheets of the Fermi surface (or of any constant-energy surface ``energy``)."""
    from skimage.measure import marching_cubes

    energies, mesh, shift = full_mesh(structure, kpoints, eigenvalues, mesh, shift)
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    recip = 2 * np.pi * np.linalg.inv(atoms.cell.array).T
    notes = []
    if min(mesh) < 15:
        notes.append(f"a {'×'.join(map(str, mesh))} mesh is coarse for a Fermi surface; "
                     "15 or more points along each direction is safer")  # fmt: skip
    normals, offsets = zone_planes(recip)
    corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * 0.5
    reach = np.abs(corners @ recip).max(axis=0) * 1.02
    axes = [np.linspace(-r, r, resolution) for r in reach]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    inside = np.all(pts @ normals.T <= offsets[None, :] + 1e-9, axis=1).reshape(gx.shape)
    # fractional coordinates of the box points on the fine periodic grid
    frac = pts @ np.linalg.inv(recip)
    from scipy.ndimage import map_coordinates

    sheets = []
    nspin, *_ = energies.shape
    nb = energies.shape[-1]
    for spin in range(nspin):
        for band in range(nb):
            e = energies[spin, ..., band]
            if not (e.min() - window <= energy <= e.max() + window):
                continue
            fine = _fourier_upsample(e, factor)
            fshape = np.array(fine.shape)
            coords = ((frac - 0.5 * np.asarray(shift) / np.asarray(mesh)) % 1.0) * fshape
            vals = map_coordinates(fine, coords.T, order=3, mode="grid-wrap").reshape(gx.shape)
            if not (vals[inside].min() <= energy <= vals[inside].max()):
                continue
            try:
                verts, faces, _n, _v = marching_cubes(vals, level=energy, mask=inside,
                    spacing=tuple(float(a[1] - a[0]) for a in axes))  # fmt: skip
            except (ValueError, RuntimeError):
                continue
            verts = verts - reach[None, :]
            sheets.append(Sheet(band, spin, verts, faces.astype(int)))
    return FermiSurface(sheets, recip, float(energy), mesh, notes)
