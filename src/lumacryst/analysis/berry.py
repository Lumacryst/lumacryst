"""Tight-binding models from Wannier90, Berry curvature, Chern numbers and spin
texture (J09).

Written from the textbook formulas (Thouless et al. 1982 for the Kubo form; Fukui,
Hatsugai & Suzuki 2005 for the lattice Chern number; Wang et al. 2006 for the
anomalous Hall conductivity), on NumPy alone.

**The model.** Wannier90 writes ``seedname_hr.dat``: the Hamiltonian between Wannier
functions, H(R), for a list of lattice vectors R. From it

    H(k) = sum_R exp(2 pi i k.R) H(R) / degeneracy(R)

for any k (in reduced coordinates), which is what makes fine meshes cheap.

**Convention.** The positions of the Wannier centres inside the cell are *not* used
in the phase. Band energies, Chern numbers and the anomalous Hall conductivity do not
depend on that choice; the curvature at a single k-point does, by a term that
integrates to zero. The window says so.

**Units.** In reduced coordinates the curvature summed over a full plane of the zone
is 2 pi times the Chern number. With the lattice vectors it is turned into Å².

**Spin.** With spinor Wannier functions the spin of a state is the expectation of
the Pauli matrices; the two orderings Wannier90 has used are both offered (all up
then all down, or up and down alternating). A VASP spin-orbit run gives the same
quantity directly: its PROCAR holds the x, y and z spin of every state, read here by
:func:`read_procar_spin`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TWO_PI = 2.0 * np.pi
#: e²/ħ in siemens; with a length in Å the conductivity is this × 1e8 per cm
E2_OVER_HBAR = 2.4341348e-4
GAP_FLOOR = 1e-9  # eV: states closer than this are treated as degenerate
ORDERS = ("blocks", "interleaved")


class BerryError(ValueError):
    """The model or the request cannot be used; the message says why."""


# ---------------------------------------------------------------- the model
@dataclass
class TightBinding:
    """H(R) on a list of lattice vectors. ``hoppings[r]`` is already divided by the
    degeneracy of ``vectors[r]``."""

    vectors: np.ndarray  # (nR, 3) integers
    hoppings: np.ndarray  # (nR, n, n) complex, eV
    name: str = ""

    def __post_init__(self):
        self.vectors = np.asarray(self.vectors, int).reshape(-1, 3)
        self.hoppings = np.asarray(self.hoppings, complex)
        if self.hoppings.ndim != 3 or len(self.hoppings) != len(self.vectors):
            raise BerryError("one matrix is needed for every lattice vector")
        if self.hoppings.shape[1] != self.hoppings.shape[2]:
            raise BerryError("the matrices must be square")

    @property
    def size(self) -> int:
        return self.hoppings.shape[1]

    def hermitian_error(self) -> float:
        """Largest |H(R) − H(−R)†|: zero for a physical model."""
        index = {tuple(v): i for i, v in enumerate(self.vectors.tolist())}
        worst = 0.0
        for v, i in index.items():
            j = index.get((-v[0], -v[1], -v[2]))
            other = self.hoppings[j].conj().T if j is not None else 0.0
            worst = max(worst, float(np.abs(self.hoppings[i] - other).max()))
        return worst

    def _phases(self, k) -> np.ndarray:
        k = np.atleast_2d(np.asarray(k, float))
        return np.exp(1j * TWO_PI * (k @ self.vectors.T))  # (m, nR)

    def hamiltonian(self, k) -> np.ndarray:
        """H(k) for k-points in reduced coordinates: (m, n, n)."""
        return np.einsum("mr,rij->mij", self._phases(k), self.hoppings)

    def derivative(self, k) -> np.ndarray:
        """dH/dκ along the three reduced coordinates: (m, 3, n, n)."""
        phases = self._phases(k)
        weights = 1j * TWO_PI * self.vectors.T  # (3, nR)
        return np.einsum("mr,ar,rij->maij", phases, weights, self.hoppings)

    def bands(self, k) -> np.ndarray:
        """Energies (eV), ascending: (m, n)."""
        return np.linalg.eigvalsh(self.hamiltonian(k))

    def states(self, k):
        """Energies (m, n) and eigenvectors (m, n, n; columns are states)."""
        return np.linalg.eigh(self.hamiltonian(k))


def read_hr(path) -> TightBinding:
    """Read a Wannier90 ``_hr.dat`` file."""
    path = Path(path)
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as error:
        raise BerryError(f"could not read {path.name}: {error}") from error
    try:
        n = int(lines[1].split()[0])
        nr = int(lines[2].split()[0])
        degeneracy: list[int] = []
        row = 3
        while len(degeneracy) < nr:
            degeneracy += [int(x) for x in lines[row].split()]
            row += 1
        table = np.array([x.split() for x in lines[row : row + nr * n * n]], float)
    except (IndexError, ValueError) as error:
        raise BerryError(
            f"{path.name} is not a Wannier90 hr file: after a comment line it should hold "
            "the number of Wannier functions, the number of lattice vectors, their "
            "degeneracies, then rows of R1 R2 R3 m n Re Im"
        ) from error
    if nr < 1 or n < 1 or table.shape != (nr * n * n, 7) or len(degeneracy) != nr:
        raise BerryError(f"{path.name} is cut short: {nr} lattice vectors of {n} × {n} expected")
    blocks = table.reshape(nr, n * n, 7)
    vectors = blocks[:, 0, :3].astype(int)
    hoppings = np.zeros((nr, n, n), complex)
    m = blocks[:, :, 3].astype(int) - 1
    j = blocks[:, :, 4].astype(int) - 1
    r = np.repeat(np.arange(nr)[:, None], n * n, axis=1)
    hoppings[r, m, j] = blocks[:, :, 5] + 1j * blocks[:, :, 6]
    hoppings /= np.asarray(degeneracy, float)[:, None, None]
    return TightBinding(vectors, hoppings, path.name)


def write_hr(model: TightBinding, path, comment: str = "written by LumaCryst") -> None:
    """Write the model as a Wannier90 ``_hr.dat`` file (degeneracies all 1)."""
    n, nr = model.size, len(model.vectors)
    out = [comment, f"{n:12d}", f"{nr:12d}"]
    for start in range(0, nr, 15):
        out.append("".join(f"{1:5d}" for _ in range(min(15, nr - start))))
    for vector, matrix in zip(model.vectors, model.hoppings, strict=True):
        for j in range(n):
            for m in range(n):
                value = matrix[m, j]
                out.append(f"{vector[0]:5d}{vector[1]:5d}{vector[2]:5d}{m + 1:5d}{j + 1:5d}"
                           f"{value.real:16.10f}{value.imag:16.10f}")  # fmt: skip
    Path(path).write_text("\n".join(out) + "\n")


def from_function(matrix_at, size: int, reach: int = 2, mesh: int = 8) -> TightBinding:
    """A model from a function ``matrix_at(kx, ky) -> H`` with k in units of 2π, by a
    discrete Fourier transform: used to build the textbook models of the validation."""
    grid = np.arange(mesh) / mesh
    values = np.array([[matrix_at(a, b) for b in grid] for a in grid], complex)
    vectors, hoppings = [], []
    for r1 in range(-reach, reach + 1):
        for r2 in range(-reach, reach + 1):
            phase = np.exp(-1j * TWO_PI * (r1 * grid[:, None] + r2 * grid[None, :]))
            h = np.einsum("ab,abij->ij", phase, values) / mesh**2
            if np.abs(h).max() > 1e-12:
                vectors.append((r1, r2, 0))
                hoppings.append(h)
    return TightBinding(np.array(vectors), np.array(hoppings).reshape(-1, size, size))


# ---------------------------------------------------------------- curvature
def berry_curvature(model: TightBinding, k, lattice=None) -> np.ndarray:
    """Berry curvature of every band at every k-point, as a vector: (m, n, 3).

    Component c belongs to the plane of the other two axes (c = 2: the plane of the
    first two). Without ``lattice`` the axes are the reduced coordinates; with the
    lattice vectors (rows, Å) they are Cartesian and the unit is Å².

    Kubo form: Ω_n = −2 Im Σ_{m≠n} <n|∂aH|m><m|∂bH|n> / (E_m − E_n)².
    """
    energies, vectors = model.states(k)
    d = model.derivative(k)
    # velocity matrices in the band basis: (m, 3, n, n)
    v = np.einsum("mji,majk,mkl->mail", vectors.conj(), d, vectors)
    gap = energies[:, None, :] - energies[:, :, None]  # E_m − E_n at [n, m]
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.where(np.abs(gap) > GAP_FLOOR, 1.0 / gap**2, 0.0)
    out = np.zeros((len(energies), model.size, 3))
    for c, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        product = v[:, a] * np.swapaxes(v[:, b], 1, 2)  # <n|a|m><m|b|n>
        out[:, :, c] = -2.0 * np.imag(product * inverse).sum(axis=2)
    if lattice is not None:
        cell = np.asarray(lattice, float).reshape(3, 3)
        # Ω_ab(Cartesian) = a_i[a] a_j[b] Ω_ij / (2π)²; for the vector form this is
        # the cofactor matrix of the cell
        cofactor = np.array([np.cross(cell[1], cell[2]), np.cross(cell[2], cell[0]),
                             np.cross(cell[0], cell[1])])  # fmt: skip
        out = out @ cofactor / TWO_PI**2
    return out


def plane_mesh(mesh: int, normal: int = 2, level: float = 0.0, shift: float = 0.0):
    """A uniform ``mesh × mesh`` set of k-points on the plane where reduced coordinate
    ``normal`` equals ``level``: (mesh², 3)."""
    if mesh < 2:
        raise BerryError("the mesh needs at least 2 points each way")
    if normal not in (0, 1, 2):
        raise BerryError("the plane's normal is 0, 1 or 2 (the first, second or third axis)")
    grid = (np.arange(mesh) + shift) / mesh
    a, b = np.meshgrid(grid, grid, indexing="ij")
    k = np.full((mesh * mesh, 3), float(level))
    first, second = [i for i in range(3) if i != normal]
    k[:, first], k[:, second] = a.ravel(), b.ravel()
    return k


def chern_number(model: TightBinding, occupied: int, mesh: int = 40, normal: int = 2,
                 level: float = 0.0) -> float:  # fmt: skip
    """Chern number of the lowest ``occupied`` bands over a plane of the zone, by the
    link-variable method of Fukui, Hatsugai & Suzuki: an integer on any mesh fine
    enough, whatever the gauge the eigenvectors come in."""
    if not 1 <= occupied < model.size:
        raise BerryError(
            f"the number of filled bands must be between 1 and {model.size - 1} "
            f"(the model has {model.size})"
        )
    k = plane_mesh(mesh, normal, level)
    energies, vectors = model.states(k)
    if float((energies[:, occupied] - energies[:, occupied - 1]).min()) < 1e-6:
        raise BerryError(
            f"bands {occupied} and {occupied + 1} touch on this plane, so the filled bands "
            "have no Chern number: there is no gap between them"
        )
    u = vectors[:, :, :occupied].reshape(mesh, mesh, model.size, occupied)
    right, up = np.roll(u, -1, axis=0), np.roll(u, -1, axis=1)
    corner = np.roll(right, -1, axis=1)

    def link(a, b):
        return np.linalg.det(np.einsum("xyji,xyjk->xyik", a.conj(), b))

    loop = link(u, right) * link(right, corner) * link(corner, up) * link(up, u)
    # the sum of the link phases is minus the Berry flux; axes (0, 2) run against
    # the cyclic order
    sign = -1.0 if normal != 1 else 1.0
    return sign * float(np.angle(loop).sum() / TWO_PI)


@dataclass
class CurvatureMap:
    """Curvature of the filled bands over a plane of the zone."""

    k: np.ndarray  # (mesh, mesh, 3) reduced
    curvature: np.ndarray  # (mesh, mesh): summed over the filled bands
    gap: np.ndarray  # (mesh, mesh): to the first empty band
    chern: float | None
    integral: float  # mean curvature × 1: equals 2π × Chern in reduced units
    normal: int
    occupied: int
    unit: str
    hall: float | None = None  # S/cm for a bulk crystal
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        axes = "xyz"[self.normal] if self.unit == "Å²" else f"axis {self.normal + 1}"
        lines = [f"Berry curvature of the lowest {self.occupied} band(s), plane normal to "
                 f"{axes}, {self.k.shape[0]} × {self.k.shape[1]} k-points"]  # fmt: skip
        lines.append(f"  curvature from {self.curvature.min():.4g} to "
                     f"{self.curvature.max():.4g} {self.unit}")  # fmt: skip
        lines.append(f"  smallest gap above the filled bands: {self.gap.min():.4f} eV")
        if self.chern is not None:
            lines.append(f"  Chern number (link variables): {self.chern:+.3f}")
        lines.append(f"  integral of the curvature / 2π: {self.integral:+.4f}")
        if self.chern is not None:
            lines.append(f"  Hall conductance of this plane: {self.integral:+.3f} e²/h")
        if self.hall is not None:
            lines.append(f"  anomalous Hall conductivity, from this plane alone: "
                         f"{self.hall:+.1f} S/cm")  # fmt: skip
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def curvature_map(model: TightBinding, occupied: int, mesh: int = 60, normal: int = 2,
                  level: float = 0.0, lattice=None) -> CurvatureMap:  # fmt: skip
    """Curvature of the filled bands on a plane, its integral, and the Chern number."""
    if not 1 <= occupied <= model.size:
        raise BerryError(f"the number of filled bands must be between 1 and {model.size}")
    k = plane_mesh(mesh, normal, level)
    energies = model.bands(k)
    reduced = berry_curvature(model, k)[:, :occupied, normal].sum(axis=1)
    notes: list[str] = []
    if occupied < model.size:
        gap = energies[:, occupied] - energies[:, occupied - 1]
    else:
        gap = np.full(len(k), np.inf)
        notes.append("every band is filled: the curvatures add up to zero")
    chern = None
    if occupied < model.size and float(gap.min()) > 1e-6:
        chern = chern_number(model, occupied, max(mesh, 24), normal, level)
    elif occupied < model.size:
        notes.append("the filled and empty bands touch on this plane: no Chern number")
    integral = float(reduced.mean() / TWO_PI)
    if chern is not None and abs(integral - chern) > 0.05:
        notes.append("the integral has not converged to the Chern number: use a finer mesh "
                     "(the curvature is sharply peaked where the gap is small)")  # fmt: skip
    shown, unit, hall = reduced, "(reduced units)", None
    if lattice is not None:
        cell = np.asarray(lattice, float).reshape(3, 3)
        cartesian = berry_curvature(model, k, cell)[:, :occupied].sum(axis=1)
        direction = np.cross(cell[(normal + 1) % 3], cell[(normal + 2) % 3])
        direction /= np.linalg.norm(direction)
        shown, unit = cartesian @ direction, "Å²"
        volume = abs(float(np.linalg.det(cell)))
        hall = -E2_OVER_HBAR * 1e8 * float(shown.mean()) / volume
    if model.hermitian_error() > 1e-6:
        notes.append("the model is not Hermitian (H(R) ≠ H(−R)†): check the file")
    shape = (mesh, mesh)
    return CurvatureMap(k.reshape(mesh, mesh, 3), shown.reshape(shape), gap.reshape(shape),
                        chern, integral, normal, occupied, unit, hall, notes)  # fmt: skip


def anomalous_hall(model: TightBinding, fermi: float, lattice, mesh: int = 24) -> np.ndarray:
    """Intrinsic anomalous Hall conductivity vector (S/cm) at zero temperature:
    conductivity_c = −(e²/ħ) ∫ d³k/(2π)³ Σ_filled Ω_c, on a ``mesh³`` grid (the z
    component is the xy conductivity)."""
    cell = np.asarray(lattice, float).reshape(3, 3)
    grid = (np.arange(mesh) + 0.5) / mesh
    total = np.zeros(3)
    for level in grid:  # one plane at a time keeps the memory flat
        a, b = np.meshgrid(grid, grid, indexing="ij")
        k = np.column_stack([a.ravel(), b.ravel(), np.full(a.size, level)])
        filled = model.bands(k) < fermi
        total += (berry_curvature(model, k, cell) * filled[:, :, None]).sum(axis=(0, 1))
    return -E2_OVER_HBAR * 1e8 * total / mesh**3 / abs(float(np.linalg.det(cell)))


# ---------------------------------------------------------------- spin
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex)


def spin_matrices(size: int, order: str = "blocks") -> np.ndarray:
    """The three Pauli matrices on a spinor basis of ``size`` functions: (3, n, n)."""
    if size % 2:
        raise BerryError(
            f"the model has {size} Wannier functions, an odd number: a spinor model has "
            "two (up and down) for every orbital"
        )
    if order not in ORDERS:
        raise BerryError(f"the order of the spinors is one of {', '.join(ORDERS)}")
    orbital = np.eye(size // 2)
    if order == "blocks":  # all up, then all down
        return np.array([np.kron(s, orbital) for s in PAULI])
    return np.array([np.kron(orbital, s) for s in PAULI])


def spin_expectation(model: TightBinding, k, order: str = "blocks") -> np.ndarray:
    """Expectation of the three Pauli matrices for every state: (m, n, 3). In a doubly
    degenerate pair the directions are arbitrary (any mix of the two is an eigenstate)."""
    _energies, vectors = model.states(k)
    s = spin_matrices(model.size, order)
    return np.real(np.einsum("mji,ajk,mki->mia", vectors.conj(), s, vectors))


def ring(radius: float, points: int = 72, centre=(0.0, 0.0, 0.0), normal: int = 2):
    """k-points on a circle (reduced coordinates) round ``centre``."""
    angle = TWO_PI * np.arange(points) / points
    k = np.tile(np.asarray(centre, float), (points, 1))
    first, second = [i for i in range(3) if i != normal]
    k[:, first] += radius * np.cos(angle)
    k[:, second] += radius * np.sin(angle)
    return k


def winding_number(sx, sy) -> int:
    """How many times an in-plane vector turns (anticlockwise positive) along a closed
    loop of points."""
    angle = np.unwrap(np.arctan2(np.asarray(sy, float), np.asarray(sx, float)))
    closing = np.arctan2(np.sin(angle[0] - angle[-1]), np.cos(angle[0] - angle[-1]))
    return int(np.rint((angle[-1] - angle[0] + closing) / TWO_PI))


@dataclass
class SpinTexture:
    """Spin of one band over a set of k-points."""

    k: np.ndarray  # (m, 3) reduced
    energies: np.ndarray  # (m,)
    spin: np.ndarray  # (m, 3)
    band: int  # counted from 1
    source: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def length(self) -> np.ndarray:
        return np.linalg.norm(self.spin, axis=1)

    def summary(self) -> str:
        s = self.spin
        lines = [f"Spin texture of band {self.band}: {len(self.k)} k-points"
                 + (f" ({self.source})" if self.source else "")]  # fmt: skip
        lines.append(f"  energy from {self.energies.min():.4f} to {self.energies.max():.4f} eV")
        lines.append(f"  |s| from {self.length.min():.3f} to {self.length.max():.3f}")
        for name, column in zip("xyz", s.T, strict=True):
            lines.append(f"  s{name}: mean {column.mean():+.3f}, from {column.min():+.3f} "
                         f"to {column.max():+.3f}")  # fmt: skip
        in_plane = np.hypot(s[:, 0], s[:, 1])
        share = float((in_plane**2).sum() / max((self.length**2).sum(), 1e-30))
        lines.append(f"  in the xy plane: {100 * share:.0f} % of the spin")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def model_texture(model: TightBinding, band: int, k, order: str = "blocks") -> SpinTexture:
    """Spin texture of one band (counted from 1) of a spinor model."""
    if not 1 <= band <= model.size:
        raise BerryError(f"the band must be between 1 and {model.size}")
    k = np.atleast_2d(np.asarray(k, float))
    energies = model.bands(k)
    spin = spin_expectation(model, k, order)[:, band - 1]
    notes = []
    others = np.delete(energies, band - 1, axis=1)
    if len(others.T) and float(np.abs(others - energies[:, [band - 1]]).min()) < 1e-6:
        notes.append("this band touches another at some k-points; the spin is not defined there")
    return SpinTexture(k, energies[:, band - 1], spin, band, model.name, notes)


_NUMBER = re.compile(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+")


@dataclass
class ProcarSpin:
    """Spin of every state of a VASP spin-orbit run."""

    kpoints: np.ndarray  # (nk, 3) reduced
    energies: np.ndarray  # (nk, nb)
    occupations: np.ndarray  # (nk, nb)
    spin: np.ndarray  # (nk, nb, 3): summed over the atoms
    weight: np.ndarray  # (nk, nb): total projected weight

    def texture(self, band: int, source: str = "PROCAR") -> SpinTexture:
        nb = self.energies.shape[1]
        if not 1 <= band <= nb:
            raise BerryError(f"the band must be between 1 and {nb}")
        notes = ["the spin is what lies inside the atoms' spheres, so |s| is below 1"]
        return SpinTexture(self.kpoints, self.energies[:, band - 1],
                           self.spin[:, band - 1], band, source, notes)  # fmt: skip

    def highest_filled(self) -> int:
        """The highest band (from 1) that is more than half filled at every k-point."""
        filled = (self.occupations > 0.5).all(axis=0)
        return int(np.flatnonzero(filled).max()) + 1 if filled.any() else 0


def read_procar_spin(path) -> ProcarSpin:
    """Read the spin of every state from the PROCAR of a VASP run with
    LSORBIT = .TRUE. (or LNONCOLLINEAR) and LORBIT = 11 or 12: after the table of
    weights each band carries three more, the x, y and z spin by atom and orbital."""
    path = Path(path)
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as error:
        raise BerryError(f"could not read {path.name}: {error}") from error
    head = next((x for x in lines[:5] if "# of k-points" in x), None)
    if head is None:
        raise BerryError(f"{path.name} is not a PROCAR (no line counting k-points and bands)")
    nk, nb, nions = (int(x) for x in _NUMBER.findall(head)[:3])
    kpoints = np.zeros((nk, 3))
    energies = np.zeros((nk, nb))
    occupations = np.zeros((nk, nb))
    spin = np.zeros((nk, nb, 3))
    weight = np.zeros((nk, nb))
    ik = ib = -1
    blocks = -1
    row = 0
    while row < len(lines):
        text = lines[row].strip()
        if text.startswith("k-point"):
            ik += 1
            if ik >= nk:
                break  # a second spin block: not a spin-orbit run
            ib = -1
            numbers = _NUMBER.findall(text.split(":", 1)[1])
            kpoints[ik] = [float(x) for x in numbers[:3]]
        elif text.startswith("band"):
            ib += 1
            numbers = [float(x) for x in _NUMBER.findall(text)]
            energies[ik, ib], occupations[ik, ib] = numbers[1], numbers[2]
        elif text.startswith("ion") and ib >= 0:
            totals = []
            row += 1
            while row < len(lines) and lines[row].strip():
                parts = lines[row].split()
                if parts[0].isdigit():
                    totals.append(float(parts[-1]))
                elif parts[0] not in ("tot", "charge"):
                    break
                row += 1
            found = len(totals) // max(nions, 1)
            blocks = found if blocks < 0 else min(blocks, found)
            if found >= 4:
                parts = np.array(totals[: 4 * nions]).reshape(4, nions).sum(axis=1)
                weight[ik, ib] = parts[0]
                spin[ik, ib] = parts[1:]
            # skip the phase table of LORBIT = 12, which has a header of its own
            while row < len(lines) and lines[row].strip() and not lines[row].startswith("band"):
                row += 1
            continue
        row += 1
    if ik + 1 < nk or blocks < 0:
        raise BerryError(f"{path.name} is cut short: {ik + 1} of {nk} k-points found")
    if blocks < 4:
        raise BerryError(
            f"{path.name} holds no spin components: it is not from a spin-orbit run. Run "
            "VASP with LSORBIT = .TRUE. and LORBIT = 11; the PROCAR then has four tables "
            "for every band (weight, and spin along x, y and z)"
        )
    return ProcarSpin(kpoints, energies, occupations, spin, weight)


def plane_of(kpoints, tolerance: float = 1e-4) -> int | None:
    """Which reduced coordinate is the same for all the k-points (the normal of the
    plane they lie in), or None when they do not lie in such a plane."""
    k = np.atleast_2d(np.asarray(kpoints, float))
    flat = [i for i in range(3) if float(np.ptp(k[:, i])) < tolerance]
    varying = [i for i in range(3) if i not in flat]
    if len(varying) != 2:
        return None
    return flat[0]
