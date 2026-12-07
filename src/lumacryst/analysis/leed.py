"""LEED patterns of a surface (H10): where the spots are, not how bright.

Low-energy electrons scatter from the top few layers, so the pattern is the
two-dimensional reciprocal lattice of the surface. This gives the geometry in the
kinematic picture at normal incidence: the spots of the substrate's own (1×1) mesh,
the extra spots of a reconstruction or an adsorbate layer with a larger mesh, which
of them reach the screen at a given beam energy, and where. Intensities need a
dynamical (multiple-scattering) calculation and are not attempted.

* electron wave number: k = √(2 m E)/ħ = 0.5123 √E Å⁻¹ (E in eV);
* a beam (h, k) with surface wave vector g leaves at sin θ = |g| / k, so it exists
  only for |g| ≤ k, and reaches a screen of half-angle θ_max only for θ ≤ θ_max;
* on a hemispherical screen seen along the surface normal it appears at a distance
  proportional to sin θ from the centre, in the direction of g.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: √(2 m_e · 1 eV)/ħ in Å⁻¹.
K_PER_ROOT_EV = 0.512316722


class LeedError(ValueError):
    """The pattern cannot be worked out."""


@dataclass
class Spot:
    h: float  # indices on the substrate's (1×1) mesh; whole numbers for its own spots
    k: float
    g: np.ndarray  # (2,) Å⁻¹ in the surface plane (with the 2π)
    xy: np.ndarray  # (2,) position on the screen, sin θ along x and y
    integer: bool
    domain: int = 0

    @property
    def label(self) -> str:
        def text(x):
            from fractions import Fraction

            f = Fraction(x).limit_denominator(12)
            return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"

        return f"({text(self.h)} {text(self.k)})"


@dataclass
class LeedPattern:
    spots: list[Spot]
    energy: float
    substrate: np.ndarray  # (2, 2) rows a1, a2 of the (1×1) mesh, Å, in the plane
    surface: np.ndarray  # (2, 2) rows of the surface mesh
    matrix: np.ndarray  # surface = matrix · substrate
    screen: float  # half-angle in degrees
    n_domains: int = 1
    notes: list[str] = field(default_factory=list)

    @property
    def wood(self) -> str:
        """Wood's notation when the mesh can be written that way."""
        return wood_notation(self.substrate, self.matrix)

    def summary(self) -> str:
        whole = sum(1 for s in self.spots if s.integer)
        extra = len({(round(s.h, 4), round(s.k, 4)) for s in self.spots if not s.integer})
        m = self.matrix + 0.0  # no "-0"
        lines = [
            f"{self.energy:g} eV: k = {K_PER_ROOT_EV * np.sqrt(self.energy):.3f} Å⁻¹, "
            f"{whole} substrate spot(s) and {extra} extra spot(s) on a "
            f"{self.screen:g}° screen",
            f"Surface mesh = [{m[0, 0]:g} {m[0, 1]:g}; {m[1, 0]:g} {m[1, 1]:g}] × "
            f"substrate mesh  {self.wood}".rstrip(),
        ]
        if self.n_domains > 1:
            lines.append(f"{self.n_domains} rotational or mirror domains are superposed.")
        return "\n".join(lines + self.notes)


def wood_notation(substrate: np.ndarray, matrix: np.ndarray) -> str:
    """Wood's notation of the surface mesh, or "" when it has none: p(2×2),
    (√3×√3)R30°, c(2×2) for a centred mesh that is not a rotated one."""
    a = np.asarray(substrate, float)
    b = np.asarray(matrix, float) @ a
    area = abs(np.linalg.det(b))

    def angle(u, v):
        return np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))

    def root(x):
        if abs(x - round(x)) < 1e-3:
            return str(round(x))
        return f"√{round(x * x)}" if abs(x * x - round(x * x)) < 1e-3 else f"{x:.3f}"

    # every pair of surface lattice vectors that is the substrate pair turned by
    # one angle and stretched: the pair with the smallest turn names the mesh
    span = range(-3, 4)
    vectors = [i * b[0] + j * b[1] for i in span for j in span if (i, j) != (0, 0)]
    # a turn by the substrate's own rotation is no turn: 60° on a hexagonal mesh,
    # 90° on a square one, 180° otherwise
    between = abs(angle(a[0], a[1]))
    alike = abs(np.linalg.norm(a[0]) - np.linalg.norm(a[1])) < 1e-3 * np.linalg.norm(a[0])
    period = (
        60.0
        if alike and min(abs(between - 60), abs(between - 120)) < 0.5
        else (90.0 if alike and abs(between - 90) < 0.5 else 180.0)
    )
    best = None
    for u in vectors:
        turn = angle(a[0], u)
        for v in vectors:
            if abs(abs(np.linalg.det(np.array([u, v]))) - area) > 1e-6 * max(area, 1.0):
                continue
            if abs((angle(a[1], v) - turn + 180) % 360 - 180) > 0.5:
                continue
            p_ = np.linalg.norm(u) / np.linalg.norm(a[0])
            q_ = np.linalg.norm(v) / np.linalg.norm(a[1])
            folded = abs(turn) % period
            folded = min(folded, period - folded)
            key = (round(folded, 3), round(p_ + q_, 6))
            if best is None or key < best[0]:
                best = (key, p_, q_, folded)
    if best is not None:
        _key, p_, q_, turn = best
        if abs(p_ - 1) < 1e-3 and abs(q_ - 1) < 1e-3:
            return "(1×1)"
        text = f"({root(p_)}×{root(q_)})"
        if turn > 0.5:
            return text + f"R{turn:.1f}°".replace(".0°", "°")
        return "p" + text
    # a centred mesh: twice the area of the primitive one, unrotated
    for u in vectors:
        for v in vectors:
            if abs(abs(np.linalg.det(np.array([u, v]))) - 2 * area) > 1e-6 * max(area, 1.0):
                continue
            if abs(angle(a[0], u)) > 0.5 or abs(angle(a[1], v)) > 0.5:
                continue
            p_ = np.linalg.norm(u) / np.linalg.norm(a[0])
            q_ = np.linalg.norm(v) / np.linalg.norm(a[1])
            if abs(p_ - round(p_)) < 1e-3 and abs(q_ - round(q_)) < 1e-3:
                return f"c({round(p_)}×{round(q_)})"
    return ""


def reciprocal_2d(mesh: np.ndarray) -> np.ndarray:
    """Rows b1, b2 with a_i · b_j = 2π δ_ij."""
    return 2 * np.pi * np.linalg.inv(np.asarray(mesh, float)).T


def pattern(
    substrate, matrix, energy: float, screen: float = 60.0, symmetry: int = 1, mirror: bool = False
) -> LeedPattern:
    """Spots for a surface mesh = ``matrix`` · substrate mesh.

    ``substrate`` is the (1×1) mesh as two in-plane vectors (rows, Å). ``symmetry``
    is the order of the substrate's rotation axis (1, 2, 3, 4, 6): a superstructure of
    lower symmetry grows in that many rotated domains, and the pattern seen is all of
    them at once; ``mirror`` adds the mirror images as well.
    """
    a = np.asarray(substrate, float).reshape(2, 2)
    m = np.asarray(matrix, float).reshape(2, 2)
    if energy <= 0:
        raise LeedError("the beam energy must be positive")
    if abs(np.linalg.det(a)) < 1e-9 or abs(np.linalg.det(m)) < 1e-9:
        raise LeedError("the mesh vectors must not be parallel")
    if not 1.0 <= screen <= 90.0:
        raise LeedError("the screen half-angle is between 1° and 90°")
    if symmetry not in (1, 2, 3, 4, 6):
        raise LeedError("a surface has a 1, 2, 3, 4 or 6-fold axis")
    k = K_PER_ROOT_EV * np.sqrt(energy)
    reach = k * np.sin(np.radians(screen))
    b_sub = reciprocal_2d(a)
    spots: dict[tuple, Spot] = {}
    operations = []
    for turn in range(symmetry):
        phi = 2 * np.pi * turn / symmetry
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        operations.append(rot)
        if mirror:
            operations.append(rot @ np.array([[1.0, 0.0], [0.0, -1.0]]))
    domains = []
    for op in operations:
        b_sup = reciprocal_2d(m @ a) @ op.T
        if not any(_same_lattice(b_sup, d) for d in domains):
            domains.append(b_sup)
    for number, b_sup in enumerate(domains):
        span = int(np.ceil(reach / min(np.linalg.norm(b_sup, axis=1)))) * 2 + 2
        idx = np.arange(-span, span + 1)
        hh, kk = np.meshgrid(idx, idx, indexing="ij")
        g = hh[..., None] * b_sup[0] + kk[..., None] * b_sup[1]
        inside = np.linalg.norm(g, axis=-1) <= reach + 1e-9
        for vector in g[inside]:
            hk = vector @ np.linalg.inv(b_sub)  # indices on the substrate mesh
            key = (round(float(hk[0]), 5), round(float(hk[1]), 5))
            whole = bool(np.allclose(hk, np.rint(hk), atol=1e-6))
            if key not in spots:
                spots[key] = Spot(float(hk[0]), float(hk[1]), vector, vector / k, whole, number)
    notes = []
    if not any(s.integer and (abs(s.h) + abs(s.k)) > 0 for s in spots.values()):
        first = min(np.linalg.norm(b_sub, axis=1))
        need = (first / (K_PER_ROOT_EV * np.sin(np.radians(screen)))) ** 2
        notes.append(
            f"Only the (0 0) beam of the substrate reaches the screen; the first "
            f"order appears above {need:.0f} eV."
        )
    ordered = sorted(spots.values(), key=lambda s: (not s.integer, np.hypot(*s.g), s.h, s.k))
    return LeedPattern(ordered, float(energy), a, m @ a, m, float(screen), len(domains), notes)


def _same_lattice(b: np.ndarray, d: np.ndarray) -> bool:
    """Whether two pairs of vectors span the same lattice: each is a whole-number
    combination of the other."""
    one = np.asarray(b, float) @ np.linalg.inv(np.asarray(d, float))
    two = np.asarray(d, float) @ np.linalg.inv(np.asarray(b, float))
    return bool(
        np.allclose(one, np.rint(one), atol=1e-6) and np.allclose(two, np.rint(two), atol=1e-6)
    )


def meshes_of_slab(atoms, depth: float = 2.5, tol: float = 0.15):
    """(substrate mesh, matrix, rotation order) read off a slab: the surface mesh is
    the slab's own cell; the substrate's (1×1) mesh is found from the translations
    that carry the deepest layers onto themselves.

    ``depth`` is how much of the bottom of the slab (Å) is taken to be bulk-like.
    """
    atoms = atoms.to_ase() if hasattr(atoms, "to_ase") else atoms
    cell = np.asarray(atoms.cell.array, float)
    normal = np.cross(cell[0], cell[1])
    if np.linalg.norm(normal) < 1e-9:
        raise LeedError("the slab's a and b vectors are parallel")
    normal /= np.linalg.norm(normal)
    if abs(cell[0] @ normal) > 1e-6 or abs(cell[1] @ normal) > 1e-6:
        raise LeedError("a and b must lie in the surface plane")
    ex = cell[0] / np.linalg.norm(cell[0])
    ey = np.cross(normal, ex)
    plane = np.array([[cell[0] @ ex, cell[0] @ ey], [cell[1] @ ex, cell[1] @ ey]])
    height = atoms.positions @ normal
    bottom = height < height.min() + depth
    if bottom.sum() < 1:
        raise LeedError("the slab has no atoms")
    everything = np.ones(len(atoms), bool)
    substrate = _primitive_mesh(atoms, bottom, plane, ex, ey, height, tol)
    surface = _primitive_mesh(atoms, everything, plane, ex, ey, height, tol)
    matrix = surface @ np.linalg.inv(substrate)
    if not np.allclose(matrix, np.rint(matrix), atol=0.02):
        raise LeedError(
            "the surface mesh is not a whole multiple of the mesh found in the "
            "slab's bottom layers; give the matrix yourself"
        )
    a1, a2 = substrate
    cos = abs(a1 @ a2) / (np.linalg.norm(a1) * np.linalg.norm(a2))
    equal = abs(np.linalg.norm(a1) - np.linalg.norm(a2)) < 0.02
    order = 6 if equal and abs(cos - 0.5) < 0.02 else 4 if equal and cos < 0.02 else 2
    return substrate, np.rint(matrix), order


def _primitive_mesh(atoms, chosen, plane, ex, ey, height, tol) -> np.ndarray:
    """The smallest mesh (rows, in the plane) whose translations carry the chosen
    atoms onto themselves, layer by layer and element by element."""
    xy = np.c_[atoms.positions[chosen] @ ex, atoms.positions[chosen] @ ey]
    numbers = atoms.numbers[chosen]
    z = height[chosen]
    inv = np.linalg.inv(plane)
    base = xy @ inv

    def same(shift) -> bool:
        moved = (xy + shift) @ inv
        for i in range(len(xy)):
            d = moved[i] - base
            d -= np.rint(d)
            close = (
                (np.linalg.norm(d @ plane, axis=1) < tol)
                & (numbers == numbers[i])
                & (np.abs(z - z[i]) < tol)
            )
            if not close.any():
                return False
        return True

    # candidate translations: from one atom to every atom like it in its layer; the
    # rarest kind of atom gives the fewest candidates
    kinds, counts = np.unique(
        np.c_[numbers, np.round(z / max(tol, 1e-6))], axis=0, return_counts=True
    )
    rare = kinds[np.argmin(counts)]
    like = np.flatnonzero((numbers == rare[0]) & (np.round(z / max(tol, 1e-6)) == rare[1]))
    first = like[0]
    found = [plane[0], plane[1]]
    for j in like:
        frac = (xy[j] - xy[first]) @ inv
        frac -= np.rint(frac)
        shift = frac @ plane
        if np.linalg.norm(shift) > tol and same(shift):
            found.append(shift)
    found = sorted(found, key=lambda v: v @ v)
    a1 = found[0]
    a2 = next((v for v in found[1:] if abs(a1[0] * v[1] - a1[1] * v[0]) > 1e-3), None)
    if a2 is None:
        raise LeedError("no two-dimensional mesh was found in the slab")
    for _ in range(20):  # Gauss reduction to the two shortest vectors
        if a1 @ a1 > a2 @ a2:
            a1, a2 = a2, a1
        shift = np.rint((a1 @ a2) / (a1 @ a1))
        if shift == 0:
            break
        a2 = a2 - shift * a1
    if a1[0] * a2[1] - a1[1] * a2[0] < 0:
        a2 = -a2
    return np.array([a1, a2])
