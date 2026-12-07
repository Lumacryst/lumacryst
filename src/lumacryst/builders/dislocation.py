"""Dislocations (B19): a straight dislocation inserted into a crystal.

The crystal is first cut into a cell with the dislocation line along z, the glide
plane normal along y and x completing the frame, repeated to the size asked for and
cut to a cylinder round the line. Every atom is then moved by the elastic
displacement field of a straight dislocation with Burgers vector **b**, so that a
circuit round the line fails to close by exactly **b**.

Two fields are offered:

* **isotropic** (Hirth & Lothe, *Theory of Dislocations*, §3–4): the screw part
  u_z = b_s θ / 2π and the edge part
  u_x = b_e/2π [θ + xy / (2(1−nu) r²)],
  u_y = −b_e/2π [(1−2nu)/(4(1−nu)) ln r² + (x²−y²) / (4(1−nu) r²)], with Poisson's ratio nu;
* **anisotropic** (the Stroh sextic formalism; Stroh, Phil. Mag. 3, 625 (1958);
  Ting, *Anisotropic Elasticity*, ch. 5): from the elastic constants rotated into
  the dislocation frame, u = (1/π) Im Σ_k a_k (l_k · b) ln(x + p_k y), with the
  eigenvalues p_k of the Stroh matrix in the upper half-plane and 2 a_k·l_k = 1.
  A cubic crystal needs C11, C12 and C44 (a Zener ratio near 1 is isotropic, where
  the formalism is degenerate, so the isotropic field is used instead).

The cut, where the displacement jumps by b, is the half of the glide plane at
x < 0. The line is placed between atomic planes and columns so no atom sits on the
cut. Atoms in a shell at the outside of the cylinder can be fixed (B13), which is
the usual boundary for relaxing the core with a potential.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.builders.crystals import BuildError
from lumacryst.builders.orient import normal_of, shortest_along

#: Presets, as (line [uvw], glide plane (hkl), b as a fraction of the conventional
#: cell, crystal structure they are for).
PRESETS: dict[str, tuple[tuple, tuple, tuple, str]] = {
    "fcc edge  ½[1̄10](111), line [112̄]": ((1, 1, -2), (1, 1, 1), (-0.5, 0.5, 0.0), "fcc"),
    "fcc screw ½[1̄10](111), line [1̄10]": ((-1, 1, 0), (1, 1, 1), (-0.5, 0.5, 0.0), "fcc"),
    "fcc 60° ½[01̄1](111), line [1̄10]": ((-1, 1, 0), (1, 1, 1), (0.0, -0.5, 0.5), "fcc"),
    "bcc screw ½[111](1̄10), line [111]": ((1, 1, 1), (-1, 1, 0), (0.5, 0.5, 0.5), "bcc"),
    "bcc edge ½[111](1̄10), line [112̄]": ((1, 1, -2), (-1, 1, 0), (0.5, 0.5, 0.5), "bcc"),
}  # fmt: skip

#: Cubic elastic constants (GPa) at room temperature, for the anisotropic field.
#: Simmons & Wang, *Single Crystal Elastic Constants* (1971).
CUBIC_CONSTANTS: dict[str, tuple[float, float, float]] = {
    "Al": (107.3, 60.9, 28.3), "Cu": (168.4, 121.4, 75.4), "Ni": (246.5, 147.3, 124.7),
    "Ag": (124.0, 93.4, 46.1), "Au": (192.9, 163.8, 41.5), "Pt": (346.7, 250.7, 76.5),
    "Pd": (227.1, 176.0, 71.7), "Fe": (231.4, 134.7, 116.4), "W": (522.4, 204.4, 160.6),
    "Mo": (440.8, 172.4, 121.7), "Nb": (246.5, 133.3, 28.7), "Ta": (266.3, 158.2, 87.4),
    "Cr": (339.8, 58.6, 99.0), "V": (228.0, 118.7, 42.6),
}  # fmt: skip


@dataclass
class DislocationReport:
    frame: np.ndarray  # rows: x, y, z of the dislocation frame in the crystal's axes
    burgers: np.ndarray  # b in the dislocation frame, Å
    character: str
    n_atoms: int
    n_fixed: int
    field: str
    notes: list[str] = field(default_factory=list)

    @property
    def screw_part(self) -> float:
        return float(self.burgers[2])

    @property
    def edge_part(self) -> float:
        return float(np.hypot(self.burgers[0], self.burgers[1]))

    def summary(self) -> str:
        b = self.burgers
        lines = [
            f"{self.character} dislocation, |b| = {np.linalg.norm(b):.4f} Å "
            f"(edge {self.edge_part:.4f} Å, screw {self.screw_part:.4f} Å), {self.field} field",
            f"{self.n_atoms} atoms, {self.n_fixed} fixed in the outer shell",
            "line along z, glide plane normal along y; the cut is the glide plane at x < 0",
        ]
        return "\n".join(lines + self.notes)


# --------------------------------------------------------------------- elasticity
def cubic_tensor(c11: float, c12: float, c44: float) -> np.ndarray:
    """The 3×3×3×3 stiffness tensor of a cubic crystal in its cube axes."""
    c = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            c[i, i, j, j] = c12
        c[i, i, i, i] = c11
    for i in range(3):
        for j in range(3):
            if i != j:
                c[i, j, i, j] = c[i, j, j, i] = c44
    return c


def rotate_tensor(c: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """C' = R R R R C, with the rows of ``rotation`` the new axes in the old frame."""
    r = np.asarray(rotation, float)
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", r, r, r, r, c, optimize=True)


def zener_ratio(c11: float, c12: float, c44: float) -> float:
    return 2.0 * c44 / (c11 - c12)


@dataclass
class Stroh:
    p: np.ndarray  # (3,) complex, Im > 0
    a: np.ndarray  # (3, 3) complex: a[:, k]
    l: np.ndarray  # (3, 3) complex: l[:, k]  # noqa: E741


def stroh(c: np.ndarray) -> Stroh:
    """The Stroh eigen-solution for stiffness ``c`` in the dislocation frame."""
    q = c[:, 0, :, 0]
    r = c[:, 0, :, 1]
    t = c[:, 1, :, 1]
    t_inv = np.linalg.inv(t)
    n1 = -t_inv @ r.T
    n3 = r @ t_inv @ r.T - q
    big = np.block([[n1, t_inv], [n3, n1.T]])
    vals, vecs = np.linalg.eig(big)
    upper = np.argsort(-vals.imag)[:3]
    p = vals[upper]
    if np.min(np.abs(np.subtract.outer(p, p)) + np.eye(3) * 10) < 1e-5:
        raise BuildError("the elastic constants are isotropic in this frame, where the "
                         "Stroh solution is degenerate; use the isotropic field")  # fmt: skip
    a = vecs[:3, upper]
    ell = vecs[3:, upper]
    norm = np.sqrt(2.0 * np.einsum("ia,ia->a", a, ell))
    return Stroh(p, a / norm, ell / norm)


def displacement(points: np.ndarray, burgers: np.ndarray, *, nu: float | None = None,
                 stiffness: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """Displacement at ``points`` (dislocation frame: line along z, glide plane y = 0,
    line through the origin) of a dislocation with Burgers vector ``burgers``.

    Give Poisson's ratio ``nu`` for the isotropic field, or ``stiffness`` (3×3×3×3 in
    the dislocation frame) for the anisotropic one.
    """
    pts = np.asarray(points, float).reshape(-1, 3)
    b = np.asarray(burgers, float)
    x, y = pts[:, 0], pts[:, 1]
    if stiffness is not None:
        s = stroh(stiffness)
        z = x[:, None] + s.p[None, :] * y[:, None]  # (N, 3)
        weight = s.l.T @ b  # (3,): l_k · b
        u = (np.log(z) * weight[None, :]) @ s.a.T  # Σ_k a_k (l_k·b) ln z_k
        return np.imag(u) / np.pi
    if nu is None:
        raise BuildError("give Poisson's ratio or the elastic constants")
    if not -1.0 < nu < 0.5:
        raise BuildError("Poisson's ratio must be between −1 and 0.5")
    theta = np.arctan2(y, x)
    r2 = np.maximum(x * x + y * y, 1e-12)
    be, bs = b[0], b[2]
    bc = b[1]
    if abs(bc) > 1e-9:
        raise BuildError("the Burgers vector must lie in the glide plane (no y component)")
    u = np.zeros_like(pts)
    u[:, 2] = bs * theta / (2 * np.pi)
    u[:, 0] = be / (2 * np.pi) * (theta + x * y / (2 * (1 - nu) * r2))
    u[:, 1] = -be / (2 * np.pi) * ((1 - 2 * nu) / (4 * (1 - nu)) * np.log(r2)
                                   + (x * x - y * y) / (4 * (1 - nu) * r2))  # fmt: skip
    return u


# --------------------------------------------------------------------- building
def frame_for(cell: np.ndarray, line, plane) -> tuple[np.ndarray, np.ndarray]:
    """Integer lattice directions (rows: x, y, z) for the dislocation cell, and the
    Cartesian rotation whose rows are the unit x, y, z axes."""
    cell = np.asarray(cell, float)
    line = np.asarray(line, float)
    if not line.any():
        raise BuildError("give the line direction")
    zc = line @ cell
    zc /= np.linalg.norm(zc)
    yc = normal_of(cell, plane)
    if abs(yc @ zc) > 1e-6:
        raise BuildError("the line must lie in the glide plane: [uvw] · (hkl) must be zero")
    xc = np.cross(yc, zc)
    ux = shortest_along(cell, xc, max_index=8)
    uy = shortest_along(cell, yc, max_index=8)
    uz = shortest_along(cell, zc, max_index=8)
    if ux is None or uy is None or uz is None:
        raise BuildError("no small lattice vectors along this frame; try a lower-index "
                         "line or plane")  # fmt: skip
    return np.array([ux, uy, uz], int), np.array([xc, yc, zc])


def build_dislocation(
    crystal, line, plane, burgers, *, radius: float = 30.0, length: float = 0.0,
    nu: float | None = 0.33, cubic: tuple[float, float, float] | None = None,
    fixed_shell: float = 5.0, vacuum: float = 0.0,
):  # fmt: skip
    """Build the dislocated crystal. Returns ``(atoms, DislocationReport)``.

    ``crystal`` is the bulk to cut from, in its conventional cell (an ASE Atoms);
    ``burgers`` is b in fractions of that cell's vectors (½[1̄10] is (−0.5, 0.5, 0)).
    ``length`` is the extent along the line in Å (0: one repeat of the cell along
    it). ``cubic`` = (C11, C12, C44) asks for the anisotropic field. ``vacuum`` pads
    the box round the cylinder; the box is periodic only along the line.
    """
    from ase.build import make_supercell

    if radius <= 2.0:
        raise BuildError("the radius must be more than 2 Å")
    cell = np.asarray(crystal.cell.array, float)
    if abs(np.linalg.det(cell)) < 1e-9 or not crystal.pbc.all():
        raise BuildError("start from a bulk crystal (periodic in all three directions)")
    p_int, rot = frame_for(cell, line, plane)
    if np.linalg.det(p_int) < 0:
        p_int[0] *= -1
        rot[0] *= -1
    b_cart = np.asarray(burgers, float) @ cell
    b_frame = rot @ b_cart
    notes: list[str] = []
    if abs(b_frame[1]) > 1e-6 * max(1.0, np.linalg.norm(b_frame)):
        raise BuildError("b does not lie in the glide plane, so this is not a glide "
                         "dislocation; check the plane and b")  # fmt: skip

    oriented = make_supercell(crystal, p_int, wrap=True)
    # rotate so the cell vectors lie along x, y, z
    oriented.set_cell(oriented.cell.array @ rot.T, scale_atoms=True)
    lx, ly, lz = (np.linalg.norm(v) for v in oriented.cell.array)
    reps = (int(np.ceil(2 * radius / lx)) + 1, int(np.ceil(2 * radius / ly)) + 1,
            max(1, int(np.ceil(length / lz))) if length > 0 else 1)  # fmt: skip
    big = oriented.repeat(reps)
    pos = big.get_positions()
    # the line between atomic planes (y) and between columns (x), near the middle
    centre = np.array([_between(pos[:, 0], 0.5 * reps[0] * lx),
                       _between(pos[:, 1], 0.5 * reps[1] * ly), 0.0])  # fmt: skip
    rel = pos - centre
    keep = np.hypot(rel[:, 0], rel[:, 1]) <= radius
    big = big[keep]
    rel = rel[keep]

    character = _character(b_frame)
    zener = None
    if cubic is not None:
        c11, c12, c44 = (float(v) for v in cubic)
        zener = zener_ratio(c11, c12, c44)
        if abs(zener - 1.0) < 0.02:
            nu_eff = c12 / (c11 + c12)
            notes.append(f"Zener ratio {zener:.3f} is isotropic; the isotropic field with "
                         f"nu = C12/(C11+C12) = {nu_eff:.3f} was used")  # fmt: skip
            u = displacement(rel, b_frame, nu=nu_eff)
            kind = "isotropic"
        else:
            cubes = np.eye(3)  # cubic constants are in the crystal's cube axes
            c = rotate_tensor(cubic_tensor(c11, c12, c44), rot @ cubes)
            u = displacement(rel, b_frame, stiffness=c)
            kind = f"anisotropic (Zener ratio {zener:.2f})"
    else:
        u = displacement(rel, b_frame, nu=nu)
        kind = f"isotropic (nu = {nu:g})"
    if (np.abs(u[:, :2]).max() if len(u) else 0) > 0.5 * float(np.linalg.norm(b_frame)) + 5:
        notes.append("the field is large near the core; relax the structure before using it")

    out = big.copy()
    out.set_positions(rel + u)
    r_out = radius + 0.5 * float(np.linalg.norm(b_frame)) + vacuum
    side = 2.0 * r_out + 1.0
    out.set_cell([side, side, lz * reps[2]])
    out.translate([side / 2, side / 2, 0.0])
    out.pbc = (False, False, True)
    out.wrap()
    n_fixed = 0
    if fixed_shell > 0:
        from ase.constraints import FixAtoms

        held = np.flatnonzero(np.hypot(rel[:, 0], rel[:, 1]) > radius - fixed_shell)
        out.set_constraint(FixAtoms(indices=held))
        n_fixed = len(held)
    report = DislocationReport(rot, b_frame, character, len(out), n_fixed, kind, notes)
    return out, report


def _between(values: np.ndarray, near: float) -> float:
    """A coordinate halfway between two neighbouring distinct values, close to ``near``."""
    levels = np.unique(np.round(values, 3))
    if len(levels) < 2:
        return near
    mids = (levels[:-1] + levels[1:]) / 2.0
    return float(mids[np.argmin(np.abs(mids - near))])


def _character(b: np.ndarray) -> str:
    edge, screw = np.hypot(b[0], b[1]), abs(b[2])
    if edge < 1e-6:
        return "screw"
    if screw < 1e-6:
        return "edge"
    angle = np.degrees(np.arctan2(edge, screw))
    return f"mixed ({angle:.0f}°)"


def burgers_closure(field_fn, radius: float = 5.0, n: int = 721) -> np.ndarray:
    """u just above the cut minus u just below it, reached the long way round the line:
    the closure failure of a circuit, which is b for a dislocation (validation)."""
    t = np.linspace(-np.pi + 1e-9, np.pi - 1e-9, n)
    ring = np.stack([radius * np.cos(t), radius * np.sin(t), np.zeros_like(t)], axis=1)
    u = field_fn(ring)
    steps = np.diff(u, axis=0)
    return steps.sum(axis=0)
