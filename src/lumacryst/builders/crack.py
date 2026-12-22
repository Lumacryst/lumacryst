"""Cracks: the displacement field round a crack tip (B32) and the strain a stress
causes (B33).

**Cracks.** Linear elastic fracture mechanics gives the displacement of every point of
an isotropic solid near the tip of a sharp crack, for each of the three ways a crack
can be loaded (Irwin 1957; Anderson, *Fracture Mechanics*, table 2.2). With the tip at
the origin, the crack lying along −x in the plane y = 0, the front along z, and (r, θ)
polar coordinates in the x-y plane:

    mode I   (opening)   u_x = K/(2μ)·√(r/2π)·cos(θ/2)·(κ − cos θ)
                         u_y = K/(2μ)·√(r/2π)·sin(θ/2)·(κ − cos θ)
    mode II  (sliding)   u_x = K/(2μ)·√(r/2π)·sin(θ/2)·(κ + 2 + cos θ)
                         u_y = −K/(2μ)·√(r/2π)·cos(θ/2)·(κ − 2 + cos θ)
    mode III (tearing)   u_z = (2K/μ)·√(r/2π)·sin(θ/2)

K is the stress intensity factor, μ the shear modulus and κ = 3 − 4·nu in plane strain
(a thick sample, and what a cell periodic along the front is) or (3 − nu)/(1 + nu) in
plane stress. The field is the leading term: right near the tip, and for a crystal
only as good as treating it as isotropic. It is not periodic across the crack, so the
cell's boundaries in x and y no longer match: add vacuum there, or hold the border
atoms where the field puts them, as is usual for a K-controlled simulation.

**Stress.** Hooke's law backwards: a stress sigma strains a crystal by ε = S·sigma, with
S = C⁻¹ the compliance. In Voigt notation with engineering shears sigma = C·ε, so ε is the
solution of that. Linear elasticity: good to a per cent or two of strain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODES = ("I", "II", "III")
AXES = {"x": 0, "y": 1, "z": 2}
MPA_SQRT_M = 100.0  # 1 MPa·√m in GPa·√Å


class CrackError(ValueError):
    pass


def kappa(nu: float, plane_stress: bool = False) -> float:
    return (3.0 - nu) / (1.0 + nu) if plane_stress else 3.0 - 4.0 * nu


def crack_field(x, y, mode: str, k: float, mu: float, nu: float,
                plane_stress: bool = False) -> np.ndarray:  # fmt: skip
    """Displacements (…, 3) in Å at points (x, y) in Å from the tip, in the crack's own
    axes (crack along −x, plane normal y, front z). ``k`` in MPa·√m, ``mu`` in GPa."""
    if mode not in MODES:
        raise CrackError(f"unknown mode {mode!r}; choose from {MODES}")
    if mu <= 0:
        raise CrackError("the shear modulus must be positive")
    if not -1.0 < nu < 0.5:
        raise CrackError("Poisson's ratio lies between −1 and 0.5")
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    r = np.hypot(x, y)
    theta = np.arctan2(y, x)
    root = np.sqrt(r / (2 * np.pi))
    amplitude = k * MPA_SQRT_M / (2 * mu) * root
    kap = kappa(nu, plane_stress)
    c, s, cos = np.cos(theta / 2), np.sin(theta / 2), np.cos(theta)
    u = np.zeros((*x.shape, 3))
    if mode == "I":
        u[..., 0] = amplitude * c * (kap - cos)
        u[..., 1] = amplitude * s * (kap - cos)
    elif mode == "II":
        u[..., 0] = amplitude * s * (kap + 2 + cos)
        u[..., 1] = -amplitude * c * (kap - 2 + cos)
    else:
        u[..., 2] = 4 * amplitude * s
    return u


def griffith_k(surface_energy: float, young: float, nu: float,
               plane_stress: bool = False) -> float:  # fmt: skip
    """The stress intensity (MPa·√m) at which a brittle crack can grow (Griffith):
    K = √(2·gamma·E'), E' = E/(1 − nu²) in plane strain. gamma in J/m², E in GPa."""
    if surface_energy <= 0 or young <= 0:
        raise CrackError("the surface energy and Young's modulus must be positive")
    effective = young if plane_stress else young / (1.0 - nu**2)
    return float(np.sqrt(2.0 * surface_energy * effective * 1e9) / 1e6)


def isotropic_moduli(stiffness) -> tuple[float, float, float]:
    """(μ, nu, E) of the isotropic solid nearest a crystal: Hill's average of the
    Voigt and Reuss bounds of its 6×6 stiffness (GPa)."""
    c = _stiffness(stiffness)
    s = np.linalg.inv(c)
    kv = (c[0, 0] + c[1, 1] + c[2, 2] + 2 * (c[0, 1] + c[0, 2] + c[1, 2])) / 9
    gv = (c[0, 0] + c[1, 1] + c[2, 2] - c[0, 1] - c[0, 2] - c[1, 2]
          + 3 * (c[3, 3] + c[4, 4] + c[5, 5])) / 15  # fmt: skip
    kr = 1 / (s[0, 0] + s[1, 1] + s[2, 2] + 2 * (s[0, 1] + s[0, 2] + s[1, 2]))
    gr = 15 / (4 * (s[0, 0] + s[1, 1] + s[2, 2]) - 4 * (s[0, 1] + s[0, 2] + s[1, 2])
               + 3 * (s[3, 3] + s[4, 4] + s[5, 5]))  # fmt: skip
    bulk, shear = (kv + kr) / 2, (gv + gr) / 2
    young = 9 * bulk * shear / (3 * bulk + shear)
    return float(shear), float((3 * bulk - 2 * shear) / (2 * (3 * bulk + shear))), float(young)


@dataclass
class CrackReport:
    mode: str
    k: float
    tip: tuple[float, float, float]
    largest: float  # Å, the largest displacement
    opening: float  # Å, between the faces at the far end of the crack
    closest: float  # Å, the closest pair afterwards
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        kind = {"I": "opening", "II": "sliding", "III": "tearing"}[self.mode]
        lines = [f"Mode {self.mode} ({kind}) crack, K = {self.k:g} MPa·√m; largest "
                 f"displacement {self.largest:.2f} Å, the two faces {self.opening:.2f} Å from "
                 f"each other at the edge; closest atoms {self.closest:.2f} Å."]  # fmt: skip
        return "\n".join(lines + self.notes)


def insert_crack(atoms, mode: str = "I", k: float = 1.0, mu: float = 50.0, nu: float = 0.3,
                 tip=(0.5, 0.5, 0.5), front: str = "z", normal: str = "y",
                 plane_stress: bool = False, vacuum: float = 0.0):  # fmt: skip
    """ASE Atoms with the crack-tip field applied, and a :class:`CrackReport`.

    ``tip`` is where the tip is, in fractional coordinates of the cell (the centre by
    default). ``front`` and ``normal`` are the Cartesian axes of the crack front and
    of the crack plane's normal; the crack runs back from the tip along minus the
    third axis. ``vacuum`` (Å) is added on the cell vectors across the crack."""
    if front not in AXES or normal not in AXES or front == normal:
        raise CrackError("the front and the plane normal are two different axes of x, y, z")
    if atoms.cell.rank < 3:
        raise CrackError("a crack is put into a crystal with a cell")
    iz, iy = AXES[front], AXES[normal]
    ix = 3 - iz - iy
    # right-handed crack axes: x = y × z
    sign = float(np.linalg.det(np.eye(3)[[ix, iy, iz]]))
    out = atoms.copy()
    origin = np.asarray(tip, float) @ out.cell.array
    rel = out.positions - origin
    u = crack_field(sign * rel[:, ix], rel[:, iy], mode, k, mu, nu, plane_stress)
    shift = np.zeros_like(rel)
    shift[:, ix], shift[:, iy], shift[:, iz] = sign * u[:, 0], u[:, 1], u[:, 2]
    out.positions += shift
    notes = []
    across = [j for j in range(3) if abs(out.cell.array[j, iz]) < 0.9 * np.linalg.norm(out.cell[j])]
    if len(across) != 2:
        notes.append("No cell vector lies along the crack front: the field is applied in "
                     "Cartesian axes, so orient the crystal first (Build → Orient).")  # fmt: skip
    if vacuum > 0:
        for j in across:
            out.center(vacuum=vacuum / 2, axis=j)
    else:
        notes.append("The cell's boundaries across the crack no longer match: add vacuum "
                     "there, or fix the border atoms before running anything.")  # fmt: skip
    reach = float(np.abs(rel[:, ix]).max())
    faces = crack_field(-reach, np.array([1e-9, -1e-9]), mode, k, mu, nu, plane_stress)
    opening = float(np.linalg.norm(faces[0] - faces[1]))
    largest = float(np.linalg.norm(shift, axis=1).max())
    if largest > 0.5 * reach:
        notes.append("The displacements are as large as the sample: K is far beyond what "
                     "this size can hold. Typical values are 0.2 to 2 MPa·√m.")  # fmt: skip
    from lumacryst.core.neighbors import neighbor_list

    d = neighbor_list("d", out, 3.0) if len(out) > 1 else np.array([])
    closest = float(d.min()) if len(d) else float("nan")
    if len(d) and closest < 1.0:
        notes.append(
            "Some atoms ended closer than 1 Å (across a boundary that no longer "
            "matches, or where the faces are pressed together): relax before use."
        )
    return out, CrackReport(mode, float(k), tuple(float(v) for v in origin), largest, opening,
                            closest, notes)  # fmt: skip


# ------------------------------------------------------------------ B33
def _stiffness(stiffness) -> np.ndarray:
    c = np.asarray(stiffness, float)
    if c.shape != (6, 6):
        raise CrackError("the elastic constants are a 6×6 matrix in GPa")
    c = (c + c.T) / 2
    if np.linalg.eigvalsh(c).min() <= 0:
        raise CrackError("these elastic constants are not those of a stable crystal "
                         "(the matrix is not positive definite)")  # fmt: skip
    return c


@dataclass
class StressReport:
    stress: tuple[float, ...]  # GPa, Voigt
    strain: tuple[float, ...]  # fractions, Voigt, engineering shears
    volume_change: float
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        names = ("xx", "yy", "zz", "yz", "xz", "xy")
        e = "  ".join(f"{n} {100 * v:+.3f} %" for n, v in zip(names, self.strain, strict=True)
                      if abs(v) > 1e-9)  # fmt: skip
        head = f"Strain: {e or 'none'}; volume {100 * self.volume_change:+.3f} %."
        return "\n".join([head, *self.notes])


def strain_for_stress(stress, stiffness) -> StressReport:
    """The strain a stress causes. ``stress`` is the six components
    (xx, yy, zz, yz, xz, xy) in GPa,
    tension positive (a pressure p is −p on the first three); ``stiffness`` the 6×6
    elastic constants in GPa, in the same Cartesian axes as the structure."""
    sigma = np.asarray(stress, float)
    if sigma.shape != (6,):
        raise CrackError("give six stress components")
    strain = np.linalg.solve(_stiffness(stiffness), sigma)
    notes = []
    if np.abs(strain).max() > 0.03:
        notes.append(f"The largest strain is {100 * np.abs(strain).max():.1f} %: beyond a few "
                     "per cent a crystal is no longer linear, so the stress reached will "
                     "differ from the one asked for.")  # fmt: skip
    full = np.array([[1 + strain[0], strain[5] / 2, strain[4] / 2],
                     [strain[5] / 2, 1 + strain[1], strain[3] / 2],
                     [strain[4] / 2, strain[3] / 2, 1 + strain[2]]])  # fmt: skip
    return StressReport(tuple(float(v) for v in sigma), tuple(float(v) for v in strain),
                        float(np.linalg.det(full) - 1.0), notes)  # fmt: skip
