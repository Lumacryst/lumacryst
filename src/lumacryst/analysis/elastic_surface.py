"""Elastic anisotropy in every direction (K03).

From the 6×6 stiffness matrix: Young's modulus and linear compressibility along a
direction, and the largest and smallest shear modulus and Poisson's ratio over the
directions perpendicular to it. The formulas are the tensor transformation of the
compliance S = C⁻¹ (Nye, *Physical Properties of Crystals*; the quantities are those
of Marmier et al.'s ElAM and Gaillac et al.'s ELATE, written here from the tensor):

    1/E(n)   = S_ijkl n_i n_j n_k n_l
    β(n)     = S_ijkk n_i n_j
    1/G(n,m) = 4 S_ijkl n_i m_j n_k m_l
    nu(n,m)  = −S_ijkl n_i n_j m_k m_l · E(n)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


class ElasticSurfaceError(ValueError):
    """The tensor cannot be used."""


def compliance_tensor(c_voigt) -> np.ndarray:
    """The 3×3×3×3 compliance from a 6×6 stiffness in GPa (result in 1/GPa)."""
    c = np.asarray(c_voigt, float)
    if c.shape != (6, 6):
        raise ElasticSurfaceError("the stiffness is a 6×6 matrix")
    c = 0.5 * (c + c.T)
    if np.linalg.eigvalsh(c).min() <= 0:
        raise ElasticSurfaceError(
            "the stiffness matrix is not positive definite: the crystal "
            "is not mechanically stable, and its moduli mean nothing"
        )
    s = np.linalg.inv(c)
    out = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_PAIRS):
        for b, (k, m) in enumerate(_PAIRS):
            # compliance carries factors of 2 and 4 on the shear components
            value = s[a, b] / ((1 if a < 3 else 2) * (1 if b < 3 else 2))
            for p, q in {(i, j), (j, i)}:
                for r, t in {(k, m), (m, k)}:
                    out[p, q, r, t] = value
    return out


def directions(n_theta: int = 61, n_phi: int = 121):
    """Unit vectors on a θ, φ grid: (n_theta, n_phi, 3), with θ and φ."""
    theta = np.linspace(0.0, np.pi, n_theta)
    phi = np.linspace(0.0, 2 * np.pi, n_phi)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    n = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)
    return n, theta, phi


def youngs(s4: np.ndarray, n: np.ndarray) -> np.ndarray:
    return 1.0 / np.einsum("ijkl,...i,...j,...k,...l->...", s4, n, n, n, n)


def compressibility(s4: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Linear compressibility in 1/TPa (the strain along n per unit pressure)."""
    return 1000.0 * np.einsum("ijkk,...i,...j->...", s4, n, n)


def _perpendiculars(n: np.ndarray, count: int) -> np.ndarray:
    """``count`` unit vectors round the circle perpendicular to each n: (..., count, 3)."""
    helper = np.where(np.abs(n[..., 2:3]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
    a = np.cross(n, helper)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    b = np.cross(n, a)
    chi = np.linspace(0.0, np.pi, count, endpoint=False)  # m and −m are the same
    return np.cos(chi)[:, None] * a[..., None, :] + np.sin(chi)[:, None] * b[..., None, :]


def shear(s4: np.ndarray, n: np.ndarray, count: int = 90):
    """(smallest, largest) shear modulus over the directions perpendicular to n."""
    m = _perpendiculars(n, count)
    inv = 4.0 * np.einsum("ijkl,...i,...cj,...k,...cl->...c", s4, n, m, n, m)
    g = 1.0 / inv
    return g.min(axis=-1), g.max(axis=-1)


def poisson(s4: np.ndarray, n: np.ndarray, count: int = 90):
    """(smallest, largest) Poisson's ratio for a pull along n."""
    m = _perpendiculars(n, count)
    nu = -np.einsum("ijkl,...i,...j,...ck,...cl->...c", s4, n, n, m, m) * youngs(s4, n)[..., None]
    return nu.min(axis=-1), nu.max(axis=-1)


@dataclass
class Extremes:
    name: str
    unit: str
    low: float
    high: float
    low_direction: np.ndarray
    high_direction: np.ndarray

    @property
    def ratio(self) -> float:
        return self.high / self.low if self.low > 0 else float("inf")


@dataclass
class ElasticSurface:
    c: np.ndarray
    n: np.ndarray  # (n_theta, n_phi, 3)
    young: np.ndarray
    beta: np.ndarray
    g_min: np.ndarray
    g_max: np.ndarray
    nu_min: np.ndarray
    nu_max: np.ndarray
    extremes: list[Extremes] = field(default_factory=list)

    def surface(self, what: str):
        """(x, y, z, values): the surface r(n) = value(n)·n for plotting."""
        values = {
            "young": self.young,
            "compressibility": self.beta,
            "shear max": self.g_max,
            "shear min": self.g_min,
            "poisson max": self.nu_max,
            "poisson min": self.nu_min,
        }[what]
        r = np.abs(values)[..., None] * self.n
        return r[..., 0], r[..., 1], r[..., 2], values

    def summary(self) -> str:
        lines = []
        for e in self.extremes:
            lo = "[" + " ".join(f"{x:+.2f}" for x in e.low_direction) + "]"
            hi = "[" + " ".join(f"{x:+.2f}" for x in e.high_direction) + "]"
            ratio = f", ratio {e.ratio:.3f}" if e.low > 0 else ""
            lines.append(
                f"{e.name}: {e.low:.3f} {e.unit} along {lo} to {e.high:.3f} {e.unit} "
                f"along {hi}{ratio}"
            )
        nu_low = next(e for e in self.extremes if e.name.startswith("Poisson")).low
        if nu_low < 0:
            lines.append(
                "Poisson's ratio is negative in some direction: the crystal widens "
                "sideways when pulled that way (auxetic)."
            )
        if self.beta.min() < 0:
            lines.append(
                "The linear compressibility is negative in some direction: the "
                "crystal lengthens that way under pressure."
            )
        return "\n".join(lines)


SURFACES = ("young", "compressibility", "shear max", "shear min", "poisson max", "poisson min")


def analyse(c_voigt, n_theta: int = 61, n_phi: int = 121) -> ElasticSurface:
    s4 = compliance_tensor(c_voigt)
    n, _theta, _phi = directions(n_theta, n_phi)
    young = youngs(s4, n)
    beta = compressibility(s4, n)
    g_min, g_max = shear(s4, n)
    nu_min, nu_max = poisson(s4, n)

    def ends(name, unit, low_field, high_field):
        lo = np.unravel_index(np.argmin(low_field), low_field.shape)
        hi = np.unravel_index(np.argmax(high_field), high_field.shape)
        return Extremes(name, unit, float(low_field[lo]), float(high_field[hi]), n[lo], n[hi])

    extremes = [
        ends("Young's modulus", "GPa", young, young),
        ends("Linear compressibility", "TPa⁻¹", beta, beta),
        ends("Shear modulus", "GPa", g_min, g_max),
        ends("Poisson's ratio", "", nu_min, nu_max),
    ]
    return ElasticSurface(
        np.asarray(c_voigt, float), n, young, beta, g_min, g_max, nu_min, nu_max, extremes
    )


def parse_matrix(text: str) -> np.ndarray:
    """A 6×6 stiffness from pasted text: six rows of six numbers, or the upper
    triangle (6, 5, … 1 numbers a row). Commas, semicolons and brackets are ignored."""
    for ch in ",;[]()":
        text = text.replace(ch, " ")
    rows = [[float(x) for x in line.split()] for line in text.splitlines() if line.split()]
    try:
        if [len(r) for r in rows] == [6] * 6:
            return np.array(rows)
        if [len(r) for r in rows] == [6, 5, 4, 3, 2, 1]:
            c = np.zeros((6, 6))
            for i, row in enumerate(rows):
                c[i, i:] = row
            return c + np.triu(c, 1).T
    except ValueError:
        pass
    raise ElasticSurfaceError(
        "give the stiffness as six rows of six numbers in GPa, or its upper triangle"
    )
