"""Validation for spin spirals (L05).

1. Geometry. Every moment of a cycloid, a helix and a spiral in a given plane lies in
   its plane (to 1e-12 μB), with the major and minor amplitudes asked for. A cycloid's
   plane holds k; a helix's plane is perpendicular to it.
2. Periodicity. For every pair of magnetic atoms in the supercell, also across its
   boundary, the moment turns by exactly 2 pi k.r between them (r the vector joining
   them): the commensurate k really is periodic in the cell that is built.
3. Independent formulas. For a circular spiral the classical Heisenberg energy summed
   in real space over the built supercell, sum over pairs J S_i.S_j, equals the
   reciprocal-space formula S^2 J(q) per atom with J(q) = 1/2 sum_n J_n sum_d cos(2 pi q.d)
   (Luttinger-Tisza), to 1e-10 relative.
4. Experiment. CeSiI: with the exchange constants of Simeth et al. (Phys. Rev. Lett.,
   in press; arXiv:2605.28698), J2 = -0.39 meV (Ce-Ce 4.17 Å) and J4 = +0.62 meV
   (7.23 Å), the spirals the tool builds along a* (k = n/m, m up to 12) are lowest at
   the fraction nearest the minimum of J(q), and that minimum is within 0.01 of the
   k_a = 0.278 measured by Okuma et al., Phys. Rev. Materials 5, L121401 (2021).
5. Refined structure. The CeSiI example cycloid has Okuma's moments: 1.024 μB along c,
   0.71 μB along a*, k = (2/7, 0, 1/5), within 0.008 r.l.u. of (0.27806, 0, 0.1936).

Run: python validation/spin_spiral.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.spacegroup import crystal

from lumacryst.builders.spin_spiral import build_spiral
from lumacryst.core.data import Structure
from lumacryst.core.neighbors import neighbor_list

rows: list[tuple[str, str, str, bool]] = []


def check(what: str, reference: str, got: str, ok: bool) -> bool:
    rows.append((what, reference, got, ok))
    return ok


def cesii() -> Structure:
    """P-3m1; Okuma et al. (2021), Supplementary Table 1 (neutron data, 19.4 K)."""
    return Structure.from_ase(crystal(
        ["Ce", "I", "Si"], basis=[(0, 0, 0.1751), (1 / 3, 2 / 3, 0.3548), (1 / 3, 2 / 3, 0.9924)],
        spacegroup=164, cellpar=[4.1697, 4.1697, 11.6581, 90, 90, 120]))  # fmt: skip


def triangular(a: float = 4.17) -> Structure:
    """One triangular Ce layer, a = 4.17 Å, 20 Å of vacuum."""
    from ase import Atoms

    cell = [[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20.0]]
    return Structure.from_ase(Atoms("Ce", cell=cell, pbc=True, positions=[[0, 0, 10.0]]))


# --------------------------------------------------------------------------- 1. geometry
def geometry() -> bool:
    ok = True
    s = cesii()
    for kind, axis in (("cycloid", (0, 0, 1)), ("helix", (0, 0, 1)), ("plane", (0, 1, 0))):
        r = build_spiral(s, (0.27806, 0, 0.1936), kind, axis, major=1.5, minor=0.6)
        m = r.structure.get_property("initial_magmoms")[list(r.magnetic)]
        normal = np.cross(r.e1, r.e2)
        off = float(np.abs(m @ normal).max())
        a1, a2 = np.abs(m @ r.e1).max(), np.abs(m @ r.e2).max()
        k_cart = r.approximant.k_used @ np.linalg.inv(s.cell).T
        k_hat = k_cart / np.linalg.norm(k_cart)
        if kind == "cycloid":
            plane_ok, plane = abs(k_hat @ normal) < 1e-12, "that holds k"
        elif kind == "helix":
            plane_ok, plane = abs(abs(k_hat @ normal) - 1) < 1e-12, "perpendicular to k"
        else:
            b = s.cell[1] / np.linalg.norm(s.cell[1])
            plane_ok, plane = abs(abs(b @ normal) - 1) < 1e-12, "perpendicular to b"
        sizes_ok = abs(a1 - 1.5) < 2e-2 and a2 <= 0.6 + 1e-12
        ok &= check(f"{kind}: moments in a plane {plane}",
                    "0 out of plane; 1.5 and 0.6 μB",
                    f"{off:.1e} μB out; {a1:.4f} and {a2:.4f} μB",
                    off < 1e-12 and plane_ok and sizes_ok)  # fmt: skip
    return ok


# --------------------------------------------------------------------------- 2. periodicity
def periodicity() -> bool:
    s = cesii()
    r = build_spiral(s, (0.27806, 0, 0.1936), "cycloid", (0, 0, 1), major=1.0, minor=1.0)
    atoms = r.structure.to_ase()
    m = atoms.arrays["initial_magmoms"]
    ce = np.array(r.magnetic)
    i, j, vec = neighbor_list("ijD", atoms[ce], 9.0)
    # angle of each moment in the spin plane
    phi = np.arctan2(m[ce] @ r.e2, m[ce] @ r.e1)
    turn = np.angle(np.exp(1j * (phi[j] - phi[i])))
    expect = np.angle(np.exp(1j * 2 * np.pi * (vec @ np.linalg.inv(s.cell) @ r.approximant.k_used)))
    worst = float(np.abs(np.angle(np.exp(1j * (turn - expect)))).max())
    return check(f"turn between {len(i)} Ce pairs (to 9 Å, across the boundary)",
                 "2π k·r", f"largest error {worst:.1e} rad", worst < 1e-9)  # fmt: skip


# --------------------------------------------------------------------------- 3. energies
J_PRL = {4.17: -0.39, 7.2226: 0.62}  # meV by Ce-Ce distance in the layer; - = ferromagnetic


def real_space_energy(r, couplings: dict[float, float]) -> float:
    """Sum over pairs of J m_i.m_j per magnetic atom (meV), unit moments assumed."""
    atoms = r.structure.to_ase()
    ce = np.array(r.magnetic)
    m = atoms.arrays["initial_magmoms"][ce]
    m = m / np.linalg.norm(m, axis=1)[:, None]
    i, j, d = neighbor_list("ijd", atoms[ce], max(couplings) + 0.1)
    e = 0.0
    for dist, J in couplings.items():
        pick = np.abs(d - dist) < 0.02
        e += 0.5 * J * float(np.sum(np.einsum("ij,ij->i", m[i[pick]], m[j[pick]])))
    return e / len(ce)


def jq(h: float, k: float, couplings: dict[float, float], a: float = 4.17) -> float:
    """Reciprocal-space energy per atom of a planar spiral with q = h a* + k b* (meV)."""
    shells = {4.17: [(1, 0), (0, 1), (1, 1)], 7.2226: [(2, 1), (1, 2), (1, -1)]}
    total = 0.0
    for dist, J in couplings.items():
        total += J * sum(np.cos(2 * np.pi * (h * u + k * v)) for u, v in shells[dist])
    return total  # 1/2 x 2 (each shell lists one of each +-d pair)


def energies() -> bool:
    ok = True
    worst = 0.0
    for k in ((1 / 4, 0, 0), (2 / 7, 0, 0), (1 / 3, 1 / 3, 0), (2 / 5, 1 / 5, 0)):
        r = build_spiral(triangular(), k, "helix", (0, 0, 1), elements=("Ce",), max_repeat=12)
        e_real = real_space_energy(r, J_PRL)
        e_q = jq(k[0], k[1], J_PRL)
        worst = max(worst, abs(e_real - e_q) / abs(e_q))
    ok &= check("Heisenberg energy, real space vs J(q), 4 spirals",
                "equal", f"largest difference {worst:.1e} relative", worst < 1e-10)  # fmt: skip
    return ok


# --------------------------------------------------------------------------- 4. experiment
def experiment() -> bool:
    from fractions import Fraction

    candidates = sorted({Fraction(n, m) for m in range(2, 13) for n in range(1, m)
                         if Fraction(n, m) < Fraction(1, 2)})  # fmt: skip
    energy = {}
    for f in candidates:
        r = build_spiral(triangular(), (float(f), 0, 0), "helix", (0, 0, 1),
                         elements=("Ce",), max_repeat=12)  # fmt: skip
        energy[f] = real_space_energy(r, J_PRL)
    best = min(energy, key=energy.get)
    measured = 0.27806
    fine = np.linspace(0, 0.5, 50001)
    model = float(fine[np.argmin([jq(h, 0, J_PRL) for h in fine])])
    nearest = min(candidates, key=lambda f: abs(float(f) - model))
    ok = check("CeSiI: lowest built spiral along a* (PRL's J2, J4)",
               f"the fraction nearest J(q)'s minimum, {nearest}",
               f"{best} ({float(best):.4f})", best == nearest)  # fmt: skip
    ok &= check("CeSiI: the model's own k_a vs neutron diffraction", f"{measured} ± 0.01",
                f"{model:.4f}", abs(model - measured) < 0.01)  # fmt: skip
    return ok


# --------------------------------------------------------------------------- 5. example
def example() -> bool:
    from lumacryst.support import gallery

    ex = gallery.by_key("cesii_cycloid")
    data = ex.step.apply(ex.build())
    s = data.structure
    m = s.get_property("initial_magmoms")
    ce = [i for i, el in enumerate(s.symbols) if el == "Ce"]
    c = np.array([0, 0, 1.0])
    along_c = float(np.abs(m[ce] @ c).max())
    in_plane = float(np.linalg.norm(m[ce] - np.outer(m[ce] @ c, c), axis=1).max())
    r = ex.step.build(ex.build())
    return check("CeSiI example: moments and k", "1.024 μB ∥ c, 0.71 μB ∥ a*; k within 0.008",
                 f"{along_c:.3f} and {in_plane:.3f} μB; {r.approximant.describe()}, "
                 f"off by {r.approximant.error:.4f}",
                 abs(along_c - 1.024) < 0.02 and abs(in_plane - 0.71) < 0.02
                 and r.approximant.error < 0.008)  # fmt: skip


def main() -> int:
    ok = geometry() & periodicity() & energies() & experiment() & example()
    width = max(len(r[0]) for r in rows) + 2
    ref_w = max(len(r[1]) for r in rows) + 2
    print(f"{'check':<{width}}{'reference':<{ref_w}}LumaCryst")
    for what, ref, got, good in rows:
        print(f"{what:<{width}}{ref:<{ref_w}}{got}  {'ok' if good else 'FAIL'}")
    print("All checks passed." if ok else "Some checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
