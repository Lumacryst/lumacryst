"""Validation for coordination polyhedron metrics (H03).

The published measures of polyhedral distortion have exact values for shapes whose
geometry is known, so every number here is checked against one:

1. A **regular octahedron** and a **regular tetrahedron** built by hand have the
   analytic hull volumes (a³√2/3 and a³/(6√2)), distortion index D = 0, quadratic
   elongation ⟨λ⟩ = 1, bond angle variance σ² = 0 and ECoN equal to the coordination
   number — the definitions all reduce to these for an undistorted polyhedron.
2. A **tetragonally stretched octahedron** (four bonds of 2 Å, two of 2.2 Å) keeps
   every angle at 90°, so σ² stays 0 while D and ⟨λ⟩ grow; D is checked against its
   definition by hand, ⟨λ⟩ against (l_i/l_0)² with l_0 from the stretched volume, and
   ECoN against Hoppe's exponential weights.
3. A **trigonally compressed octahedron** keeps all six bonds equal, so D = 0, but its
   angles tilt: σ² > 0 and matches the variance of the twelve cis angles worked out
   from the coordinates. ⟨λ⟩ rises above 1 as well, which is the point of Robinson's
   measure — the regular reference has the *same volume*, and squashing the shape
   loses volume, so ⟨λ⟩ picks up angular distortion too; the value is checked against
   (l/l₀)² with l₀ from the hull volume computed here.
4. **Rock salt** (NaCl, a = 5.64 Å) built from ASE: both sites are regular octahedra
   with d = a/2, volume (a/2)³·√2/3·2√2 = a³/6, D = 0, ⟨λ⟩ = 1, σ² = 0, ECoN = 6.
5. **Zinc blende** (ZnS, a = 5.41 Å): regular ZnS₄ tetrahedra with d = a√3/4 and the
   tetrahedral angle, so D = 0, ⟨λ⟩ = 1 and σ² = 0.
6. **Rutile TiO₂** (a = 4.594 Å, c = 2.959 Å, x = 0.3053): the TiO₆ octahedron has
   four equatorial bonds of √2·x·a and two apical bonds, a known 4+2 split, so D
   equals the value worked out from those two lengths; its σ² is positive (the real
   O–Ti–O angles are not 90°) and both are compared with the geometry of the cell.
7. **Perovskite SrTiO₃** (a = 3.905 Å): TiO₆ is a regular octahedron with d = a/2
   (D = 0, σ² = 0) while Sr sits in a twelve-fold site, which has no ⟨λ⟩ or σ² by the
   Robinson definition — the code reports those as unavailable rather than inventing
   a number.

Run: python validation/polyhedra.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.spacegroup import crystal

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.analysis.polyhedra import metrics_from_vectors, polyhedra
from lumacryst.core.data import DataCollection, Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def octahedron(d=2.0) -> np.ndarray:
    return np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                    float) * d  # fmt: skip


def tetrahedron(r=2.0) -> np.ndarray:
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    return v / np.linalg.norm(v, axis=1, keepdims=True) * r


def ideal_shapes() -> bool:
    ok = True
    p = metrics_from_vectors(0, "Ti", ["O"] * 6, octahedron(2.0))
    edge = 2.0 * np.sqrt(2)
    volume = edge**3 * np.sqrt(2) / 3
    ok &= check("regular octahedron, d = 2 Å: volume", f"{volume:.4f} Å³",
                f"{p.volume:.4f} Å³", abs(p.volume - volume) < 1e-6)  # fmt: skip
    ok &= check("regular octahedron: D, ⟨λ⟩, σ², ECoN", "0, 1, 0, 6",
                f"{p.distortion:.2g}, {p.elongation:.6f}, {p.angle_variance:.2g}, "
                f"{p.econ:.4f}",
                abs(p.distortion) < 1e-12 and abs(p.elongation - 1) < 1e-9
                and abs(p.angle_variance) < 1e-9 and abs(p.econ - 6) < 1e-9)  # fmt: skip

    q = metrics_from_vectors(1, "Si", ["O"] * 4, tetrahedron(2.0))
    a = 2.0 / np.sqrt(3 / 8)
    volume = a**3 / (6 * np.sqrt(2))
    ok &= check("regular tetrahedron, d = 2 Å: volume", f"{volume:.4f} Å³",
                f"{q.volume:.4f} Å³", abs(q.volume - volume) < 1e-6)  # fmt: skip
    ok &= check("regular tetrahedron: D, ⟨λ⟩, σ², ECoN", "0, 1, 0, 4",
                f"{q.distortion:.2g}, {q.elongation:.6f}, {q.angle_variance:.2g}, "
                f"{q.econ:.4f}",
                abs(q.distortion) < 1e-12 and abs(q.elongation - 1) < 1e-9
                and abs(q.angle_variance) < 1e-9 and abs(q.econ - 4) < 1e-9)  # fmt: skip
    return ok


def distorted_shapes() -> bool:
    ok = True
    v = octahedron(2.0)
    v[4:] *= 1.1  # 4 × 2.0 Å and 2 × 2.2 Å
    p = metrics_from_vectors(2, "Ti", ["O"] * 6, v)
    lengths = np.array([2.0] * 4 + [2.2] * 2)
    want_d = np.abs(lengths - lengths.mean()).mean() / lengths.mean()
    edge = (3 * p.volume / np.sqrt(2)) ** (1 / 3)
    want_lambda = float(np.mean((lengths / (edge / np.sqrt(2))) ** 2))
    want_econ = float(np.exp(1 - (lengths / lengths.min()) ** 6).sum())
    ok &= check("4+2 stretched octahedron: D", f"{want_d:.6f} (by hand)",
                f"{p.distortion:.6f}", abs(p.distortion - want_d) < 1e-9)  # fmt: skip
    ok &= check("4+2 stretched octahedron: ⟨λ⟩", f"{want_lambda:.6f} (from the volume)",
                f"{p.elongation:.6f}", abs(p.elongation - want_lambda) < 1e-9)  # fmt: skip
    ok &= check("4+2 stretched octahedron: σ², ECoN", f"0, {want_econ:.4f}",
                f"{p.angle_variance:.2g}, {p.econ:.4f}",
                abs(p.angle_variance) < 1e-9 and abs(p.econ - want_econ) < 1e-9)  # fmt: skip

    # trigonal compression: squash along [1 1 1], keeping every bond 2 Å long
    axis = np.ones(3) / np.sqrt(3)
    squashed = octahedron(2.0)
    squashed = squashed - 0.25 * np.outer(squashed @ axis, axis)
    squashed = squashed / np.linalg.norm(squashed, axis=1, keepdims=True) * 2.0
    r = metrics_from_vectors(3, "Ti", ["O"] * 6, squashed)
    unit = squashed / 2.0
    i, j = np.triu_indices(6, k=1)
    angles = np.sort(np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", unit[i], unit[j]),
                                                  -1, 1))))[:12]  # fmt: skip
    want_sigma = float(((angles - 90.0) ** 2).sum() / 11)
    from scipy.spatial import ConvexHull

    volume = float(ConvexHull(squashed).volume)
    l0 = ((3 * volume / np.sqrt(2)) ** (1 / 3)) / np.sqrt(2)
    want_lambda = (2.0 / l0) ** 2
    ok &= check("trigonally compressed octahedron: σ²",
                f"{want_sigma:.4f} deg² (cis angles)", f"{r.angle_variance:.4f} deg²",
                abs(r.angle_variance - want_sigma) < 1e-9)  # fmt: skip
    ok &= check("trigonally compressed octahedron: D, ⟨λ⟩",
                f"0 (bonds all 2 Å), {want_lambda:.4f} (from the volume)",
                f"{r.distortion:.2g}, {r.elongation:.4f}",
                abs(r.distortion) < 1e-12 and abs(r.elongation - want_lambda) < 1e-9
                and r.elongation > 1.0)  # fmt: skip
    return ok


def _sites(atoms: Atoms, centers=()) -> list:
    s = Structure.from_ase(atoms)
    data = DataCollection(structure=s, bonds=detect_bonds(s))
    return polyhedra(data, centers=tuple(centers))


def crystals() -> bool:
    ok = True
    a = 5.64
    nacl = _sites(bulk("NaCl", "rocksalt", a=a, cubic=True), centers=("Na",))
    volume = a**3 / 6
    good = bool(nacl) and all(
        p.cn == 6
        and abs(p.mean_length - a / 2) < 1e-6
        and abs(p.volume - volume) < 1e-6
        and abs(p.distortion) < 1e-9
        and abs(p.elongation - 1) < 1e-6
        and abs(p.angle_variance) < 1e-9
        and abs(p.econ - 6) < 1e-9
        for p in nacl
    )
    ours = (f"{len(nacl)} sites, d {nacl[0].mean_length:.4f} Å, V {nacl[0].volume:.4f} Å³, "
            f"D {nacl[0].distortion:.1g}") if nacl else "none found"  # fmt: skip
    ok &= check(
        "NaCl rock salt: NaCl₆ octahedra",
        f"d = a/2 = {a / 2:.4f} Å, V = a³/6 = {volume:.4f} Å³, D = 0",
        ours,
        good,
    )

    a = 5.41
    zns = _sites(bulk("ZnS", "zincblende", a=a, cubic=True), centers=("Zn",))
    d = a * np.sqrt(3) / 4
    good = bool(zns) and all(
        p.cn == 4
        and abs(p.mean_length - d) < 1e-6
        and abs(p.distortion) < 1e-9
        and abs(p.elongation - 1) < 1e-6
        and abs(p.angle_variance) < 1e-6
        for p in zns
    )
    ours = (f"d {zns[0].mean_length:.4f} Å, ⟨λ⟩ {zns[0].elongation:.6f}, "
            f"σ² {zns[0].angle_variance:.2g}") if zns else "none found"  # fmt: skip
    ok &= check(
        "ZnS zinc blende: ZnS₄ tetrahedra", f"d = a√3/4 = {d:.4f} Å, ⟨λ⟩ = 1, σ² = 0", ours, good
    )

    a_r, c_r, x = 4.594, 2.959, 0.3053
    rutile = crystal(("Ti", "O"), basis=[(0, 0, 0), (x, x, 0)], spacegroup=136,
                     cellpar=[a_r, a_r, c_r, 90, 90, 90])  # fmt: skip
    sites = _sites(rutile, centers=("Ti",))
    equatorial = np.sqrt(2) * x * a_r
    apical = np.sqrt(2 * (0.5 - x) ** 2 * a_r**2 + c_r**2 / 4)
    lengths = np.array([equatorial] * 4 + [apical] * 2)
    want_d = np.abs(lengths - lengths.mean()).mean() / lengths.mean()
    good = bool(sites) and all(
        p.cn == 6 and abs(p.distortion - want_d) < 2e-3 and p.angle_variance > 1.0 for p in sites
    )
    ours = (f"{len(sites)} sites, CN {sites[0].cn}, D {sites[0].distortion:.5f}, "
            f"σ² {sites[0].angle_variance:.2f} deg²") if sites else "none found"  # fmt: skip
    ok &= check(
        "rutile TiO₂: TiO₆ 4+2 octahedron",
        f"D = {want_d:.5f} from {equatorial:.4f}/{apical:.4f} Å, σ² > 0",
        ours,
        good,
    )

    a_p = 3.905
    srtio3 = crystal(("Sr", "Ti", "O"), basis=[(0.5, 0.5, 0.5), (0, 0, 0), (0.5, 0, 0)],
                     spacegroup=221, cellpar=[a_p, a_p, a_p, 90, 90, 90])  # fmt: skip
    ti = _sites(srtio3, centers=("Ti",))
    good = bool(ti) and all(
        p.cn == 6
        and abs(p.mean_length - a_p / 2) < 1e-6
        and abs(p.distortion) < 1e-9
        and abs(p.angle_variance) < 1e-9
        for p in ti
    )
    ours = (f"d {ti[0].mean_length:.4f} Å, D {ti[0].distortion:.1g}, "
            f"σ² {ti[0].angle_variance:.1g}") if ti else "none found"  # fmt: skip
    ok &= check(
        "SrTiO₃ perovskite: TiO₆ octahedron",
        f"d = a/2 = {a_p / 2:.4f} Å, D = 0, σ² = 0",
        ours,
        good,
    )

    twelve = metrics_from_vectors(0, "Sr", ["O"] * 12, _cuboctahedron(a_p / np.sqrt(2)))
    ok &= check("twelve-fold site: ⟨λ⟩ and σ²", "not defined (Robinson 1971)",
                f"{twelve.elongation}, {twelve.angle_variance}, ECoN {twelve.econ:.2f}",
                twelve.elongation is None and twelve.angle_variance is None
                and abs(twelve.econ - 12) < 1e-9)  # fmt: skip
    return ok


def _cuboctahedron(d: float) -> np.ndarray:
    v = []
    for i in range(3):
        for s1 in (1, -1):
            for s2 in (1, -1):
                p = np.zeros(3)
                p[(i + 1) % 3] = s1
                p[(i + 2) % 3] = s2
                v.append(p)
    return np.array(v) / np.sqrt(2) * d


def main() -> int:
    ok = ideal_shapes() & distorted_shapes() & crystals()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<52}  {ours:<52}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
