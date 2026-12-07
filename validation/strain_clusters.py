"""Validation of atomic strain (M05) and cluster analysis (M09).

Atomic strain is checked against deformations whose strain is known in closed form:
a homogeneous map gives every atom exactly E = ½(FᵀF − I) and D²min = 0, a rigid
rotation gives no strain at all, and one atom moved by u in a centrosymmetric shell
of n neighbours has D²min = n|u|².

Clusters are checked against brute force (connected components of the full
periodic distance matrix, with SciPy), against molecules that straddle the cell
boundary, against an infinite sheet, and against the radius of gyration of a
13-atom cuboctahedron, √(12/13)·d.

Run:  python validation/strain_clusters.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, graphene, molecule
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from lumacryst.analysis.atomic_strain import atomic_strain
from lumacryst.analysis.clusters import find_clusters

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def von_mises(e: np.ndarray) -> float:
    return float(
        np.sqrt(
            e[0, 1] ** 2
            + e[0, 2] ** 2
            + e[1, 2] ** 2
            + ((e[0, 0] - e[1, 1]) ** 2 + (e[0, 0] - e[2, 2]) ** 2 + (e[1, 1] - e[2, 2]) ** 2) / 6
        )
    )


def main() -> int:
    ok = True
    rng = np.random.default_rng(5)

    # ------------------------------------------------------------------ strain
    for name, base in (
        ("fcc Cu", bulk("Cu", "fcc", a=3.61, cubic=True).repeat(3)),
        ("hcp Mg (non-orthogonal cell)", bulk("Mg", "hcp").repeat((4, 4, 3))),
    ):
        f = np.eye(3) + rng.normal(scale=0.02, size=(3, 3))
        moved = base.copy()
        moved.set_cell(base.cell.array @ f.T, scale_atoms=True)
        moved.rattle(0.0)
        moved.wrap()  # atoms that crossed a face come back in, as an MD code writes them
        r = atomic_strain(base, moved, cutoff=3.4)
        exact = 0.5 * (f.T @ f - np.eye(3))
        err = float(np.abs(r.strain[r.valid] - exact).max())
        ok &= check(
            f"{name}, random homogeneous F: E of every atom",
            "½(FᵀF − I)",
            f"max error {err:.1e}",
            err < 1e-10 and r.valid.all(),
        )
        eta = float(np.nanmax(np.abs(r.shear - von_mises(exact))))
        ok &= check(
            f"{name}: von Mises shear", f"{von_mises(exact):.5f}", f"error {eta:.1e}", eta < 1e-10
        )
        ok &= check(
            f"{name}: D²min of an affine map",
            "0",
            f"{np.nanmax(r.d2min):.1e} Å²",
            np.nanmax(r.d2min) < 1e-18,
        )
        r2 = atomic_strain(base, moved, cutoff=3.4, eliminate_cell_deformation=True)
        ok &= check(
            f"{name}: with the cell's own deformation left out",
            "η = 0",
            f"{np.nanmax(r2.shear):.1e}",
            np.nanmax(r2.shear) < 1e-10,
        )

    cluster = Atoms("Cu13", positions=np.vstack([[0, 0, 0], _cubocta(2.55)]))
    turned = cluster.copy()
    turned.positions = Rotation.from_euler("xyz", (20, -35, 50), degrees=True).apply(
        cluster.positions
    )
    r = atomic_strain(cluster, turned, cutoff=2.7)
    ok &= check(
        "rigid rotation of a cluster: strain of the centre",
        "0",
        f"{np.abs(r.strain[0]).max():.1e}",
        np.abs(r.strain[0]).max() < 1e-12,
    )

    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(3)
    u = np.array([0.05, -0.08, 0.03])
    pushed = cu.copy()
    pushed.positions[13] += u
    r = atomic_strain(cu, pushed, cutoff=3.0)
    expect = 12 * float(u @ u)
    ok &= check(
        "one atom moved by u among 12 neighbours: its D²min",
        f"12|u|² = {expect:.5f} Å²",
        f"{r.d2min[13]:.5f} Å²",
        abs(r.d2min[13] - expect) < 1e-12,
    )

    # ------------------------------------------------------------------ clusters
    gas = Atoms("Ar120", positions=rng.uniform(0, 18, (120, 3)), cell=[18] * 3, pbc=True)
    cutoff = 2.6
    dist = gas.get_all_distances(mic=True)
    n_ref, labels_ref = connected_components((dist < cutoff) & (dist > 0), directed=False)
    r = find_clusters(gas, cutoff)
    same = sorted(np.bincount(labels_ref).tolist()) == sorted(r.sizes.tolist())
    ok &= check(
        "random gas: cluster sizes vs connected components (SciPy)",
        f"{n_ref} clusters",
        f"{len(r.clusters)} clusters",
        same and n_ref == len(r.clusters),
    )

    box = Atoms(cell=[10, 10, 10], pbc=True)
    for k in range(6):
        w = molecule("H2O")
        w.translate([k * 1.67, 9.6 if k % 2 else 0.2, 5.0])  # half of them cross the y face
        box += w
    box.wrap()
    r = find_clusters(box, 1.2)
    formulas = {c.formula for c in r.clusters}
    ok &= check(
        "water molecules across the cell boundary",
        "6 × H2O",
        f"{len(r.clusters)} × {'/'.join(sorted(formulas))}",
        len(r.clusters) == 6 and formulas == {"H2O"},
    )
    rg_free = find_clusters(molecule("H2O"), 1.2).clusters[0].radius_of_gyration
    rgs = [c.radius_of_gyration for c in r.clusters]
    ok &= check(
        "their radius of gyration, made whole first",
        f"{rg_free:.4f} Å",
        f"{min(rgs):.4f}–{max(rgs):.4f} Å",
        np.allclose(rgs, rg_free, atol=1e-9),
    )

    sheet = graphene(size=(4, 4, 1), vacuum=6.0)
    r = find_clusters(sheet, 1.6)
    ok &= check(
        "graphene sheet: one cluster, infinite along a and b",
        "(a, b)",
        str(tuple(a for a, on in zip("abc", r.clusters[0].percolates, strict=True) if on)),
        len(r.clusters) == 1 and r.clusters[0].percolates == (True, True, False),
    )

    r = find_clusters(cluster, 2.7)
    exact = np.sqrt(12 / 13) * 2.55
    ok &= check(
        "13-atom cuboctahedron: radius of gyration",
        f"√(12/13)·d = {exact:.5f} Å",
        f"{r.clusters[0].radius_of_gyration:.5f} Å",
        abs(r.clusters[0].radius_of_gyration - exact) < 1e-9,
    )

    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<24}  {ours:<24}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


def _cubocta(d: float) -> np.ndarray:
    pts = []
    for a in (-1, 1):
        for b in (-1, 1):
            pts += [(a, b, 0), (a, 0, b), (0, a, b)]
    return np.array(pts, float) * d / np.sqrt(2)


if __name__ == "__main__":
    sys.exit(main())
