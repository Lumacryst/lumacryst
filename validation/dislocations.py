"""Validation of the dislocation builder (B19) and symmetry elements (C04).

Dislocations, against elasticity that does not depend on the code under test:

* a circuit round the line fails to close by exactly b (both fields, five
  dislocations in Cu and Fe frames);
* the anisotropic (Stroh) field of a nearly isotropic cubic crystal equals the
  isotropic Volterra field with nu = C12/(C11 + C12);
* the anisotropic field is in equilibrium: the divergence of its stress vanishes,
  checked by finite differences away from the core;
* the isotropic edge field gives the textbook shear stress on the glide plane,
  sigma_xy = mu b / (2 pi (1 - nu) x) (Hirth & Lothe, eq. 3-43);
* away from the core the built crystal is still perfect fcc (polyhedral template
  matching), and the core is not.

Symmetry elements, against International Tables: the elements of P2_1/c, P-1,
Fm-3m and P6_3/mmc that meet one cell, and every element's own operation rebuilt
from its geometry maps the crystal onto itself.

Run:  python validation/dislocations.py
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk
from ase.spacegroup import crystal

from lumacryst.analysis import symmetry_elements as se
from lumacryst.builders.dislocation import (
    CUBIC_CONSTANTS,
    PRESETS,
    build_dislocation,
    burgers_closure,
    cubic_tensor,
    displacement,
    frame_for,
    rotate_tensor,
)

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def _gradient(fn, p, h=1e-5):
    g = np.zeros((3, 3))
    for k in range(2):  # the field does not depend on z
        e = np.zeros(3)
        e[k] = h
        g[:, k] = (fn(p + e) - fn(p - e))[0] / (2 * h)
    return g  # g[i, k] = du_i / dx_k


def main() -> int:
    ok = True
    for name, (line, plane, b_frac, lattice) in PRESETS.items():
        cr = bulk("Cu", "fcc", a=3.615, cubic=True) if lattice == "fcc" else \
            bulk("Fe", "bcc", a=2.866, cubic=True)  # fmt: skip
        el = "Cu" if lattice == "fcc" else "Fe"
        _p, rot = frame_for(cr.cell.array, line, plane)
        b = rot @ (np.asarray(b_frac) @ cr.cell.array)
        c = rotate_tensor(cubic_tensor(*CUBIC_CONSTANTS[el]), rot)
        for label, kw in (("isotropic", {"nu": 0.33}), ("anisotropic", {"stiffness": c})):
            closure = burgers_closure(lambda pts, kw=kw, b=b: displacement(pts, b, **kw))
            err = float(np.abs(closure - b).max())
            ok &= check(f"{name.split(',')[0]} in {el}, {label}: closure", "b",
                        f"error {err:.1e} Å", err < 1e-8)  # fmt: skip

    # the isotropic limit of the Stroh solution
    c11, c12 = 200.0, 100.0
    c44 = 0.5 * (c11 - c12) * 1.0005
    _p, rot = frame_for(bulk("Cu", "fcc", a=3.6, cubic=True).cell.array, (1, 1, -2), (1, 1, 1))
    stiff = rotate_tensor(cubic_tensor(c11, c12, c44), rot)
    b = np.array([1.8, 0.0, 1.1])
    rng = np.random.default_rng(2)
    pts = rng.normal(size=(50, 3)) * 6 + np.array([0, 0.3, 0])
    worst = 0.0
    for p in pts:
        ga = _gradient(lambda q: displacement(q, b, stiffness=stiff), p)
        gi = _gradient(lambda q: displacement(q, b, nu=c12 / (c11 + c12)), p)
        worst = max(worst, float(np.abs(ga - gi).max() / np.abs(gi).max()))
    ok &= check("Stroh at Zener ratio 1.0005 vs the isotropic field", "same strain",
                f"relative difference {worst:.1e}", worst < 2e-3)  # fmt: skip

    # equilibrium of the anisotropic field: d sigma_ij / d x_j = 0
    stiff = rotate_tensor(cubic_tensor(*CUBIC_CONSTANTS["Cu"]), rot)

    def stress(q):
        g = _gradient(lambda r: displacement(r, b, stiffness=stiff), q, h=1e-4)
        eps = 0.5 * (g + g.T)
        return np.einsum("ijkl,kl->ij", stiff, eps)

    worst = 0.0
    for p in pts[:20]:
        h = 1e-3
        div = np.zeros(3)
        for j in range(2):
            e = np.zeros(3)
            e[j] = h
            div += (stress(p + e) - stress(p - e))[:, j] / (2 * h)
        scale = np.abs(stress(p)).max() / np.linalg.norm(p[:2])
        worst = max(worst, float(np.abs(div).max() / scale))
    ok &= check("anisotropic field in Cu: |div sigma| against |sigma|/r", "0",
                f"{worst:.1e}", worst < 1e-3)  # fmt: skip

    # isotropic edge: sigma_xy on the glide plane
    mu, nu, be = 1.0, 0.3, 2.0
    lam = 2 * mu * nu / (1 - 2 * nu)
    iso = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            iso[i, i, j, j] += lam
            iso[i, j, i, j] += mu
            iso[i, j, j, i] += mu
    errs = []
    for x in (2.0, 5.0, 9.0):  # x > 0: finite differences must not straddle the cut
        g = _gradient(lambda q: displacement(q, np.array([be, 0, 0]), nu=nu),
                      np.array([x, 0.0, 0.0]), h=1e-5)  # fmt: skip
        sxy = np.einsum("klmn,mn->kl", iso, 0.5 * (g + g.T))[0, 1]
        exact = mu * be / (2 * np.pi * (1 - nu) * x)
        errs.append(abs(sxy / exact - 1))
    ok &= check("isotropic edge: sigma_xy on the glide plane", "mu b / 2pi(1-nu)x",
                f"relative error {max(errs):.1e}", max(errs) < 1e-6)  # fmt: skip

    # the built crystal: perfect far from the core
    from lumacryst.analysis.ptm import classify

    out, report = build_dislocation(bulk("Cu", "fcc", a=3.615, cubic=True), (1, 1, -2), (1, 1, 1),
                                    (-0.5, 0.5, 0.0), radius=22.0, length=9.0,
                                    cubic=CUBIC_CONSTANTS["Cu"], fixed_shell=0.0)  # fmt: skip
    res = classify(out, kinds=("fcc",))
    centre = out.cell.array[0, 0] / 2, out.cell.array[1, 1] / 2
    r = np.hypot(out.positions[:, 0] - centre[0], out.positions[:, 1] - centre[1])
    labels = np.array(res.labels)[res.codes]
    far = (r > 8) & (r < 18)
    near = r < 3
    fcc_far = float(np.mean(labels[far] == "fcc"))
    ok &= check("built Cu edge dislocation: fcc between 8 and 18 Å from the line", "≥ 99 %",
                f"{fcc_far * 100:.1f} %", fcc_far >= 0.99)  # fmt: skip
    fcc_near = float(np.mean(labels[near] == "fcc"))
    ok &= check("... and within 3 Å of the line", "not all fcc", f"{fcc_near * 100:.0f} %",
                fcc_near < 0.9)  # fmt: skip
    expected = 4 / 3.615**3 * np.pi * 22.0**2 * out.cell.array[2, 2]
    good = abs(len(out) / expected - 1) < 0.05
    ok &= check("atoms in the cylinder against its volume", f"{expected:.0f}",
                f"{len(out)} ({report.character})", good)  # fmt: skip

    # ------------------------------------------------------------------ C04
    p21c = crystal(["C", "O"], [(0.1, 0.2, 0.3), (0.3, 0.1, 0.25)], spacegroup=14,
                   cellpar=[5, 6, 7, 90, 100, 90])  # fmt: skip
    p1 = crystal(["C", "O"], [(0.1, 0.2, 0.3), (0.3, 0.1, 0.25)], spacegroup=2,
                 cellpar=[5, 6, 7, 80, 100, 95])  # fmt: skip
    fcc = bulk("Cu", "fcc", a=3.6, cubic=True)
    hcp = bulk("Mg", "hcp")
    expect = {
        "P2_1/c": (p21c, {"screw": 6, "glide": 2, "inversion": 27}),
        "P-1": (p1, {"inversion": 27}),
        "Fm-3m (cube)": (fcc, {"4": 27, "inversion": 63}),
        "P6_3/mmc (hexagonal cell)": (hcp, {"6": 0, "3": 6, "mirror": 8}),
    }
    for name, (atoms, wanted) in expect.items():
        found = se.elements(atoms)
        n = se.counts(found, atoms.cell.array)
        got = {k: n[k] for k in wanted}
        ok &= check(f"{name}: elements meeting the cell", str(wanted), str(got), got == wanted)
        bad = _maps_onto_itself(atoms, found)
        ok &= check(f"{name}: every element's operation maps the crystal", "all",
                    "all" if not bad else f"{bad} fail", bad == 0)  # fmt: skip

    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<36}  {ours:<28}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


def _rotation(axis, angle):
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.asarray(axis) * angle).as_matrix()


def _maps_onto_itself(atoms, found, limit: int = 400) -> int:
    """Rebuild each element's operation from its geometry and apply it."""
    from ase.geometry import get_distances

    bad = 0
    for e in found[:limit]:
        if e.kind == "inversion":
            r = -np.eye(3)
        elif e.kind in ("mirror", "glide"):
            r = np.eye(3) - 2 * np.outer(e.direction, e.direction)
        elif e.kind == "rotoinversion":
            r = -_rotation(e.direction, {"-3": 2 * np.pi / 3, "-4": np.pi / 2,
                                         "-6": np.pi / 3}[e.symbol])  # fmt: skip
        else:
            r = _rotation(e.direction, 2 * np.pi / e.order)
        moved = (atoms.positions - e.point) @ r.T + e.point + e.glide
        if e.kind in ("rotation", "screw") and np.linalg.det(r) < 0:
            bad += 1
            continue
        _, d = get_distances(moved, atoms.positions, cell=atoms.cell, pbc=True)
        if d.min(axis=1).max() > 1e-3:
            # the opposite sense of rotation is the same element
            r2 = r.T
            moved = (atoms.positions - e.point) @ r2.T + e.point + e.glide
            _, d = get_distances(moved, atoms.positions, cell=atoms.cell, pbc=True)
            if d.min(axis=1).max() > 1e-3:
                bad += 1
    return bad


if __name__ == "__main__":
    sys.exit(main())
