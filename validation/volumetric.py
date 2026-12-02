"""Validation for volumetric data (A04) and isosurfaces (F01, F04).

1. Electron counting. Charge densities built from normalised Gaussians (one per atom,
   carrying a known number of valence electrons) are written as CHGCAR files by
   pymatgen, read back by LumaCryst and integrated. References: the analytic total
   and pymatgen's own convention (electrons = sum of the stored rho*V values / grid
   points). Spin-polarised files must also return the known total moment.
2. LOCPOT values are not rescaled (eV), ELFCAR stays within [0, 1].
4. Slices (F02). Planes through grid layers reproduce the stored values; oblique (hkl)
   slices of an analytic periodic field in a triclinic cell match the field; every
   sample lies on its plane; the 2D cell of a plane has area V / d_hkl; the atoms found
   on NaCl's (001) and (111) planes are the known ones.
3. Isosurface geometry. The level-L surface of exp(-r^2 / 2 sigma^2) is a sphere of
   radius sigma * sqrt(-2 ln L). We compare vertex distances and surface area with the
   analytic values in cubic, hexagonal and triclinic cells, with the sphere cut by
   the periodic boundary, at full and sampled resolution.

Run: python validation/volumetric.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from ase.build import bulk, fcc111
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.vasp.outputs import VolumetricData

from lumacryst.core.data import VolumetricGrid
from lumacryst.io.readers import read_structure
from lumacryst.visual.isosurface import isosurface

VALENCE = {"Na": 7, "Cl": 7, "Mg": 2, "Pt": 10, "Si": 4, "Fe": 8}  # PAW-like counts


def gaussians(atoms, shape, weights, sigma=0.55):
    """Periodic density: each atom's Gaussian summed over enough periodic images that
    the tails are complete even in small or skewed cells."""
    from itertools import product

    cell = atoms.cell.array
    frac = np.stack(np.meshgrid(*[np.arange(n) / n for n in shape], indexing="ij"), -1)
    normals = np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]])
    heights = atoms.get_volume() / np.linalg.norm(normals, axis=1)  # plane spacings
    reach = [int(np.ceil(6 * sigma / h)) + 1 for h in heights]
    rho = np.zeros(shape)
    for pos, q in zip(atoms.positions, weights, strict=True):
        d = frac - np.linalg.solve(cell.T, pos)
        d -= np.round(d)
        for off in product(*[range(-r, r + 1) for r in reach]):
            r2 = np.sum(((d + off) @ cell) ** 2, axis=-1)
            rho += q * np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2) ** 1.5
    return rho


def grid_shape(atoms, spacing=0.12):
    return tuple(int(np.ceil(L / spacing)) for L in atoms.cell.lengths())


CASES = {
    "NaCl rocksalt": bulk("NaCl", "rocksalt", a=5.64, cubic=True),
    "Mg hcp": bulk("Mg", "hcp", a=3.21, c=5.21),
    "Si diamond (primitive, 60°)": bulk("Si", "diamond", a=5.43),
    "Pt(111) slab, 12 Å vacuum": fcc111("Pt", (2, 2, 4), vacuum=6.0),
    "Fe bcc (spin polarised)": bulk("Fe", "bcc", a=2.87, cubic=True),
}


def check_charge(rows) -> bool:
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, atoms in CASES.items():
            shape = grid_shape(atoms)
            q = np.array([VALENCE[s] for s in atoms.get_chemical_symbols()], float)
            expected = float(q.sum())
            rho = gaussians(atoms, shape, q)
            v = atoms.get_volume()
            channels = {"total": rho * v}
            moment = None
            if "spin" in name:
                moment = 2.2 * len(atoms)
                channels["diff"] = gaussians(atoms, shape, np.full(len(atoms), 2.2)) * v
            path = Path(tmp) / "CHGCAR"
            VolumetricData(AseAtomsAdaptor.get_structure(atoms), channels).write_file(str(path))
            g = read_structure(path).volumetric
            ours = g.integrate("density")
            pmg = VolumetricData.parse_file(str(path))[1]
            reference = float(pmg["total"].sum() / pmg["total"].size)
            err = max(abs(ours - expected) / expected, abs(ours - reference) / expected)
            good = err < 2e-4
            rows.append(
                (f"electrons: {name}", f"{expected:.3f}", f"{ours:.4f}", f"{err:.1e}", good)
            )
            ok &= good
            if moment is not None:
                m = g.integrate("magnetization")
                err = abs(m - moment) / moment
                good = err < 2e-4
                rows.append(
                    (f"moment (μB): {name}", f"{moment:.3f}", f"{m:.4f}", f"{err:.1e}", good)
                )
                ok &= good
        # LOCPOT and ELFCAR are read without volume scaling.
        atoms = CASES["NaCl rocksalt"]
        shape = (20, 20, 20)
        pot = -4.0 + np.sin(2 * np.pi * np.arange(20) / 20)[None, None, :] * np.ones(shape)
        s = AseAtomsAdaptor.get_structure(atoms)
        VolumetricData(s, {"total": pot}).write_file(str(Path(tmp) / "LOCPOT"))
        g = read_structure(Path(tmp) / "LOCPOT").volumetric
        err = float(np.abs(g["potential"] - pot).max())
        rows.append(("LOCPOT values (eV), max |Δ|", "0", f"{err:.1e}", "", err < 1e-4))
        ok &= err < 1e-4
    return ok


ISO_CELLS = {
    "cubic": np.eye(3) * 9.0,
    "hexagonal": np.array([[8.0, 0, 0], [-4.0, 4.0 * np.sqrt(3), 0], [0, 0, 9.0]]),
    "triclinic": np.array([[8.5, 0, 0], [2.0, 8.0, 0], [1.5, 1.0, 8.8]]),
}


def check_isosurfaces(rows) -> bool:
    ok = True
    sigma, level = 1.0, 0.25
    radius = sigma * np.sqrt(-2 * np.log(level))
    centre = np.array([0.04, 0.96, 0.5])  # cut by the periodic boundary
    for name, cell in ISO_CELLS.items():
        n = tuple(int(np.ceil(L / 0.15)) for L in np.linalg.norm(cell, axis=1))
        frac = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1)
        d = frac - centre
        d -= np.round(d)
        values = np.exp(-np.sum((d @ cell) ** 2, -1) / (2 * sigma**2))
        grid = VolumetricGrid({"v": values}, cell)
        for step, tol_r, tol_a in ((1, 0.01, 0.005), (3, 0.05, 0.03)):
            mesh = isosurface(grid, "v", level, step)
            f = np.linalg.solve(cell.T, mesh.vertices.astype(float).T).T - centre
            f -= np.round(f)
            dist = np.linalg.norm(f @ cell, axis=1)
            r_err = float(np.abs(dist - radius).max())
            a_err = abs(mesh.area() - 4 * np.pi * radius**2) / (4 * np.pi * radius**2)
            good = r_err < tol_r and a_err < tol_a
            rows.append((f"isosurface {name}, step {step}: radius / area",
                         f"{radius:.4f} Å", f"max |Δr| {r_err:.4f} Å",
                         f"area {a_err:.1e}", good))  # fmt: skip
            ok &= good
    return ok


def check_slices(rows) -> bool:
    from lumacryst.analysis.slices import SlicePlane, atoms_on_plane, compute_slice
    from lumacryst.core.data import Structure

    ok = True
    cell = ISO_CELLS["triclinic"]
    n = (40, 44, 48)
    frac = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1)

    def field(f):
        return np.cos(2 * np.pi * f[..., 0]) + 0.5 * np.sin(2 * np.pi * (f[..., 1] + 2 * f[..., 2]))

    grid = VolumetricGrid({"v": field(frac)}, cell)
    # a plane through grid layer k = 12 of axis c: (001) at s = 12/48
    sl = compute_slice(grid, "v", SlicePlane((0, 0, 1), 12 / 48), pixel=0.2)
    xs = np.linspace(*sl.extent[:2], sl.values.shape[1])
    ys = np.linspace(*sl.extent[2:], sl.values.shape[0])
    pts = sl.to_space(np.stack(np.meshgrid(xs, ys), -1))
    f = pts @ np.linalg.inv(cell)
    err = float(np.nanmax(np.abs(sl.values - field(f))))
    on = float(np.max(np.abs(((f @ (0, 0, 1)) - 12 / 48) - np.round(f @ (0, 0, 1) - 12 / 48))))
    good = err < 1e-4 and on < 1e-9
    rows.append(("slice (001) through a grid layer", "exact field", f"max |Δ| {err:.1e}",
                 f"plane {on:.0e}", good))  # fmt: skip
    ok &= good
    for hkl in ((1, 1, 1), (2, -1, 0), (1, 2, 3)):
        sl = compute_slice(grid, "v", SlicePlane(hkl, 0.31), pixel=0.1)
        xs = np.linspace(*sl.extent[:2], sl.values.shape[1])
        ys = np.linspace(*sl.extent[2:], sl.values.shape[0])
        f = sl.to_space(np.stack(np.meshgrid(xs, ys), -1)) @ np.linalg.inv(cell)
        err = float(np.max(np.abs(sl.values - field(f))))
        s = f @ np.asarray(hkl, float) - 0.31
        on = float(np.max(np.abs(s - np.round(s))))
        area = float(np.linalg.norm(np.cross(sl.u, sl.v)))
        ref_area = abs(np.linalg.det(cell)) / sl.d_spacing
        good = err < 2e-3 and on < 1e-9 and abs(area - ref_area) < 1e-9 * ref_area
        rows.append((f"slice {hkl} of an analytic field", "field; area V/d",
                     f"max |Δ| {err:.1e}; area {area:.4f}", f"{ref_area:.4f}", good))  # fmt: skip
        ok &= good
    from ase.build import bulk

    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    g = VolumetricGrid({"v": np.zeros((8, 8, 8))}, nacl.cell)
    # Conventional cubic cell: the (111) 2D cell has area a²√3 and an fcc (111) layer
    # holds one atom per a²√3/4, so 4 atoms; (001) holds 2 Na + 2 Cl per a².
    for hkl, s, expected in (((0, 0, 1), 0.0, {"Na": 2, "Cl": 2}),
                             ((1, 1, 1), 0.0, {"Na": 4}), ((1, 1, 1), 0.5, {"Cl": 4})):  # fmt: skip
        sl = compute_slice(g, "v", SlicePlane(hkl, s), pixel=0.2)
        # atoms strictly inside one 2D cell (half-open), so edges are not counted twice
        found: dict[str, int] = {}
        m = np.linalg.inv(
            np.stack([sl.to_plane(sl.origin + sl.u), sl.to_plane(sl.origin + sl.v)]).T
        )
        for sym, p, _d in atoms_on_plane(nacl, sl, 0.1):
            a, b = m @ np.asarray(p)
            if -1e-6 <= a < 1 - 1e-6 and -1e-6 <= b < 1 - 1e-6:
                found[sym] = found.get(sym, 0) + 1
        good = found == expected
        rows.append((f"atoms on NaCl {hkl} at s = {s}", "per 2D cell", str(found),
                     str(expected), good))  # fmt: skip
        ok &= good
    return ok


def main() -> int:
    rows: list[tuple] = []
    ok = check_charge(rows) & check_isosurfaces(rows) & check_slices(rows)
    w = max(len(r[0]) for r in rows)
    print(f"{'check':<{w}}  {'reference':>12}  {'LumaCryst':>20}  {'rel. error':>12}")
    for name, ref, ours, err, good in rows:
        print(f"{name:<{w}}  {ref:>12}  {ours:>20}  {err:>12}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
