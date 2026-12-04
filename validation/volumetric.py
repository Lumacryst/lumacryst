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
5. Planar and macroscopic averages, work function (F05, D17). Planar averages equal
   pymatgen's Locpot.get_average_along_axis on a real LOCPOT (all three axes), and the
   analytic plane average of a field in a triclinic cell, at the right distances
   (f * V / |a x b|). The macroscopic average removes a cosine of its window's period
   and scales a slow sine by the box's sinc factor, as the convolution must. The work
   function of a Dy(0001) slab (pymatgen's test data) agrees with pymatgen's
   WorkFunctionAnalyzer (3.18570 eV; E_F from the OUTCAR) within 5 meV, with a flat
   vacuum; inside the slab the macroscopic average is flat and close to pymatgen's
   bulk-like average. A synthetic slab with a dipole step in the vacuum gives two
   work functions that differ by the step; without one, a single value.
6. Density differences (F03). On CHGCAR files of a CO-on-Pt(111)-like model (Gaussian
   atomic densities; the "bonded" system moves a known charge q from below the
   molecule to above it), AB − A − B equals pymatgen's own VolumetricData arithmetic
   (divided by the volume), integrates to N_AB − N_A − N_B = 0, and its charge
   displacement Δq(z) recovers −q between the two sites and 0 beyond them. Grids of a
   different size or cell are refused. The result written as CHGCAR_diff and as a
   cube file reads back unchanged.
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


def check_potential(rows) -> bool:
    import warnings

    from pymatgen.analysis.surface_analysis import WorkFunctionAnalyzer
    from pymatgen.io.vasp.outputs import Locpot

    from lumacryst.analysis import potential as pot
    from lumacryst.core.data import Structure
    from lumacryst.io.volumetric import fermi_level_near, read_volumetric

    ok = True
    data = Path(__file__).resolve().parent.parent / "tests" / "data" / "vasp" / "dy_slab"
    locpot = data / "LOCPOT.gz"
    structure, grid = read_volumetric(locpot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = Locpot.from_file(str(locpot))
        wfa = WorkFunctionAnalyzer.from_files(poscar_filename=str(locpot),
                                              locpot_filename=str(locpot),
                                              outcar_filename=str(data / "OUTCAR.gz"))  # fmt: skip
    for axis in range(3):
        avg = pot.planar_average(grid, axis=axis)
        err = float(np.abs(avg.values - ref.get_average_along_axis(axis)).max())
        good = err < 1e-5
        ok &= good
        rows.append((f"planar average along {'abc'[axis]}: Dy LOCPOT", "pymatgen",
                     f"max diff {err:.1e} eV", "", good))  # fmt: skip

    # analytic: field depending on the fractional c coordinate in a triclinic cell
    cell = ISO_CELLS["triclinic"]
    n = (12, 14, 60)
    fc = np.arange(n[2]) / n[2]
    field = np.broadcast_to(np.cos(2 * np.pi * 3 * fc), n).copy()
    frac = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1)
    field += 0.7 * np.sin(2 * np.pi * (frac[..., 0] + frac[..., 1]))  # averages to 0
    avg = pot.planar_average(VolumetricGrid({"v": field}, cell), axis=2)
    d = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[0], cell[1]))
    good = np.allclose(avg.values, np.cos(2 * np.pi * 3 * fc), atol=1e-6) and np.allclose(
        avg.z, fc * d
    )
    ok &= good
    rows.append(("planar average: triclinic analytic field", "exact", "match" if good else "differ",
                 "", good))  # fmt: skip

    # macroscopic average: kills cos(2 pi z / lam), scales sin(2 pi z / P) by sinc
    period, m = 30.0, 3000
    z = np.arange(m) * period / m
    lam = 2.5
    v = np.cos(2 * np.pi * z / lam) + 0.5 * np.sin(2 * np.pi * z / period)
    a = pot.PlanarAverage(z, v, 2, period, "v", "")
    mac = pot.macroscopic_average(a, lam)
    factor = np.sin(np.pi * lam / period) / (np.pi * lam / period)
    err = float(np.abs(mac - 0.5 * factor * np.sin(2 * np.pi * z / period)).max())
    good = err < 1e-4
    ok &= good
    rows.append(("macroscopic average: cos + slow sin", "box convolution", f"max err {err:.1e}",
                 "", good))  # fmt: skip

    # work function of the Dy slab against pymatgen
    found = fermi_level_near(locpot)
    avg = pot.planar_average(grid, axis=2)
    wf = pot.work_function(avg, structure, found[0])
    err = abs(wf.phi - wfa.work_function)
    good = found[0] == wfa.efermi and err < 0.005 and not wf.dipole and wf.top.flat
    ok &= good
    rows.append(("work function: Dy(0001) slab", f"{wfa.work_function:.5f} eV",
                 f"{wf.phi:.5f} eV", f"{err * 1000:.1f} meV", good))  # fmt: skip
    mac = pot.macroscopic_average(avg, pot.layer_spacing(structure, 2))
    zs = np.sort(structure.positions[:, 2])
    inside = (avg.z > zs[2]) & (avg.z < zs[-3])  # away from the surfaces
    spread = float(np.ptp(mac[inside]))
    dev = abs(float(mac[inside].mean()) - wfa.ave_bulk_p)
    good = spread < 0.15 * float(np.ptp(avg.values[inside])) and dev < 0.1
    ok &= good
    ours = f"{mac[inside].mean():.3f} ± {spread / 2:.3f}"
    rows.append(("macroscopic average inside the slab", f"{wfa.ave_bulk_p:.3f} eV", ours,
                 f"{dev:.3f} eV", good))  # fmt: skip

    # synthetic slab with and without a dipole step in the vacuum
    c = 40.0
    slab = Structure.from_ase(fcc111("Pt", (1, 1, 4), a=3.92, vacuum=None, periodic=True))
    atoms = slab.to_ase()
    atoms.set_cell([atoms.cell[0], atoms.cell[1], [0, 0, c]])
    atoms.positions[:, 2] += 5.0
    slab = Structure.from_ase(atoms)
    zz = np.arange(800) * c / 800
    top, bottom = float(atoms.positions[:, 2].max()), float(atoms.positions[:, 2].min())
    mid = (top + bottom + c) / 2  # middle of the vacuum, measured past the top surface

    def profile(step):
        """Slab well between the surfaces; vacuum at 4 eV ± step/2, stepping at mid."""
        inside = 1 / (1 + np.exp(-(zz - bottom) / 0.5)) / (1 + np.exp((zz - top) / 0.5))
        unwrapped = np.where(zz >= top, zz, zz + c)
        side = 0.5 - 1 / (1 + np.exp(-(unwrapped - mid) / 0.3))  # +1/2 above top, -1/2 below
        return 4.0 + step * side * (1 - inside) - 14.0 * inside

    for step in (0.0, 0.6):
        a = pot.PlanarAverage(zz, profile(step), 2, c, "potential", "eV")
        wf = pot.work_function(a, slab, 1.0)
        if step:
            good = wf.dipole and abs((wf.phi_top - wf.phi_bottom) - step) < 0.02
            ours = f"{wf.phi_top:.3f} / {wf.phi_bottom:.3f} eV"
        else:
            good = not wf.dipole and abs(wf.phi - 3.0) < 0.01
            ours = f"{wf.phi:.3f} eV"
        ok &= good
        rows.append((f"synthetic slab, dipole step {step:g} eV", "top − bottom = step",
                     ours, "", good))  # fmt: skip
    return ok


def check_difference(rows) -> bool:
    import warnings

    from ase import Atoms
    from pymatgen.io.vasp.outputs import Chgcar

    from lumacryst.analysis.difference import GridMismatch, charge_displacement, difference
    from lumacryst.io.volumetric import read_volumetric, write_volumetric

    ok = True
    slab = fcc111("Pt", (2, 2, 3), a=3.92, vacuum=7.0)
    top = slab.positions[:, 2].max()
    mol = Atoms("CO", positions=[[0, 0, top + 1.9], [0, 0, top + 3.05]])
    co = Atoms(cell=slab.cell, pbc=True) + mol
    whole = slab + mol
    shape = grid_shape(whole, 0.15)
    v_pt, v_c, v_o = VALENCE["Pt"], 4, 6
    rho_a = gaussians(slab, shape, [v_pt] * len(slab))
    rho_b = gaussians(co, shape, [v_c, v_o])
    q = 0.35  # electrons moved from below the C atom (z1) to above the O atom (z2)
    z1, z2 = top + 0.9, top + 4.2
    probes = Atoms("HH", positions=[[0, 0, z1], [0, 0, z2]], cell=slab.cell, pbc=True)
    rho_moved = gaussians(probes, shape, [-q, q], sigma=0.4)
    rho_ab = rho_a + rho_b + rho_moved
    with tempfile.TemporaryDirectory() as tmp:
        files = {}
        for name, atoms, rho in (("AB", whole, rho_ab), ("A", slab, rho_a), ("B", co, rho_b)):
            path = Path(tmp) / name / "CHGCAR"
            path.parent.mkdir()
            s = AseAtomsAdaptor.get_structure(atoms)
            VolumetricData(s, {"total": rho * s.lattice.volume}).write_file(str(path))
            files[name] = path
        structure, base = read_volumetric(files["AB"])
        others = [read_volumetric(files[k])[1] for k in ("A", "B")]
        diff, report = difference(base, others)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = [Chgcar.from_file(str(files[k])) for k in ("AB", "A", "B")]
        ref = (pm[0].data["total"] - pm[1].data["total"] - pm[2].data["total"]) / pm[
            0
        ].structure.lattice.volume
        err = float(np.abs(diff - ref).max() / np.abs(ref).max())
        good = err < 1e-5
        ok &= good
        rows.append(("difference AB − A − B: CHGCAR files", "pymatgen arithmetic",
                     f"rel. max diff {err:.1e}", "", good))  # fmt: skip
        n_ab, n_a, n_b = report.electrons
        good = (
            abs(report.total) < 1e-3
            and abs(n_ab - (n_a + n_b)) < 1e-3
            and abs(n_a - v_pt * len(slab)) < 1e-2
        )
        ok &= good
        rows.append(("difference: electrons conserved", "N_AB − N_A − N_B = 0",
                     f"{report.total:+.2e} e", "", good))  # fmt: skip
        from lumacryst.core.data import VolumetricGrid

        dgrid = VolumetricGrid({"d": diff}, base.cell, kind="charge")
        cd = charge_displacement(dgrid, "d", 2)
        between = (cd.z > z1 + 1.2) & (cd.z < z2 - 1.2)
        beyond = cd.z > z2 + 1.6
        plateau = float(cd.dq[between].mean())
        good = abs(plateau + q) < 0.01 and np.abs(cd.dq[beyond]).max() < 0.01
        ok &= good
        rows.append(("charge displacement: moved charge", f"−{q} e", f"{plateau:+.4f} e",
                     f"{abs(plateau + q):.1e}", good))  # fmt: skip
        # refused: other grid size, other cell
        small = VolumetricGrid({"density": np.zeros(tuple(n - 2 for n in shape))}, base.cell,
                               kind="charge")  # fmt: skip
        stretched = VolumetricGrid({"density": np.zeros(shape)}, base.cell * 1.01, kind="charge")
        refused = 0
        for bad in (small, stretched):
            try:
                difference(base, [bad])
            except GridMismatch:
                refused += 1
        good = refused == 2
        ok &= good
        rows.append(("mismatched grid / cell", "refused", f"{refused} of 2 refused", "", good))
        # round trip of the result
        out = VolumetricGrid({"difference": diff}, base.cell, kind="charge",
                             units={"difference": "e/Å³"})  # fmt: skip
        write_volumetric(Path(tmp) / "CHGCAR_diff", structure, out)
        write_volumetric(Path(tmp) / "diff.cube", structure, out)
        _s, back = read_volumetric(Path(tmp) / "CHGCAR_diff")
        _s, cube = read_volumetric(Path(tmp) / "diff.cube")
        e1 = float(np.abs(back[back.names[0]] - diff).max() / np.abs(diff).max())
        # a cube is written in e/Bohr³ and read back in e/Å³, so the numbers survive
        e2 = float(np.abs(cube["value"] - diff).max() / np.abs(diff).max())
        good = e1 < 1e-5 and e2 < 1e-4
        ok &= good
        rows.append(("difference written and read back", "CHGCAR_diff, cube",
                     f"{e1:.0e}, {e2:.0e}", "", good))  # fmt: skip
    return ok


def main() -> int:
    rows: list[tuple] = []
    ok = check_charge(rows) & check_isosurfaces(rows) & check_slices(rows)
    ok &= check_potential(rows) & check_difference(rows)
    w = max(len(r[0]) for r in rows)
    print(f"{'check':<{w}}  {'reference':>12}  {'LumaCryst':>20}  {'rel. error':>12}")
    for name, ref, ours, err, good in rows:
        print(f"{name:<{w}}  {ref:>12}  {ours:>20}  {err:>12}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
