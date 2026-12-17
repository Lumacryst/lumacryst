"""Validation for the constant-potential set-up (R26) and the double layer (R27).

R26
1. **Debye length.** A 1:1 electrolyte in water at 25 °C has kappa^-1 = 0.304 nm /
   sqrt(I/M): 3.04 Å at 1 M and 9.61 Å at 0.1 M.
2. **The capacitance comes back both ways.** For a synthetic series whose runs are
   thermodynamically consistent (sigma = C (U - U_pzc), Omega = Omega0 - C_tot (U -
   U_pzc)^2 / 2, E = Omega - dN Phi), the potential of zero charge, dsigma/dU and the
   curvature of Omega(U) all return the C and U_pzc that made them; changing the
   absolute SHE potential from 4.44 to 4.6 V moves every U by -0.16 V.
3. **Charges have the codes' signs.** dN = +0.5 electrons is NELECT + 0.5 for VASP
   (the cell's charge is -0.5) and tot_charge = -0.5 for Quantum ESPRESSO, whose
   tot_charge is positive when electrons are removed.

R27
4. **Parallel plates.** Sheets of +Q and -Q a distance d apart give a potential step
   Q d / (eps0 A) across them and no field outside.
5. **A layer of dipoles** (point-charge water, SPC/E charges) steps the potential up by
   N p_z / (eps0 A) (the Helmholtz equation) from its negative to its positive side.
6. **Orientation and density.** Waters with their dipole along the outward normal on
   both faces read <cos theta> = +1, the other way -1; N waters in a bin read
   N m / (A dz).
7. A sigma(U) table of slope C gives C.

Run: python validation/double_layer.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import fcc111

from lumacryst.analysis import double_layer as dl
from lumacryst.core.data import Structure, VolumetricGrid
from lumacryst.io import constant_potential as cp
from lumacryst.io.volumetric import write_volumetric

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def series(folder: Path, capacitance: float, pzc: float, she: float = 4.44) -> None:
    slab = fcc111("Pt", (2, 2, 4), vacuum=10.0)
    area = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
    c_total = capacitance * 2 * area / cp.UC_PER_CM2
    for dn in (-0.6, -0.3, 0.0, 0.3, 0.6):
        sigma = -dn / (2 * area) * cp.UC_PER_CM2
        u = pzc + sigma / capacitance
        phi = u + she
        energy = -150.0 - 0.5 * c_total * (u - pzc) ** 2 - dn * phi
        nz = 160
        z = np.arange(nz) / nz * slab.cell[2, 2]
        metal = (z > slab.positions[:, 2].min() - 1) & (z < slab.positions[:, 2].max() + 1)
        e_f = -2.0
        data = np.broadcast_to(np.where(metal, phi + e_f - 12, phi + e_f), (6, 6, nz)).copy()
        grid = VolumetricGrid({"potential": data}, slab.cell.array, kind="potential",
                              units={"potential": "eV"})  # fmt: skip
        sub = folder / cp.folder_name(dn)
        sub.mkdir(parents=True)
        write_volumetric(sub / "LOCPOT", Structure.from_ase(slab), grid)
        (sub / "OUTCAR").write_text(f" E-fermi :  {e_f:.6f}\n"
                                    f"  free  energy   TOTEN  =  {energy:.10f} eV\n")  # fmt: skip


def constant_potential() -> bool:
    ok = check("Debye length, 1 M and 0.1 M", "3.04, 9.61 Å",
               f"{cp.debye_length(1.0):.3f}, {cp.debye_length(0.1):.3f}",
               abs(cp.debye_length(1.0) - 3.04) < 0.01
               and abs(cp.debye_length(0.1) - 9.61) < 0.02)  # fmt: skip
    folder = Path(tempfile.mkdtemp())
    series(folder, 25.0, -0.2)
    c = cp.read_series(folder)
    ok &= check("potential of zero charge", "-0.200 V", f"{c.pzc:+.6f}", abs(c.pzc + 0.2) < 1e-6)
    ok &= check("dσ/dU", "25.00 µF/cm²", f"{c.capacitance():.6f}",  # noqa: RUF001
                abs(c.capacitance() - 25.0) < 1e-5)  # fmt: skip
    ok &= check("curvature of Ω(U)", "25.00 µF/cm²", f"{c.from_curvature():.6f}",
                abs(c.from_curvature() - 25.0) < 1e-3)  # fmt: skip
    moved = cp.read_series(folder, she=4.6)
    ok &= check("SHE 4.6 V instead of 4.44 V", "every U -0.16 V",
                f"{np.ptp(moved.potentials - c.potentials):.1e} spread, "
                f"{(moved.potentials - c.potentials)[0]:+.3f}",
                np.allclose(moved.potentials - c.potentials, -0.16))  # fmt: skip
    slab = Structure.from_ase(fcc111("Pt", (2, 2, 3), vacuum=8.0))
    out = Path(tempfile.mkdtemp())
    cp.write_vasp(slab, [0.5], out)
    incar = (out / "dN_+0.500" / "INCAR").read_text()
    cp.write_environ(slab, [0.5], out / "qe")
    pw = (out / "qe" / "dN_+0.500" / "pw.in").read_text()
    ok &= check("signs: +0.5 electrons", "VASP charge -0.5; QE tot_charge -0.5",
                "N_neutral - (-0.5)" if "N_neutral - (-0.5)" in incar else "?",
                "N_neutral - (-0.5)" in incar and "tot_charge       = -0.500000" in pw)  # fmt: skip
    return ok


def double_layer() -> bool:
    cell = np.diag([10.0, 10.0, 24.0])
    pos = [[x, y, 9.0] for x in (2.5, 7.5) for y in (2.5, 7.5)]
    pos += [[x, y, 14.0] for x in (2.5, 7.5) for y in (2.5, 7.5)]
    plates = Atoms("Na4Cl4Pt", positions=[*pos, [5, 5, 2.0]], cell=cell, pbc=True)
    q = 0.3
    p = dl.profiles([plates], bin_width=0.05, charges={"Na": q, "Cl": -q}, electrode=("Pt",))
    expected = 4 * q * 5.0 / (dl.EPS0 * 100.0)
    z = p.z
    left = p.potential[(z > 4) & (z < 8)]
    right = p.potential[(z > 15) & (z < 20)]
    ok = check("parallel plates: step Q d / (eps0 A)", f"{expected:.4f} V",
               f"{left.mean() - right.mean():.4f}",
               abs((left.mean() - right.mean()) / expected - 1) < 1e-9)  # fmt: skip
    ok &= check("no field outside the plates", "0", f"{np.ptp(right):.1e} V",
                np.ptp(right) < 1e-9 and np.ptp(left) < 1e-9)  # fmt: skip
    # a layer of 9 point-charge waters, dipoles along +z, above a neutral Pt slab
    slab = fcc111("Pt", (3, 3, 3), vacuum=0.0, periodic=True)
    box = slab.cell.array.copy()
    box[2, 2] = 40.0
    slab.set_cell(box)
    slab.center(axis=2)
    top = slab.positions[:, 2].max()
    parts = []
    angle = np.radians(104.52 / 2)
    for i in range(3):
        for j in range(3):
            o = (i + 0.5) / 3 * box[0] + (j + 0.5) / 3 * box[1] + np.array([0, 0, top + 6.0])
            for sign in (1, -1):
                parts.append(("H", o + 0.9572 * np.array([sign * np.sin(angle), 0,
                                                          np.cos(angle)])))  # fmt: skip
            parts.append(("O", o))
    water = Atoms([s for s, _ in parts], positions=[r for _, r in parts], cell=box, pbc=True)
    atoms = slab + water
    charges = {"O": -0.8476, "H": 0.4238}
    p = dl.profiles([atoms], bin_width=0.05, charges=charges)
    pz = 2 * 0.4238 * 0.9572 * np.cos(angle)  # e Å per water
    area = float(np.linalg.norm(np.cross(box[0], box[1])))
    helmholtz = 9 * pz / (dl.EPS0 * area)
    z = p.z
    below = p.potential[(z > top + 2) & (z < top + 4)].mean()
    above = p.potential[(z > top + 9) & (z < top + 12)].mean()
    ok &= check("dipole layer: N p_z / (eps0 A)", f"{helmholtz:.4f} V", f"{above - below:.4f}",
                abs((above - below) / helmholtz - 1) < 1e-9)  # fmt: skip
    ok &= check("orientation of that layer", "+1", f"{np.nanmax(p.cos_theta):+.3f}",
                abs(np.nanmax(p.cos_theta) - 1) < 1e-9)  # fmt: skip
    dz = p.z[1] - p.z[0]
    expected_density = 9 * dl.WATER_MASS / (area * dz) / 0.602214076
    ok &= check("water density in its bin", f"{expected_density:.4f} g/cm³",
                f"{p.water_density.max():.4f}",
                abs(p.water_density.max() / expected_density - 1) < 1e-9)  # fmt: skip
    table = dl.parse_capacitance("-0.4 -3.2\n0 3.2\n0.4 9.6\n0.8 16.0\n")
    ok &= check("σ(U) table of slope 16", "16 µF/cm²", f"{table.integral():.6f}",  # noqa: RUF001
                abs(table.integral() - 16.0) < 1e-9)  # fmt: skip
    return ok


def main() -> int:
    ok = constant_potential() & double_layer()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<30}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
