"""Validation for equation-of-state fits (K04).

1. Exact data. Energies generated from the textbook formulas (written out here, not
   taken from pymatgen) of the third-order Birch–Murnaghan (Birch, Phys. Rev. 71, 809
   (1947)), Vinet (Vinet et al., J. Geophys. Res. 92, 9319 (1987)) and Murnaghan
   (Proc. Natl. Acad. Sci. 30, 244 (1944)) equations with known V0, E0, B0, B0' are
   fitted with the same form: the parameters come back to 1e-6.
2. An independent code. EMT copper (ASE's calculator, 7 volumes, ±6 %): V0 and B0
   equal ASE's own EquationOfState fit, and B0 equals V d²E/dV² at V0 from finite
   differences of the EMT energy itself (no fitted form at all). EMT Cu is fitted to
   experiment: a0 ≈ 3.59 Å, B0 ≈ 134 GPa (experiment 3.61 Å, 140 GPa).
3. Forms agree. Birch–Murnaghan, Vinet, Murnaghan and Poirier–Tarantola give B0
   within 3 % of each other on the same EMT data.
4. Bookkeeping. Primitive (1 atom) and conventional (4 atoms) cells fitted together per
   atom give the same result as the primitive cells alone; the scaled reference cell
   gives a0 = (4 V0)^(1/3) for the conventional fcc cell.
5. Warnings. Points that are all compressed (minimum outside the range) and too few
   points are reported.
6. Strained inputs. The written POSCARs have exactly the requested volume factors
   and unchanged fractional coordinates.

Run: python validation/eos.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

from lumacryst.analysis.eos import EV_A3_TO_GPA, EosPoint, fit
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def bm3(v, e0, v0, b0, b1):
    x = (v0 / v) ** (2 / 3) - 1
    return e0 + 9 * v0 * b0 / 16 * (x**3 * b1 + x**2 * (6 - 4 * (x + 1)))


def vinet(v, e0, v0, b0, b1):
    eta = (v / v0) ** (1 / 3)
    return e0 + 2 * b0 * v0 / (b1 - 1) ** 2 * (
        2 - (5 + 3 * b1 * (eta - 1) - 3 * eta) * np.exp(-3 * (b1 - 1) * (eta - 1) / 2)
    )


def murnaghan(v, e0, v0, b0, b1):
    return e0 + b0 * v / b1 * ((v0 / v) ** b1 / (b1 - 1) + 1) - v0 * b0 / (b1 - 1)


def exact_data() -> bool:
    ok = True
    e0, v0, b0, b1 = -3.7, 16.0, 0.85, 4.6
    volumes = v0 * np.linspace(0.9, 1.1, 11)
    for form, func in (("birch_murnaghan", bm3), ("vinet", vinet), ("murnaghan", murnaghan)):
        pts = [EosPoint(v, func(v, e0, v0, b0, b1), 1) for v in volumes]
        r = fit(pts, form)
        errs = [abs(r.v0 - v0) / v0, abs(r.e0 - e0), abs(r.b0 / EV_A3_TO_GPA - b0) / b0,
                abs(r.b1 - b1) / b1]  # fmt: skip
        good = max(errs) < 1e-6 and not r.warnings
        ok &= check(f"exact {form} data", f"B0 {b0 * EV_A3_TO_GPA:.2f} GPa, B0' {b1}",
                    f"{r.b0:.4f} GPa, {r.b1:.5f} (max err {max(errs):.0e})", good)  # fmt: skip
    return ok


def emt_points(atoms, factors) -> list[EosPoint]:
    pts = []
    for f in factors:
        a = atoms.copy()
        a.set_cell(atoms.cell[:] * f ** (1 / 3), scale_atoms=True)
        a.calc = EMT()
        pts.append(EosPoint(a.get_volume(), a.get_potential_energy(), len(a), f"{f:.3f}", "Cu"))
    return pts


def emt_copper() -> bool:
    from ase.eos import EquationOfState
    from ase.units import GPa

    ok = True
    prim = bulk("Cu", "fcc", a=3.6)
    factors = np.linspace(0.94, 1.06, 7)
    pts = emt_points(prim, factors)
    r = fit(pts, "birch_murnaghan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eos = EquationOfState([p.volume for p in pts], [p.energy for p in pts],
                              eos="birchmurnaghan")  # fmt: skip
        v0_ase, _e0, b_ase = eos.fit()
    b_ase /= GPa
    good = abs(r.v0 - v0_ase) / v0_ase < 1e-4 and abs(r.b0 - b_ase) / b_ase < 1e-3
    ok &= check("EMT Cu vs ASE EquationOfState", f"V0 {v0_ase:.4f}, B0 {b_ase:.2f} GPa",
                f"V0 {r.v0:.4f}, B0 {r.b0:.2f} GPa", good)  # fmt: skip

    # B = V d2E/dV2 at V0 by central differences of the EMT energy (no fitted form)
    h = 0.002
    vals = []
    for f in (1 - h, 1.0, 1 + h):
        a = prim.copy()
        a.set_cell(prim.cell[:] * (r.v0 * f / prim.get_volume()) ** (1 / 3), scale_atoms=True)
        a.calc = EMT()
        vals.append(a.get_potential_energy())
    d2 = (vals[0] - 2 * vals[1] + vals[2]) / (h * r.v0) ** 2
    b_fd = r.v0 * d2 * EV_A3_TO_GPA
    good = abs(r.b0 - b_fd) / b_fd < 0.01
    ok &= check("EMT Cu B0 vs V d²E/dV² (finite differences)", f"{b_fd:.2f} GPa",
                f"{r.b0:.2f} GPa", good)  # fmt: skip
    a0 = (4 * r.v0) ** (1 / 3)
    good = abs(a0 - 3.59) < 0.01 and abs(r.b0 - 134) < 3
    ok &= check("EMT Cu a0, B0", "≈ 3.59 Å, ≈ 134 GPa (EMT; exp. 3.61 Å, 140 GPa)",
                f"{a0:.4f} Å, {r.b0:.1f} GPa", good)  # fmt: skip

    b0s = {form: fit(pts, form).b0 for form in ("birch_murnaghan", "vinet", "murnaghan",
                                                 "pourier_tarantola")}  # fmt: skip
    spread = (max(b0s.values()) - min(b0s.values())) / np.mean(list(b0s.values()))
    ok &= check("four forms on the same data", "B0 within 3 %",
                ", ".join(f"{v:.1f}" for v in b0s.values()) + " GPa", spread < 0.03)  # fmt: skip

    conv = bulk("Cu", "fcc", a=3.6, cubic=True)
    mixed = pts[::2] + emt_points(conv, factors[1::2])
    rm = fit(mixed, "birch_murnaghan", reference=Structure.from_ase(conv))
    good = (
        abs(rm.v0 - r.v0) / r.v0 < 1e-4
        and abs(rm.b0 - r.b0) / r.b0 < 2e-3
        and abs(rm.lattice["abc"][0] - a0) < 1e-4
    )
    ok &= check("primitive + conventional cells per atom", f"V0 {r.v0:.4f}, a0 {a0:.4f}",
                f"V0 {rm.v0:.4f}, a0 {rm.lattice['abc'][0]:.4f}", good)  # fmt: skip

    squeezed = fit(emt_points(prim, np.linspace(0.85, 0.95, 6)), "birch_murnaghan")
    few = fit(pts[1:6], "birch_murnaghan")
    good = any("outside" in w for w in squeezed.warnings) and any("points" in w for w in
                                                                  few.warnings)  # fmt: skip
    ok &= check("warnings: minimum outside, too few points", "both reported",
                "; ".join(squeezed.warnings[:1] + few.warnings[:1])[:60] + "…", good)  # fmt: skip
    return ok


def strained_inputs() -> bool:
    from ase.io import read

    from lumacryst.io.eos import write_strained_inputs
    from lumacryst.io.vasp_inputs import VaspSettings

    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64))
    with tempfile.TemporaryDirectory() as tmp:
        folders = write_strained_inputs(s, tmp, VaspSettings(task="static"), points=5, span=0.05)
        vols, fracs = [], []
        for folder in folders:
            atoms = read(Path(folder) / "POSCAR")
            vols.append(atoms.get_volume() / s.to_ase().get_volume())
            fracs.append(atoms.get_scaled_positions())
    good = (
        np.allclose(vols, np.linspace(0.95, 1.05, 5), atol=1e-6)
        and all(np.allclose(f, fracs[0], atol=1e-6) for f in fracs)
        and len(folders) == 5
    )
    return check("strained inputs (5 points, ±5 %)", "0.950 … 1.050",
                 " ".join(f"{v:.3f}" for v in vols), good)  # fmt: skip


def main() -> int:
    ok = exact_data() & emt_copper() & strained_inputs()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<46}  {ours:<44}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
