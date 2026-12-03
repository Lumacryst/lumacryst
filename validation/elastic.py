"""Validation for elastic constants (K01, K02).

1. Real DFT data. pymatgen's test set of Materials Project strain–stress pairs for fcc
   Cu (84 strains, PBE): the 28 smallest (±1.67 %) give C11, C12 and C44 within 1 % of
   pymatgen's own fitted second-order constants.
2. An independent method. For EMT copper (ASE's calculator, conventional cubic cell at
   the EOS lattice constant) Cij from stresses at ±0.5 % and ±1 % strains equal the
   second derivatives of the energy density with respect to strain, computed by finite
   differences of the EMT energy itself (C11 from uniaxial, C11 + C12 from biaxial,
   C44 from shear strain), and the bulk modulus (C11 + 2 C12)/3 equals the
   equation-of-state B0 (K04) within 1 %.
3. Lower symmetry with relaxed ions. hcp Cu (EMT, atoms relaxed in every strained cell)
   satisfies the hexagonal relations C11 = C22, C13 = C23, C44 = C55 and
   C66 = (C11 − C12)/2 before any symmetrisation, and is Born-stable.
4. Born stability. For 500 random cubic tensors the eigenvalue test agrees with the
   textbook cubic conditions C11 − C12 > 0, C11 + 2 C12 > 0, C44 > 0.
5. Conventions. VASP-style stresses (kB, pressure sign) read through our conversion
   give the same Cij as pymatgen's ``from_independent_strains(..., vasp=True)``; the
   strain inferred from each written cell equals the strain asked for (1e-12).

Run: python validation/elastic.py   (exit status 1 on failure)
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT

from lumacryst.analysis.elastic import (
    StrainStress,
    deformation_from_strain,
    fit,
    green_lagrange,
)
from lumacryst.core.data import Structure
from lumacryst.io.elastic import EV_A3_TO_GPA, deformed_structures

ROOT = Path(__file__).resolve().parent.parent
rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def real_dft() -> bool:
    d = json.loads((ROOT / "tests" / "data" / "elastic" / "cu_mp_strain_stress.json").read_text())
    pairs = [StrainStress(np.array(e), np.array(s)) for e, s in zip(d["strains"], d["stresses"],
                                                                     strict=True)]  # fmt: skip
    small = [p for p in pairs if np.abs(p.strain).max() <= 0.017]
    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.63, cubic=True))
    r = fit(small, cu, eq_stress=np.array(d["eq_stress"]))
    ref = np.array(d["C2_raw"])
    ours = [r.matrix[0, 0], r.matrix[0, 1], r.matrix[3, 3]]
    theirs = [ref[0, 0], ref[0, 1], ref[3, 3]]
    err = max(abs(a - b) / b for a, b in zip(ours, theirs, strict=True))
    return check("Cu, Materials Project strains/stresses", "C11, C12, C44 = " +
                 ", ".join(f"{x:.1f}" for x in theirs) + " GPa",
                 ", ".join(f"{x:.1f}" for x in ours) + f" GPa ({100 * err:.2f} %)",
                 err < 0.01 and r.stable)  # fmt: skip


def emt_stresses(structure: Structure, relax: bool = False):
    from ase.optimize import BFGS

    out = []
    for _name, strain, s in deformed_structures(structure):
        atoms = s.to_ase()
        atoms.calc = EMT()
        if relax:
            BFGS(atoms, logfile=None).run(fmax=1e-4, steps=200)
        out.append(StrainStress(strain, atoms.get_stress(voigt=False) * EV_A3_TO_GPA))
    ref = structure.to_ase()
    ref.calc = EMT()
    if relax:
        BFGS(ref, logfile=None).run(fmax=1e-4, steps=200)
    return out, ref.get_stress(voigt=False) * EV_A3_TO_GPA


def energy_density(atoms, strain, v0) -> float:
    a = atoms.copy()
    a.set_cell(atoms.cell[:] @ deformation_from_strain(strain).T, scale_atoms=True)
    a.calc = EMT()
    return a.get_potential_energy() / v0 * EV_A3_TO_GPA


def emt_copper() -> bool:
    from lumacryst.analysis.eos import EosPoint
    from lumacryst.analysis.eos import fit as eos_fit

    ok = True
    prim = bulk("Cu", "fcc", a=3.6)
    pts = []
    for f in np.linspace(0.94, 1.06, 7):
        a = prim.copy()
        a.set_cell(prim.cell[:] * f ** (1 / 3), scale_atoms=True)
        a.calc = EMT()
        pts.append(EosPoint(a.get_volume(), a.get_potential_energy(), 1, "", "Cu"))
    eos = eos_fit(pts)
    a0 = (4 * eos.v0) ** (1 / 3)
    cu = Structure.from_ase(bulk("Cu", "fcc", a=a0, cubic=True))
    pairs, eq = emt_stresses(cu)
    r = fit(pairs, cu, eq_stress=eq)
    c11, c12, c44 = r.matrix[0, 0], r.matrix[0, 1], r.matrix[3, 3]

    atoms = cu.to_ase()
    v0 = atoms.get_volume()
    h = 0.002
    e0 = energy_density(atoms, np.zeros((3, 3)), v0)

    def second(strain):
        return (
            energy_density(atoms, strain * h, v0) + energy_density(atoms, -strain * h, v0) - 2 * e0
        )

    uni = np.zeros((3, 3))
    uni[0, 0] = 1
    bi = np.diag([1.0, 1.0, 0.0])
    shear = np.zeros((3, 3))
    shear[1, 2] = shear[2, 1] = 1
    c11_e = second(uni) / h**2
    c11c12_e = second(bi) / (2 * h**2)
    c44_e = second(shear) / (4 * h**2)
    ref = (c11_e, c11c12_e - c11_e, c44_e)
    errs = [abs(a - b) / b for a, b in zip((c11, c12, c44), ref, strict=True)]
    ok &= check("EMT Cu: stress fit vs energy second derivatives",
                "C11, C12, C44 = " + ", ".join(f"{x:.1f}" for x in ref) + " GPa",
                f"{c11:.1f}, {c12:.1f}, {c44:.1f} GPa (max {100 * max(errs):.2f} %)",
                max(errs) < 0.01)  # fmt: skip
    k = (c11 + 2 * c12) / 3
    ok &= check("EMT Cu: (C11 + 2 C12)/3 vs EOS B0", f"{eos.b0:.2f} GPa", f"{k:.2f} GPa",
                abs(k - eos.b0) / eos.b0 < 0.01)  # fmt: skip
    ok &= check("EMT Cu: Born stable, Zener ratio", "stable, A > 1 (Cu is anisotropic)",
                f"{'stable' if r.stable else 'unstable'}, A = "
                f"{r.extra['Zener anisotropy 2C44/(C11−C12)']:.2f}",
                r.stable and r.extra["Zener anisotropy 2C44/(C11−C12)"] > 1)  # fmt: skip
    return ok


def hcp_relaxed() -> bool:
    hcp = Structure.from_ase(bulk("Cu", "hcp", a=2.54, c=2.54 * 1.63))
    pairs, eq = emt_stresses(hcp, relax=True)
    r = fit(pairs, None, eq_stress=eq)  # no symmetrisation: test the raw fit
    c = r.c
    rel = {
        "C11 = C22": (c[0, 0], c[1, 1]),
        "C13 = C23": (c[0, 2], c[1, 2]),
        "C44 = C55": (c[3, 3], c[4, 4]),
        "C66 = (C11 − C12)/2": (c[5, 5], (c[0, 0] - c[0, 1]) / 2),
    }
    worst = max(abs(a - b) for a, b in rel.values())
    return check("hcp Cu (EMT, relaxed ions): hexagonal relations", "hold within 1 GPa",
                 f"max deviation {worst:.2f} GPa, C11 {c[0, 0]:.0f}, C33 {c[2, 2]:.0f}, "
                 f"{'stable' if r.stable else 'unstable'}", worst < 1.0 and r.stable)  # fmt: skip


def born() -> bool:
    from pymatgen.analysis.elasticity import ElasticTensor

    rng = np.random.default_rng(3)
    agree = 0
    unstable = 0
    for _ in range(500):
        c11, c12, c44 = rng.uniform(-50, 300), rng.uniform(-150, 200), rng.uniform(-50, 150)
        m = np.zeros((6, 6))
        m[:3, :3] = c12
        np.fill_diagonal(m[:3, :3], c11)
        m[3, 3] = m[4, 4] = m[5, 5] = c44
        textbook = c11 - c12 > 0 and c11 + 2 * c12 > 0 and c44 > 0
        ours = np.linalg.eigvalsh(np.asarray(ElasticTensor.from_voigt(m).voigt)).min() > 0
        agree += ours == textbook
        unstable += not textbook
    return check("Born stability, 500 random cubic tensors", "cubic conditions",
                 f"{agree}/500 agree ({unstable} unstable)", agree == 500)  # fmt: skip


def conventions() -> bool:
    from pymatgen.analysis.elasticity import ElasticTensor, Strain, Stress

    ok = True
    rng = np.random.default_rng(5)
    a = rng.uniform(50, 200, (6, 6))
    c_true = (a + a.T) / 2 + 300 * np.eye(6)
    pairs, vasp_strains, vasp_stresses = [], [], []
    for k in range(6):
        for e in (-0.01, -0.005, 0.005, 0.01):
            v = np.zeros(6)
            v[k] = e
            strain = Strain.from_voigt(v)
            sigma = Stress.from_voigt(c_true @ v)
            kb = -10.0 * np.asarray(sigma)  # how VASP prints it
            pairs.append(StrainStress(np.asarray(strain), -0.1 * kb))  # our reader's conversion
            vasp_strains.append(strain)
            vasp_stresses.append(Stress(kb))
    ours = fit(pairs).c
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = np.asarray(ElasticTensor.from_independent_strains(
            vasp_strains, vasp_stresses, vasp=True).voigt)  # fmt: skip
    err = float(np.abs(ours - theirs).max())
    ok &= check("VASP sign/units vs pymatgen (vasp=True)", "same Cij", f"max diff {err:.1e} GPa",
                err < 1e-6)  # fmt: skip

    s = Structure.from_ase(bulk("Al", "fcc", a=4.05))
    worst = 0.0
    for name, strain, d in deformed_structures(s):
        k = ("xx", "yy", "zz", "yz", "xz", "xy").index(name.split("_")[0])
        e = float(name.split("_")[1])
        want = np.zeros((3, 3))
        i, j = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)][k]
        want[i, j] = want[j, i] = e
        got = green_lagrange(s.cell, d.cell)
        worst = max(worst, float(np.abs(got - want).max()), float(np.abs(strain - want).max()))
    ok &= check("strains of the written cells", "as asked", f"max diff {worst:.0e}", worst < 1e-12)
    return ok


def main() -> int:
    ok = real_dft() & emt_copper() & hcp_relaxed() & born() & conventions()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<36}  {ours:<52}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
