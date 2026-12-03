"""Validation for symmetry (C01, C02, C05, B04, C03) and measurements (H01).

1. Space groups and Wyckoff positions. Nine crystals are built with ASE's ``crystal``
   (its own space-group tables, independent of spglib) from a space group and Wyckoff
   positions; the analysis must return the same space-group number and, for each
   orbit, the Wyckoff letter and multiplicity of the International Tables (in spglib's
   standard setting: origin choice 1 for Fd-3m).
2. Tolerance. A crystal with atoms moved by up to 0.003 Å is P1 at 1e-5 Å and recovers
   its group at 0.01 Å; symmetrizing it at 0.01 Å gives the exact group (found at
   1e-5 Å), keeps the cell and the atom order, and moves no atom more than 0.01 Å.
3. Cells. Primitive and conventional cells have the textbook atom counts and volume
   ratios (fcc 4:1, bcc 2:1, diamond 8:2, rock salt 8:2, hcp 2:2) and the same space
   group; the lattice keeps its orientation.
4. Molecules. Schoenflies point groups of nine molecules.
5. Measurements. Distances, angles and dihedrals equal ASE's (minimum image) for 300
   random atom chains in a triclinic cell; the water angle and the staggered-ethane
   dihedrals are reproduced; a bond across the cell boundary is measured between the
   images that touch.

Run: python validation/symmetry.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule
from ase.spacegroup import crystal

from lumacryst.analysis.geometry import chain, measure_atoms
from lumacryst.analysis.symmetry import analyze, standard_cell, symmetrize
from lumacryst.core.data import Structure

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


# name, elements, basis, space group, cellpar, expected Wyckoff labels (per orbit, in order)
CRYSTALS = [
    ("NaCl (rock salt)", ["Na", "Cl"], [(0, 0, 0), (0.5, 0.5, 0.5)], 225,
     [5.64, 5.64, 5.64, 90, 90, 90], ["4a", "4b"]),
    ("Si (diamond)", ["Si"], [(0, 0, 0)], 227, [5.43, 5.43, 5.43, 90, 90, 90], ["8a"]),
    ("TiO2 (rutile)", ["Ti", "O"], [(0, 0, 0), (0.3049, 0.3049, 0)], 136,
     [4.594, 4.594, 2.959, 90, 90, 90], ["2a", "4f"]),
    ("ZnO (wurtzite)", ["Zn", "O"], [(1 / 3, 2 / 3, 0), (1 / 3, 2 / 3, 0.382)], 186,
     [3.25, 3.25, 5.21, 90, 90, 120], ["2b", "2b"]),
    ("SrTiO3 (perovskite)", ["Sr", "Ti", "O"], [(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
     221, [3.905, 3.905, 3.905, 90, 90, 90], ["1a", "1b", "3c"]),
    ("MgAl2O4 (spinel, origin choice 1)", ["Mg", "Al", "O"],
     [(0, 0, 0), (0.625, 0.625, 0.625), (0.388, 0.388, 0.388)], 227,
     [8.08, 8.08, 8.08, 90, 90, 90], ["8a", "16d", "32e"]),
    ("CaCO3 (calcite)", ["Ca", "C", "O"], [(0, 0, 0), (0, 0, 0.25), (0.257, 0, 0.25)], 167,
     [4.99, 4.99, 17.06, 90, 90, 120], ["6b", "6a", "18e"]),
    ("SiO2 (alpha-quartz)", ["Si", "O"], [(0.4697, 0, 2 / 3), (0.4135, 0.2669, 0.7857)],
     154, [4.913, 4.913, 5.405, 90, 90, 120], ["3a", "6c"]),
    ("CsCl", ["Cs", "Cl"], [(0, 0, 0), (0.5, 0.5, 0.5)], 221,
     [4.12, 4.12, 4.12, 90, 90, 90], ["1a", "1b"]),
]  # fmt: skip


def space_groups() -> bool:
    ok = True
    for name, elements, basis, sg, cellpar, wyckoff in CRYSTALS:
        atoms = crystal(elements, basis=basis, spacegroup=sg, cellpar=cellpar)
        info = analyze(Structure.from_ase(atoms), 1e-4)
        labels = [w.label for w in info.sites]
        by_element = [info.sites[i].element for i in range(len(info.sites))]
        good = info.number == sg and sorted(zip(by_element, labels, strict=True)) == sorted(
            zip(elements, wyckoff, strict=True))  # fmt: skip
        ok &= check(name, f"{sg}: " + " ".join(wyckoff),
                    f"{info.number} {info.symbol}: " + " ".join(labels), good)  # fmt: skip
    return ok


def tolerance() -> bool:
    ok = True
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    rng = np.random.default_rng(4)
    d = rng.normal(size=(len(nacl), 3))
    d *= 0.003 / np.linalg.norm(d, axis=1).max()
    nacl.positions += d
    s = Structure.from_ase(nacl)
    exact, normal = analyze(s, 1e-5).number, analyze(s, 0.01).number
    ok &= check("NaCl moved by <= 0.003 Å", "P1 at 1e-5 Å, 225 at 0.01 Å",
                f"{exact} at 1e-5, {normal} at 0.01", exact == 1 and normal == 225)  # fmt: skip
    atoms, moved = symmetrize(s, 0.01)
    after = analyze(Structure.from_ase(atoms), 1e-5).number
    same = (
        np.allclose(atoms.cell[:], nacl.cell[:], atol=1e-3)
        and atoms.get_chemical_symbols() == nacl.get_chemical_symbols()
    )
    ok &= check("symmetrize at 0.01 Å", "225 exact, same cell and order, move <= 0.01 Å",
                f"{after}, {'same' if same else 'changed'}, {moved:.4f} Å",
                after == 225 and same and moved <= 0.01)  # fmt: skip
    return ok


def cells() -> bool:
    ok = True
    cases = [("Cu fcc", bulk("Cu", "fcc", a=3.6, cubic=True), 4, 1),
             ("Fe bcc", bulk("Fe", "bcc", a=2.87, cubic=True), 2, 1),
             ("Si diamond", bulk("Si", "diamond", a=5.43, cubic=True), 8, 2),
             ("NaCl", bulk("NaCl", "rocksalt", a=5.64, cubic=True), 8, 2),
             ("Mg hcp", bulk("Mg", "hcp", a=3.21, c=5.21), 2, 2)]  # fmt: skip
    for name, atoms, n_conv, n_prim in cases:
        s = Structure.from_ase(atoms)
        prim = standard_cell(s, "primitive")
        conv = standard_cell(Structure.from_ase(prim), "conventional")
        ratio = conv.get_volume() / prim.get_volume()
        sg = {analyze(Structure.from_ase(x), 1e-4).number for x in (atoms, prim, conv)}
        good = (
            len(prim) == n_prim
            and len(conv) == n_conv
            and abs(ratio - n_conv / n_prim) < 1e-6
            and len(sg) == 1
        )
        ok &= check(f"{name}: primitive / conventional", f"{n_prim} / {n_conv} atoms",
                    f"{len(prim)} / {len(conv)}, volume ratio {ratio:.4f}, group {sg}",
                    good)  # fmt: skip
    # orientation: the conventional cell of rotated Cu is rotated the same way
    cu = bulk("Cu", "fcc", a=3.6, cubic=True)
    cu.rotate(30, "z", rotate_cell=True)
    conv = standard_cell(Structure.from_ase(cu), "conventional")
    same = np.allclose(conv.cell.cellpar(), cu.cell.cellpar(), atol=1e-6)
    a_dir = conv.cell[0] / np.linalg.norm(conv.cell[0])
    aligned = max(abs(a_dir @ (v / np.linalg.norm(v))) for v in cu.cell[:]) > 1 - 1e-9
    ok &= check("orientation kept (Cu rotated 30°)", "a along a cell edge",
                "yes" if aligned and same else "no", aligned and same)  # fmt: skip
    return ok


MOLECULES = {"H2O": "C2v", "NH3": "C3v", "CH4": "Td", "C6H6": "D6h", "CO2": "D*h",
             "HCN": "C*v", "C2H6": "D3d", "BF3": "D3h", "C60": "Ih"}  # fmt: skip


def molecules() -> bool:
    got = {}
    for name in MOLECULES:
        got[name] = analyze(Structure.from_ase(molecule(name))).symbol
    good = got == MOLECULES
    return check("point groups of 9 molecules", " ".join(MOLECULES.values()),
                 " ".join(got.values()), good)  # fmt: skip


def measurements() -> bool:
    ok = True
    rng = np.random.default_rng(7)
    cell = [[5.1, 0.0, 0.0], [1.3, 4.7, 0.0], [0.9, -1.1, 6.2]]
    atoms = Atoms("C30", scaled_positions=rng.random((30, 3)), cell=cell, pbc=True)
    s = Structure.from_ase(atoms)
    worst = 0.0
    for _ in range(300):
        idx = [int(i) for i in rng.choice(30, 4, replace=False)]
        m = measure_atoms(s, idx)
        ref_d = [atoms.get_distance(idx[k], idx[k + 1], mic=True) for k in range(3)]
        # ASE's angles use the minimum image of each bond from the middle atom; our chain
        # does the same for consecutive atoms, so both agree
        ref_a = [atoms.get_angle(*idx[k : k + 3], mic=True) for k in range(2)]
        ref_t = atoms.get_dihedral(*idx, mic=True)
        dt = abs((m.dihedral - ref_t + 180) % 360 - 180)
        worst = max(worst, *(abs(a - b) for a, b in zip(m.distances, ref_d, strict=True)),
                    *(abs(a - b) for a, b in zip(m.angles, ref_a, strict=True)), dt)  # fmt: skip
    ok &= check("300 random chains, triclinic cell", "ASE (minimum image)",
                f"max difference {worst:.1e}", worst < 1e-8)  # fmt: skip

    w = molecule("H2O")
    a = measure_atoms(Structure.from_ase(w), [1, 0, 2]).value
    ok &= check("H2O angle", f"{w.get_angle(1, 0, 2):.4f}°", f"{a:.4f}°",
                abs(a - w.get_angle(1, 0, 2)) < 1e-9)  # fmt: skip
    e = Structure.from_ase(molecule("C2H6"))  # staggered: H–C–C–H at 60° and 180°
    values = sorted(abs(measure_atoms(e, [2, 0, 1, h]).value) for h in (5, 6, 7))
    ok &= check("staggered ethane dihedrals", "60, 60, 180", ", ".join(f"{v:.2f}" for v in values),
                np.allclose(values, [60, 60, 180], atol=0.5))  # fmt: skip

    pair = Atoms("Na2", positions=[[0.2, 1, 1], [5.4, 1, 1]], cell=[5.6, 5, 5], pbc=True)
    sp = Structure.from_ase(pair)
    d = measure_atoms(sp, [0, 1]).value
    pts = chain(sp, [0, 1])
    ok &= check("bond across the boundary", "0.400 Å (minimum image)",
                f"{d:.3f} Å, second atom at x = {pts[1][0]:.2f}",
                abs(d - 0.4) < 1e-12 and abs(pts[1][0] + 0.2) < 1e-12)  # fmt: skip
    clicked = measure_atoms(sp, [0, 1], [[0.2, 1, 1], [5.4, 1, 1]]).value
    ok &= check("clicked images are used as given", "5.200 Å", f"{clicked:.3f} Å",
                abs(clicked - 5.2) < 1e-12)  # fmt: skip
    return ok


def main() -> int:
    ok = space_groups() & tolerance() & cells() & molecules() & measurements()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<46}  {ours:<52}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
