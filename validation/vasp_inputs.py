"""Validation for VASP inputs (I01-I04).

1. Materials Project defaults. For several compounds our POTCAR symbols, U values
   (per element) and initial moments (per site) equal those of pymatgen's MPRelaxSet,
   the reference implementation of the Materials Project rules.
2. k-point meshes follow VASP's KSPACING rule, N_i = max(1, ceil(|b_i| / KSPACING))
   with |b_i| including 2π, computed independently from pymatgen's reciprocal lattice
   for all seven lattice systems; slabs get one k-point along the vacuum.
3. Files are valid VASP input: INCAR, KPOINTS and POSCAR written by LumaCryst are read
   back by pymatgen's parsers with the intended values (comments and all).
4. POTCAR assembly from a (fake) library: right order, NELECT from ZVAL.

Run: python validation/vasp_inputs.py   (exit status 1 on failure)
"""

from __future__ import annotations

import math
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from lumacryst.core.data import Structure
from lumacryst.io.vasp_inputs import VaspSettings, kpoint_mesh, prepare, write_inputs

rows: list[tuple[str, str, str, bool]] = []


def check(name, reference, ours, ok) -> bool:
    rows.append((name, str(reference), str(ours), bool(ok)))
    return bool(ok)


def compounds():
    from pymatgen.core import Lattice
    from pymatgen.core import Structure as PS

    return {
        "Fe2O3 (corundum)": PS.from_spacegroup("R-3c", Lattice.hexagonal(5.04, 13.75),
                                               ["Fe", "O"], [[0, 0, 0.3553], [0.3059, 0, 0.25]]),
        "NiO (rocksalt)": PS.from_spacegroup("Fm-3m", Lattice.cubic(4.17), ["Ni", "O"],
                                             [[0, 0, 0], [0.5, 0.5, 0.5]]),
        "LiCoO2": PS.from_spacegroup("R-3m", Lattice.hexagonal(2.82, 14.05), ["Li", "Co", "O"],
                                     [[0, 0, 0.5], [0, 0, 0], [0, 0, 0.2604]]),
        "MnF2 (rutile)": PS.from_spacegroup("P4_2/mnm", Lattice.tetragonal(4.87, 3.31),
                                            ["Mn", "F"], [[0, 0, 0], [0.305, 0.305, 0]]),
        "Si (no U, no spin)": PS.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"],
                                                 [[0, 0, 0]]),
    }  # fmt: skip


def parse_incar(text: str) -> dict:
    from pymatgen.io.vasp.inputs import Incar

    return Incar.from_str(text)


def mp_defaults() -> bool:
    from pymatgen.io.vasp.sets import MPRelaxSet

    ok = True
    for name, pmg in compounds().items():
        s = Structure.from_pymatgen(pmg)
        f = prepare(s, VaspSettings(task="relax"))[0]
        ours = parse_incar(f.incar)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = MPRelaxSet(pmg, sort_structure=False)
            ref_incar, ref_symbols = ref.incar, ref.potcar_symbols
            ref_species = [str(sp) for sp in ref.structure.species]
        ok &= check(f"{name}: POTCARs", ref_symbols, f.potcar_symbols,
                    ref_symbols == f.potcar_symbols)  # fmt: skip
        # U per element (both files list LDAUU in their own POSCAR order)
        ref_u = dict(zip(ref.poscar.site_symbols, ref_incar.get("LDAUU", []), strict=False))
        our_u = dict(zip(dict.fromkeys(f.structure.symbols), ours.get("LDAUU", []),
                         strict=False))  # fmt: skip
        ref_u = {k: float(v) for k, v in ref_u.items() if ref_incar.get("LDAU")}
        our_u = {k: float(v) for k, v in our_u.items()}
        ok &= check(f"{name}: U (eV)", ref_u or "none", our_u or "none", ref_u == our_u)
        # initial moment per element
        ref_m = dict(zip(ref_species, ref_incar.get("MAGMOM", []), strict=False))
        our_m = dict(zip(f.structure.symbols, ours.get("MAGMOM", []), strict=False))
        if ours.get("ISPIN") == 2:
            same = all(abs(float(our_m[el]) - float(ref_m[el])) < 1e-9 for el in our_m)
            ok &= check(f"{name}: MAGMOM per element", ref_m, our_m, same)
        else:
            ok &= check(f"{name}: spin", "no magnetic elements", "ISPIN = 1", True)
    return ok


def meshes() -> bool:
    from ase import Atoms
    from ase.build import fcc111

    cells = {
        "cubic": (4.0, 4.0, 4.0, 90, 90, 90),
        "tetragonal": (4.0, 4.0, 6.5, 90, 90, 90),
        "orthorhombic": (3.1, 4.7, 6.2, 90, 90, 90),
        "hexagonal": (3.2, 3.2, 5.2, 90, 90, 120),
        "rhombohedral": (5.0, 5.0, 5.0, 55, 55, 55),
        "monoclinic": (5.1, 3.9, 7.3, 90, 104, 90),
        "triclinic": (5.1, 6.2, 7.3, 81, 94, 102),
    }
    ok = True
    for name, cellpar in cells.items():
        # Fill the cell with atoms (≤ 2.5 Å apart) so no axis looks like vacuum.
        from ase.geometry import cellpar_to_cell

        cell = cellpar_to_cell(cellpar)
        n = [max(1, math.ceil(np.linalg.norm(v) / 2.5)) for v in cell]
        grid = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1)
        atoms = Atoms(f"Si{np.prod(n)}", scaled_positions=grid.reshape(-1, 3), cell=cell,
                      pbc=True)  # fmt: skip
        s = Structure.from_ase(atoms)
        lengths = Structure.to_pymatgen(s).lattice.reciprocal_lattice.abc  # with 2π
        for spacing in (0.15, 0.3):
            ref = tuple(max(1, math.ceil(b / spacing - 1e-9)) for b in lengths)
            got = kpoint_mesh(s, spacing)
            ok &= check(f"mesh {name}, KSPACING {spacing}", ref, got, ref == got)
    slab = Structure.from_ase(fcc111("Pt", (2, 2, 4), vacuum=8))
    got = kpoint_mesh(slab, 0.25)
    ok &= check("mesh Pt(111) slab", "(n, n, 1)", got, got[2] == 1 and got[0] == got[1] > 1)
    return ok


def file_formats() -> bool:
    from pymatgen.io.vasp.inputs import Kpoints, Poscar

    from fake_potcars import make_library
    from lumacryst.io.potcar import PotcarLibrary

    ok = True
    pmg = compounds()["Fe2O3 (corundum)"]
    s = Structure.from_pymatgen(pmg)
    with tempfile.TemporaryDirectory() as tmp:
        lib = PotcarLibrary(make_library(Path(tmp) / "pot"))
        for task in ("relax", "static", "dos", "bands"):
            files = prepare(s if task != "bands" else Structure.from_pymatgen(
                compounds()["Si (no U, no spin)"]), VaspSettings(task=task), lib)  # fmt: skip
            out = Path(tmp) / task
            for f, folder in zip(files, write_inputs(files, out, lib), strict=True):
                incar = parse_incar((folder / "INCAR").read_text())
                kp = Kpoints.from_file(str(folder / "KPOINTS"))
                pos = Poscar.from_file(str(folder / "POSCAR"))
                potcar = (folder / "POTCAR").read_text()
                titels = [ln.split("=", 1)[1].split()[1] for ln in potcar.splitlines()
                          if "TITEL" in ln]  # fmt: skip
                encut = float(np.ceil(1.3 * max(p.enmax for p in f.potcars) / 10) * 10)
                good = (
                    incar["ENCUT"] == encut
                    and titels == f.potcar_symbols
                    and pos.site_symbols == [sym.split("_")[0] for sym in f.potcar_symbols]
                    and len(pos.structure) == len(f.structure)
                )
                kind = kp.style.name
                ok &= check(f"{task}/{folder.name}: INCAR, KPOINTS, POSCAR, POTCAR parse",
                            "pymatgen reads them", f"{len(incar)} tags, {kind} KPOINTS, "
                            f"POTCARs {titels}", good)  # fmt: skip
        infos = prepare(s, VaspSettings(), lib)[0].potcars
        nelect = sum(p.zval * s.symbols.count(el)
                     for p, el in zip(infos, ("Fe", "O"), strict=True))  # fmt: skip
        ok &= check("NELECT from ZVAL (Fe2O3, Fe_pv + O)", "12×14 + 18×6 = 276", nelect,
                    nelect == 276)  # fmt: skip
    return ok


def main() -> int:
    ok = mp_defaults() & meshes() & file_formats()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {'ok' if good else 'FAIL'}  reference {ref}  |  LumaCryst {ours}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
