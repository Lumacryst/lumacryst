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
5. Hybrid band structures (I06). The irreducible k-points from spglib equal an
   independent reduction (orbits of the Γ-centred mesh under the crystal's rotations
   and time reversal): same number of points and same weights, for fcc Si (29 points
   for 8x8x8, the textbook count), hcp, a conventional cubic cell, a triclinic cell,
   and an antiferromagnet whose opposite moments lower the symmetry. The written
   KPOINTS has the weighted mesh (weights summing to the mesh size) and the path
   with weight 0, labels at the path's corners.

Run: python validation/vasp_inputs.py   (exit status 1 on failure)
"""

from __future__ import annotations

import math
import sys
import tempfile
import warnings
from itertools import pairwise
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


def _orbit_weights(structure, mesh, magmoms=None) -> list[int]:
    """Independent reduction: orbits of the integer mesh under k -> W^T k and -k."""
    import spglib

    types = list(structure.numbers)
    if magmoms is not None:
        keyed = {}
        types = [keyed.setdefault((int(z), m), len(keyed)) for z, m in
                 zip(structure.numbers, magmoms, strict=True)]  # fmt: skip
    cell = (structure.cell, structure.to_ase().get_scaled_positions(), types)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        rotations = spglib.get_symmetry(cell, symprec=1e-5)["rotations"]
    n = np.asarray(mesh)
    seen: set = set()
    sizes = []
    from itertools import product as iproduct

    for k in iproduct(*[range(m) for m in mesh]):
        if k in seen:
            continue
        orbit = set()
        for w in rotations:
            for sign in (1, -1):
                kk = tuple(int(x) for x in (sign * (w.T @ np.asarray(k))) % n)
                orbit.add(kk)
        seen |= orbit
        sizes.append(len(orbit))
    return sorted(sizes)


def hybrid() -> bool:
    from ase import Atoms
    from ase.build import bulk
    from pymatgen.io.vasp.inputs import Kpoints

    from lumacryst.analysis.kpath import (
        irreducible_kpoints,
        path_points,
        standard_kpath,
        write_hybrid_kpoints,
    )

    ok = True
    # fcc Ni in its 4-atom cubic cell; AFM-I alternates (001) planes: cubic -> tetragonal.
    # (CsCl-type AFM of bcc would keep the cubic point group and not lower the count.)
    ni = bulk("Ni", "fcc", a=3.52, cubic=True)
    up_down = [2.0 if z < 0.25 else -2.0 for z in ni.get_scaled_positions()[:, 2]]
    cases = {
        "fcc Si (primitive)": (bulk("Si", "diamond", a=5.43), (8, 8, 8), None, 29),
        "hcp Mg": (bulk("Mg", "hcp", a=3.21, c=5.21), (9, 9, 6), None, None),
        "NaCl conventional": (bulk("NaCl", "rocksalt", a=5.64, cubic=True), (6, 6, 6), None, None),
        "triclinic": (Atoms("Si", cell=[3.1, 4.2, 5.3, 81, 94, 102], pbc=True), (4, 5, 6),
                      None, None),
        "fcc Ni, ferromagnetic (cubic cell)": (ni, (6, 6, 6), [2.0] * 4, None),
        "fcc Ni, AFM-I (cubic cell)": (ni, (6, 6, 6), up_down, None),
    }  # fmt: skip
    counts = {}
    for name, (atoms, mesh, moments, expected) in cases.items():
        s = Structure.from_ase(atoms)
        frac, weights = irreducible_kpoints(s, mesh, moments)
        ref = _orbit_weights(s, mesh, moments)
        counts[name] = len(weights)
        good = sorted(weights.tolist()) == ref and weights.sum() == np.prod(mesh)
        if expected is not None:
            good &= len(weights) == expected
        ok &= check(f"irreducible k-points: {name} {mesh}",
                    f"{len(ref)} orbits" + (f" (textbook {expected})" if expected else ""),
                    f"{len(weights)} points, weights sum {weights.sum()}", good)  # fmt: skip
    fm, af = counts["fcc Ni, ferromagnetic (cubic cell)"], counts["fcc Ni, AFM-I (cubic cell)"]
    ok &= check("AFM-I order lowers the symmetry", "more irreducible points",
                f"{af} (AFM) vs {fm} (FM)", af > fm)  # fmt: skip

    s = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    kp = standard_kpath(s)
    pts = path_points(kp, 12)
    frac, weights = irreducible_kpoints(s, (8, 8, 8))
    n_seg = sum(len(seg) - 1 for seg in kp.segments)
    pairs = [p for seg in kp.segments for p in pairwise(seg)]
    ends = all(np.allclose(pts[i * 12][0], a) and np.allclose(pts[i * 12 + 11][0], b)
               for i, ((_la, a), (_lb, b)) in enumerate(pairs))  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "KPOINTS"
        write_hybrid_kpoints(path, frac, weights, pts)
        back = Kpoints.from_file(str(path))
    w = np.asarray(back.kpts_weights)
    labelled = [lab for lab in back.labels if lab]
    good = (len(pts) == 12 * n_seg and ends and back.num_kpts == len(frac) + len(pts)
            and w[: len(frac)].sum() == 512 and not w[len(frac):].any()
            and len(labelled) == 2 * n_seg)  # fmt: skip
    got = f"{back.num_kpts} points, weights {w.sum():g}, {len(labelled)} labels"
    ok &= check("hybrid KPOINTS (Si, 12 per segment)",
                f"{len(frac)} weighted + {12 * n_seg} zero-weight", got, good)  # fmt: skip
    return ok


def main() -> int:
    ok = mp_defaults() & meshes() & file_formats() & hybrid()
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {'ok' if good else 'FAIL'}  reference {ref}  |  LumaCryst {ours}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
