import numpy as np
import pytest
from ase.build import bulk, fcc111, molecule
from ase.io import write

from lumacryst.analysis.bonding import BondRule, detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.readers import ReadError, guess_format, read_structure


def pt_co():
    from ase.build import add_adsorbate

    slab = fcc111("Pt", size=(4, 4, 3), vacuum=8.0)
    top = [a.index for a in slab if a.tag == 1]
    for k in (5, 10):
        x, y = slab.positions[top[k], :2]
        add_adsorbate(slab, molecule("CO"), 1.85, position=(x, y), mol_index=1)  # C binds
    return slab


# --- data model -------------------------------------------------------------------
def test_structure_is_read_only_copy():
    atoms = molecule("H2O")
    s = Structure.from_ase(atoms)
    atoms.positions[0] += 10  # original changes...
    assert not np.allclose(s.positions[0], atoms.positions[0])  # ...the copy doesn't
    with pytest.raises(ValueError):
        s.positions[0, 0] = 1.0
    assert s.formula == "H2O" and len(s) == 3


def test_pymatgen_roundtrip():
    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64))
    back = Structure.from_pymatgen(s.to_pymatgen())
    assert back.formula == s.formula
    np.testing.assert_allclose(back.cell, s.cell, atol=1e-8)


def test_datacollection_replace():
    d = DataCollection(source="x")
    assert d.replace(source="y").source == "y" and d.source == "x"


# --- bonding ----------------------------------------------------------------------
def test_water_has_two_bonds():
    b = detect_bonds(Structure.from_ase(molecule("H2O")))
    assert len(b) == 2 and not b.periodic.any()


def test_rocksalt_periodic_bonds():
    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    b = detect_bonds(s)
    assert len(b) == 8 * 6 // 2  # every ion has 6 neighbours, no Na-Na or Cl-Cl
    assert b.periodic.any()


def test_metal_metal_hidden_by_default():
    s = Structure.from_ase(pt_co())
    default = detect_bonds(s)
    syms = np.array(s.symbols)
    pair_syms = {tuple(sorted(p)) for p in syms[default.pairs]}
    assert ("Pt", "Pt") not in pair_syms
    assert ("C", "O") in pair_syms and ("C", "Pt") in pair_syms
    assert len(detect_bonds(s, BondRule(include_metal_metal=True))) > len(default)


def test_bond_vectors_have_bond_lengths():
    s = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    b = detect_bonds(s)
    vec = s.positions[b.pairs[:, 1]] + b.offsets @ s.cell - s.positions[b.pairs[:, 0]]
    np.testing.assert_allclose(np.linalg.norm(vec, axis=1), 5.43 * np.sqrt(3) / 4, atol=1e-6)
    assert len(b) == 4 * 2 // 2  # 2 atoms × 4 bonds / 2


# --- readers ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, fmt",
    [
        ("pt_co.cif", "cif"),
        ("POSCAR", "vasp"),
        ("CONTCAR_relaxed", "vasp"),
        ("pt_co.vasp", "vasp"),
        ("pt_co.xyz", "extxyz"),
        ("pt_co.pdb", "proteindatabank"),
        ("pt_co.xsf", "xsf"),
        ("pt_co.lmp", "lammps-data"),
    ],
)
def test_read_formats(tmp_path, name, fmt):
    atoms = pt_co()
    path = tmp_path / name
    write(path, atoms, format=fmt, **({"masses": True} if fmt == "lammps-data" else {}))
    assert guess_format(path) == fmt
    data = read_structure(path)
    assert len(data.structure) == len(atoms)
    assert sorted(data.structure.symbols) == sorted(atoms.get_chemical_symbols())
    assert data.bonds is not None and len(data.bonds) >= 4
    assert data.source == str(path)


def test_read_errors(tmp_path):
    with pytest.raises(ReadError):
        read_structure(tmp_path / "missing.cif")
    bad = tmp_path / "bad.cif"
    bad.write_text("this is not a cif file")
    with pytest.raises(ReadError):
        read_structure(bad)


# ---------------------------------------------- batch conversion (A06)
def test_batch_convert_many_files(tmp_path):
    from pathlib import Path

    from ase.build import bulk, molecule
    from ase.io import write as ase_write

    from lumacryst.io.writers import convert_files, output_path, summary

    ase_write(tmp_path / "nacl.cif", bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    ase_write(tmp_path / "mgo.cif", bulk("MgO", "rocksalt", a=4.21, cubic=True))
    ase_write(tmp_path / "water.xyz", molecule("H2O"))
    (tmp_path / "broken.cif").write_text("not a cif")
    out = tmp_path / "out"
    out.mkdir()

    seen = []
    sources = [*sorted(tmp_path.glob("*.cif")), tmp_path / "water.xyz"]
    results = convert_files(sources, "vasp", out,
                            progress=lambda i, n, p: seen.append(p.name))  # fmt: skip
    by_name = {r.source.name: r for r in results}
    assert by_name["nacl.cif"].ok and by_name["nacl.cif"].n_atoms == 8
    assert by_name["mgo.cif"].ok
    assert not by_name["broken.cif"].ok and by_name["broken.cif"].output is None
    assert "needs a cell" in by_name["water.xyz"].error  # a molecule is not a POSCAR
    assert (out / "POSCAR_nacl").is_file() and (out / "POSCAR_mgo").is_file()
    assert len(seen) == 4 and summary(results) == "Converted 2 of 4 files; 2 failed."

    # names, suffixes and the no-overwrite guard
    assert output_path("a/b.cif", None, "cif") == Path("a/b.cif")
    assert output_path("a/b.cif", "out", "extxyz", "_x") == Path("out/b_x.xyz")
    assert output_path("a/b.cif", "out", "vasp") == Path("out/POSCAR_b")
    again = convert_files([tmp_path / "nacl.cif"], "vasp", out, overwrite=False)
    assert not again[0].ok and "already there" in again[0].error
    # converting a file onto itself is refused
    same = convert_files([tmp_path / "nacl.cif"], "cif", tmp_path)
    assert not same[0].ok and "overwrite" in same[0].error
    assert summary([]) == "Nothing to convert."
