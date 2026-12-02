"""Collinear antiferromagnetic orders (I04): enumeration, magnetic cells, VASP inputs."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bcc100, bulk

from lumacryst.analysis.kpath import standard_kpath
from lumacryst.analysis.magnetic_order import (
    alternating_planes,
    enumerate_orders,
    moments,
)
from lumacryst.cli.main import main
from lumacryst.core.data import Structure
from lumacryst.io.vasp_inputs import VaspSettings, prepare


def perovskite(c_over_a=1.0, a=3.9):
    return Structure.from_ase(Atoms(
        "SrMnO3",
        scaled_positions=[[0, 0, 0], [.5, .5, .5], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]],
        cell=[a, a, a * c_over_a], pbc=True))  # fmt: skip


def nio(cubic=False):
    return Structure.from_ase(bulk("NiO", "rocksalt", a=4.17, cubic=cubic))


def test_perovskite_wollan_koehler_types():
    s = perovskite()
    orders = enumerate_orders(s)
    assert [o.name for o in orders] == ["G-type", "C-type", "A-type"]
    for o, anti in zip(orders, (6, 4, 2), strict=True):
        assert o.n_atoms == 10 and o.shells[0].neighbours == 6
        assert o.shells[0].antiparallel == anti
        cell = o.apply(s, {"Mn": 4.0})
        m = moments(cell)
        assert sorted(set(np.round(m, 6))) == [-4.0, 0.0, 4.0] and abs(m.sum()) < 1e-12
        assert cell.get_property("initial_magmoms") is not None
    assert alternating_planes(orders[0].apply(s), s) == (1, 1, 1)
    # Tetragonal: A and C split into two each.
    assert len(enumerate_orders(perovskite(1.04))) == 5


def test_nio_types_and_cells():
    prim = enumerate_orders(nio())
    assert [o.name for o in prim] == ["Type I (fcc)", "Type II (fcc)"]
    assert all(o.n_atoms == 4 for o in prim)
    conv = enumerate_orders(nio(cubic=True))
    names = [o.name for o in conv]
    assert names.count("Type I (fcc)") == 1 and names.count("Type II (fcc)") == 1
    assert len(conv) == 8  # six more orders that are not single-q sheets
    t1 = next(o for o in conv if o.name == "Type I (fcc)")
    assert t1.q == (0.0, 0.0, 0.0) and t1.n_atoms == 8
    t2 = next(o for o in prim if o.name == "Type II (fcc)")
    assert (
        np.linalg.det(np.asarray(t2.matrix)) == pytest.approx(2)
        and "(0 0 2) sheets" in t1.description
    )


def test_no_magnetic_atoms_and_limits():
    assert enumerate_orders(Structure.from_ase(bulk("Si", "diamond", a=5.43))) == []
    on_o = enumerate_orders(nio(), elements=["O"])  # any element can be chosen
    assert on_o and all(o.signs[0] == 0 and o.signs[1] != 0 for o in on_o)
    # Too many sites for sign patterns: only uniform cells with q != 0.
    big = Structure.from_ase(bulk("NiO", "rocksalt", a=4.17, cubic=True).repeat((2, 1, 1)))
    few = enumerate_orders(big, max_sites=4)
    assert few and all(any(o.q) for o in few)
    with pytest.raises(ValueError, match="different structure"):
        enumerate_orders(nio())[0].apply(nio(cubic=True))


def test_slab_never_doubles_along_vacuum():
    slab = Structure.from_ase(bcc100("Fe", (1, 1, 4), vacuum=8.0, a=2.87))
    orders = enumerate_orders(slab)
    assert orders and all(o.q[2] == 0 for o in orders)
    assert all(np.allclose(np.asarray(o.matrix)[2], (0, 0, 1)) for o in orders)
    # Fixed atoms stay fixed in the doubled cell (selective dynamics in the POSCAR).
    from ase.constraints import FixAtoms

    atoms = slab.to_ase()
    atoms.set_constraint(FixAtoms(mask=atoms.positions[:, 2] < atoms.positions[:, 2].min() + 2))
    pinned = Structure.from_ase(atoms)
    doubled = next(o for o in enumerate_orders(pinned) if any(o.q)).apply(pinned)
    assert len(doubled) == 2 * len(pinned) and doubled.fixed.sum() == 2 * pinned.fixed.sum()


def test_magnetic_kpath_keeps_moments():
    s = nio()
    cell = next(o for o in enumerate_orders(s) if o.name == "Type II (fcc)").apply(s, {"Ni": 2})
    for convention in ("setyawan_curtarolo", "hinuma"):
        kp = standard_kpath(cell, convention)
        m = moments(kp.structure)
        assert len(kp.structure) == 4 and m is not None and sorted(m) == [-2, 0, 0, 2]
    labels = {lab for seg in standard_kpath(cell).segments for lab, _ in seg}
    assert "F" in labels and "Z" in labels  # rhombohedral, not fcc


def test_vasp_inputs_with_order(tmp_path):
    s = perovskite()
    g = enumerate_orders(s)[0]
    (f,) = prepare(s, VaspSettings(task="static", magnetic_order=g))
    assert len(f.structure) == 10 and f.structure.symbols[:2] == ["Sr", "Sr"]
    magmom = next(line for line in f.incar.splitlines() if line.startswith("MAGMOM"))
    assert "2*0 5 -5 6*0" in magmom and "G-type order" in magmom
    assert f.notes[0].startswith("Magnetic order G-type")
    with pytest.raises(ValueError, match="spin"):
        prepare(s, VaspSettings(magnetic_order=g, spin="off"))
    bands = prepare(nio(), VaspSettings(task="bands", functional="HSE06",
                                        magnetic_order=enumerate_orders(nio())[1]))  # fmt: skip
    assert "of the magnetic structure" in " ".join(bands[0].notes)
    assert "-5" in bands[1].incar and "zero-weight" in bands[1].notes[0]
    # Moments stored in the structure (no order chosen) are used as they are.
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    (f,) = prepare(Structure.from_ase(atoms), VaspSettings(task="static"))
    assert "MAGMOM = 2 -2" in f.incar and "from the structure" in f.incar


def test_cli_orders(tmp_path, capsys):
    src = tmp_path / "SrMnO3.cif"
    perovskite().to_ase().write(src)
    assert main(["vasp-inputs", str(src), "--list-orders"]) == 0
    out = capsys.readouterr().out
    assert "G-type" in out and "A-type" in out
    assert main(["vasp-inputs", str(src), "--order", "C-type", "--task", "static",
                 "-o", str(tmp_path / "c")]) == 0  # fmt: skip
    assert "C-type order" in (tmp_path / "c" / "INCAR").read_text()
    assert main(["vasp-inputs", str(src), "--order", "2", "-o", str(tmp_path / "d")]) == 0
    assert main(["vasp-inputs", str(src), "--order", "nope"]) == 1
