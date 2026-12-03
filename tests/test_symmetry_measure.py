"""Measurements (H01) and symmetry (C01, C02, C05, B04, C03)."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule

from lumacryst.analysis.geometry import angle, chain, dihedral, measure, measure_atoms
from lumacryst.analysis.symmetry import analyze, crystal_system, standard_cell, symmetrize
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import StandardCell, StepError, Symmetrize


def test_angle_and_dihedral_formulas():
    assert angle([1, 0, 0], [0, 0, 0], [0, 1, 0]) == pytest.approx(90)
    assert angle([1, 0, 0], [0, 0, 0], [1, 1e-9, 0]) == pytest.approx(0, abs=1e-6)
    assert angle([1, 0, 0], [0, 0, 0], [-1, 1e-9, 0]) == pytest.approx(180, abs=1e-6)
    # cis 0°, trans 180°, and the sign convention (IUPAC)
    a, b, c = [1, 1, 0], [0, 0, 0], [0, 0, 1]
    assert dihedral([1, 0, 0], b, c, [1, 0, 1]) == pytest.approx(0, abs=1e-12)
    assert dihedral([1, 0, 0], b, c, [-1, 0, 1]) == pytest.approx(180)
    assert dihedral([1, 0, 0], b, c, [0, 1, 1]) == pytest.approx(90)
    assert dihedral([1, 0, 0], b, c, [0, -1, 1]) == pytest.approx(-90)
    with pytest.raises(ValueError, match="line"):
        dihedral([0, 0, -1], b, c, a)
    with pytest.raises(ValueError):
        measure([[0, 0, 0]])
    with pytest.raises(ValueError, match="twice"):
        measure([[0, 0, 0], [0, 0, 0]])


def test_measurement_text_and_chain():
    w = Structure.from_ase(molecule("H2O"))
    m = measure_atoms(w, [1, 0, 2])
    assert m.kind == "angle" and m.name == "H2–O1–H3"
    assert m.value_text.endswith("°") and "distances" in m.text
    pair = Structure.from_ase(Atoms("Na2", positions=[[0.2, 1, 1], [5.4, 1, 1]],
                                    cell=[5.6, 5, 5], pbc=True))  # fmt: skip
    assert measure_atoms(pair, [0, 1]).value == pytest.approx(0.4)
    assert np.allclose(chain(pair, [1, 0])[1], [5.6 + 0.2, 1, 1])
    d = measure_atoms(Structure.from_ase(molecule("C2H6")), [2, 0, 1, 5])
    assert d.kind == "dihedral" and abs(d.value) == pytest.approx(180, abs=0.5)
    assert len(d.distances) == 3 and len(d.angles) == 2


def test_space_group_and_wyckoff():
    info = analyze(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)))
    assert info.label == "Fm-3m (225)" and info.crystal_system == "cubic"
    assert [w.label for w in info.sites] == ["4a", "4b"]
    assert info.n_primitive == 2 and info.n_conventional == 8
    assert "Wyckoff" in info.text
    slab = analyze(Structure.from_ase(fcc111("Pt", (1, 1, 3), vacuum=6.0)))
    assert any("slab" in n for n in slab.notes)
    mol = analyze(Structure.from_ase(molecule("NH3")))
    assert not mol.periodic and mol.symbol == "C3v" and "Point group" in mol.text
    assert analyze(Structure.from_ase(Atoms("He"))).symbol == "Kh"
    assert [crystal_system(n) for n in (1, 3, 16, 75, 143, 168, 195)] == [
        "triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal",
        "cubic"]  # fmt: skip


def test_cells_and_symmetrize():
    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    assert len(standard_cell(cu, "primitive")) == 1
    with pytest.raises(ValueError):
        standard_cell(cu, "weird")
    rattled = bulk("Cu", "fcc", a=3.6, cubic=True)
    rattled.positions[0] += [0.004, -0.002, 0.001]
    atoms, moved = symmetrize(Structure.from_ase(rattled), 0.01)
    assert 0 < moved < 0.01
    assert analyze(Structure.from_ase(atoms), 1e-5).number == 225


def test_steps():
    doc = Document.build("bulk", name="Si", crystalstructure="diamond", a=5.43, cubic=True)
    doc.apply(StandardCell("primitive"))
    assert len(doc.data.structure) == 2
    doc.apply(StandardCell("conventional"))
    assert len(doc.data.structure) == 8
    doc.undo()
    assert len(doc.data.structure) == 2
    doc.apply(Symmetrize(0.01))
    assert "largest move" in doc.data.metadata["symmetrize"]
    assert StandardCell().describe() == "Primitive cell"
    mol = DataCollection(structure=Structure.from_ase(molecule("H2O")))
    with pytest.raises(StepError, match="3D periodic"):
        StandardCell().apply(mol)
    with pytest.raises(StepError, match="3D periodic"):
        Symmetrize().apply(mol)
    fixed = bulk("Cu", "fcc", a=3.6, cubic=True)
    from ase.constraints import FixAtoms

    fixed.set_constraint(FixAtoms(indices=[0]))
    out = Symmetrize(0.01).apply(DataCollection(structure=Structure.from_ase(fixed)))
    assert out.structure.fixed.tolist() == [True, False, False, False]
