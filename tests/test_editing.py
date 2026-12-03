"""Adding and moving atoms (B05, B28), selection by expression and layer, hiding (E11)."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import add_adsorbate, bulk, fcc111, molecule

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.analysis.selection import SelectionError, evaluate, slab_layers
from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import (
    AddAtoms,
    StepError,
    TransformAtoms,
    mirror_matrix,
    rotation_matrix,
)
from lumacryst.visual.build import Style, build_scene


def data(atoms) -> DataCollection:
    s = Structure.from_ase(atoms)
    return DataCollection(structure=s, bonds=detect_bonds(s))


def test_add_atoms():
    cu = data(bulk("Cu", "fcc", a=3.6, cubic=True))
    out = AddAtoms(("H",), ((0.5, 0.5, 0.0),), fractional=True).apply(cu)
    assert len(out.structure) == 5 and out.structure.symbols[-1] == "H"
    assert np.allclose(out.structure.positions[-1], [1.8, 1.8, 0.0])
    out = AddAtoms(("O", "O"), ((0, 0, 5), (0, 0, 6.2))).apply(cu)
    assert out.structure.symbols[-2:] == ["O", "O"]
    assert AddAtoms(("O", "O"), ((0, 0, 0), (1, 1, 1))).describe() == "Add 2 O atoms"
    for bad, msg in ((AddAtoms(("Xx",), ((0, 0, 0),)), "not an element"),
                     (AddAtoms(("H",), ()), "one position"),
                     (AddAtoms(("H", "H"), ((0, 0, 0),)), "one position")):  # fmt: skip
        with pytest.raises(StepError, match=msg):
            bad.apply(cu)
    with pytest.raises(StepError, match="unit cell"):
        AddAtoms(("H",), ((0, 0, 0),), True).apply(data(molecule("H2O")))


def test_rotation_and_mirror_matrices():
    r = rotation_matrix((0, 0, 1), 90)
    assert np.allclose(r @ [1, 0, 0], [0, 1, 0])
    assert np.isclose(np.linalg.det(r), 1)
    m = mirror_matrix((1, 1, 0))
    assert np.isclose(np.linalg.det(m), -1) and np.allclose(m @ m, np.eye(3))
    assert np.allclose(m @ [1, 1, 0], [-1, -1, 0]) and np.allclose(m @ [1, -1, 0], [1, -1, 0])
    with pytest.raises(ValueError):
        rotation_matrix((0, 0, 0), 10)


def test_transform_atoms():
    w = data(molecule("H2O"))
    before = w.structure.to_ase().get_all_distances()
    idx = (0, 1, 2)
    r = rotation_matrix((1, 1, 1), 37)
    out = TransformAtoms(idx, tuple(r.ravel()), (0.3, -0.2, 0.1), (1, 2, 3), "Rotate").apply(w)
    assert np.allclose(out.structure.to_ase().get_all_distances(), before)  # rigid
    moved = TransformAtoms((1,), shift=(0, 0, 1.5)).apply(w)
    assert np.allclose(moved.structure.positions[1] - w.structure.positions[1], [0, 0, 1.5])
    assert np.allclose(moved.structure.positions[0], w.structure.positions[0])
    m = mirror_matrix((0, 0, 1))
    flipped = TransformAtoms(idx, tuple(m.ravel())).apply(w)
    assert np.allclose(flipped.structure.positions[:, 2], -w.structure.positions[:, 2])
    with pytest.raises(StepError, match="rotation or a reflection"):
        TransformAtoms(idx, (2, 0, 0, 0, 1, 0, 0, 0, 1)).apply(w)
    with pytest.raises(StepError, match="out of range"):
        TransformAtoms((9,)).apply(w)
    assert TransformAtoms((0, 1), label="Mirror").describe() == "Mirror 2 atoms"
    doc = Document.from_data(w)
    doc.apply(TransformAtoms((1,), shift=(1.0, 0, 0)))
    doc.undo()
    assert np.allclose(doc.data.structure.positions, w.structure.positions)


def slab_with_o():
    a = fcc111("Pt", (2, 2, 4), vacuum=8.0)
    add_adsorbate(a, "O", 1.5, "fcc")
    return Structure.from_ase(a)


def test_selection_expressions():
    s = slab_with_o()
    assert evaluate("element == 'O'", s).sum() == 1
    assert evaluate("layer <= 1", s).sum() == 4  # top Pt layer, not the O
    assert evaluate("layer == 4", s).sum() == 4
    assert evaluate("element in ('O', 'H') or layer == 1", s).sum() == 5
    assert evaluate("element not in ('Pt',)", s).sum() == 1
    assert evaluate("cn == 12", s).sum() == 8  # the two middle layers
    assert evaluate("1 < layer < 4", s).sum() == 8
    assert evaluate("index <= 3", s).tolist()[:4] == [True, True, True, False]
    assert evaluate("0.4 < c and c < 0.6", s).sum() >= 0
    assert evaluate("abs(x - x) < 1 and not fixed", s).all()
    assert evaluate("True", s).all()
    for bad in ("__import__('os').system('x')", "open('f')", "x.real", "lambda: 1",
                "foo > 1", "z", "x +", "", "element in 'O'"):  # fmt: skip
        with pytest.raises(SelectionError):
            evaluate(bad, s)
    layers = slab_layers(s)
    assert np.isnan(layers[-1]) and np.nanmax(layers) == 4


def test_hidden_atoms_in_scene():
    w = data(molecule("H2O"))
    rs = build_scene(w, Style(show_labels=True))
    assert len(rs.spheres[0].ids) == 3 and len(rs.cylinders[0].p0) == 2
    rs = build_scene(w, Style(show_labels=True), hidden={0})  # hide the O
    assert set(rs.spheres[0].ids) == {1, 2}
    assert rs.cylinders == []  # both O–H bonds go with it
    assert rs.labels[0].texts == ["H2", "H3"]
