"""Fixed-line, fixed-plane and spring constraints (B13)."""

import numpy as np
import pytest
from ase.build import fcc111, molecule
from ase.calculators.emt import EMT
from ase.constraints import FixedLine, FixedPlane, Hookean
from ase.optimize import BFGS

from lumacryst.core.data import DataCollection, Structure
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import Constrain, FixAtoms, Step, StepError
from lumacryst.visual.constraints import constraint_guides, constraint_segments


def _doc(atoms):
    return Document.from_data(DataCollection(structure=Structure.from_ase(atoms)))


def test_line_and_plane_constraints_are_ase_constraints_and_replace_each_other():
    doc = _doc(fcc111("Cu", (2, 2, 3), vacuum=6.0))
    doc.apply(FixAtoms((0, 1, 2, 3)))
    doc.apply(Constrain("line", (8, 9, 10), (0, 0, 2.0)))
    atoms = doc.data.structure.to_ase()
    line = next(c for c in atoms.constraints if isinstance(c, FixedLine))
    assert sorted(line.index) == [8, 9, 10] and np.allclose(line.dir, (0, 0, 1))  # normalised
    assert doc.data.structure.fixed.sum() == 4  # the fixed atoms are left alone
    assert doc.undo_label == "Constrain 3 atoms to a line along [0 0 2]"
    # Putting atom 9 in a plane takes it off the line, and leaves 8 and 10 on it.
    doc.apply(Constrain("plane", (9, 11), (0, 0, 1)))
    atoms = doc.data.structure.to_ase()
    line = next(c for c in atoms.constraints if isinstance(c, FixedLine))
    plane = next(c for c in atoms.constraints if isinstance(c, FixedPlane))
    assert sorted(line.index) == [8, 10] and sorted(plane.index) == [9, 11]
    # They do what they say in a relaxation: x and y of a line atom cannot change.
    atoms.rattle(0.05, seed=1)
    before = atoms.positions.copy()
    atoms.calc = EMT()
    BFGS(atoms, logfile=None).run(fmax=0.05, steps=15)
    assert np.allclose(atoms.positions[[8, 10], :2], before[[8, 10], :2], atol=1e-9)
    assert np.allclose(atoms.positions[[9, 11], 2], before[[9, 11], 2], atol=1e-9)
    assert np.allclose(atoms.positions[:4], before[:4])
    # Clear from some atoms, then from all; fixed atoms stay fixed.
    doc.apply(Constrain("clear", (8,)))
    line = next(c for c in doc.data.structure.to_ase().constraints if isinstance(c, FixedLine))
    assert sorted(line.index) == [10]
    doc.apply(Constrain("clear"))
    kinds = {type(c).__name__ for c in doc.data.structure.to_ase().constraints}
    assert kinds == {"FixAtoms"} and doc.undo_label == "Remove constraints from all atoms"
    doc.undo()
    assert any(isinstance(c, FixedPlane) for c in doc.data.structure.to_ase().constraints)


def test_spring_and_refusals():
    water = molecule("H2O")
    doc = _doc(water)
    doc.apply(Constrain("spring", (0, 1), spring=7.5))
    spring = next(c for c in doc.data.structure.to_ase().constraints if isinstance(c, Hookean))
    assert spring.indices == [0, 1] and spring.spring == 7.5
    assert spring.threshold == pytest.approx(water.get_distance(0, 1))  # their present distance
    doc.apply(Constrain("spring", (0, 1), spring=2.0, length=1.4))  # replaces, does not stack
    springs = [c for c in doc.data.structure.to_ase().constraints if isinstance(c, Hookean)]
    assert len(springs) == 1 and springs[0].threshold == 1.4
    step = Constrain("plane", (0, 2), (1.0, 1.0, 0.0), 5.0, 0.0)
    assert Step.from_dict(step.to_dict()) == step
    for bad in (Constrain("spring", (0, 1, 2)), Constrain("line", ()), Constrain("glue", (0,)),
                Constrain("line", (0,), (0, 0, 0)), Constrain("line", (99,))):  # fmt: skip
        with pytest.raises(StepError):
            doc.apply(bad)


def test_guides_draw_each_kind():
    slab = fcc111("Cu", (2, 2, 2), vacuum=6.0)
    assert constraint_guides(Structure.from_ase(slab)) is None
    doc = _doc(slab)
    doc.apply(FixAtoms((0,)))
    assert constraint_guides(doc.data.structure) is None  # fixed atoms are drawn muted
    doc.apply(Constrain("line", (4,), (0, 0, 1)))
    seg = constraint_segments(doc.data.structure.to_ase())
    assert seg.shape == (2, 3)
    assert np.allclose(seg.mean(axis=0), slab.positions[4]) and np.allclose(
        seg[1] - seg[0], (0, 0, 3.2)
    )
    doc.apply(Constrain("plane", (5,), (0, 0, 1)))
    seg = constraint_segments(doc.data.structure.to_ase())
    square = seg[2:]
    assert seg.shape == (10, 3) and np.allclose(square[:, 2], slab.positions[5, 2])  # in the plane
    doc.apply(Constrain("spring", (6, 7)))
    seg = constraint_segments(doc.data.structure.to_ase())
    assert seg.shape == (22, 3)
    assert np.allclose(seg[10], slab.positions[6])  # the zigzag starts on one atom
    guides = constraint_guides(doc.data.structure)
    assert guides is not None and guides.on_top and len(guides.points) == 22
