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


# --------------------------------------------------------------- bond rules (E04)
def test_pair_rules_override_the_covalent_rule():
    from ase.build import bulk

    from lumacryst.analysis.bonding import BondRule, PairRule, detect_bonds
    from lumacryst.core.data import Structure

    # An all-metal structure bonds metal to metal by itself. Off by default is
    # VESTA's convention and right for an oxide, but in a structure with nothing
    # else to bond it gave zero bonds -- and then the coordination window
    # reported "mean CN 0.00" for bcc iron as though it had measured it, which a
    # user quite reasonably filed as wrong. See bonding._metal_metal.
    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    assert len(detect_bonds(cu)) == 24
    assert len(detect_bonds(cu, BondRule(include_metal_metal=True))) == 24
    assert len(detect_bonds(cu, BondRule(pairs=(PairRule("Cu", "Cu", 0.5, 2.6),)))) == 24
    assert len(detect_bonds(cu, BondRule(pairs=(PairRule("Cu", "Cu", 2.7, 3.0),)))) == 0

    nacl = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert len(detect_bonds(nacl)) == 24  # 6 per atom, counted once
    tight = detect_bonds(nacl, BondRule(pairs=(PairRule("Na", "Cl", 0.0, 2.5),)))
    assert len(tight) == 0  # the rule replaces the covalent criterion


def test_hydrogen_bonds():
    import numpy as np
    from ase import Atoms

    from lumacryst.analysis.bonding import BondRule, detect_bonds
    from lumacryst.core.data import Structure

    # two waters, the second donating a straight hydrogen bond to the first
    ice = Structure.from_ase(Atoms(
        "OH2OH2", positions=[[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0],
                             [0, 0, 2.80], [0, 0, 1.83], [0, 0.76, 3.39]]))  # fmt: skip
    assert len(detect_bonds(ice)) == 4
    bonds = detect_bonds(ice, BondRule(hydrogen_bonds=True))
    assert len(bonds) == 5 and int((bonds.kind == 1).sum()) == 1
    hb = bonds.pairs[bonds.kind == 1][0]
    assert sorted(ice.symbols[i] for i in hb) == ["H", "O"]
    # the acceptor is the oxygen of the *other* molecule, not the H's own
    assert set(hb.tolist()) == {0, 4}
    assert len(detect_bonds(ice, BondRule(hydrogen_bonds=True, hydrogen_max=1.5))) == 4
    assert len(detect_bonds(ice, BondRule(hydrogen_bonds=True, hydrogen_angle=181))) == 4

    # across a periodic boundary
    chain = Structure.from_ase(Atoms("OH2", positions=[[0, 0, 0], [0.76, 0.59, 0], [0, 0, 0.97]],
                                     cell=[6, 6, 2.8], pbc=True))  # fmt: skip
    hbonds = detect_bonds(chain, BondRule(hydrogen_bonds=True))
    assert int((hbonds.kind == 1).sum()) == 1
    assert np.any(hbonds.offsets[hbonds.kind == 1] != 0)


def test_bond_rules_step_survives_later_edits():
    from ase.build import bulk

    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import BondRules, StepError, Supercell

    s = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    cu = DataCollection(structure=s, bonds=detect_bonds(s))
    doc = Document.from_data(cu)
    doc.apply(BondRules(include_metal_metal=True))
    assert len(doc.data.bonds) == 24
    doc.apply(Supercell((2, 1, 1)))
    assert len(doc.data.bonds) == 48  # the rule is kept through the edit
    doc.undo()
    doc.undo()
    # Back to the default rule, which for an all-metal structure now bonds metal
    # to metal anyway (see bonding._metal_metal), so the count returns to the
    # unit cell's 24 rather than to nothing.
    assert len(doc.data.bonds) == 24
    with pytest.raises(StepError, match="shorter than"):
        BondRules(pairs=(("Cu", "Cu", 3.0, 1.0),)).apply(cu)
    with pytest.raises(StepError, match="positive"):
        BondRules(factor=0).apply(cu)


def test_coordination_numbers():
    from ase.build import bulk, molecule

    from lumacryst.analysis.bonding import BondRule, detect_bonds
    from lumacryst.analysis.coordination import coordination
    from lumacryst.core.data import Structure

    for atoms, rule, expected in (
        (bulk("NaCl", "rocksalt", a=5.64, cubic=True), BondRule(), 6),
        (bulk("Si", "diamond", a=5.43, cubic=True), BondRule(), 4),
        (bulk("Cu", "fcc", a=3.61, cubic=True), BondRule(include_metal_metal=True), 12),
    ):
        s = Structure.from_ase(atoms)
        r = coordination(s, detect_bonds(s, rule))
        assert set(r.numbers.tolist()) == {expected}
        assert r.mean == expected
        assert all(row.mean == expected and row.range_text == str(expected) for row in r.elements)

    water = Structure.from_ase(molecule("H2O"))
    r = coordination(water, detect_bonds(water))
    assert r.numbers.tolist() == [2, 1, 1]
    assert {row.element: row.environment for row in r.elements} == {"O": "H 2", "H": "O 1"}
    assert r.atoms_with(1).tolist() == [1, 2] and r.of_element("O").tolist() == [0]


# ------------------------------------------------- properties and colours (A12, E09, G14)
def test_property_steps():
    from ase.build import bulk

    from lumacryst.analysis import properties as props
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import RemoveProperty, SetProperty, StepError, Supercell

    data = DataCollection(structure=Structure.from_ase(
        bulk("NaCl", "rocksalt", a=5.64, cubic=True)))  # fmt: skip
    charged = SetProperty("charge", tuple([1.0, -1.0] * 4), unit="e").apply(data)
    assert np.allclose(charged.structure.get_property("charge"), [1, -1] * 4)
    some = SetProperty("charge", (5.0,), (0, 2)).apply(charged)
    assert some.structure.get_property("charge").tolist() == [5, -1, 5, -1, 1, -1, 1, -1]
    bigger = Supercell((2, 1, 1)).apply(some)  # properties are tiled with the atoms
    assert len(bigger.structure) == 16
    assert np.allclose(bigger.structure.get_property("charge")[:4], [5, -1, 5, -1])
    assert props.values_of(bigger, "charge") is not None
    gone = RemoveProperty("charge").apply(bigger)
    assert gone.structure.get_property("charge") is None
    for bad, message in ((SetProperty("", (1.0,)), "name"),
                         (SetProperty("q", ()), "at least one"),
                         (SetProperty("q", (1.0, 2.0)), "one value per atom"),
                         (SetProperty("positions", (1.0,) * 8), "structure itself"),
                         (RemoveProperty("q"), "no property")):  # fmt: skip
        with pytest.raises(StepError, match=message):
            bad.apply(data)


def test_properties_listed_and_computed():
    from ase.build import bulk

    from lumacryst.analysis import properties as props
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection, Structure

    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    atoms.set_initial_charges([1.0, -1.0] * 4)
    atoms.arrays["forces"] = np.zeros((8, 3))
    atoms.arrays["forces"][0] = (3.0, 4.0, 0.0)
    s = Structure.from_ase(atoms)
    data = DataCollection(structure=s, bonds=detect_bonds(s))
    names = props.names(data)
    for expected in ("coordination", "z", "fractional a", "distance from centre",
                     "charge", "|forces|", "forces x"):  # fmt: skip
        assert expected in names, expected
    assert props.values_of(data, "coordination").tolist() == [6.0] * 8
    assert props.get(data, "|forces|").values[0] == 5.0
    assert props.get(data, "charge").unit == "e"
    assert props.array_name(data, "charge") == "initial_charges"
    assert props.array_name(data, "coordination") is None
    assert props.values_of(data, "nothing") is None
    assert props.get(data, "z").range() == (0.0, 2.82)


def test_colour_maps_and_colour_blind_check():
    from lumacryst.visual import colormaps as cm
    from lumacryst.visual.colorblind import KINDS, check, difference, safe_palette, simulate
    from lumacryst.visual.elements import element_colors

    values = np.array([-2.0, 0.0, 2.0, np.nan])
    rgba = cm.colors_for(values, "coolwarm")
    assert rgba.shape == (4, 4)
    assert np.allclose(rgba[3, :3], 0.6)  # missing values are grey
    assert cm.limits(np.array([-1.0, 3.0]), "coolwarm") == (-3.0, 3.0)  # symmetric
    assert cm.limits(np.array([-1.0, 3.0]), "viridis") == (-1.0, 3.0)
    assert cm.limits(np.array([1.0, 1.0]), "viridis") == (1.0, 2.0)
    assert cm.limits(np.array([0.0, 1.0]), "viridis", (2.0, 5.0)) == (2.0, 5.0)
    assert cm.gradient("viridis").shape == (256, 4)
    assert cm.colormap("no such map").name == cm.colormap("viridis").name

    red, green = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.8, 0.0])
    assert difference(red, green) > 50  # obvious to most readers
    assert difference(red, green, "deuteranopia") < 25  # but not to a deuteranope
    assert np.allclose(simulate(np.array([[0.5, 0.5, 0.5]]), "greyscale")[0, 0], 0.5, atol=1e-6)
    for kind in KINDS:
        assert simulate(np.array([[0.2, 0.4, 0.6]]), kind).shape == (1, 3)
    with pytest.raises(ValueError, match="unknown kind"):
        simulate(np.array([[0.0, 0.0, 0.0]]), "nonsense")

    assert check(["a", "b"], np.array([[1.0, 0, 0], [1.0, 0, 0]]))  # identical: a clash
    for n in (2, 4, 6):
        assert not check([str(i) for i in range(n)], safe_palette(n))
    assert len(safe_palette(30)) == 30  # more elements than the palette still works
    numbers = np.array([11, 17, 11])
    safe = element_colors(numbers, "colorblind")
    assert np.allclose(safe[0], safe[2]) and not np.allclose(safe[0], safe[1])


def test_cut_plane_geometry():
    """E12: which atoms a cut keeps, with and without a cell."""
    from ase.build import bulk, molecule

    from lumacryst.core.data import Structure
    from lumacryst.visual.cut import CutPlane, from_style, keep, span, values

    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    pos, cell = np.asarray(cu.positions), cu.cell
    # with a cell the plane is h·f = offset, so (0 0 1) at 0.5 halves the cell
    assert values(pos, cell, (0, 0, 1)).tolist() == [0.0, 0.5, 0.5, 0.0]
    assert keep(pos, cell, CutPlane((0, 0, 1), 0.25)).tolist() == [False, True, True, False]
    assert keep(pos, cell, CutPlane((0, 0, 1), 0.25, flip=True)).tolist() == [
        True, False, False, True]  # fmt: skip
    assert keep(pos, cell, CutPlane((0, 0, 1), 0.4, thickness=0.2)).sum() == 2
    assert keep(pos, cell, CutPlane((0, 0, 0))).all()  # no normal: nothing is cut
    lo, hi = span(pos, cell, (0, 0, 1))
    assert lo < 0.0 and hi > 0.5

    water = Structure.from_ase(molecule("H2O"))
    v = values(np.asarray(water.positions), None, (0, 0, 1))  # no cell: Å along z
    assert np.allclose(v, np.asarray(water.positions)[:, 2])

    assert from_style(Style()) is None
    cut = from_style(Style(cut_normal=(1, 1, 1), cut_offset=0.3, cut_thickness=0.1,
                           cut_flip=True))  # fmt: skip
    assert cut == CutPlane((1.0, 1.0, 1.0), 0.3, 0.1, True)


# -------------------------------------------- building and tidying (B12, B15, B27, B30, B31)
def test_strain_step():
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import StepError, Strain

    s = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    data = DataCollection(structure=s)
    v0 = np.linalg.det(np.asarray(s.cell))
    out = Strain((0.02,) * 3 + (0.0,) * 3).apply(data)
    assert np.linalg.det(np.asarray(out.structure.cell)) == pytest.approx(v0 * 1.02**3)
    assert np.allclose(
        np.asarray(out.structure.positions), np.asarray(s.positions) * 1.02
    )  # atoms move with the cell
    kept = Strain((0.1, 0, 0, 0, 0, 0), scale_atoms=False).apply(data)
    assert np.allclose(np.asarray(kept.structure.positions), np.asarray(s.positions))
    shear = Strain((0, 0, 0, 0, 0, 0.1)).apply(data).structure.cell
    assert shear[0][1] == pytest.approx(3.61 * 0.05)  # engineering shear, split evenly
    assert Strain((0.05,) * 3 + (0.0,) * 3).describe() == "Strain +5 %"
    with pytest.raises(StepError, match="inside out"):
        Strain((-2.0, 0, 0, 0, 0, 0)).apply(data)


def test_sort_and_duplicates():
    from ase import Atoms
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import RemoveDuplicates, SortAtoms, StepError

    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True)
    data = DataCollection(structure=Structure.from_ase(atoms))
    assert SortAtoms("element").apply(data).structure.symbols == ["Na"] * 4 + ["Cl"] * 4
    assert SortAtoms("element", reverse=True).apply(data).structure.symbols[0] == "Cl"
    z = np.asarray(SortAtoms("z").apply(data).structure.positions)[:, 2]
    assert np.all(np.diff(z) >= -1e-9)
    with pytest.raises(StepError, match="unknown order"):
        SortAtoms("mass").apply(data)

    doubled = atoms.copy() + atoms[[0, 1]]
    doubled.positions[-2:] += (0.03, 0.0, 0.0)
    pair = DataCollection(structure=Structure.from_ase(doubled))
    assert len(RemoveDuplicates(0.1).apply(pair).structure) == 8
    assert len(RemoveDuplicates(0.01).duplicates(pair.structure)) == 0
    swapped = Atoms("NaCl", positions=[[0, 0, 0], [0.02, 0, 0]], cell=[6, 6, 6], pbc=True)
    different = DataCollection(structure=Structure.from_ase(swapped))
    assert len(RemoveDuplicates(0.1, same_element=True).duplicates(different.structure)) == 0
    assert len(RemoveDuplicates(0.1, same_element=False).duplicates(different.structure)) == 1
    with pytest.raises(StepError, match="no atoms are within"):
        RemoveDuplicates(0.001).apply(pair)


def test_orient_crystal_and_orthogonal_cells():
    from ase.build import bulk

    from lumacryst.builders.orient import normal_of, orthogonal_cell, shortest_along
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import OrientCrystal, StepError

    cu = bulk("Cu", "fcc", a=3.61)
    cell = cu.cell[:]
    a, b, c = orthogonal_cell(cell, (1, 1, 1))
    assert tuple(c) == (1, 1, 1)
    vectors = np.array([a, b, c], float) @ cell
    cosines = [vectors[i] @ vectors[j] for i, j in ((0, 1), (0, 2), (1, 2))]
    assert np.allclose(cosines, 0, atol=1e-6)  # really orthogonal
    assert shortest_along(cell, normal_of(cell, (1, 1, 1))).tolist() == [1, 1, 1]
    assert orthogonal_cell(cell, (1, 2, 3), max_index=1) is None

    data = DataCollection(structure=Structure.from_ase(cu))
    out = OrientCrystal(tuple(map(float, a)), tuple(map(float, b)), (1.0, 1.0, 1.0)).apply(data)
    angles = out.structure.to_ase().cell.cellpar()[3:]
    assert np.allclose(angles, 90, atol=0.5)
    assert len(out.structure) == round(abs(np.linalg.det(np.array([a, b, c], float))))
    with pytest.raises(StepError, match="one plane"):
        OrientCrystal((1, 0, 0), (2, 0, 0), (0, 0, 1)).apply(data)
    with pytest.raises(StepError, match="left-handed"):
        OrientCrystal((0, 1, 0), (1, 0, 0), (0, 0, 1)).apply(data)


@pytest.mark.parametrize(
    ("element", "lattice", "a0", "hkl"),
    [("Cu", "fcc", 3.615, (1, 1, 1)), ("Ni", "fcc", 3.52, (3, 1, 1)),
     ("Pt", "fcc", 3.92, (2, 1, 0)), ("Fe", "bcc", 2.87, (3, 1, 1))],
)  # fmt: skip
def test_cleaved_slab_made_rectangular_keeps_every_atom(element, lattice, a0, hkl):
    """Reported 25 Dec: an FCC slab from Cleave Slab, made rectangular with the
    Rectangular Cell button or Orient Crystal, had atoms on top of each other and
    others missing. The atoms did not turn with the cell, and ASE's cut dropped
    boundary atoms (Cu(111): 11 of 12)."""
    from ase.build import bulk

    from lumacryst.builders.orient import rectangular_surface_cell
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import CleaveSlab, OrientCrystal

    crystal = Structure.from_ase(bulk(element, lattice, a=a0, cubic=True))
    step = CleaveSlab(miller=hkl, thickness=10.0, vacuum=15.0, exact_vacuum=True)
    slab = step.apply(DataCollection(structure=crystal))
    f = rectangular_surface_cell(np.asarray(slab.structure.cell, float))
    assert f is not None
    orient = OrientCrystal(a=f[0], b=f[1], c=f[2], standard_orientation=True)
    out = orient.apply(slab).structure.to_ase()

    area = round(abs(np.linalg.det(np.array(f, float))))
    assert len(out) == len(slab.structure) * area
    assert np.allclose(out.cell.cellpar()[3:], 90, atol=1e-6)
    assert np.allclose(out.cell[0][1:], 0, atol=1e-9)  # a along x
    d = out.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    before = slab.structure.to_ase().get_all_distances(mic=True)
    np.fill_diagonal(before, np.inf)
    assert d.min() == pytest.approx(before.min(), abs=1e-6)  # nothing on top of anything
    # the exported Python script gives the same structure
    space = {"atoms": slab.structure.to_ase()}
    exec("\n".join(orient.python()), space)
    assert len(space["atoms"]) == len(out)
    assert np.allclose(space["atoms"].positions, out.positions)


def test_merge_and_stack(tmp_path):
    from ase.build import fcc111

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import MergeStructures, Step, StepError

    slab = fcc111("Pt", (2, 2, 2), vacuum=0.0, periodic=True)
    path = tmp_path / "pt.vasp"
    slab.write(path, format="vasp")
    data = DataCollection(structure=Structure.from_ase(slab))

    stacked = MergeStructures(str(path), "stack", 2, 2.0).apply(data)
    assert len(stacked.structure) == 2 * len(slab)
    assert stacked.structure.cell[2][2] > slab.cell[2][2]
    merged = MergeStructures(str(path), "merge", offset=(0.0, 0.0, 1.0)).apply(data)
    assert len(merged.structure) == 2 * len(slab)
    assert np.allclose(merged.structure.cell, slab.cell[:])  # the cell is kept

    step = MergeStructures(str(path))
    assert step.file_paths() == (str(path),)
    moved = step.relocate({str(path): "/elsewhere/pt.vasp"})
    assert moved.path == "/elsewhere/pt.vasp"
    assert Step.from_dict(step.to_dict()) == step
    with pytest.raises(StepError, match="choose a structure"):
        MergeStructures("").apply(data)
    with pytest.raises(StepError, match="unknown mode"):
        MergeStructures(str(path), "weld").apply(data)


def test_rattle_and_separate():
    from ase import Atoms
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import Rattle, Separate, StepError

    s = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    data = DataCollection(structure=s)
    out = Rattle(0.1, seed=5).apply(data)
    shift = np.asarray(out.structure.positions) - np.asarray(s.positions)
    assert 0 < np.abs(shift).max() < 1.0
    assert np.allclose(
        shift,
        np.asarray(Rattle(0.1, seed=5).apply(data).structure.positions) - np.asarray(s.positions),
    )  # the seed repeats exactly
    one = Rattle(0.1, seed=5, indices=(0,)).apply(data)
    moved = np.asarray(one.structure.positions) - np.asarray(s.positions)
    assert np.abs(moved[0]).max() > 0 and np.allclose(moved[1:], 0)
    with pytest.raises(StepError, match="amplitude"):
        Rattle(0.0).apply(data)

    close = Atoms("Cu2", positions=[[0, 0, 0], [0.3, 0, 0]], cell=[10, 10, 10], pbc=True)
    apart = Separate(1.0).apply(DataCollection(structure=Structure.from_ase(close)))
    p = np.asarray(apart.structure.positions)
    assert np.linalg.norm(p[0] - p[1]) >= 1.0
    assert np.allclose((p[0] + p[1]) / 2, [0.15, 0, 0], atol=1e-6)  # the centre stays put
    with pytest.raises(StepError, match="distance"):
        Separate(0.0).apply(data)


# ------------------------------------------------------------- python export (O03)
def _run_script(code: str, tmp_path, name="script.py"):
    """Run a generated script in a fresh process and return what it wrote."""
    import os
    import subprocess
    import sys

    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True,
                       cwd=tmp_path, timeout=300, env=env)  # fmt: skip
    assert r.returncode == 0, r.stderr[-2000:]
    return r


def test_generated_script_reproduces_the_structure(tmp_path):
    from ase.build import bulk
    from ase.io import read

    from lumacryst.pipeline.codegen import script
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import (
        DeleteAtoms,
        SetElement,
        SetVacuum,
        Strain,
        Supercell,
        Wrap,
    )

    source = tmp_path / "cu.cif"
    bulk("Cu", "fcc", a=3.61, cubic=True).write(source)
    doc = Document.open(source)
    for step in (Supercell((2, 2, 1)), DeleteAtoms((0,)), SetElement((1,), "Ag"),
                 Strain((0.01, 0.01, 0.0, 0.0, 0.0, 0.0)), SetVacuum(12.0), Wrap()):  # fmt: skip
        doc.apply(step)
    expected = doc.data.structure.to_ase()

    code = script(doc.state, output="out.vasp")
    assert "every step below is plain ASE" in code
    assert "LumaCryst" not in code.split('"""')[2]  # no fallbacks in the body
    _run_script(code, tmp_path)
    got = read(tmp_path / "out.vasp")
    assert got.get_chemical_symbols() == expected.get_chemical_symbols()
    assert np.allclose(got.positions, expected.positions, atol=1e-6)
    assert np.allclose(got.cell[:], expected.cell[:], atol=1e-6)


def test_generated_script_falls_back_to_lumacryst(tmp_path):
    from ase.build import bulk
    from ase.io import read

    from lumacryst.pipeline.codegen import call, script
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import BondRules, StandardCell, Supercell

    source = tmp_path / "nacl.cif"
    bulk("NaCl", "rocksalt", a=5.64, cubic=True).write(source)
    doc = Document.open(source)
    doc.apply(StandardCell("conventional"))  # no short ASE equivalent
    doc.apply(Supercell((2, 1, 1)))
    doc.apply(BondRules(include_metal_metal=True))
    expected = doc.data.structure.to_ase()

    code = script(doc.state, output="out.cif")
    assert "StandardCell(kind='conventional').apply_to(atoms)  # LumaCryst" in code
    assert "pip install lumacryst" in code
    assert code.count("from lumacryst.pipeline.steps import") == 1  # imports are merged
    _run_script(code, tmp_path)
    got = read(tmp_path / "out.cif")
    assert len(got) == len(expected)
    assert np.allclose(sorted(got.get_atomic_numbers()), sorted(expected.get_atomic_numbers()))

    assert call(Supercell((2, 1, 1))) == "Supercell(repeat=(2, 1, 1))"
    assert call(BondRules()) == "BondRules()"  # defaults are left out


def test_script_from_a_builder_and_the_pipeline_flavour(tmp_path):
    from ase.io import read

    from lumacryst.pipeline.codegen import script
    from lumacryst.pipeline.document import Document
    from lumacryst.pipeline.steps import Supercell

    doc = Document.build("bulk", name="Cu", crystalstructure="fcc", a=3.61, cubic=True)
    doc.apply(Supercell((2, 1, 1)))
    code = script(doc.state, output="built.xyz")
    assert "build_bulk(" in code and "atoms.repeat((2, 1, 1))" in code
    _run_script(code, tmp_path, "built.py")
    assert len(read(tmp_path / "built.xyz")) == len(doc.data.structure)

    pipeline = script(doc.state, output="pipe.xyz", flavour="lumacryst")
    assert "Document.build('bulk'" in pipeline and "document.apply(Supercell(" in pipeline
    _run_script(pipeline, tmp_path, "pipe.py")
    assert len(read(tmp_path / "pipe.xyz")) == len(doc.data.structure)


# ------------------------------------------------- partial occupancy (A02, E14)
DISORDERED_CIF = """\
data_test
_cell_length_a 3.6
_cell_length_b 3.6
_cell_length_c 3.6
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.0 0.0 0.0 0.6
Ni1 Ni 0.0 0.0 0.0 0.4
Cu1 Cu 0.5 0.5 0.5 0.75
"""


@pytest.fixture
def disordered(tmp_path):
    path = tmp_path / "disorder.cif"
    path.write_text(DISORDERED_CIF)
    return path


def test_reads_partial_occupancy(disordered):
    from lumacryst.io.occupancy import formula, sites_from, summary
    from lumacryst.io.readers import read_structure

    data = read_structure(disordered)
    assert len(data.structure) == 2  # one atom per site, the majority element
    assert list(data.structure.symbols) == ["Fe", "Cu"]
    sites = sites_from(data.metadata)
    assert set(sites) == {0, 1}
    assert sites[0].species == (("Fe", 0.6), ("Ni", 0.4))
    assert sites[0].is_mixed and not sites[0].is_partial and sites[0].majority == "Fe"
    assert sites[1].is_partial and not sites[1].is_mixed
    assert sites[1].label == "Cu 0.75, vacancy 0.25"
    assert summary(sites) == "1 mixed site and 1 partly empty site"
    assert formula(data.structure, sites) == "Cu0.75Fe0.6Ni0.4"
    assert "majority element" in data.metadata["warning"]


def test_ordered_files_have_no_occupancy(tmp_path):
    from ase.build import bulk

    from lumacryst.io.occupancy import sites_from
    from lumacryst.io.readers import read_structure

    path = tmp_path / "cu.cif"
    bulk("Cu", "fcc", a=3.6, cubic=True).write(path)
    data = read_structure(path)
    assert not sites_from(data.metadata) and "warning" not in data.metadata
    assert len(data.structure) == 4


def test_resolve_disorder(disordered):
    from lumacryst.io.occupancy import sites_from
    from lumacryst.io.readers import read_structure
    from lumacryst.pipeline.steps import ResolveDisorder, StepError

    data = read_structure(disordered)
    kept = ResolveDisorder("majority").apply(data)
    assert list(kept.structure.symbols) == ["Fe", "Cu"]
    assert not sites_from(kept.metadata) and "warning" not in kept.metadata

    seen = set()
    for seed in range(12):
        out = ResolveDisorder("random", seed).apply(data)
        seen.add(tuple(out.structure.symbols))
        assert all(sym in ("Fe", "Ni", "Cu") for sym in out.structure.symbols)
        assert len(out.structure) in (1, 2)  # the Cu site can come out empty
    assert ("Fe", "Cu") in seen and ("Ni", "Cu") in seen  # both elements turn up
    assert any(len(s) == 1 for s in seen)  # and the vacancy does too
    repeated = ResolveDisorder("random", 3).apply(data).structure.symbols
    assert list(repeated) == list(ResolveDisorder("random", 3).apply(data).structure.symbols)

    with pytest.raises(StepError, match="unknown way"):
        ResolveDisorder("guess").apply(data)
    ordered = DataCollection(structure=Structure.from_ase(bulk("Cu", "fcc", a=3.6)))
    with pytest.raises(StepError, match="no partly occupied"):
        ResolveDisorder().apply(ordered)


def test_pie_spheres_for_disordered_sites(disordered):
    from lumacryst.io.readers import read_structure
    from lumacryst.visual.build import Style, build_scene
    from lumacryst.visual.occupancy import VACANCY_COLOR, wedge

    data = read_structure(disordered)
    scene = build_scene(data, Style())
    pies = [m for m in scene.meshes if m.role == "occupancy"]
    assert len(pies) == 4  # Fe, Ni, Cu and the vacancy
    assert any(np.allclose(m.color, VACANCY_COLOR) for m in pies)
    assert sum(len(b) for b in scene.spheres) == 0  # both sites are drawn as pies
    plain = build_scene(data, Style(show_occupancy=False))
    assert not [m for m in plain.meshes if m.role == "occupancy"]
    assert sum(len(b) for b in plain.spheres) >= 2  # boundary images are drawn too

    v, f, n = wedge((1.0, 2.0, 3.0), 2.0, 0.0, np.pi)
    assert np.allclose(np.linalg.norm(v - (1.0, 2.0, 3.0), axis=1).max(), 2.0, atol=1e-6)
    assert (v[:, 1] >= 2.0 - 1e-6).all()  # the half with positive y
    assert len(f) and f.max() < len(v)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6)


def test_occupancy_is_a_property(disordered):
    from lumacryst.analysis import properties as props
    from lumacryst.io.readers import read_structure

    data = read_structure(disordered)
    assert "occupancy" in props.names(data)
    assert np.allclose(props.values_of(data, "occupancy"), [1.0, 0.75])
    assert props.values_of(DataCollection(
        structure=Structure.from_ase(bulk("Cu", "fcc", a=3.6))), "occupancy") is None  # fmt: skip


def test_every_interstitial_site_agrees_with_the_orbits_and_scales():
    """One entry per site, the same sites the symmetry search finds, without the
    symmetry: counts for the textbook lattices, and a cell far past the old limit."""
    from collections import Counter

    from ase.build import bulk

    from lumacryst.builders.defects import (
        MAX_ATOMS,
        equivalent_positions,
        every_interstitial_site,
        interstitial_sites,
    )
    from lumacryst.core.data import Structure

    expected = {
        "Cu": {"octahedral": 4, "tetrahedral": 8},
        "Fe": {"octahedral (distorted)": 6, "tetrahedral": 12},
        "Si": {"hexagonal ring": 16, "tetrahedral": 8},
    }
    for symbol, counts in expected.items():
        for repeat in (1, 2):
            s = Structure.from_ase(bulk(symbol, cubic=True).repeat(repeat))
            every = every_interstitial_site(s)
            assert dict(Counter(x.kind for x in every)) == {
                k: v * repeat**3 for k, v in counts.items()
            }
            assert all(x.multiplicity == 1 for x in every)
            # Position for position the same sites as the orbits expand to.
            mine = np.array([x.frac for x in every])
            for orbit in interstitial_sites(s):
                for p in equivalent_positions(s, orbit) @ np.linalg.inv(s.cell):
                    d = mine - p
                    d -= np.round(d)
                    assert np.linalg.norm(d @ s.cell, axis=1).min() < 0.05
    big = Structure.from_ase(bulk("Cu", cubic=True).repeat(6))  # 864 atoms
    assert len(big) > MAX_ATOMS and len(every_interstitial_site(big)) == 12 * 6**3
    # A defect already in the cell does not stop the search, it changes the map.
    holed = bulk("Cu", cubic=True).repeat(3)
    del holed[0]
    assert len(every_interstitial_site(Structure.from_ase(holed))) > 0
