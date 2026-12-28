"""Phonons (K05, E17), Fermi surfaces (J06), band unfolding (J05) and the sketcher."""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from lumacryst.builders.crystals import BuildError
from lumacryst.builders.sketch import Sketch, build_sketch, to_smiles
from lumacryst.core.data import DataCollection, Structure


# --------------------------------------------------------------------- phonons
def test_phonons_with_emt(tmp_path):
    pytest.importorskip("phonopy")
    from lumacryst.analysis import phonons as ph

    s = Structure.from_ase(bulk("Cu", "fcc", a=3.59, cubic=True))
    setup = ph.setup(s, (2, 2, 2))
    assert setup.n_displacements >= 1
    result = ph.compute(setup, ph.forces_from_calculator(setup, "emt", s), mesh=(8, 8, 8))
    assert result.stable and 6 < result.frequencies.max() < 10
    assert result.labels[0][1] == "Γ" and "no imaginary" in result.summary()
    frames = ph.mode_frames(result, 0, amplitude=0.1)
    assert len(frames) == 20
    paths = ph.write_displacements(setup, tmp_path / "phon")
    assert (tmp_path / "phon" / "phonopy_disp.yaml").exists() and paths[0].exists()
    with pytest.raises(ph.PhononError):
        ph.forces_from_folder(setup, tmp_path / "phon")  # nothing has run there yet
    with pytest.raises(ph.PhononError):
        ph.setup(Structure.from_ase(Atoms("CO", positions=[[0, 0, 0], [0, 0, 1.1]])))


# --------------------------------------------------------------------- Fermi
def _cubic_band():
    import spglib

    a = 3.0
    cubic = Atoms("H", cell=[a, a, a], pbc=True)
    cell = (cubic.cell.array, cubic.get_scaled_positions(), cubic.numbers)
    mapping, grid = spglib.get_ir_reciprocal_mesh([12, 12, 12], cell, is_shift=[0, 0, 0])
    k = grid[np.unique(mapping)] / 12.0
    e = -np.cos(2 * np.pi * k).sum(axis=1)
    return cubic, k, e[None, :, None]


def test_fermi_surface_and_errors():
    from lumacryst.analysis.fermi_surface import FermiSurfaceError, fermi_surface, infer_mesh

    cubic, k, eig = _cubic_band()
    assert infer_mesh(k) == ((12, 12, 12), (0, 0, 0))
    fs = fermi_surface(cubic, k, eig, energy=-0.5, resolution=40)
    assert len(fs.sheets) == 1 and fs.sheets[0].area > 0
    assert "coarse" in fs.summary()  # 12 points is below the 15 recommended
    empty = fermi_surface(cubic, k, eig, energy=5.0, resolution=24)
    assert not empty.sheets and "insulator" in empty.summary()
    with pytest.raises(FermiSurfaceError):
        infer_mesh(np.array([[0.1234567, 0.3, 0.0], [0.77, 0.21, 0.5]]))


# --------------------------------------------------------------------- unfolding
def test_unfolding_path_and_kpoints(tmp_path):
    from lumacryst.analysis.kpath import standard_kpath
    from lumacryst.analysis.unfolding import (
        UnfoldError,
        guess_primitive,
        kpoints_for_path,
        path_points,
        supercell_matrix,
    )

    prim = bulk("Si", "diamond", a=5.43)
    sc = prim.repeat((2, 2, 2))
    sc[0].symbol = "Ge"  # a substitution: the loose primitive search still finds the host
    lattice, _p, _n = guess_primitive(Structure.from_ase(sc))
    assert np.allclose(np.abs(supercell_matrix(sc.cell.array, lattice)), 2 * np.eye(3))
    kp = standard_kpath(Structure.from_ase(prim))
    pts = path_points(kp, sc.cell.array, 8)
    assert np.all((pts.K >= 0) & (pts.K < 1))
    assert np.all(np.diff(pts.distances) >= -1e-12)
    path = kpoints_for_path(pts, tmp_path / "KPOINTS")
    lines = path.read_text().splitlines()
    assert lines[2] == "Reciprocal" and int(lines[1]) == len(lines) - 3
    with pytest.raises(UnfoldError):
        supercell_matrix(sc.cell.array * 1.1, prim.cell.array)


# --------------------------------------------------------------------- sketch
def test_sketch_smiles_and_flat_build():
    ring = [("C", np.cos(a), np.sin(a)) for a in np.arange(6) * np.pi / 3]
    benzene = Sketch(ring, [(i, (i + 1) % 6, 2 if i % 2 == 0 else 1) for i in range(6)])
    assert to_smiles(benzene) == "C1=CC=CC=C1"
    assert to_smiles(Sketch([("C", 0, 0), ("O", 1, 0)], [(0, 1, 2)])) == "C=O"
    assert to_smiles(Sketch([("Na", 0, 0), ("Cl", 5, 0)], [])) == "[Na].Cl"
    flat = build_sketch(benzene.atoms, benzene.bonds, use_rdkit=False)
    assert flat.get_chemical_formula() == "C6H6" and np.ptp(flat.positions[:, 2]) == 0
    with pytest.raises(BuildError):  # five bonds on a carbon
        build_sketch([("C", 0, 0)] + [("F", 1, k) for k in range(5)],
                     [(0, k, 1) for k in range(1, 6)], use_rdkit=False)  # fmt: skip
    with pytest.raises(BuildError):
        Sketch([("Xx", 0, 0)], []).check()


def test_sketch_with_rdkit_and_source():
    pytest.importorskip("rdkit")
    from rdkit import Chem

    from lumacryst.pipeline.document import BuildSource

    atoms = (("C", 0, 0), ("C", 50, 0), ("O", 75, 40))
    bonds = ((0, 1, 1), (1, 2, 1))
    smiles = to_smiles(Sketch.from_params(atoms, bonds))
    assert Chem.MolToSmiles(Chem.MolFromSmiles(smiles)) == "CCO"
    data = BuildSource.make("sketch", atoms=atoms, bonds=bonds, hydrogens=True).load()
    assert data.structure.formula in ("C2H6O", "C2OH6", "C2H6O1")
    assert np.ptp(data.structure.positions[:, 2]) > 0.5  # really 3D


@pytest.mark.parametrize("use_rdkit", [False, True])
def test_a_built_molecule_comes_back_as_a_sketch(use_rdkit):
    """From Canvas (B06): bonds, bond orders and implicit hydrogens come back."""
    from ase.build import molecule
    from ase.collections import g2

    from lumacryst.builders.sketch import sketch_from_atoms

    if use_rdkit:
        pytest.importorskip("rdkit")
    expected = {"C6H6": "C1=CC=CC=C1", "CH3COOH": "C(=O)(O)C", "HCN": "C#N", "CO2": "C(=O)=O",
                "CH3NO2": "CN(=O)=O", "C2H4": "C=C", "SO2": "S(=O)=O"}  # fmt: skip
    for name, smiles in expected.items():
        r = sketch_from_atoms(molecule(name), use_rdkit=use_rdkit)
        assert Chem_canonical(to_smiles(r.sketch)) == Chem_canonical(smiles), name
    wrong = []
    for name in g2.names:
        if name == "ClF3":  # the sketcher gives chlorine one bond, drawn or redrawn
            continue
        m = molecule(name)
        r = sketch_from_atoms(m, use_rdkit=use_rdkit)
        built = build_sketch(r.sketch.atoms, r.sketch.bonds, hydrogens=r.hydrogens,
                             use_rdkit=False)  # fmt: skip
        if built.get_chemical_formula() != m.get_chemical_formula():
            wrong.append(name)
    assert not wrong, wrong
    methyl = sketch_from_atoms(molecule("CH3"), use_rdkit=use_rdkit)  # a radical
    assert not methyl.hydrogens and "Fill in hydrogens is off" in methyl.note
    benzene = sketch_from_atoms(molecule("C6H6"), use_rdkit=use_rdkit)
    assert len(benzene.sketch.atoms) == 6 and benzene.hydrogens  # H left to the filling
    xy = np.array([a[1:] for a in benzene.sketch.atoms])
    sides = [np.linalg.norm(xy[i] - xy[j]) for i, j, _o in benzene.sketch.bonds]
    assert np.allclose(sides, 48.0, rtol=0.05)  # as long as a bond dragged out by hand


def Chem_canonical(smiles):
    """The same molecule written the same way (RDKit where there is one)."""
    try:
        from rdkit import Chem
    except ImportError:
        return smiles
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def test_only_molecules_are_redrawn_and_a_split_one_is_put_back_together():
    from ase.build import molecule

    from lumacryst.builders.sketch import MAX_REDRAWN, sketch_from_atoms

    with pytest.raises(BuildError, match="crystal, slab or chain"):
        sketch_from_atoms(bulk("Cu", "fcc", a=3.6))
    m = molecule("CH3CH2OH")
    m.center(vacuum=4.0)
    m.pbc = True
    m.positions += [m.cell[0, 0] / 2 + 0.3, 0, 0]  # across the wall of its box
    m.wrap()
    r = sketch_from_atoms(m, use_rdkit=False)
    assert to_smiles(r.sketch) in ("CCO", "OCC", "C(C)O", "C(O)C")
    xy = np.array([a[1:] for a in r.sketch.atoms])
    assert np.ptp(xy, axis=0).max() < 4 * 48  # whole, not stretched across the box
    chain = Atoms(
        "C" * (MAX_REDRAWN + 1), positions=[(1.5 * k, 0, 0) for k in range(MAX_REDRAWN + 1)]
    )
    with pytest.raises(BuildError, match="too many"):
        sketch_from_atoms(chain)


def test_the_document_gives_its_drawing_back_and_takes_a_new_one():
    from ase.build import molecule

    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import Structure
    from lumacryst.pipeline.document import BuildSource, Document
    from lumacryst.pipeline.steps import SetElement

    drawn = (("C", 0.0, 0.0), ("C", 50.0, 0.0), ("O", 75.0, 40.0))
    doc = Document.build("sketch", atoms=drawn, bonds=((0, 1, 1), (1, 2, 1)), hydrogens=True)
    again = doc.as_sketch()
    assert again.sketch.atoms == list(drawn) and "as you left it" in again.note
    oxygen = doc.data.structure.symbols.index("O")
    doc.apply(SetElement((oxygen,), "N"))  # changed since: redrawn from its atoms
    edited = doc.as_sketch()
    assert "Redrawn" in edited.note and "N" in to_smiles(edited.sketch)
    assert not edited.hydrogens  # an N short of a hydrogen: all drawn, none filled in
    assert all(type(k) is int for bond in edited.sketch.bonds for k in bond)  # saveable
    s = Structure.from_ase(molecule("CH3COOH"))
    other = Document.from_data(DataCollection(structure=s, bonds=detect_bonds(s)))
    r = other.as_sketch()
    params = {"atoms": tuple(r.sketch.atoms), "bonds": tuple(r.sketch.bonds), "hydrogens": True}
    other.replace_source(BuildSource.make("sketch", **params), "Edit Sketch")
    assert other.state.source.builder == "sketch" and other.data.structure.formula == s.formula
    assert other.undo() == "Edit Sketch" and getattr(other.state.source, "builder", "") != "sketch"


# --------------------------------------------------------------------- the window
@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.resize(800, 600)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_windows(window, tmp_path):
    from ase.io import write

    path = tmp_path / "cu.cif"
    write(path, bulk("Cu", "fcc", a=3.59, cubic=True))
    window.open_file(path)
    tabs = window.doc_tabs.count()
    try:
        import phonopy  # noqa: F401
    except ImportError:
        pass
    else:
        w = window.show_phonons()
        for box in w.cells:
            box.setValue(2)
        assert w.compute_here() is not None
        assert w.modes.count() == 3
        w.animate(0)
        assert window.doc_tabs.count() == tabs + 1
        w.close()
    window.open_file(path)
    u = window.show_unfolding()
    assert u.matrix_value().tolist() != np.zeros((3, 3)).tolist()
    assert u.write_kpoints(str(tmp_path)) is not None
    u.close()
    f = window.show_fermi_surface()
    assert "uniform" in f.summary.text()  # no electronic data in this tab
    f.close()

    from lumacryst.gui.sketch_dialog import SketchDialog
    from lumacryst.pipeline.steps import SetElement

    d = SketchDialog(window)
    d.canvas.add_ring(6, aromatic=True)
    assert d.smiles.text() == "C1=CC=CC=C1"
    d.canvas.undo()
    assert d.canvas.atoms == []
    d.canvas.add_ring(5, aromatic=False)
    n_tabs = window.doc_tabs.count()
    window.sketch_dialog(dialog=d)
    assert window.doc_tabs.count() == n_tabs + 1
    assert window.data.structure.formula.startswith("C5")
    # From Canvas (B06): the drawing comes back as drawn, and Build replaces it
    d = SketchDialog(window, from_canvas=window.document.as_sketch)
    assert d.from_canvas_button.isEnabled() and not d.replaces()
    assert d.load_from_canvas() and len(d.canvas.atoms) == 5 and d.replaces()
    x, y = d.canvas.atoms[0][1:]
    d.canvas.atoms.append(["O", x, y - 48.0])
    d.canvas.bonds.append([0, 5, 1])
    d.canvas.changed.emit()
    doc = window.document
    window.sketch_dialog(dialog=d)
    assert window.doc_tabs.count() == n_tabs + 1 and window.document is doc  # the same tab
    assert window.data.structure.formula.startswith("C5") and "O" in window.data.structure.formula
    assert window.document.undo() == "Edit Sketch"
    assert "O" not in window.document.data.structure.formula
    # going back to a snapshot (O09) keeps the document too, so it can be undone
    window.document.redo()
    first = window.document.state
    window.apply_step(SetElement((0,), "N"))
    assert window.go_to_state(first, "Back to the sketch") and window.document is doc
    assert "N" not in window.data.structure.formula
    assert window.document.undo() == "Back to the sketch" and "N" in window.data.structure.formula
    assert not SketchDialog(window).from_canvas_button.isEnabled()  # nothing to bring in
    _ = DataCollection
