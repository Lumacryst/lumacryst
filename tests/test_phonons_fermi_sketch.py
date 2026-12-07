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
    _ = DataCollection
