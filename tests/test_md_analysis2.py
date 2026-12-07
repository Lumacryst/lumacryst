"""Vibrational DOS (M11), structure factor (M10), rings (N10), surface mesh (E16), grains (N09)."""

import os
import time

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, graphene
from ase.io import write

from lumacryst.analysis.grains import GrainError, segment
from lumacryst.analysis.rings import RingError, ring_statistics
from lumacryst.analysis.structure_factor import (
    StructureFactorError,
    s_of_q,
    spatial_correlation,
    structure_factor,
)
from lumacryst.analysis.surface_mesh import SurfaceMeshError, surface_mesh
from lumacryst.analysis.vdos import VdosError, vdos


def _oscillators(n: int = 600, dt: float = 5.0, with_velocities: bool = False):
    frames = []
    for k in range(n):
        t = k * dt
        w = 2 * np.pi * 4.0e-3
        x, v = 0.05 * np.sin(w * t), 0.05 * w * np.cos(w * t)
        a = Atoms("Ar2", positions=[[5 + x, 5, 5], [9 - x, 5, 5]], cell=[14, 10, 10], pbc=True)
        if with_velocities:
            a.arrays["velocities"] = np.array([[v, 0, 0], [-v, 0, 0]])
        frames.append(a)
    return frames


def test_vdos_peak_and_sources():
    r = vdos(_oscillators(), 5.0)
    assert r.source == "positions" and abs(r.peak() - 4.0) <= r.resolution
    assert r.nyquist == pytest.approx(100.0)
    assert np.trapezoid(r.spectra["all"], r.frequencies) == pytest.approx(1.0)
    assert r.vacf["all"][0] == pytest.approx(1.0)
    stored = vdos(_oscillators(with_velocities=True), 5.0, max_frequency=20.0)
    assert stored.source == "velocities" and stored.frequencies.max() <= 20.0
    assert abs(stored.peak() - 4.0) <= stored.resolution
    assert "Nyquist" in stored.summary()
    with pytest.raises(VdosError):
        vdos(_oscillators(4), 5.0)
    with pytest.raises(VdosError):
        vdos(_oscillators(20), 0.0)


def test_structure_factor_and_correlation():
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(3)
    k = 2 * np.pi / 3.6
    s = s_of_q(cu, k * np.array([[1, 1, 1], [1, 0, 0]], float))
    assert s[0] == pytest.approx(len(cu)) and s[1] < 1e-18
    res = structure_factor([cu], q_max=6.0)
    assert res.q_min == pytest.approx(2 * np.pi / 10.8)
    near_111 = np.abs(res.q - k * np.sqrt(3)) < 0.05
    assert res.total[near_111].max() > 10 and res.total[res.q < 2.5].max() < 1e-12
    weighted = structure_factor([bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(2)],
                                q_max=5.0, weighting="neutron")  # fmt: skip
    assert "neutron" in weighted.summary() and ("Cl", "Na") in weighted.partials
    with pytest.raises(StructureFactorError):
        structure_factor([Atoms("Ar2", positions=[[0, 0, 0], [3, 0, 0]])])
    with pytest.raises(StructureFactorError):
        spatial_correlation(cu, np.ones(len(cu)))


def test_rings():
    sheet = graphene(size=(4, 4, 1), vacuum=6.0)
    r = ring_statistics(sheet)
    assert r.counts() == {6: 16} and r.per_atom()[6] == pytest.approx(0.5)
    assert set(r.through_atom(len(sheet))) == {3}
    assert "6-rings: 16" in r.summary()
    none = ring_statistics(sheet, max_size=5)
    assert not none.rings and none.notes
    with pytest.raises(RingError):
        ring_statistics(sheet, cutoff=0.5)
    with pytest.raises(RingError):
        ring_statistics(sheet, method="smallest")


def test_surface_mesh():
    slab = fcc111("Cu", (3, 3, 5), a=3.6, vacuum=9.0)
    slab.pbc = True
    m = surface_mesh(slab)
    face = np.linalg.norm(np.cross(slab.cell[0], slab.cell[1]))
    assert m.area == pytest.approx(2 * face, rel=1e-4)
    assert len(m.surface_atoms) == 18 and 0.4 < m.empty_fraction < 0.8
    assert m.faces.max() == len(m.vertices) - 1
    bulk_cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(4)
    solid = surface_mesh(bulk_cu)
    assert solid.area == 0 and solid.empty_fraction == pytest.approx(0.0, abs=1e-9)
    tiny = surface_mesh(bulk_cu, probe=0.5)  # smaller than the atoms' spacing
    assert tiny.solid_volume == 0 and tiny.notes
    with pytest.raises(SurfaceMeshError):
        surface_mesh(Atoms("Ar3", positions=np.eye(3)))


def test_grain_segment_rules():
    from scipy.spatial.transform import Rotation

    atoms = bulk("Cu", "fcc", a=3.615, cubic=True).repeat(4)
    q = np.tile([0.0, 0.0, 0.0, 1.0], (len(atoms), 1))
    left = atoms.positions[:, 0] < atoms.cell[0, 0] / 2
    q[left] = Rotation.from_euler("x", 20, degrees=True).as_quat()
    good = np.ones(len(atoms), bool)
    r = segment(atoms, q, good, min_size=5)
    assert len(r.grains) == 2 and r.misorientation(0, 1) == pytest.approx(20.0, abs=1e-6)
    assert r.n_boundary == 0 and "2 grain" in r.summary()
    assert len(segment(atoms, q, good, threshold=25.0, min_size=5).grains) == 1
    good[~left] = False  # half the atoms unnamed: adopted or left out
    assert segment(atoms, q, good, min_size=5, adopt=False).n_boundary == (~left).sum()
    with pytest.raises(GrainError):
        segment(atoms, q, np.zeros(len(atoms), bool))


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


def _wait(window, done, seconds: float = 20.0) -> bool:
    from PySide6.QtWidgets import QApplication

    deadline = time.time() + seconds
    while time.time() < deadline:
        QApplication.processEvents()
        if done():
            return True
        time.sleep(0.01)
    return False


def test_spectrum_windows(window, tmp_path):
    path = tmp_path / "run.extxyz"
    write(path, _oscillators(64))
    window.open_file(path)
    assert _wait(window, lambda: window.document.n_frames == 64)
    w = window.show_vdos()
    w.dt.setValue(5.0)
    assert w.compute() and abs(w.result.peak() - 4.0) <= w.result.resolution
    assert w.export_data(tmp_path / "vdos.csv") is not None
    w.close()
    s = window.show_structure_factor()
    s.qmax.setValue(4.0)
    assert s.compute() and s.result.q_min > 0
    s.what.setCurrentIndex(1)
    assert s.prop.count() > 0
    assert s.export_data(tmp_path / "sq.csv") is not None
    s.close()


def test_structure_windows(window, tmp_path):
    path = tmp_path / "slab.vasp"
    slab = fcc111("Cu", (3, 3, 4), a=3.6, vacuum=8.0)
    slab.pbc = True
    write(path, slab, format="vasp")
    window.open_file(path)
    w = window.show_surface_mesh()
    assert w.compute() is not None
    assert window._surface is not None
    assert any(m.role == "surface-mesh" for m in window.graph.render_scene.meshes)
    assert len(w.select()) == 18 and len(window.selection) == 18
    w.close()
    assert window._surface is None

    sheet = tmp_path / "sheet.vasp"
    write(sheet, graphene(size=(4, 4, 1), vacuum=6.0), format="vasp")
    window.open_file(sheet)
    r = window.show_rings()
    r.bonds.setCurrentIndex(1)
    r.cutoff.setValue(1.6)
    assert r.compute() is not None and r.result.counts() == {6: 16}
    assert r.colour() and window.style_.color_by == "rings"
    r.size_box.setValue(6)
    assert len(r.select()) == 32
    r.close()

    crystal = tmp_path / "cu.vasp"
    write(crystal, bulk("Cu", "fcc", a=3.615, cubic=True).repeat(3), format="vasp")
    window.open_file(crystal)
    g = window.show_grains()
    assert g.compute() is not None and len(g.result.grains) == 1
    assert g.table.rowCount() == 1 and g.colour()
    assert window.style_.color_by == "grain"
    g.close()

    # past 3000 atoms the matching runs in a worker thread with a progress dialog
    large = tmp_path / "cu-large.vasp"
    write(large, bulk("Cu", "fcc", a=3.615, cubic=True).repeat(10), format="vasp")
    window.open_file(large)
    g = window.show_grains()
    assert g.compute() is not None, g.summary.text()
    assert len(g.result.grains) == 1 and g.result.grains[0].size == 4000
    g.close()


def test_one_crystal_on_the_edge_of_the_orientation_zone_is_one_grain():
    """Atoms of one crystal can report orientations that differ by a symmetry
    operation; the misorientation between them must still come out as zero."""
    from ase.build import bulk
    from scipy.spatial.transform import Rotation

    from lumacryst.analysis import grains

    rng = np.random.default_rng(1)
    atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(4)
    turn = Rotation.from_euler("zx", (30, 45), degrees=True).as_matrix()
    atoms.set_cell(atoms.cell.array @ turn.T, scale_atoms=True)
    atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
    found = grains.find_grains(atoms)
    assert len(found.grains) == 1
    assert found.n_boundary == 0
