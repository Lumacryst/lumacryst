"""Atomic strain (M05) and clusters (M09)."""

import os

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, graphene, molecule

from lumacryst.analysis.atomic_strain import StrainError, atomic_strain, suggested_cutoff
from lumacryst.analysis.clusters import ClusterError, find_clusters, largest_over_frames
from lumacryst.core.data import Structure


def test_uniaxial_strain_every_atom():
    a = bulk("Al", "fcc", a=4.05, cubic=True).repeat(3)
    b = a.copy()
    b.set_cell(a.cell.array * [1.01, 1.0, 1.0], scale_atoms=True)
    r = atomic_strain(Structure.from_ase(a), Structure.from_ase(b), suggested_cutoff(a))
    exx = 0.5 * (1.01**2 - 1)
    assert np.allclose(r.strain[:, 0, 0], exx)
    assert np.allclose(r.volumetric, exx / 3)
    assert np.allclose(r.shear, np.sqrt(2 * exx**2 / 6))
    assert r.valid.all() and (r.neighbours == 12).all()
    assert "12" not in r.summary() or "atoms with a strain" in r.summary()


def test_strain_refusals_and_isolated_atoms():
    a = bulk("Cu", cubic=True)
    with pytest.raises(StrainError):
        atomic_strain(a, a.repeat(2))
    b = a.copy()
    b[0].symbol = "Ni"
    with pytest.raises(StrainError):
        atomic_strain(a, b)
    lone = Atoms("Cu2", positions=[[0, 0, 0], [10, 0, 0]], cell=[20] * 3)
    r = atomic_strain(lone, lone, cutoff=3.0)
    assert not r.valid.any() and np.isnan(r.shear).all()
    assert any("too few neighbours" in n for n in r.notes)


def test_clusters_basic():
    gas = Atoms("Ar4", positions=[[0, 0, 0], [1.5, 0, 0], [5, 5, 0.3], [5, 5, 9.0]],
                cell=[10, 10, 10], pbc=True)  # fmt: skip
    r = find_clusters(gas, 2.0)
    assert sorted(r.sizes.tolist()) == [2, 2]  # 2 and 3 are joined across the z face
    assert r.labels[2] == r.labels[3]
    assert find_clusters(gas, 2.0, min_size=3).clusters == []
    with pytest.raises(ClusterError):
        find_clusters(gas, 2.0, elements=("Xe",))
    with pytest.raises(ClusterError):
        find_clusters(gas, 0)
    sheet = find_clusters(graphene(size=(2, 2, 1), vacuum=5), 1.6)
    assert sheet.clusters[0].infinite and np.isnan(sheet.clusters[0].centre).all()
    pairs = find_clusters(molecule("CH3OH"), 1.2, pair_cutoffs={("C", "O"): 1.0})
    assert len(pairs.clusters) == 2  # the C-O bond (1.43 Å) is cut by its own cutoff
    series = largest_over_frames([gas, gas], 2.0)
    assert series["largest"].tolist() == [2, 2]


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


def test_strain_and_cluster_windows(window, tmp_path):
    from ase.io import write

    frames = []
    base = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(2)
    for k in range(3):
        f = base.copy()
        f.set_cell(base.cell.array * [1 + 0.01 * k, 1, 1], scale_atoms=True)
        frames.append(f)
    path = tmp_path / "run.extxyz"
    write(path, frames)
    window.open_file(path)
    import time

    from PySide6.QtWidgets import QApplication

    deadline = time.time() + 20
    while window.document.n_frames < 3 and time.time() < deadline:
        QApplication.processEvents()
        time.sleep(0.02)
    window.set_frame(2)
    w = window.show_atomic_strain()
    assert w.reference.currentData() == "frame"
    result = w.compute()
    assert result is not None and np.allclose(result.strain[:, 0, 0], 0.5 * (1.02**2 - 1))
    assert w.colour_by("shear")
    assert window.style_.color_by == "shear strain"
    picked = w.select_top()
    assert len(picked) >= 1 and window.selection == set(picked)
    w.close()

    c = window.show_clusters()
    c.elements.setText("Cu")
    res = c.compute()
    assert res is not None and len(res.clusters) == 1 and res.clusters[0].infinite
    c.table.selectRow(0)
    assert len(window.selection) == len(base)
    assert c.colour()
    assert window.style_.color_by == "cluster"
    assert "Formula" in c.copy()
    c.close()
