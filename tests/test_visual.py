import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.visual.build import STYLES, Style, build_scene, cell_edges
from lumacryst.visual.elements import element_colors, vdw_radius
from lumacryst.visual.scene import SphereBatch


def data_of(atoms):
    s = Structure.from_ase(atoms)
    return DataCollection(structure=s, bonds=detect_bonds(s))


def test_element_colors_shape_and_unknown():
    c = element_colors(np.array([1, 8, 500]))
    assert c.shape == (3, 4) and np.all(c[:, 3] == 1)
    np.testing.assert_allclose(c[2, :3], [1, 0, 1])  # out-of-range → magenta


def test_vdw_fallback_has_no_nan():
    assert not np.isnan(vdw_radius(np.arange(1, 104))).any()


def test_cell_edges():
    e = cell_edges(np.eye(3) * 2)
    assert e.shape == (24, 3)
    lengths = np.linalg.norm(e[1::2] - e[0::2], axis=1)
    np.testing.assert_allclose(lengths, 2.0)


@pytest.mark.parametrize("mode", STYLES)
def test_build_scene_styles(mode):
    scene = build_scene(data_of(molecule("CH4")), Style(mode=mode))
    assert scene.n_spheres == 5
    if mode == "space-filling":
        assert scene.n_cylinders == 0
    else:
        assert scene.n_cylinders == 4
    assert scene.camera is not None and scene.camera.radius > 0
    assert not scene.lines  # molecule without a cell


def test_periodic_bonds_become_half_bonds():
    d = data_of(bulk("Si", "diamond", a=5.43))
    n_periodic = int(d.bonds.periodic.sum())
    scene = build_scene(d)
    assert n_periodic > 0
    assert scene.n_cylinders == (len(d.bonds) - n_periodic) + 2 * n_periodic
    assert len(scene.lines) == 1  # unit cell
    # Every cylinder starts at an atom inside the cell.
    starts = scene.cylinders[0].p0
    pos = d.structure.positions
    assert all(np.min(np.linalg.norm(pos - p, axis=1)) < 1e-5 for p in starts)


def test_batch_validation():
    with pytest.raises(ValueError):
        SphereBatch(np.zeros((3, 3)), np.zeros(2), np.zeros((3, 4)), np.arange(3))
    with pytest.raises(ValueError):
        Style(mode="cartoon")
