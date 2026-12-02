"""2D slices (F02)."""

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis.slices import (
    SlicePlane,
    atoms_on_plane,
    compute_slice,
    d_spacing,
    plane_lattice,
    plane_quad,
    sample,
)
from lumacryst.core.data import DataCollection, Structure, VolumetricGrid

CUBIC = np.eye(3) * 4.0


def wave_grid(cell=CUBIC, n=(32, 32, 32)):
    f = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1)
    return VolumetricGrid({"v": np.cos(2 * np.pi * f[..., 2]), "s": np.sin(2 * np.pi * f[..., 0])},
                          cell, units={"v": "e/Å³"})  # fmt: skip


def test_plane_geometry():
    assert d_spacing(CUBIC, (1, 1, 0)) == pytest.approx(4 / np.sqrt(2))
    u, v = plane_lattice(CUBIC, (0, 0, 1))
    assert {round(float(np.linalg.norm(u)), 6), round(float(np.linalg.norm(v)), 6)} == {4.0}
    u, v = plane_lattice(CUBIC, (1, 1, 1))
    assert np.dot(u, (1, 1, 1)) == pytest.approx(0) and np.dot(v, (1, 1, 1)) == pytest.approx(0)
    with pytest.raises(ValueError):
        plane_lattice(CUBIC, (0, 0, 0))


def test_slice_values_follow_the_field():
    g = wave_grid()
    # cos(2π z) on (001) planes is constant: cos(2π s)
    for s in (0.0, 0.25, 0.6):
        sl = compute_slice(g, "v", SlicePlane((0, 0, 1), s))
        assert np.allclose(sl.values, np.cos(2 * np.pi * s), atol=1e-5)
    sl = compute_slice(g, "s", SlicePlane((0, 0, 1), 0.3), repeat=(2, 3))
    assert sl.values.shape[1] < sl.values.shape[0]  # 2 × 3 cells: taller than wide
    assert sl.unit == "" and sl.channel == "s"
    with pytest.raises(ValueError):
        compute_slice(g, "nope", SlicePlane())


def test_non_periodic_grid_outside_is_nan():
    g = VolumetricGrid({"v": np.ones((5, 5, 5))}, CUBIC, periodic=False)
    pts = np.array([[1.0, 1.0, 1.0], [9.0, 1.0, 1.0]])
    vals = sample(g, "v", pts)
    assert vals[0] == pytest.approx(1.0) and np.isnan(vals[1])


def test_atoms_and_quad():
    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    g = VolumetricGrid({"v": np.zeros((8, 8, 8))}, s.cell)
    sl = compute_slice(g, "v", SlicePlane((0, 0, 1), 0.0))
    names = {sym for sym, _p, _d in atoms_on_plane(s, sl, 0.1)}
    assert names == {"Na", "Cl"}
    assert all(abs(d) <= 0.1 for _s, _p, d in atoms_on_plane(s, sl, 0.1))
    empty = compute_slice(g, "v", SlicePlane((0, 0, 1), 0.25))  # between layers
    assert atoms_on_plane(s, empty, 0.1) == []
    quad = plane_quad(s.cell, SlicePlane((1, 1, 0), 0.0))
    frac = quad @ np.linalg.inv(s.cell)
    assert np.allclose(frac @ (1, 1, 0), np.round(frac @ (1, 1, 0)))  # on an equivalent plane
    centre = quad.mean(axis=0)
    assert np.linalg.norm(centre - s.cell.sum(axis=0) / 2) < 5.0  # placed over the cell


def test_figure_and_csv(tmp_path):
    from lumacryst.visual.slices import SliceStyle, export_csv, figure

    s = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    g = wave_grid(s.cell, (24, 24, 24))
    sl = compute_slice(g, "s", SlicePlane((0, 0, 1), 0.1), repeat=(2, 2))  # sin(2πx) varies
    fig = figure(sl, s, SliceStyle(contours=5, repeat=(2, 2)))
    ax = fig.axes[0]
    assert "(0 0 1) plane" in ax.get_title()
    image = ax.get_images()[0]
    assert image.norm.vmin < 0 < image.norm.vmax  # signed data: centred diverging scale
    sl2 = compute_slice(VolumetricGrid({"d": 1.5 + g["v"]}, s.cell), "d", SlicePlane((1, 0, 0)))
    fig2 = figure(sl2, None, SliceStyle(log_scale=True))
    assert fig2.axes[0].get_images()[0].norm.__class__.__name__ == "LogNorm"
    export_csv(sl, tmp_path / "s.csv")
    lines = (tmp_path / "s.csv").read_text(encoding="utf-8").splitlines()
    assert lines[1] == "x,y,X,Y,Z,value" and len(lines) == 2 + sl.values.size


def test_plane_in_the_scene():
    from lumacryst.visual.build import Style, build_scene

    s = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    data = DataCollection(structure=s, volumetric=wave_grid(s.cell, (8, 8, 8)))
    rs = build_scene(data, Style(slice_plane=SlicePlane((1, 1, 1), 0.5), show_iso=False))
    planes = [m for m in rs.meshes if m.role == "plane"]
    assert len(planes) == 1 and len(planes[0]) == 2
