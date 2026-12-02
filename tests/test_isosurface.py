"""Isosurfaces (F01, F04, F09): geometry against analytic surfaces, levels, scenes."""

import numpy as np
import pytest

from lumacryst.core.data import DataCollection, Structure, VolumetricGrid
from lumacryst.visual.isosurface import (
    IsoSettings,
    cached_isosurfaces,
    default_level,
    is_signed,
    isosurface,
    isosurfaces,
    resolve,
    sampling_step,
)


def gaussian_grid(cell, centre_frac, n=(48, 48, 48), sigma=1.0, sign=1.0):
    """exp(-r^2 / 2 sigma^2) around one point, minimum image in a periodic cell."""
    cell = np.asarray(cell, float)
    frac = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1)
    d = frac - np.asarray(centre_frac)
    d -= np.round(d)
    r2 = np.sum((d @ cell) ** 2, axis=-1)
    return sign * np.exp(-r2 / (2 * sigma**2))


def radial_check(mesh, cell, centre_frac):
    cell = np.asarray(cell, float)
    frac = np.linalg.solve(cell.T, mesh.vertices.astype(float).T).T - centre_frac
    frac -= np.round(frac)
    vec = frac @ cell
    dist = np.linalg.norm(vec, axis=1)
    outward = np.einsum("ij,ij->i", vec / dist[:, None], mesh.normals)
    return dist, outward


HEX = [[8.0, 0, 0], [-4.0, 4.0 * np.sqrt(3), 0], [0, 0, 9.0]]


@pytest.mark.parametrize("cell", [np.eye(3) * 9.0, HEX], ids=["cubic", "hexagonal"])
@pytest.mark.parametrize("step", [1, 2, 5])
def test_sphere_radius_area_and_normals(cell, step):
    """A Gaussian's isosurface is a sphere of radius sigma * sqrt(-2 ln L), here placed across
    a cell corner so it is cut into pieces by the periodic boundary."""
    centre = np.array([0.03, 0.97, 0.5])
    grid = VolumetricGrid({"v": gaussian_grid(cell, centre)}, cell)
    level = 0.25
    radius = np.sqrt(-2 * np.log(level))
    mesh = isosurface(grid, "v", level, step)
    dist, outward = radial_check(mesh, cell, centre)
    tol = 0.01 if step == 1 else 0.06 * step
    assert np.abs(dist - radius).max() < tol
    assert (outward > 0.9).mean() > 0.99
    assert mesh.area() == pytest.approx(4 * np.pi * radius**2, rel=0.01 * step)


def test_winding_matches_normals():
    grid = VolumetricGrid({"v": gaussian_grid(np.eye(3) * 8, [0.5, 0.5, 0.5])}, np.eye(3) * 8)
    for level in (0.3, -0.3):
        g = grid if level > 0 else VolumetricGrid({"v": -grid["v"]}, grid.cell)
        mesh = isosurface(g, "v", level)
        v = mesh.vertices[mesh.faces]
        face_n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        agree = np.einsum("ij,ij->i", face_n, mesh.normals[mesh.faces].sum(1)) > 0
        assert agree.all()


def test_negative_lobes_point_outwards():
    cell = np.eye(3) * 9
    grid = VolumetricGrid({"m": gaussian_grid(cell, [0.5, 0.5, 0.5], sign=-1)}, cell)
    mesh = isosurface(grid, "m", -0.25)
    _dist, outward = radial_check(mesh, cell, np.array([0.5, 0.5, 0.5]))
    assert (outward > 0.9).mean() > 0.99


def test_level_outside_data_gives_no_surface():
    grid = VolumetricGrid({"v": np.ones((8, 8, 8))}, np.eye(3))
    assert len(isosurface(grid, "v", 2.0)) == 0


def test_signed_data_draws_both_lobes():
    cell = np.eye(3) * 10
    m = gaussian_grid(cell, [0.25, 0.5, 0.5]) - gaussian_grid(cell, [0.75, 0.5, 0.5])
    grid = VolumetricGrid({"magnetization": m}, cell, kind="charge")
    assert is_signed(m)
    surfaces = isosurfaces(grid, IsoSettings())
    assert len(surfaces) == 2
    (pos, c_pos), (neg, c_neg) = surfaces
    assert pos.vertices[:, 0].mean() < 5 < neg.vertices[:, 0].mean()  # + left, − right
    assert c_pos[:3] != c_neg[:3]
    only_pos = isosurfaces(grid, IsoSettings(signed=False))
    assert len(only_pos) == 1


def test_default_levels():
    cell = np.eye(3) * 6
    rho = gaussian_grid(cell, [0.5, 0.5, 0.5], n=(20, 20, 20))
    assert default_level(VolumetricGrid({"ELF": rho}, cell, kind="elf"), "ELF") == 0.75
    level = default_level(VolumetricGrid({"d": rho}, cell, kind="charge"), "d")
    assert np.mean(rho > level) == pytest.approx(0.15, abs=0.01)
    pot = -3 + rho
    assert default_level(VolumetricGrid({"p": pot}, cell, kind="potential"), "p") == (
        pytest.approx(float(pot.mean()))
    )
    grid = VolumetricGrid({"a": rho, "b": -rho + 0.0}, cell)
    channel, _level, signed = resolve(grid, IsoSettings(channel="nope"))
    assert channel == "a" and not signed


def test_sampling_step():
    assert sampling_step((100, 100, 100), 3_000_000) == 1
    assert sampling_step((300, 300, 300), 3_000_000) == 3
    assert sampling_step((300, 300, 300), 0) == 1


def test_scene_meshes_follow_repeat_and_cache():
    from ase.build import bulk

    from lumacryst.visual.build import Style, build_scene

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    cell = atoms.cell.array
    grid = VolumetricGrid({"v": gaussian_grid(cell, [0.5, 0.5, 0.5], n=(24, 24, 24))}, cell)
    data = DataCollection(structure=Structure.from_ase(atoms), volumetric=grid)
    one = build_scene(data, Style())
    assert len(one.meshes) == 1 and one.meshes[0].role == "isosurface"
    two = build_scene(data, Style(repeat=(2, 1, 1)))
    assert len(two.meshes[0]) == 2 * len(one.meshes[0])
    assert two.meshes[0].vertices[:, 0].max() > cell[0, 0] + 1
    assert build_scene(data, Style(show_iso=False)).meshes == []
    s = IsoSettings(level=0.3)
    assert cached_isosurfaces(grid, s) is cached_isosurfaces(grid, s)
    assert one.bounds() is not None
