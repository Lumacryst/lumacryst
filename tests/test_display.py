"""Polyhedra (E05), lattice planes (E06), labels and axes (E10)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from ase.build import bulk, molecule
from ase.spacegroup import crystal

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.visual.build import Style, build_scene, style_from_dict, style_to_dict
from lumacryst.visual.decorations import (
    LatticePlane,
    auto_centers,
    d_spacing,
    hull,
    plane_polygon,
)


def data(atoms) -> DataCollection:
    s = Structure.from_ase(atoms)
    return DataCollection(structure=s, bonds=detect_bonds(s))


def rutile():
    return crystal(["Ti", "O"], basis=[(0, 0, 0), (0.3049, 0.3049, 0)], spacegroup=136,
                   cellpar=[4.594, 4.594, 2.959, 90, 90, 90])  # fmt: skip


def perovskite():
    return crystal(["Sr", "Ti", "O"], basis=[(0, 0, 0), (0.5, 0.5, 0.5), (0.5, 0.5, 0)],
                   spacegroup=221, cellpar=[3.905] * 3 + [90] * 3)  # fmt: skip


def test_auto_centers():
    d = data(perovskite())
    assert auto_centers(d.structure, d.bonds) == ("Ti",)  # not the 12-coordinate Sr
    d = data(rutile())
    assert auto_centers(d.structure, d.bonds) == ("Ti",)
    d = data(bulk("Cu", "fcc", a=3.6))
    assert auto_centers(d.structure, d.bonds) == ()


def test_hull_shapes():
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1.0]])
    verts, tris, normals, edges = hull(octa)
    assert len(tris) == 8 and len(edges) == 12
    for t, n in zip(tris, normals, strict=True):  # outward and consistently wound
        c = verts[t].mean(axis=0)
        assert n @ c > 0
        assert np.cross(verts[t[1]] - verts[t[0]], verts[t[2]] - verts[t[0]]) @ n > 0
    cube = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    assert len(hull(cube)[3]) == 12  # no diagonals across the square faces
    square = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0.0]])
    _v, t, _n, e = hull(square)  # coplanar: one flat polygon
    assert len(t) == 2 and len(e) == 4
    assert hull(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])) is None


def test_polyhedra_in_scene():
    rs = build_scene(data(rutile()), Style(show_polyhedra=True, boundary=False))
    polys = [m for m in rs.meshes if m.role == "polyhedron"]
    assert len(polys) == 1 and len(polys[0].faces) == 2 * 8  # two TiO6 octahedra
    assert polys[0].color[3] == pytest.approx(0.55)
    rs = build_scene(data(rutile()), Style(show_polyhedra=True, polyhedra_centers=("O",),
                                           boundary=False))  # fmt: skip
    (tri,) = [m for m in rs.meshes if m.role == "polyhedron"]  # O has 3 Ti: flat triangles
    assert len(tri.faces) == 4
    rs = build_scene(data(rutile()), Style())
    assert not [m for m in rs.meshes if m.role == "polyhedron"]


def test_planes():
    a = 3.6
    cell = np.eye(3) * a
    sq = plane_polygon(cell, LatticePlane((1, 0, 0), 0.5))
    assert len(sq) == 4 and np.allclose(sq[:, 0], a / 2)
    tri = plane_polygon(cell, LatticePlane((1, 1, 1), 1.0))
    area = 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
    assert len(tri) == 3 and area == pytest.approx(np.sqrt(3) / 2 * a**2)
    hexagon = plane_polygon(cell, LatticePlane((1, 1, 1), 1.5))
    assert len(hexagon) == 6
    assert len(plane_polygon(cell, LatticePlane((1, 0, 0), 2.0))) == 0  # outside
    assert len(plane_polygon(cell, LatticePlane((1, 0, 0), 2.0), (3, 1, 1))) == 4
    assert d_spacing(cell, (1, 1, 1)) == pytest.approx(a / np.sqrt(3))
    hexcell = bulk("Mg", "hcp", a=3.21, c=5.21).cell[:]
    assert d_spacing(hexcell, (0, 0, 1)) == pytest.approx(5.21)
    assert d_spacing(hexcell, (1, 0, 0)) == pytest.approx(3.21 * np.sqrt(3) / 2)
    with pytest.raises(ValueError):
        plane_polygon(cell, LatticePlane((0, 0, 0)))
    rs = build_scene(data(bulk("Cu", "fcc", a=a, cubic=True)),
                     Style(planes=((1, 1, 1, 1.0), (0, 0, 0, 1.0), (2, 0, 0, 1.0))))  # fmt: skip
    assert [m.role for m in rs.meshes] == ["lattice-plane", "lattice-plane"]


def test_labels_and_axes():
    cu = data(bulk("Cu", "fcc", a=3.6, cubic=True))
    rs = build_scene(cu, Style(show_labels=True))  # boundary atoms are on: 14 shown
    assert rs.labels[0].texts == ["Cu1", "Cu2", "Cu3", "Cu4"]
    assert np.allclose(rs.axes[0], cu.structure.cell) and rs.axes[1] == ("a", "b", "c")
    rs = build_scene(cu, Style(show_labels=True, label_mode="number", show_axes=False))
    assert rs.labels[0].texts == ["1", "2", "3", "4"] and rs.axes is None
    mol = build_scene(data(molecule("H2O")), Style())
    assert mol.axes[1] == ("x", "y", "z") and mol.labels == []


def test_style_round_trip_with_decorations():
    s = Style(show_polyhedra=True, polyhedra_centers=("Ti",), polyhedra_opacity=0.3,
              planes=((1, 1, 0, 0.5), (0, 0, 1, 1.0)), show_labels=True, label_mode="element",
              label_size=0.8, show_axes=False)  # fmt: skip
    back = style_from_dict(json.loads(json.dumps(style_to_dict(s))))
    assert back == s and hash(back) == hash(s)


def test_render_with_labels_and_polyhedra():
    pytest.importorskip("pygfx")  # the renderer is not in the core install
    from lumacryst.render.realtime.view import render_image

    rs = build_scene(data(rutile()), Style(show_polyhedra=True, show_labels=True))
    img = render_image(rs, size=(160, 120), safe_mode=True)
    assert img.shape == (120, 160, 4) and img[..., :3].std() > 5
