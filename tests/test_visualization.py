"""Isosurface painting, structure overlay, thermal ellipsoids and web export.

F06, E13, E08 and G18. Each one has a convention or a transformation that is wrong
without ever raising: a field sampled in the wrong basis, a reference drawn on top
of what it should sit beside, an ADP tensor left in the crystal basis, or a page
that parses and shows nothing.
"""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.analysis.adp import AdpError, ellipsoid_axes, read_cif, to_cartesian
from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure, VolumetricGrid
from lumacryst.render.export.web import WebExportError
from lumacryst.render.export.web import write as write_page
from lumacryst.visual.build import Style, build_scene
from lumacryst.visual.ellipsoids import meshes as ellipsoid_meshes
from lumacryst.visual.isosurface import paint, sample_field
from lumacryst.visual.overlay import OverlayError, place

CIF = """data_t
_cell_length_a 5.0
_cell_length_b 5.0
_cell_length_c 5.0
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
_atom_site_U_iso_or_equiv
O1 O 0.0 0.0 0.0 0.0150(3)
C1 C 0.5 0.5 0.5 0.0210
loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_23
_atom_site_aniso_U_13
_atom_site_aniso_U_12
O1 0.0300 0.0100 0.0100 0.0 0.0 0.0
"""


# ------------------------------------------------------------------------ F06
def _two_field_grid():
    n = 20
    x = np.arange(n) / n
    X, _Y, _Z = np.meshgrid(x, x, x, indexing="ij")
    return VolumetricGrid(
        channels={"density": np.exp(-((X - 0.5) ** 2) * 30), "potential": X * 10.0},
        cell=np.diag([10.0, 10.0, 10.0]),
    )


def test_a_field_is_sampled_exactly_where_it_is_linear():
    grid = _two_field_grid()
    points = np.array([[1.0, 5.0, 5.0], [2.5, 5.0, 5.0], [9.0, 5.0, 5.0]])
    assert sample_field(grid, "potential", points) == pytest.approx([1.0, 2.5, 9.0])


def test_sampling_works_in_a_cell_that_is_not_orthogonal():
    """A naive sampler is right for a cube and wrong for anything oblique."""
    n = 20
    x = np.arange(n) / n
    X, _, _ = np.meshgrid(x, x, x, indexing="ij")
    cell = np.array([[10.0, 0, 0], [3.0, 9.0, 0], [1.0, 2.0, 8.0]])
    grid = VolumetricGrid(channels={"f": X * 10.0}, cell=cell)
    fractional = np.array([[0.3, 0.4, 0.2]])
    assert sample_field(grid, "f", fractional @ cell)[0] == pytest.approx(3.0, abs=1e-9)


def test_sampling_wraps_round_the_cell():
    grid = _two_field_grid()
    inside = sample_field(grid, "potential", np.array([[1.0, 5.0, 5.0]]))
    wrapped = sample_field(grid, "potential", np.array([[11.0, 5.0, 5.0]]))
    assert inside == pytest.approx(wrapped)


def test_an_unknown_channel_lists_the_ones_there_are():
    grid = _two_field_grid()
    with pytest.raises(KeyError, match="potential"):
        sample_field(grid, "nonsense", np.zeros((1, 3)))


def test_painting_gives_one_colour_per_vertex_and_keeps_the_opacity():
    from lumacryst.visual.isosurface import IsoMesh

    grid = _two_field_grid()
    mesh = IsoMesh(
        vertices=np.array([[1.0, 5, 5], [5, 5, 5], [9, 5, 5]], np.float32),
        faces=np.array([[0, 1, 2]], np.int32),
        normals=np.tile([0, 0, 1.0], (3, 1)).astype(np.float32),
    )
    colors, (low, high) = paint(mesh, grid, "potential", opacity=0.7)
    assert colors.shape == (3, 4)
    assert colors[:, 3] == pytest.approx(0.7)
    assert low < high
    # the three vertices sit at different field values, so they differ in colour
    assert not np.allclose(colors[0, :3], colors[2, :3])


def test_a_painted_isosurface_carries_its_colours_into_the_scene():
    grid = _two_field_grid()
    data = DataCollection(
        structure=Structure.from_ase(bulk("Cu", "fcc", a=10.0, cubic=True)),
        volumetric=grid,
    )
    plain = build_scene(data, Style(show_iso=True))
    painted = build_scene(data, Style(show_iso=True, iso=_painted_settings(plain)))
    meshes = [m for m in painted.meshes if m.role == "isosurface"]
    if meshes:  # scikit-image may be unavailable in this install
        assert meshes[0].vertex_colors is not None
        assert len(meshes[0].vertex_colors) == len(meshes[0].vertices)


def _painted_settings(scene):
    from dataclasses import replace

    from lumacryst.visual.isosurface import IsoSettings

    return replace(IsoSettings(), channel="density", color_by="potential")


# ------------------------------------------------------------------------ E13
def test_an_overlay_leaves_the_reference_where_it_is():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    b = a.copy()
    b.rattle(0.2, seed=1)
    positions, report = place(Structure.from_ase(a), Structure.from_ase(b), "overlay")
    assert positions == pytest.approx(b.get_positions())
    assert report.shift == (0.0, 0.0, 0.0)
    assert report.largest_displacement > 0


def test_side_by_side_separates_them_and_does_so_predictably():
    """Along x, not along whichever axis is longest: for a near-cubic cell the
    longest axis is decided by rounding, and the reference would jump about."""
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    structure = Structure.from_ase(a)
    moved, report = place(structure, structure, "side")
    assert report.shift[0] > 0
    assert report.shift[1] == 0 and report.shift[2] == 0
    assert moved[:, 0].min() > structure.positions[:, 0].max()


def test_aligning_needs_the_same_atoms_and_says_so_otherwise():
    a = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    b = Structure.from_ase(bulk("Cu", "fcc", a=3.6))
    _moved, report = place(a, b, "overlay", align=True)
    assert not report.aligned
    assert any("not aligned" in n for n in report.notes)


def test_the_reference_is_faded_shrunken_and_unpickable():
    from lumacryst.visual.overlay import REFERENCE_FADE, reference_batch

    structure = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    batch = reference_batch(structure, structure.positions, "jmol", 0.45)
    assert batch.colors[:, 3] == pytest.approx(REFERENCE_FADE)
    assert set(batch.ids.tolist()) == {-1}  # a click must land on the real structure
    assert batch.role == "reference"


def test_an_empty_reference_is_refused():
    from ase import Atoms

    structure = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    with pytest.raises(OverlayError, match="no atoms"):
        place(structure, Structure.from_ase(Atoms()), "overlay")
    with pytest.raises(OverlayError, match="unknown mode"):
        place(structure, structure, "beside-ish")


def test_the_scene_gains_a_reference_batch():
    a = bulk("Cu", "fcc", a=3.6, cubic=True)
    b = a.copy()
    b.rattle(0.2, seed=1)
    data = DataCollection(structure=Structure.from_ase(a))
    scene = build_scene(data, Style(), reference=(Structure.from_ase(b), "overlay", False))
    assert [s.role for s in scene.spheres].count("reference") == 1


# ------------------------------------------------------------------------ E08
def test_adps_are_read_from_a_cif_with_their_uncertainties_stripped(tmp_path):
    path = tmp_path / "t.cif"
    path.write_text(CIF)
    adps = read_cif(path)
    assert set(adps.labels) == {"O1", "C1"}
    assert adps.anisotropic.sum() == 1
    # O1 is anisotropic: U_eq = (0.03 + 0.01 + 0.01)/3
    index = adps.labels.index("O1")
    assert adps.equivalent[index] == pytest.approx(0.05 / 3)
    # C1 is isotropic, written with no uncertainty
    assert adps.equivalent[adps.labels.index("C1")] == pytest.approx(0.0210)


def test_b_iso_is_converted_rather_than_read_as_u(tmp_path):
    """B = 8 pi^2 U: reading one as the other is wrong by about 79."""
    path = tmp_path / "b.cif"
    path.write_text(
        CIF.replace("_atom_site_U_iso_or_equiv", "_atom_site_B_iso_or_equiv")
        .replace("0.0150(3)", "1.184")
        .replace("0.0210", "1.658")
    )
    adps = read_cif(path)
    value = adps.equivalent[adps.labels.index("C1")]
    assert value == pytest.approx(1.658 / (8 * np.pi**2), rel=1e-6)


def test_a_cif_with_no_displacement_parameters_says_so(tmp_path):
    path = tmp_path / "plain.cif"
    path.write_text("data_x\n_cell_length_a 5.0\n")
    with pytest.raises(AdpError, match="no displacement parameters"):
        read_cif(path)


def test_the_cartesian_transform_is_the_identity_only_for_a_cubic_cell():
    u = np.diag([0.02, 0.01, 0.01])
    cubic = to_cartesian(u, np.eye(3) * 5.0)
    assert cubic == pytest.approx(u)
    oblique = to_cartesian(u, np.array([[5.0, 0, 0], [2.0, 4.5, 0], [0, 0, 6.0]]))
    assert not np.allclose(oblique, u)  # the thing that is silently wrong if skipped


def test_the_ellipsoid_radii_are_the_square_roots_of_the_eigenvalues():
    from scipy.stats import chi2

    radii, rotation = ellipsoid_axes(np.diag([0.02, 0.01, 0.01]), 0.5)
    scale = float(np.sqrt(chi2.ppf(0.5, df=3)))
    assert sorted(radii) == pytest.approx(sorted(scale * np.sqrt([0.02, 0.01, 0.01])), rel=1e-9)
    assert np.allclose(rotation @ rotation.T, np.eye(3))


def test_a_tensor_that_is_not_positive_definite_has_no_ellipsoid():
    with pytest.raises(AdpError, match="positive definite"):
        ellipsoid_axes(np.diag([0.02, -0.01, 0.01]))


def test_ellipsoid_meshes_have_the_right_axes_and_unit_normals():
    from lumacryst.analysis.adp import Adps

    structure = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True))
    tensors = np.array([np.diag([0.02, 0.01, 0.01])] * 4)
    built = ellipsoid_meshes(structure, Adps(tensors=tensors, anisotropic=np.ones(4, bool)))
    assert built and built[0].role == "ellipsoid"
    mesh = built[0]
    assert np.allclose(np.linalg.norm(mesh.normals, axis=1), 1.0)
    per = len(mesh.vertices) // 4
    half = np.ptp(mesh.vertices[:per], axis=0) / 2
    assert sorted(half) == pytest.approx(sorted([0.2175, 0.1538, 0.1538]), abs=1e-3)


def test_ellipsoids_replace_the_spheres_rather_than_joining_them(tmp_path):
    from lumacryst.io.readers import read_structure

    path = tmp_path / "t.cif"
    path.write_text(CIF)
    data = read_structure(path)
    assert "adps" in data.metadata
    plain = build_scene(data, Style())
    drawn = build_scene(data, Style(show_ellipsoids=True))
    assert len(plain.spheres) == 1 and not [m for m in plain.meshes if m.role == "ellipsoid"]
    assert not [s for s in drawn.spheres if s.role == "atom"]
    assert [m.role for m in drawn.meshes].count("ellipsoid") >= 1


# ------------------------------------------------------------------------ G18
def _benzene_scene():
    m = molecule("C6H6")
    m.center(vacuum=4.0)
    s = Structure.from_ase(m)
    return build_scene(DataCollection(structure=s, bonds=detect_bonds(s)), Style())


def test_the_page_is_one_file_with_nothing_loaded_from_the_network(tmp_path):
    path = tmp_path / "page.html"
    report = write_page(path, _benzene_scene(), title="Benzene")
    text = path.read_text()
    assert report.atoms == 12
    assert "<script" in text and "src=" not in text.split("<script")[1][:200]
    for forbidden in ("http://", "https://", "//cdn", "integrity="):
        assert forbidden not in text, f"the page reaches outside itself: {forbidden}"


def test_the_page_carries_the_structure_and_a_title(tmp_path):
    path = tmp_path / "page.html"
    write_page(path, _benzene_scene(), title="My <structure>", caption="a & b")
    text = path.read_text()
    assert "My &lt;structure&gt;" in text  # escaped, not injected
    assert "a &amp; b" in text
    assert '"centers"' in text and '"radii"' in text


def test_an_empty_scene_is_refused(tmp_path):
    from lumacryst.visual.scene import RenderScene

    with pytest.raises(WebExportError, match="nothing to put"):
        write_page(tmp_path / "x.html", RenderScene())


def test_the_generated_javascript_parses():
    """`node --check` if node is here: the page is useless if it does not run."""
    import shutil
    import subprocess
    import tempfile

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    with tempfile.TemporaryDirectory() as folder:
        path = __import__("pathlib").Path(folder) / "page.html"
        write_page(path, _benzene_scene(), title="Benzene")
        script = path.read_text().split("<script>", 1)[1].rsplit("</script>", 1)[0]
        js = path.with_suffix(".js")
        js.write_text(script)
        done = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


# ------------------------------------------------------------------------ G09
def test_the_layouts_tile_the_canvas_without_overlapping():
    from lumacryst.gui import viewports

    for layout, (_label, count) in viewports.LAYOUTS.items():
        boxes = viewports.rects(layout, 800, 600)
        assert len(boxes) == count
        for x, y, w, h in boxes:
            assert w > 0 and h > 0
            assert x >= 0 and y >= 0 and x + w <= 800 and y + h <= 600
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ax, ay, aw, ah = boxes[i]
                bx, by, bw, bh = boxes[j]
                apart = ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay
                assert apart, f"{layout}: panes {i} and {j} overlap"


def test_a_point_lands_in_the_pane_it_is_over():
    from lumacryst.gui import viewports

    boxes = viewports.rects("four", 800, 600)
    assert viewports.which(boxes, 10, 10) == 0
    assert viewports.which(boxes, 790, 10) == 1
    assert viewports.which(boxes, 10, 590) == 2
    assert viewports.which(boxes, 790, 590) == 3
    # a point in the gap goes to the nearest pane rather than nowhere
    assert viewports.which(boxes, 400, 300) in (0, 1, 2, 3)


def test_the_first_pane_keeps_the_view_you_had():
    from lumacryst.gui import viewports

    panes = viewports.panes_for("four")
    assert panes[0].down == "current"
    assert [p.down for p in panes[1:]] == ["a", "b", "c"]


def test_a_pane_looks_down_its_lattice_vector_with_a_sensible_up():
    from lumacryst.gui import viewports

    cell = np.diag([4.0, 4.0, 6.0])
    view, up = viewports.direction_for("c", cell)
    assert view == pytest.approx([0, 0, -1])
    assert abs(float(np.dot(view, up))) < 1e-9  # up is not along the view
    assert viewports.direction_for("current", cell) is None
    assert viewports.direction_for("c", None) is None


def test_an_unknown_layout_is_refused():
    from lumacryst.gui import viewports

    with pytest.raises(ValueError, match="unknown layout"):
        viewports.rects("sixteen", 800, 600)
