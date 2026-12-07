"""Vector export of the view: SVG, PDF and EPS (G04).

A PNG at 600 dpi is not a vector figure, so what is checked here is that the output
really is made of circles, polygons and lines — not a raster in a wrapper — and that
it is honest about the two things it cannot do.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.render.export import vector
from lumacryst.visual.build import Style, build_scene


def _scene(atoms=None, style: Style | None = None):
    atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True) if atoms is None else atoms
    structure = Structure.from_ase(atoms)
    data = DataCollection(structure=structure, bonds=detect_bonds(structure))
    return build_scene(data, style or Style())


# --------------------------------------------------------------------- projection
def test_the_projection_puts_the_centre_in_the_middle() -> None:
    scene = _scene()
    view = vector.projector(scene.camera, (800, 600))
    points, depth = view.project(np.asarray([scene.camera.center]))
    assert points[0][0] == pytest.approx(400, abs=1)
    assert points[0][1] == pytest.approx(300, abs=1)
    assert depth[0] > 0, "the centre of the scene is in front of the camera"


def test_a_nearer_atom_is_bigger_in_perspective() -> None:
    scene = _scene()
    view = vector.projector(scene.camera, (800, 600))
    near, far = np.array([2.0, 8.0])
    radii = view.radius_at(np.array([2.0, 8.0]), np.array([1.0, 1.0]))
    assert radii[0] > radii[1]
    assert near < far  # named for the reader


def test_an_orthographic_view_draws_every_atom_the_same_size() -> None:
    scene = _scene(style=Style(projection="orthographic"))
    view = vector.projector(scene.camera, (800, 600))
    radii = view.radius_at(np.array([2.0, 20.0]), np.array([1.0, 1.0]))
    assert radii[0] == pytest.approx(radii[1])


def test_depth_runs_the_way_the_sort_expects() -> None:
    """Primitives are drawn back to front, so depth must grow with distance."""
    scene = _scene()
    view = vector.projector(scene.camera, (400, 400))
    forward = np.asarray(scene.camera.view_dir, float)
    centre = np.asarray(scene.camera.center, float)
    _p, depth = view.project(np.stack([centre, centre + forward * 5.0]))
    assert depth[1] > depth[0]


# --------------------------------------------------------------------- the page
def test_the_page_holds_one_circle_per_drawn_atom() -> None:
    scene = _scene()
    page = vector.build_page(scene, size=(600, 450))
    assert len(page.circles) == scene.n_spheres
    for _x, _y, r, rgba, d in page.circles:
        assert r > 0 and d > 0
        assert len(rgba) == 4


def test_bonds_become_two_polygons_each() -> None:
    scene = _scene()
    page = vector.build_page(scene, size=(600, 450))
    assert page.polygons, "no bonds were drawn"
    # a two-coloured bond is two quads, so each has four corners
    assert all(len(points) == 4 for points, _rgba, _d in page.polygons)


def test_the_cell_becomes_lines() -> None:
    scene = _scene()
    page = vector.build_page(scene, size=(600, 450))
    assert len(page.polylines) == 12, "a unit cell has twelve edges"


def test_the_two_halves_of_a_bond_keep_their_own_colours() -> None:
    scene = _scene()
    page = vector.build_page(scene, size=(600, 450))
    colours = {tuple(round(c, 2) for c in rgba[:3]) for _p, rgba, _d in page.polygons}
    assert len(colours) > 1, "both elements should colour their half of each bond"


def test_everything_is_sorted_back_to_front() -> None:
    page = vector.build_page(_scene(), size=(600, 450))
    depths = [
        payload[4] if kind == "circle" else (payload[2] if kind == "polygon" else payload[4])
        for kind, payload in page.ordered()
    ]
    assert depths == sorted(depths, reverse=True)


def test_a_scene_with_no_camera_is_refused() -> None:
    from dataclasses import replace

    scene = replace(_scene(), camera=None)
    with pytest.raises(vector.VectorExportError, match="no camera"):
        vector.build_page(scene)


def test_polyhedra_become_polygons() -> None:
    scene = _scene(style=Style(mode="polyhedral"))
    page = vector.build_page(scene, size=(600, 450))
    triangles = [p for p in page.polygons if len(p[0]) == 3]
    assert triangles, "the polyhedra faces should be triangles"


def test_too_many_triangles_are_left_out_with_a_warning() -> None:
    scene = _scene(style=Style(mode="polyhedral"))
    page = vector.build_page(scene, size=(400, 300), max_triangles=1)
    assert page.warnings and "vector file" in page.warnings[0]
    assert not [p for p in page.polygons if len(p[0]) == 3]


# --------------------------------------------------------------------- the files
def test_the_svg_is_made_of_shapes_not_a_raster(tmp_path) -> None:
    out, warnings = vector.write(_scene(), tmp_path / "view.svg", size=(500, 400))
    text = out.read_text()
    assert not warnings
    assert "<circle" in text and "<polygon" in text and "<polyline" in text
    assert "image" not in text, "a vector file must not embed a bitmap"
    assert 'width="500"' in text and 'height="400"' in text


def test_the_svg_is_well_formed_and_in_the_right_order(tmp_path) -> None:
    out, _ = vector.write(_scene(), tmp_path / "view.svg", size=(400, 300))
    text = out.read_text()
    root = ET.fromstring(text)  # raises if it is not well formed
    assert root.tag.endswith("svg")
    # the description comes first, then the gradient definitions, then the drawing
    assert text.index("<desc>") < text.index("<defs>") < text.index("<circle")
    # one gradient per distinct colour, not per atom
    assert 0 < text.count("radialGradient") < text.count("<circle")


def test_a_transparent_svg_has_no_background_rectangle(tmp_path) -> None:
    opaque, _ = vector.write(_scene(), tmp_path / "a.svg", size=(300, 200))
    clear, _ = vector.write(_scene(), tmp_path / "b.svg", size=(300, 200), transparent=True)
    assert "<rect" in opaque.read_text()
    assert "<rect" not in clear.read_text()


@pytest.mark.parametrize("suffix", [".pdf", ".eps"])
def test_matplotlib_writes_the_other_formats(tmp_path, suffix) -> None:
    out, _ = vector.write(_scene(), tmp_path / f"view{suffix}", size=(400, 300))
    assert out.is_file() and out.stat().st_size > 2000
    head = out.read_bytes()[:40]
    assert head.startswith(b"%PDF" if suffix == ".pdf" else b"%!PS")


def test_a_raster_suffix_is_refused(tmp_path) -> None:
    with pytest.raises(vector.VectorExportError, match="not a vector format"):
        vector.write(_scene(), tmp_path / "view.png")


def test_every_style_can_be_exported(tmp_path) -> None:
    from lumacryst.visual.build import STYLES

    for mode in STYLES:
        out, _ = vector.write(
            _scene(style=Style(mode=mode)), tmp_path / f"{mode}.svg", size=(320, 240)
        )
        assert out.stat().st_size > 500, mode


def test_a_molecule_without_a_cell_exports(tmp_path) -> None:
    out, _ = vector.write(_scene(molecule("CH4")), tmp_path / "ch4.svg", size=(300, 300))
    text = out.read_text()
    assert text.count("<circle") == 5
    assert "<polyline" not in text, "no cell means no cell edges"


def test_the_light_matches_the_viewport() -> None:
    """A vector figure lit from somewhere else than the window would look wrong."""
    from lumacryst.render.realtime import shadows

    assert vector.KEY_LIGHT == shadows.KEY_LIGHT


# --------------------------------------------------------------------- the window
def test_the_window_saves_vector_art(tmp_path) -> None:
    pytest.importorskip("PySide6")
    from ase.io import write

    from lumacryst.gui.app import create_window

    app, window = create_window()
    window.confirm_discard = False
    try:
        path = tmp_path / "nacl.cif"
        write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
        window.open_file(path)
        out = window.export_image(tmp_path / "view.svg")
        assert out.read_text().count("<circle") > 0
        assert "vector art" in window.statusBar().currentMessage()
        # and a PNG still goes the raster route
        png = window.export_image(tmp_path / "view.png")
        assert png.read_bytes()[:4] == b"\x89PNG"
    finally:
        window.close()
        app.processEvents()


def test_the_export_uses_the_camera_the_user_is_looking_through(tmp_path) -> None:
    """build_scene frames the structure; the window's camera is where the user is."""
    pytest.importorskip("PySide6")
    from ase.io import write

    from lumacryst.gui.app import create_window

    app, window = create_window()
    window.confirm_discard = False
    try:
        path = tmp_path / "cu.cif"
        write(path, bulk("Cu", "fcc", a=3.6, cubic=True))
        window.open_file(path)
        scene = build_scene(window.data, window.style_)
        spec = window._camera_spec(scene)
        assert spec is not None
        assert abs(np.linalg.norm(spec.view_dir) - 1.0) < 1e-6
    finally:
        window.close()
        app.processEvents()


def test_saving_pictures_by_format(tmp_path):
    """The file dialog's filter decides the suffix, and formats without
    transparency get the picture over white instead of an error."""
    from PIL import Image

    from lumacryst.io.images import ImageError, flatten, save_picture, suffix_for_filter

    assert suffix_for_filter("a/structure.png", "PDF, the same picture (*.pdf)").name == (
        "structure.pdf"
    )
    assert suffix_for_filter("fig.PNG", "PNG image (*.png)").name == "fig.PNG"
    assert suffix_for_filter("fig", "TIFF image (*.tif)").name == "fig.tif"
    assert suffix_for_filter("fig.jpeg", "JPEG image (*.jpg *.jpeg)").name == "fig.jpeg"
    assert suffix_for_filter("fig.png", "All files").name == "fig.png"
    rgba = np.zeros((6, 8, 4), np.uint8)
    rgba[:3] = (200, 30, 30, 255)  # top half opaque red, bottom half clear
    flat = flatten(rgba)
    assert flat.shape == (6, 8, 3)
    assert tuple(flat[0, 0]) == (200, 30, 30) and tuple(flat[5, 0]) == (255, 255, 255)
    for name in ("p.png", "p.tif", "p.jpg", "p.pdf"):
        out = save_picture(rgba, tmp_path / name, dpi=300)
        assert out.exists() and out.stat().st_size > 0
    assert (tmp_path / "p.pdf").read_bytes().startswith(b"%PDF")
    assert Image.open(tmp_path / "p.png").mode == "RGBA"  # transparency kept where it can be
    with pytest.raises(ImageError):
        save_picture(rgba, tmp_path / "p.xyz")


def test_export_image_white_background_and_pdf_picture(tmp_path):
    pytest.importorskip("PySide6")
    from PIL import Image

    from lumacryst.gui.app import create_window

    _app, window = create_window()
    window.confirm_discard = False
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.61)
    window.set_dark_canvas(True)
    try:
        assert window._dark_canvas()
        dark = np.asarray(Image.open(window.export_image(tmp_path / "dark.png", scale=1)))
        saved = window.export_image(tmp_path / "white.png", scale=1, white_background=True)
        white = np.asarray(Image.open(saved))
        assert dark[2, 2, :3].mean() < 80 and tuple(white[2, 2, :3]) == (255, 255, 255)
        assert window._dark_canvas(), "saving on white must not change the view"
        # A PDF of the same picture, not the vector drawing.
        picture = window.export_image(tmp_path / "same.pdf", scale=1, vector=False,
                                      white_background=True)  # fmt: skip
        drawing = window.export_image(tmp_path / "drawn.pdf", scale=1)
        assert picture.read_bytes().startswith(b"%PDF") and b"/Image" in picture.read_bytes()
        assert drawing.read_bytes().startswith(b"%PDF") and drawing.stat().st_size > 0
        # A drawing asked for under a picture's name is saved as the picture.
        assert window.export_image(tmp_path / "x.png", scale=1, vector=True).exists()
    finally:
        window.set_dark_canvas(False)
        window.close()
