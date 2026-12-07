"""Box and lasso selection, and crops (headless parts, then the window)."""

import os

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.visual import region
from lumacryst.visual.scene import RenderScene, SphereBatch, ViewCamera


def _scene(points, ids=None, radius=0.5):
    points = np.asarray(points, float)
    ids = np.arange(len(points)) if ids is None else np.asarray(ids)
    batch = SphereBatch(points, np.full(len(points), radius), np.ones((len(points), 4)), ids)
    return RenderScene(spheres=[batch])


ORTHO = ViewCamera((0.0, 0.0, 10.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), ortho_height=10.0)
PERSP = ViewCamera((0.0, 0.0, 10.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), fov_y=45.0)


def test_projection_matches_pygfx():
    gfx = pytest.importorskip("pygfx")
    from lumacryst.render.realtime.view import view_camera

    rng = np.random.default_rng(3)
    for cam in (gfx.PerspectiveCamera(35), gfx.OrthographicCamera(12, 12)):
        cam.local.position = (3, 4, 20)
        cam.look_at((1, 0.5, -1))
        size = (800, 500)
        cam.set_view_size(*size)
        pts = rng.normal(size=(20, 3)) * 3
        screen, _ = region.project(pts, view_camera(cam, size), size)
        h = np.c_[pts, np.ones(len(pts))] @ np.asarray(cam.camera_matrix).T
        ndc = h[:, :2] / h[:, 3:]
        ref = np.c_[(ndc[:, 0] + 1) / 2 * size[0], (1 - ndc[:, 1]) / 2 * size[1]]
        assert np.allclose(screen, ref, atol=1e-6)


def test_centre_of_view_and_orientation():
    screen, depth = region.project([[0, 0, 0], [1, 0, 0], [0, 1, 0]], ORTHO, (200, 100))
    assert np.allclose(screen[0], (100, 50))
    assert screen[1, 0] > 100  # +x is to the right
    assert screen[2, 1] < 50  # +y is up, screen y runs down
    assert np.allclose(depth, 10.0)


def test_point_in_polygon_even_odd():
    square = region.box_polygon((0, 0), (10, 10))
    pts = np.array([[5, 5], [11, 5], [-1, -1], [9.9, 0.1]])
    assert region.inside(square, pts).tolist() == [True, False, False, True]
    # a box dragged from bottom-right to top-left is the same box
    assert region.inside(region.box_polygon((10, 10), (0, 0)), pts).tolist() == [
        True, False, False, True,
    ]  # fmt: skip
    # an L-shaped lasso: the notch is outside
    ell = np.array([[0, 0], [10, 0], [10, 4], [4, 4], [4, 10], [0, 10]])
    assert region.inside(ell, np.array([[2, 8], [8, 2], [8, 8]])).tolist() == [True, True, False]
    assert region.polygon_area(ell) == pytest.approx(64.0)


def test_atoms_in_region_selects_images_and_ignores_depth():
    # atom 0 at the centre, atom 1 far behind it, atom 2 off to the right; a
    # periodic image of atom 2 (id 2) sits at the centre too
    scene = _scene([[0, 0, 0], [0, 0, -50], [4, 0, 0], [0.2, 0.1, 0]], ids=[0, 1, 2, 2])
    size = (200, 200)
    small = region.box_polygon((90, 90), (110, 110))
    assert region.atoms_in_region(scene, ORTHO, size, small) == [0, 1, 2]
    right = region.box_polygon((170, 90), (199, 110))
    assert region.atoms_in_region(scene, ORTHO, size, right) == [2]
    # sites (adsorption markers) are never selected as atoms
    scene.spheres.append(SphereBatch([[0, 0, 0]], [0.3], [[1, 0, 0, 1]], [7], role="site"))
    assert 7 not in region.atoms_in_region(scene, ORTHO, size, small)
    # behind the camera: never
    behind = _scene([[0, 0, 20]])
    assert region.atoms_in_region(behind, PERSP, size, region.box_polygon((0, 0), size)) == []


def test_whole_sphere_mode():
    scene = _scene([[0, 0, 0]], radius=1.0)  # 20 px radius at 20 px/Å
    size = (200, 200)
    tight = region.box_polygon((95, 95), (105, 105))
    assert region.atoms_in_region(scene, ORTHO, size, tight) == [0]
    assert region.atoms_in_region(scene, ORTHO, size, tight, whole_sphere=True) == []
    roomy = region.box_polygon((70, 70), (130, 130))
    assert region.atoms_in_region(scene, ORTHO, size, roomy, whole_sphere=True) == [0]


def test_simplify_lasso():
    path = [(x * 0.1, 0.0) for x in range(1000)] + [(100, 50), (0, 50)]
    kept = region.simplify(path, spacing=3.0)
    assert len(kept) < 60
    assert tuple(kept[0]) == (0.0, 0.0)


def test_crops():
    assert region.normalise_crop(None) == region.FULL
    assert region.normalise_crop((0.8, 0.9, 0.2, 0.1)) == (0.2, 0.1, 0.8, 0.9)
    assert region.normalise_crop((0.5, 0.5, 0.505, 0.9)) == region.FULL  # a stray click
    assert region.normalise_crop((-1, -1, 2, 0.5)) == (0.0, 0.0, 1.0, 0.5)
    img = np.zeros((100, 200, 4), np.uint8)
    img[30:50, 120:160] = 255
    assert region.crop_image(img, (0.5, 0.25, 1.0, 0.75)).shape == (50, 100, 4)
    assert region.crop_pixels((0.0, 0.0, 1.0, 1.0), 200, 100) == (0, 0, 200, 100)
    # content_box finds the drawn block on a black canvas
    box = region.content_box(img[..., :3], background=(0, 0, 0), margin=0.0)
    assert box == pytest.approx((0.6, 0.3, 0.8, 0.5))
    # ... and on a transparent picture, by alpha
    clear = np.zeros((100, 200, 4), np.uint8)
    clear[10:20, 10:20] = (200, 0, 0, 255)
    assert region.content_box(clear, margin=0.0) == pytest.approx((0.05, 0.1, 0.1, 0.2))
    assert region.content_box(np.zeros((50, 50, 3), np.uint8)) == region.FULL


def test_vector_crop(tmp_path):
    from lumacryst.render.export import vector
    from lumacryst.visual.scene import CameraSpec

    scene = _scene([[0, 0, 0], [3, 0, 0]])
    scene.camera = CameraSpec(center=(0, 0, 0), radius=5.0, view_dir=(0, 0, -1), up=(0, 1, 0),
                              projection="orthographic")  # fmt: skip
    page = vector.build_page(scene, size=(400, 400))
    half = vector.crop_page(page, (0.5, 0.0, 1.0, 0.5))
    assert (half.width, half.height) == (200, 200)
    assert half.circles[0][0] == pytest.approx(page.circles[0][0] - 200)
    assert vector.crop_page(page, None) is page
    path, _ = vector.write(scene, tmp_path / "half.svg", size=(400, 400), crop=(0.5, 0, 1, 0.5))
    assert 'width="200"' in path.read_text()


# --------------------------------------------------------------------- the window
gui = pytest.mark.skipif(
    os.environ.get("LUMACRYST_SKIP_GUI") == "1", reason="GUI tests switched off"
)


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


@gui
def test_box_and_lasso_in_window(window, tmp_path):
    from ase.io import write

    path = tmp_path / "cu.cif"
    write(path, bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2)))
    window.open_file(path)
    window.set_region_mode("box")
    assert window.actions["select.box"].isChecked()
    assert not window.controller.enabled
    w, h = window.canvas.get_logical_size()
    # the whole view: every atom
    found = window.select_in_region(region.box_polygon((0, 0), (w, h)))
    assert sorted(window.selection) == list(range(len(window.data.structure))) == found
    # the left half removed with Ctrl leaves only atoms whose centres lie right of it
    window.select_in_region(region.box_polygon((0, 0), (w / 2, h)), ("Control",))
    assert 0 < len(window.selection) < len(window.data.structure)
    # a drag through the pointer handlers: begin, move, end
    window.set_region_mode("lasso")
    assert window.actions["select.lasso"].isChecked()
    assert not window.actions["select.box"].isChecked()
    window.begin_region(1, 1)
    for x, y in ((w - 1, 1), (w - 1, h - 1), (1, h - 1)):
        window.extend_region(x, y)
    assert window.graph.region_points is not None
    found = window.end_region()
    assert window.graph.region_points is None
    assert len(found) == len(window.data.structure)
    # a click (no area) changes nothing
    assert window.select_in_region(region.box_polygon((5, 5), (6, 6))) == []
    window.set_region_mode(None)
    assert window.controller.enabled
    assert not window.actions["select.lasso"].isChecked()


@gui
def test_export_crop(window, tmp_path):
    from ase.io import write
    from PIL import Image

    path = tmp_path / "si.cif"
    write(path, bulk("Si", "diamond", a=5.43, cubic=True))
    window.open_file(path)
    out = window.export_image(tmp_path / "half.png", scale=1, crop=(0.0, 0.0, 0.5, 0.5))
    w, h = window.canvas.get_logical_size()
    with Image.open(out) as im:
        x0, y0, x1, y1 = region.crop_pixels((0, 0, 0.5, 0.5), max(16, int(w)), max(16, int(h)))
        assert im.size == (x1 - x0, y1 - y0)
        assert abs(im.size[0] - w / 2) <= 1 and abs(im.size[1] - h / 2) <= 1
    dlg = window.export_image_dialog()
    assert dlg.preview.crop == region.FULL
    dlg.preview.set_crop((0.25, 0.25, 0.75, 0.75))
    assert "×" in dlg.scale.currentText()
    dlg.deleteLater()
