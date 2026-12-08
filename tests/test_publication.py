"""Volume rendering (F07), cover art (G06), live path tracing (G11) and environment
lighting (G12)."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, molecule

from lumacryst.core.data import DataCollection, Structure, VolumetricGrid
from lumacryst.render.pathtrace import mitsuba_backend as mb
from lumacryst.visual import environments, volume_cloud
from lumacryst.visual.build import (
    Style,
    build_scene,
    style_for_new_structure,
    style_from_dict,
    style_to_dict,
)
from lumacryst.visual.scene import RenderScene, SphereBatch, ViewCamera

ROOT = Path(__file__).resolve().parents[1]


def _grid(signed=False, n=16):
    x = np.arange(n) / n
    field = np.sin(2 * np.pi * x)[:, None, None] * np.ones((n, n, n))
    if not signed:
        field = field**2 + 0.1 * np.cos(2 * np.pi * x)[None, :, None] ** 2
    return VolumetricGrid({"rho": field, "other": field + 1.0}, np.eye(3) * 4.0)


# ------------------------------------------------------------------ the cloud, headless
def test_cloud_defaults_follow_the_data():
    channel, low, high, signed, colormap = volume_cloud.resolve(
        _grid(), volume_cloud.CloudSettings()
    )
    assert (channel, signed, colormap) == ("rho", False, "inferno") and high > low >= 0
    channel, low, high, signed, colormap = volume_cloud.resolve(
        _grid(True), volume_cloud.CloudSettings(channel="nonsense", colormap="inferno")
    )
    assert signed and low == -high and colormap == "RdBu_r"  # a one-signed map does not fit
    chosen = volume_cloud.resolve(_grid(), volume_cloud.CloudSettings(channel="other", high=1.5))
    assert chosen[0] == "other" and chosen[2] == 1.5
    flat = VolumetricGrid({"rho": np.ones((4, 4, 4))}, np.eye(3))
    with pytest.raises(volume_cloud.CloudError, match="same value everywhere"):
        volume_cloud.cloud_of(flat)
    with pytest.raises(volume_cloud.CloudError):
        volume_cloud.transfer_table("inferno", False, -1.0, 1.0, 0.1, 4.0)
    assert "transparent" in volume_cloud.describe(_grid(True), volume_cloud.CloudSettings())


def test_cloud_sampling_repeats_and_the_scene():
    grid = _grid(n=40)
    cloud = volume_cloud.cloud_of(grid, volume_cloud.CloudSettings(max_points=5000), (2, 1, 3))
    assert cloud.values.size <= 9000 and cloud.values.min() >= 0 and cloud.values.max() <= 1
    assert len(cloud.shifts) == 6 and np.allclose(cloud.shifts[-1], [4.0, 0, 8.0])
    assert cloud.table.shape == (256, 4) and cloud.table[0, 3] == 0
    data = DataCollection(structure=Structure.from_ase(bulk("Cu", cubic=True)), volumetric=grid)
    assert not build_scene(data, Style()).volumes
    scene = build_scene(data, Style(show_cloud=True, cloud_density=2.0, cloud_map="viridis"))
    assert len(scene.volumes) == 1
    flat = replace(data, volumetric=VolumetricGrid({"rho": np.ones((4, 4, 4))}, np.eye(3) * 3.61))
    told = build_scene(flat, Style(show_cloud=True, show_iso=False))
    assert not told.volumes and any("same value" in w for w in told.warnings)


def test_cloud_settings_are_saved_and_reset_with_the_structure():
    style = Style(show_cloud=True, cloud_map="magma", cloud_density=7.5, cloud_gamma=2.0)
    back = style_from_dict(style_to_dict(style))
    assert (back.show_cloud, back.cloud_map, back.cloud_density, back.cloud_gamma) == (
        True, "magma", 7.5, 2.0)  # fmt: skip
    fresh = style_for_new_structure(style)
    assert not fresh.show_cloud and fresh.cloud_map == "magma"  # the look carries over


# ------------------------------------------------------------------ environments
def test_environments_and_their_refusals(tmp_path):
    for name in environments.ENVIRONMENTS:
        image = environments.environment(name, 32)
        assert image.shape == (32, 64, 3) and image.min() >= 0
        assert environments.mean_radiance(image) == pytest.approx(1.0, abs=1e-4)
        assert name in environments.LABELS and environments.is_builtin(name)
    with pytest.raises(environments.EnvironmentError_):
        environments.environment("disco")
    with pytest.raises(environments.EnvironmentError_):
        environments.environment("sky", 4)
    with pytest.raises(environments.EnvironmentError_):
        environments.normalised(np.zeros((8, 16, 3)))
    assert environments.mean_radiance(np.full((10, 30, 3), 2.0)) == pytest.approx(2.0)
    assert mb.load_environment("overcast", 16).shape == (16, 32, 3)
    with pytest.raises(ValueError, match="no such file"):
        mb.load_environment(str(tmp_path / "missing.hdr"))


# ------------------------------------------------------------------ the floor, headless
def _two_spheres():
    scene = RenderScene()
    scene.spheres.append(SphereBatch(np.array([[0.0, 0, 0], [0, 0, 3.0]]), np.array([1.0, 0.5]),
                                     np.ones((2, 4)), np.arange(2)))  # fmt: skip
    return scene


def test_the_floor_lies_along_the_crystal_and_says_when_it_cannot_be_seen():
    scene = _two_spheres()
    tilted = ViewCamera((0, -16, 12), (0, 0.8, -0.6), (0, 0.6, 0.8), ortho_height=8.0)
    assert np.allclose(mb.ground_normal(tilted.forward, tilted.up), [0, 0, 1])
    assert mb.ground_height(scene, np.array([0, 0, 1.0])) == pytest.approx(-1.0)
    assert mb.ground_height(scene, np.array([0, 0, -1.0])) == pytest.approx(-3.5)
    floor = mb.PathTraceSettings(ground="shadow")
    assert mb.ground_notes(tilted, mb.PathTraceSettings()) == []
    assert len(mb.ground_notes(tilted, floor)) == 1
    level = ViewCamera((0, -20, 0), (0, 1, 0), (0, 0, 1), ortho_height=8.0)
    assert any("edge-on" in n for n in mb.ground_notes(level, floor))
    from_below = ViewCamera((0, 0, -20), (0, 0.1, 0.995), (0, 0.995, -0.1), ortho_height=8.0)
    assert np.allclose(mb.ground_normal(from_below.forward, from_below.up), [0, 1, 0])


def test_shadow_compositing_on_colours_gradients_and_transparency():
    h, w = 4, 6
    linear = np.zeros((h, w, 4), np.float32)
    linear[..., 3] = 1.0  # the floor covers everything
    linear[..., :3] = 0.5  # the bare floor's radiance …
    linear[0, 0, :3] = 0.25  # … half of it in one pixel: a shadow
    linear[1, 1, :3] = (0.9, 0.1, 0.1)  # a red atom
    coverage = np.zeros((h, w), np.float32)
    coverage[1, 1] = 1.0
    floor = np.full((h, w, 4), 0.5, np.float32)
    packed = mb._catch_shadow(linear, floor, coverage, False)
    blue = (0.2, 0.4, 1.0, 1.0)
    image = mb._to_srgba(packed, blue, catcher=True)
    assert tuple(image[3, 5]) == (51, 102, 255, 255)  # untouched background
    assert tuple(image[1, 1, :3]) == tuple(np.round(mb._linear_to_srgb(
        np.array([0.9, 0.1, 0.1])) * 255).astype(int))  # fmt: skip
    shadowed = mb._srgb_to_linear(image[0, 0, :3] / 255.0)
    assert np.allclose(shadowed, 0.5 * mb._srgb_to_linear(np.array(blue[:3])), atol=0.01)
    clear = mb._to_srgba(mb._catch_shadow(linear, floor, coverage, True), None, catcher=True)
    assert clear[3, 5, 3] == 0 and clear[1, 1, 3] == 255
    assert clear[0, 0, 3] == pytest.approx(128, abs=2) and tuple(clear[0, 0, :3]) == (0, 0, 0)
    graded = mb._to_srgba(np.zeros((5, 2, 4), np.float32), (1, 1, 1, 1), (0, 0, 0, 1))
    assert graded[0, 0, 0] == 0 and graded[-1, 0, 0] == 255 and graded[2, 0, 0] == 128


# ------------------------------------------------------------------ the path tracer
def _traceable() -> bool:
    if not mb.available():
        return False
    try:
        import wgpu

        return wgpu.gpu.request_adapter_sync() is not None
    except Exception:
        return False


needs_tracer = pytest.mark.skipif(not _traceable(), reason="Mitsuba or a GPU adapter missing")


def _view(atoms, size=(64, 48), **style):
    from lumacryst.render.realtime.view import camera_for, view_camera

    scene = build_scene(DataCollection(structure=Structure.from_ase(atoms)),
                        Style(show_cell=False, **style))  # fmt: skip
    return scene, view_camera(camera_for(scene, size), size)


@needs_tracer
def test_cover_art_renders_in_the_child_process_with_previews():
    from lumacryst.render.pathtrace.process import RenderProcessError, render_in_process

    scene, cam = _view(molecule("H2O"))
    base = mb.PathTraceSettings(size=(64, 48), spp=12, denoise=False)
    plain = render_in_process(scene, cam, base)
    seen = []
    live = render_in_process(scene, cam, base, pass_spp=4,
                             preview=lambda image, f: seen.append((image.shape, f)))  # fmt: skip
    assert [f for _s, f in seen] == pytest.approx([1 / 3, 2 / 3]) and seen[0][0] == (48, 64, 4)
    assert np.abs(live.astype(int) - plain).mean() < 12  # the same picture, other samples
    cover = render_in_process(scene, cam, replace(base, environment="softbox", ground="shadow",
                                                  aperture=0.1, background=(1, 1, 1, 1),
                                                  background_top=(0.2, 0.3, 0.6, 1)))  # fmt: skip
    assert cover.shape == (48, 64, 4) and cover[..., 3].min() == 255
    assert tuple(cover[0, 0, :3]) != tuple(cover[-1, 0, :3])  # the gradient
    backdrop = render_in_process(scene, cam, replace(base, environment="sky",
                                                     show_environment=True))  # fmt: skip
    assert backdrop[0, 0, 2] > backdrop[0, 0, 0]  # blue sky behind the molecule
    cut_out = render_in_process(scene, cam, replace(base, ground="glossy", background=None))
    assert cut_out[..., 3].min() < 255 < 256 and cut_out[..., 3].max() == 255
    for bad in ({"ground": "lava"}, {"environment": "disco"}):
        with pytest.raises(RenderProcessError):
            render_in_process(scene, cam, replace(base, **bad))


@needs_tracer
def test_renderer_validation_passes():
    """The checks that need the path tracer run in their own process, as renders do."""
    out = subprocess.run([sys.executable, str(ROOT / "validation" / "publication.py")],
                         capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=1500)  # fmt: skip
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-2000:]
    assert "skipped: the path tracer" not in out.stdout


# ------------------------------------------------------------------ the windows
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
    win.resize(900, 650)
    win.show()
    app.processEvents()
    yield win
    win.close()


def _density_file(tmp_path):
    from ase.io.cube import write_cube

    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    n = 24
    f = np.stack(np.meshgrid(*[np.arange(n) / n] * 3, indexing="ij"), -1)
    rho = np.zeros((n, n, n))
    for p in atoms.get_scaled_positions():
        d = f - p
        d -= np.round(d)
        rho += np.exp(-(((d @ atoms.cell.array) ** 2).sum(-1)) / 0.5)
    path = tmp_path / "si.cube"
    with open(path, "w") as handle:
        write_cube(handle, atoms, rho)
    return path


def test_the_cloud_is_drawn_from_the_panel(window, tmp_path):
    from PySide6.QtWidgets import QApplication

    from lumacryst.render.realtime.view import render_image

    window.open_file(_density_file(tmp_path))
    QApplication.processEvents()
    panel = window.iso_panel
    panel.show_box.setChecked(False)
    panel.flush()
    without = render_image(build_scene(window.data, window.style_), (200, 160),
                           style=window.style_)  # fmt: skip
    panel.cloud_box.setChecked(True)
    panel.cloud_density.setValue(80)
    panel.flush()
    assert window.style_.show_cloud and window.style_.cloud_density == 8.0
    assert "Cloud of" in panel.cloud_info.text() and panel.cloud_map.count() >= 5
    scene = build_scene(window.data, window.style_)
    assert len(scene.volumes) == 1 and len(window.graph.render_scene.volumes) == 1
    drawn = render_image(scene, (200, 160), style=window.style_)
    assert np.abs(drawn.astype(int) - without).mean() > 1.0  # the cloud is in the picture
    panel.cloud_map.setCurrentIndex(panel.cloud_map.findData("viridis"))
    panel.flush()
    assert window.style_.cloud_map == "viridis"
    panel.cloud_box.setChecked(False)
    panel.flush()
    assert not window.graph.render_scene.volumes


def test_cover_art_controls_of_the_path_trace_dialog(window, tmp_path):
    if not mb.available():
        pytest.skip("the path tracer is not installed")
    window.open_file(_density_file(tmp_path))
    assert not window.actions["render.dof"].toolTip().count("future version")
    dialog = window.pathtrace_dialog("blur")
    plain = dialog.settings()
    assert (plain.environment, plain.ground, plain.aperture, plain.focus) == ("", "none", 0.0, None)
    dialog.cover_art()
    s = dialog.settings()
    assert (s.environment, s.ground, s.aperture, s.spp) == ("softbox", "shadow", 0.12, 256)
    assert s.background == tuple(window.graph.render_scene.background)
    assert "floor" in dialog.notes.text()
    dialog.focus.setCurrentIndex(dialog.focus.findData("selection"))
    assert dialog.settings().focus is None and "No atoms are selected" in dialog.notes.text()
    window.selection = {0, 1}
    assert dialog.settings().focus > 0
    window.selection = set()
    picture = tmp_path / "studio.hdr"
    picture.write_bytes(b"")
    dialog.set_environment(str(picture))
    assert dialog.settings().environment == str(picture)
    assert "studio.hdr" in dialog.environment.currentText()
    dialog.set_environment("")
    dialog.rotation.setValue(90)
    dialog.strength.setValue(2.0)
    dialog.show_environment.setChecked(True)
    s = dialog.settings()
    assert (s.environment, s.environment_rotation, s.environment_strength) == ("", 90.0, 2.0)
    assert s.show_environment
    dialog.close()


def test_live_path_tracing_follows_the_view(window, tmp_path, monkeypatch):
    if not mb.available():
        pytest.skip("the path tracer is not installed")
    import time

    from PySide6.QtWidgets import QApplication

    from lumacryst.gui import live_render

    monkeypatch.setattr(live_render, "SAMPLES", 8)
    monkeypatch.setattr(live_render, "MAX_SIDE", 160)
    window.open_file(_density_file(tmp_path))
    QApplication.processEvents()
    assert window.set_live_render(True) and window.actions["render.live"].isChecked()
    live = window._live_render
    assert max(live.settings().size) <= 160 and live.settings().spp == 8
    deadline = time.monotonic() + 240
    while live.fraction < 1.0 and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.05)
    assert live.fraction == 1.0 and live.overlay.isVisible()
    assert live.overlay.pixmap().width() == live.settings().size[0]
    # moving the view takes the picture away and starts another
    before = live.renders
    window.camera.local.position = tuple(np.array(window.camera.local.position) * 1.2)
    live._check()
    assert not live.overlay.isVisible() and live._settle.isActive()
    deadline = time.monotonic() + 20
    while live.renders == before and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.05)
    assert live.renders == before + 1
    assert not window.set_live_render(False) and not live.overlay.isVisible()
    assert not window.actions["render.live"].isChecked() and live.worker is None


# ------------------------------------------------------------------ the cloud, path traced
def _uniform_cloud(alpha=0.05, colour=(0.0, 0.0, 0.0), n=12, cell=None):
    from lumacryst.visual.scene import VolumeCloud

    table = np.zeros((256, 4), np.float32)
    table[:, :3] = colour
    table[:, 3] = alpha
    cell = np.eye(3) * 6.0 if cell is None else cell
    return VolumeCloud(np.full((n, n, n), 0.5), cell, np.zeros(3), table)


def test_cloud_as_a_medium():
    from lumacryst.render.pathtrace.mitsuba_backend import cloud_medium

    cell = np.array([[6.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.0, 0.0, 8.0]])
    cloud = _uniform_cloud(0.05, (1.0, 0.5, 0.0), n=11, cell=cell)
    sigma, albedo, box = cloud_medium(cloud)
    voxel = np.mean(np.linalg.norm(cell, axis=1) / 10)
    assert sigma.shape == (11, 11, 11) and sigma == pytest.approx(-np.log(0.95) / voxel)
    assert albedo.shape == (11, 11, 11, 3)
    assert albedo[0, 0, 0] == pytest.approx([0.98, 0.2140, 0.0], abs=1e-3)  # linear, capped
    # the unit cube goes to the cell grown by half a voxel on every side, sheared with it
    corner = box @ np.array([0.0, 0.0, 0.0, 1.0])
    far = box @ np.array([1.0, 1.0, 1.0, 1.0])
    assert corner[:3] == pytest.approx(-0.05 * cell.sum(axis=0))
    assert far[:3] == pytest.approx(1.05 * cell.sum(axis=0))
    clear = _uniform_cloud(0.0)
    assert float(cloud_medium(clear)[0].max()) == 0.0


def test_scene_bounds_take_in_a_cloud():
    from lumacryst.visual.scene import RenderScene

    scene = RenderScene()
    assert scene.bounds() is None
    cloud = _uniform_cloud()
    cloud.shifts = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    scene.volumes.append(cloud)
    lo, hi = scene.bounds()
    assert lo == pytest.approx([0, 0, 0]) and hi == pytest.approx([12, 6, 6])


def test_a_cloud_is_path_traced(tmp_path):
    # looked for, never imported: Dr.Jit in this process crashes Python on exit on
    # Windows, so only the render child may load it
    import importlib.util

    if importlib.util.find_spec("mitsuba") is None:
        pytest.skip("Mitsuba is not installed")
    from PIL import Image

    from lumacryst.render.pathtrace.mitsuba_backend import PathTraceSettings
    from lumacryst.render.pathtrace.process import render_in_process
    from lumacryst.visual.scene import RenderScene, ViewCamera

    Image.new("RGB", (32, 16), (200, 200, 200)).save(tmp_path / "even.png")
    settings = PathTraceSettings(size=(48, 48), spp=16, denoise=False, show_environment=True,
                                 environment=str(tmp_path / "even.png"))  # fmt: skip
    cam = ViewCamera((3.0, 3.0, 23.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), ortho_height=12.0)
    scene = RenderScene()
    scene.volumes.append(_uniform_cloud(0.2))  # black: it only absorbs
    image = np.asarray(render_in_process(scene, cam, settings))
    assert image.shape == (48, 48, 4)
    assert image[24, 24, :3].mean() < 0.5 * image[2, 2, :3].mean()  # dark where the cloud is
    assert image[2, 2, :3].min() > 240  # and nothing outside it
