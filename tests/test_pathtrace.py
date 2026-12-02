"""Path tracer tests (G03). Skipped when Mitsuba or a GPU adapter for the viewport
camera is not available. Images are tiny with few samples to keep CI fast."""

import numpy as np
import pytest

pytest.importorskip("mitsuba")
pytest.importorskip("pygfx")
wgpu = pytest.importorskip("wgpu")

from ase.build import bulk, molecule  # noqa: E402

from lumacryst.analysis.bonding import detect_bonds  # noqa: E402
from lumacryst.core.data import DataCollection, Structure  # noqa: E402
from lumacryst.render.pathtrace import mitsuba_backend as mb  # noqa: E402
from lumacryst.visual.build import Style, build_scene  # noqa: E402


def _ready() -> bool:
    try:
        mb.select_variant()
        return wgpu.gpu.request_adapter_sync() is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ready(), reason="no Mitsuba variant or GPU adapter")
SIZE = (160, 120)


def _scene(atoms, **style):
    s = Structure.from_ase(atoms)
    d = DataCollection(structure=s, bonds=detect_bonds(s))
    return s, build_scene(d, Style(**style))


def _camera(rs, size=SIZE):
    from lumacryst.render.realtime.view import camera_for, view_camera

    cam = camera_for(rs, size)
    return cam, view_camera(cam, size)


def _iou(a, b):
    a, b = a > 128, b > 128
    return (a & b).sum() / max((a | b).sum(), 1)


@pytest.mark.parametrize("projection", ["perspective", "orthographic"])
@pytest.mark.parametrize("size", [(160, 120), (120, 160)])
def test_framing_matches_the_viewport(projection, size):
    """The path-traced silhouette must coincide with the real-time one."""
    from lumacryst.render.realtime.view import render_image

    _s, rs = _scene(bulk("NaCl", "rocksalt", a=5.64, cubic=True), projection=projection,
                    show_cell=False)  # fmt: skip
    cam, vc = _camera(rs, size)
    rt = render_image(rs, size=size, camera_state=cam.get_state(), transparent=True)
    pt = mb.render(rs, vc, mb.PathTraceSettings(size=size, spp=4, background=None, denoise=False))
    assert pt.shape == (size[1], size[0], 4)
    assert _iou(rt[..., 3], pt[..., 3]) > 0.9


def test_backgrounds():
    _s, rs = _scene(molecule("CH4"), show_cell=False)
    _cam, vc = _camera(rs)
    clear = mb.render(rs, vc, mb.PathTraceSettings(size=SIZE, spp=4, background=None))
    assert clear[0, 0, 3] == 0 and clear[60, 80, 3] == 255
    white = mb.render(rs, vc, mb.PathTraceSettings(size=SIZE, spp=4))
    assert tuple(white[0, 0]) == (255, 255, 255, 255)
    black = mb.render(rs, vc, mb.PathTraceSettings(size=SIZE, spp=4, background=(0, 0, 0, 1)))
    assert tuple(black[0, 0, :3]) == (0, 0, 0)


def test_colours_are_faithful_under_soft_light():
    """Oxygen must stay red and carbon grey (an earlier calibration washed both out)."""
    _s, rs = _scene(molecule("CO"), show_cell=False, mode="space-filling")
    _cam, vc = _camera(rs)
    img = mb.render(rs, vc, mb.PathTraceSettings(size=SIZE, spp=16, lighting="soft"))
    rgb = img[..., :3].astype(int)
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 110) & (rgb[..., 2] < 110)
    grey = (rgb.sum(-1) > 200) & (rgb.sum(-1) < 560) & (np.ptp(rgb, axis=-1) < 30)
    assert red.sum() > 100 and grey.sum() > 100


@pytest.mark.parametrize("material", mb.MATERIALS)
@pytest.mark.parametrize("lighting", mb.LIGHTING)
def test_all_presets_render(material, lighting):
    s, rs = _scene(bulk("Cu", "fcc", a=3.6, cubic=True), show_cell=True)
    _cam, vc = _camera(rs, (64, 48))
    settings = mb.PathTraceSettings(size=(64, 48), spp=2, material=material, lighting=lighting)
    img = mb.render(rs, vc, settings, mb.metal_mask_for(s.numbers))
    assert img.shape == (48, 64, 4) and img[..., :3].std() > 1


def test_progress_and_cancel():
    _s, rs = _scene(molecule("H2O"), show_cell=False)
    _cam, vc = _camera(rs, (48, 36))
    seen = []
    mb.render(rs, vc, mb.PathTraceSettings(size=(48, 36), spp=32), progress=seen.append, pass_spp=8)
    assert seen == [0.25, 0.5, 0.75, 1.0]
    with pytest.raises(mb.RenderCancelled):
        mb.render(rs, vc, mb.PathTraceSettings(size=(48, 36), spp=32), cancelled=lambda: True)


def test_scene_uses_instances_and_skips_site_markers():
    from lumacryst.visual.scene import SphereBatch

    _s, rs = _scene(bulk("Cu", "fcc", a=3.6, cubic=True) * (3, 3, 3), show_cell=False)
    rs.spheres.append(SphereBatch(np.zeros((5, 3)), np.ones(5), np.ones((5, 4)), np.arange(5),
                                  role="site"))  # fmt: skip
    _cam, vc = _camera(rs)
    d = mb.build_mitsuba_scene(rs, vc, mb.PathTraceSettings(size=SIZE))
    groups = [k for k, v in d.items() if isinstance(v, dict) and v.get("type") == "shapegroup"]
    instances = [k for k, v in d.items() if isinstance(v, dict) and v.get("type") == "instance"]
    assert len(groups) <= 3  # one sphere group for Cu (+ none for markers)
    assert len(instances) == rs.n_spheres - 5  # markers are left out


def test_metal_mask():
    assert mb.metal_mask_for([78, 6, 8, 26]).tolist() == [True, False, False, True]


def test_unknown_lighting_rejected():
    _s, rs = _scene(molecule("H2O"))
    _cam, vc = _camera(rs)
    with pytest.raises(ValueError):
        mb.build_mitsuba_scene(rs, vc, mb.PathTraceSettings(lighting="disco"))


def test_denoiser_smooths_noise():
    if mb._import_oidn() is None:
        pytest.skip("Open Image Denoise not installed")
    rng = np.random.default_rng(0)
    flat = np.full((64, 64, 3), 0.5, np.float32)
    noisy = flat + rng.normal(0, 0.08, flat.shape).astype(np.float32)
    albedo = np.full_like(flat, 0.5)
    normal = np.zeros_like(flat)
    normal[..., 2] = 1
    out = mb._denoise(noisy, albedo, normal)
    assert np.abs(out - flat).mean() < 0.5 * np.abs(noisy - flat).mean()


def test_render_in_process_matches_and_reports():
    import time

    from lumacryst.render.pathtrace.process import RenderProcessError, render_in_process

    _s, rs = _scene(molecule("H2O"), show_cell=False)
    _cam, vc = _camera(rs, (48, 36))
    seen = []
    img = render_in_process(
        rs, vc, mb.PathTraceSettings(size=(48, 36), spp=16), progress=seen.append
    )
    assert img.shape == (36, 48, 4) and seen[-1] == 1.0

    with pytest.raises(RenderProcessError, match="disco"):
        render_in_process(rs, vc, mb.PathTraceSettings(size=(48, 36), spp=4, lighting="disco"))

    t0 = time.monotonic()
    with pytest.raises(mb.RenderCancelled):
        render_in_process(rs, vc, mb.PathTraceSettings(size=(800, 600), spp=100000),
                          cancelled=lambda: time.monotonic() - t0 > 3)  # fmt: skip
    assert time.monotonic() - t0 < 20  # stopped mid-pass, not after 100k samples
