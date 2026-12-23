"""Path tracer tests (G03). Skipped when Mitsuba or a GPU adapter for the viewport
camera is not available. Images are tiny with few samples to keep CI fast.

Renders go through the child process, as in the app: Mitsuba aborted intermittently on
Windows when run in a process that also hosts Qt and wgpu, and this test process must
never load Dr.Jit (it also crashes the interpreter on exit on Windows)."""

import numpy as np
import pytest

pytest.importorskip("pygfx")
wgpu = pytest.importorskip("wgpu")

from ase.build import bulk, molecule  # noqa: E402

from lumacryst.analysis.bonding import detect_bonds  # noqa: E402
from lumacryst.core.data import DataCollection, Structure  # noqa: E402
from lumacryst.render.pathtrace import mitsuba_backend as mb  # noqa: E402
from lumacryst.render.pathtrace.process import (  # noqa: E402
    RenderProcessError,
    render_in_process,
)
from lumacryst.visual.build import Style, build_scene  # noqa: E402


def _ready() -> bool:
    if not mb.available():
        return False
    try:
        return wgpu.gpu.request_adapter_sync() is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _ready(), reason="Mitsuba or a GPU adapter missing")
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
    pt = render_in_process(
        rs, vc, mb.PathTraceSettings(size=size, spp=4, background=None, denoise=False)
    )
    assert pt.shape == (size[1], size[0], 4)
    assert _iou(rt[..., 3], pt[..., 3]) > 0.9


def test_backgrounds():
    _s, rs = _scene(molecule("CH4"), show_cell=False)
    _cam, vc = _camera(rs)
    clear = render_in_process(rs, vc, mb.PathTraceSettings(size=SIZE, spp=4, background=None))
    assert clear[0, 0, 3] == 0 and clear[60, 80, 3] == 255
    white = render_in_process(rs, vc, mb.PathTraceSettings(size=SIZE, spp=4))
    assert tuple(white[0, 0]) == (255, 255, 255, 255)
    black = render_in_process(
        rs, vc, mb.PathTraceSettings(size=SIZE, spp=4, background=(0, 0, 0, 1))
    )
    assert tuple(black[0, 0, :3]) == (0, 0, 0)


def test_colours_are_faithful_under_soft_light():
    """Oxygen must stay red and carbon grey (an earlier calibration washed both out)."""
    _s, rs = _scene(molecule("CO"), show_cell=False, mode="space-filling")
    _cam, vc = _camera(rs)
    img = render_in_process(rs, vc, mb.PathTraceSettings(size=SIZE, spp=16, lighting="soft"))
    rgb = img[..., :3].astype(int)
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 110) & (rgb[..., 2] < 110)
    grey = (rgb.sum(-1) > 200) & (rgb.sum(-1) < 560) & (np.ptp(rgb, axis=-1) < 30)
    assert red.sum() > 100 and grey.sum() > 100


@pytest.mark.parametrize("material", mb.MATERIALS)
def test_every_material_renders(material):
    s, rs = _scene(bulk("Cu", "fcc", a=3.6, cubic=True), show_cell=True)
    _cam, vc = _camera(rs, (64, 48))
    settings = mb.PathTraceSettings(size=(64, 48), spp=2, material=material)
    img = render_in_process(rs, vc, settings, mb.metal_mask_for(s.numbers))
    assert img.shape == (48, 64, 4) and img[..., :3].std() > 1


@pytest.mark.parametrize("lighting", mb.LIGHTING)
def test_every_lighting_preset_renders(lighting):
    s, rs = _scene(bulk("Cu", "fcc", a=3.6, cubic=True), show_cell=True)
    _cam, vc = _camera(rs, (64, 48))
    settings = mb.PathTraceSettings(size=(64, 48), spp=2, lighting=lighting)
    img = render_in_process(rs, vc, settings, mb.metal_mask_for(s.numbers))
    assert img.shape == (48, 64, 4) and img[..., :3].std() > 1


def test_a_material_per_surface(tmp_path):
    """G12: the atoms, the bonds and the meshes can each be made of something else."""
    from lumacryst.visual import materials as library

    s, rs = _scene(bulk("NaCl", "rocksalt", a=5.64, cubic=True), show_cell=True)
    _cam, vc = _camera(rs, (64, 48))
    chosen = library.as_pairs({"atoms": "matte", "bonds": "metallic", "polyhedra": "glass"})
    settings = mb.PathTraceSettings(size=(64, 48), spp=2, materials=chosen)
    img = render_in_process(rs, vc, settings, mb.metal_mask_for(s.numbers))
    assert img.shape == (48, 64, 4) and img[..., :3].std() > 1


def test_progress_and_cancel():
    _s, rs = _scene(molecule("H2O"), show_cell=False)
    _cam, vc = _camera(rs, (48, 36))
    seen = []
    settings = mb.PathTraceSettings(size=(48, 36), spp=64)  # four passes of 16
    render_in_process(rs, vc, settings, progress=seen.append)
    assert seen == [0.25, 0.5, 0.75, 1.0]
    with pytest.raises(mb.RenderCancelled):
        render_in_process(rs, vc, settings, cancelled=lambda: True)


INSTANCING_CHECK = """
import json
import numpy as np
from ase.build import bulk
from lumacryst.analysis.bonding import BondRule, detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.render.pathtrace import mitsuba_backend as mb
from lumacryst.visual.build import Style, build_scene
from lumacryst.visual.scene import SphereBatch, ViewCamera

s = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True) * (3, 3, 3))
# No bonds: this checks instancing and marker skipping, and an all-metal
# structure now bonds metal to metal unless told not to.
bonds = detect_bonds(s, BondRule(include_metal_metal=False))
rs = build_scene(DataCollection(structure=s, bonds=bonds), Style(show_cell=False))
rs.spheres.append(SphereBatch(np.zeros((5, 3)), np.ones(5), np.ones((5, 4)), np.arange(5),
                              role="site"))
vc = ViewCamera((0, 0, 30), (0, 0, -1), (0, 1, 0), fov_y=30)
mb.select_variant()
r = {"atoms": int(rs.n_spheres)}
d = mb.build_mitsuba_scene(rs, vc, mb.PathTraceSettings(size=(32, 24)))
shapes = [v for v in d.values() if isinstance(v, dict)]
kinds = [v.get("type") for v in shapes]
r["kinds"] = {k: kinds.count(k) for k in ("shapegroup", "instance", "sphere", "ellipsoids")}
r["held"] = [int(v["centers"].shape[0]) for v in shapes if v.get("type") == "ellipsoids"]
print(json.dumps(r), flush=True)
from lumacryst.core.exit import hard_exit
hard_exit(0)  # Dr.Jit crashes during process teardown on Windows
"""


def test_scene_is_one_shape_per_material_and_markers_are_skipped():
    import json
    import os
    import subprocess
    import sys

    env = {**os.environ, mb.VARIANT_ENV: "scalar_rgb"}  # builds a dict; no JIT needed
    p = subprocess.run([sys.executable, "-c", INSTANCING_CHECK], capture_output=True,
                       text=True, timeout=300, env=env)  # fmt: skip
    # Only the printed result counts: on Windows, Dr.Jit can still abort while the child
    # process ends, after the work is done (the app ignores render children's exit codes).
    lines = p.stdout.strip().splitlines()
    assert lines, f"no result (exit {p.returncode})\n{p.stderr[-3000:]}"
    r = json.loads(lines[-1])
    n = r["atoms"] - 5  # markers are left out
    # One shape for all the copper atoms, never one per atom: Mitsuba's time before
    # the first pass grows with the number of shapes, and steeply with instances
    # (seven minutes for 4096 atoms, which is why a polycrystal never started).
    assert r["kinds"] == {"shapegroup": 0, "instance": 0, "sphere": 0, "ellipsoids": 1}
    assert r["held"] == [n]


def test_cylinders_become_one_closed_mesh():
    starts = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    ends = np.array([[0.0, 0.0, 2.0], [3.0, 1.0, 1.0]])
    vertices, faces, normals = mb.tube_mesh(starts, ends, [0.5, 0.25], sides=12)
    assert vertices.shape == normals.shape == (2 * (4 * 12 + 2), 3)
    assert faces.shape == (2 * 4 * 12, 3) and faces.max() == len(vertices) - 1
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    first = vertices[:24]  # the wall of the first: 0.5 from the z axis, at z = 0 and 2
    assert np.allclose(np.hypot(first[:, 0], first[:, 1]), 0.5)
    assert set(np.round(first[:, 2], 6)) == {0.0, 2.0}
    # every triangle faces outwards: its normal agrees with the normals at its corners
    tri = vertices[faces]
    out = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (np.einsum("ij,ij->i", out, normals[faces].sum(axis=1)) > 0).all()


def test_metal_mask():
    assert mb.metal_mask_for([78, 6, 8, 26]).tolist() == [True, False, False, True]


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


def test_llvm_crash_falls_back_to_scalar(monkeypatch):
    """A crashing LLVM child (as with some system LLVM builds on Windows) is retried with
    the scalar variant, which then sticks for the session."""
    from lumacryst.render.pathtrace import process

    monkeypatch.setitem(process._session, "variant", None)
    monkeypatch.setenv(process.TEST_ABORT_ENV, "llvm_ad_rgb")
    monkeypatch.setenv(mb.VARIANT_ENV, "llvm_ad_rgb")
    _s, rs = _scene(molecule("H2O"), show_cell=False)
    _cam, vc = _camera(rs, (32, 24))
    img = render_in_process(rs, vc, mb.PathTraceSettings(size=(32, 24), spp=4))
    assert img.shape == (24, 32, 4) and process._session["variant"] == "scalar_rgb"

    # Other failures are not retried.
    monkeypatch.setitem(process._session, "variant", None)
    monkeypatch.setenv(process.TEST_ABORT_ENV, "scalar_rgb")
    monkeypatch.setenv(mb.VARIANT_ENV, "scalar_rgb")
    with pytest.raises(RenderProcessError) as info:
        render_in_process(rs, vc, mb.PathTraceSettings(size=(32, 24), spp=4))
    assert info.value.crashed and info.value.variant == "scalar_rgb"
    assert process._session["variant"] is None


def test_isosurfaces_are_path_traced():
    """An opaque yellow isosurface shows up in the path-traced image, at full grid
    resolution, alongside the atoms."""
    from lumacryst.core.data import DataCollection, Structure, VolumetricGrid
    from lumacryst.visual.isosurface import IsoSettings

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    f = np.arange(24) / 24
    x, y, z = np.meshgrid(f, f, f, indexing="ij")
    r2 = ((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) * 3.6**2
    grid = VolumetricGrid({"v": np.exp(-r2 / 0.5)}, atoms.cell.array)
    s = Structure.from_ase(atoms)
    data = DataCollection(structure=s, bonds=detect_bonds(s), volumetric=grid)
    rs = build_scene(data, Style(show_cell=False, atom_scale=0.2, iso_full_resolution=True,
                                 iso=IsoSettings(level=0.2, opacity=1.0)))  # fmt: skip
    assert len(rs.meshes) == 1
    _cam, vc = _camera(rs, (80, 60))
    img = render_in_process(rs, vc, mb.PathTraceSettings(size=(80, 60), spp=8))
    rgb = img[..., :3].astype(int)
    yellow = (rgb[..., 0] > 150) & (rgb[..., 1] > 110) & (rgb[..., 2] < 90)
    assert yellow.sum() > 50


def test_lights_stay_out_of_the_picture_with_mitsuba_3_10():
    """Mitsuba 3.10 ignores hide_emitters inside the AOV integrator; the lights are
    then marked visibility="secondary" instead (23 Dec)."""
    scene = {
        "integrator": {"type": "aov", "inner": {"type": "path", "hide_emitters": True}},
        "env": {"type": "constant"},
        "key": {"type": "rectangle", "emitter": {"type": "area"}},
        "atoms": {"type": "sphere"},
    }
    mb._hide_lights(scene)
    assert "hide_emitters" not in scene["integrator"]["inner"]
    assert scene["env"]["visibility"] == scene["key"]["visibility"] == "secondary"
    assert "visibility" not in scene["atoms"]
