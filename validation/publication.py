"""Validation of the publication rendering tools: volume rendering (F07), cover art
(G06) and environment lighting (G12).

Each against something known without the code under test:

* the cloud: the Beer–Lambert law. A ray through a uniform field must come out with
  the opacity the transfer function was built for, both in the table itself and in
  what the ray caster draws;
* environments: the solid angles of a map add up to 4π; every map has mean radiance 1;
  a matte floor of albedo 0.8 in a uniform environment of radiance 1 has radiance 0.8
  (the furnace test), and half of it at half the strength; the sun of the sky is over
  the viewer's left shoulder and moves with the rotation;
* the floor: under uniform light a black sphere of radius R resting on the floor hides
  the fraction R³/(x² + R²)^(3/2) of the sky from a point x from where it touches (the
  view factor of a sphere), so the shadow must be exactly that deep; away from the
  structure the background must be untouched;
* depth of field: the thin-lens formula. A point at distance d, with the focus at d_f
  and a lens of radius A, is spread over a circle of radius A·|d − d_f|/d at the plane
  in focus;
* the gradient: the first and last rows are the two colours asked for.

The checks that need the path tracer (Mitsuba) or a graphics adapter say so and are
skipped where there is none; the others always run.

Run:  python validation/publication.py
"""

from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def skipped(name: str, why: str) -> bool:
    rows.append((name, "-", f"skipped: {why}", True))
    return True


def linear(srgb8) -> np.ndarray:
    c = np.asarray(srgb8, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------ the cloud
def uniform_grid(value: float, n: int = 24, length: float = 6.0):
    from lumacryst.core.data import VolumetricGrid

    values = np.full((n, n, n), value)
    values[0, 0, 0] = 0.0  # the range needs two different values
    values[1, 0, 0] = 1.0
    return VolumetricGrid({"rho": values}, np.eye(3) * length, periodic=False)


def cloud_checks() -> bool:
    from lumacryst.visual import volume_cloud as vc

    ok = True
    for density in (0.5, 4.0):
        grid = uniform_grid(1.0)
        settings = vc.CloudSettings(density=density, gamma=1.5, high=1.0, low=0.0)
        cloud = vc.cloud_of(grid, settings)
        steps = cloud.values.shape[0] - 1  # voxel lengths across the box
        got = vc.opacity_through(cloud.table, 1.0, steps)
        ok &= check(
            f"cloud table, density {density}: a ray across the box at the top value",
            f"{1 - math.exp(-density):.5f} opaque",
            f"{got:.5f}",
            abs(got - (1 - math.exp(-density))) < 1e-5,
        )
    half = vc.opacity_through(cloud.table, 0.5, steps)
    ok &= check(
        "... at half the top value and contrast 1.5 the optical depth is 0.5^1.5 of it",
        f"{1 - math.exp(-4.0 * 0.5**1.5):.4f}",
        f"{half:.4f}",
        abs(half - (1 - math.exp(-4.0 * 0.5**1.5))) < 2e-3,
    )
    from lumacryst.core.data import VolumetricGrid

    x = np.linspace(-1, 1, 20, endpoint=False)
    signed = VolumetricGrid(
        {"spin": np.sin(np.pi * x)[:, None, None] * np.ones((20, 20, 20))}, np.eye(3) * 5.0
    )
    cloud = vc.cloud_of(signed)
    middle = cloud.table[127:129, 3].max()
    ok &= check(
        "signed field: zero is transparent, the two signs equally opaque",
        "0 at the middle, equal ends",
        f"{middle:.1e}; {cloud.table[0, 3]:.5f} and {cloud.table[-1, 3]:.5f}",
        middle < 1e-3 and abs(cloud.table[0, 3] - cloud.table[-1, 3]) < 1e-7,
    )
    ok &= check(
        "a periodic grid is closed with its wrapped plane, so the cloud fills the cell",
        "21 points each way",
        f"{cloud.values.shape[0]}",
        cloud.values.shape == (21, 21, 21) and np.allclose(cloud.values[0], cloud.values[-1]),
    )
    return ok


def have_adapter() -> bool:
    if importlib.util.find_spec("pygfx") is None or importlib.util.find_spec("wgpu") is None:
        return False
    try:
        import wgpu

        return wgpu.gpu.request_adapter_sync() is not None
    except Exception:
        return False


def cloud_render_checks() -> bool:
    name = "cloud drawn: light through a uniform field (Beer–Lambert)"
    if not have_adapter():
        return skipped(name, "no graphics adapter here")
    from lumacryst.render.realtime.view import render_image
    from lumacryst.visual.scene import CameraSpec, RenderScene, VolumeCloud

    ok = True
    n, length = 24, 6.0
    for alpha in (0.02, 0.08):
        table = np.zeros((256, 4), np.float32)  # a black cloud on a white canvas
        table[:, 3] = alpha
        scene = RenderScene()
        scene.volumes.append(
            VolumeCloud(np.full((n, n, n), 0.5), np.eye(3) * length, np.zeros(3), table)
        )
        scene.camera = CameraSpec(
            (length / 2,) * 3,
            length,
            view_dir=(0.0, 0.0, -1.0),
            up=(0.0, 1.0, 0.0),
            projection="orthographic",
        )
        image = render_image(scene, (240, 240))
        through = float(linear(image[120, 120, :3]).mean())
        # the ray caster's box reaches half a voxel beyond the first and last samples
        expected = (1 - alpha) ** n
        ok &= check(
            f"{name}, {alpha} per voxel over {n} voxels",
            f"{expected:.4f} of the light",
            f"{through:.4f}",
            abs(through - expected) < 0.015,
        )
    outside = image[5, 5, :3]
    ok &= check(
        "... and nothing is drawn outside the box",
        "white",
        f"{tuple(int(v) for v in outside)}",
        int(outside.min()) == 255,
    )
    return ok


# ------------------------------------------------------------------ environments
def cloud_pathtrace_checks(folder) -> bool:
    """The cloud as the path tracer sees it: a participating medium. A black cloud
    only absorbs, so it obeys Beer-Lambert; a white one in light that is the same from
    everywhere gives back what it takes (a furnace), so it cannot be seen."""
    name = "cloud path traced: light through a uniform black cloud (Beer–Lambert)"
    if not have_mitsuba():
        return skipped(name, "Mitsuba is not installed")
    from lumacryst.render.pathtrace.mitsuba_backend import PathTraceSettings, cloud_medium
    from lumacryst.visual.scene import RenderScene, VolumeCloud

    n, length = 24, 6.0
    settings = PathTraceSettings(size=(96, 96), spp=64, denoise=False, show_environment=True,
                                 environment=str(uniform_environment(folder)))  # fmt: skip
    cam = camera((0, 0, -1), (0, 1, 0), height=12.0, target=(length / 2,) * 3)
    ok = True

    def through(table):
        scene = RenderScene()
        scene.volumes.append(
            VolumeCloud(np.full((n, n, n), 0.5), np.eye(3) * length, np.zeros(3), table)
        )
        image = np.asarray(trace(scene, cam, settings))
        middle = float(linear(image[40:56, 40:56, :3]).mean())
        return middle / float(linear(image[2:6, 2:6, :3]).mean())

    for alpha in (0.02, 0.08):
        table = np.zeros((256, 4), np.float32)
        table[:, 3] = alpha
        got = through(table)
        ok &= check(
            f"{name}, {alpha} per voxel over {n} voxels",
            f"{(1 - alpha) ** n:.4f} of the light",
            f"{got:.4f}",
            abs(got - (1 - alpha) ** n) < 0.02,
        )
    white = np.ones((256, 4), np.float32)
    white[:, 3] = 0.08
    got = through(white)
    ok &= check(
        "... a white cloud in even light: scattering returns what it takes (albedo 0.98)",
        "nearly all of the light, far more than the black cloud's 0.135",
        f"{got:.3f}",
        0.80 < got <= 1.01,
    )
    cloud = VolumeCloud(np.full((n, n, n), 0.5), np.diag([6.0, 4.0, 9.0]), np.ones(3), white)
    sigma, albedo, box = cloud_medium(cloud)
    voxel = np.mean(np.array([6.0, 4.0, 9.0]) / (n - 1))
    ok &= check(
        "... its extinction is −ln(1 − a)/voxel, and the box is the grid plus half a voxel",
        f"{-np.log(1 - 0.08) / voxel:.5f} per Å; from {1 - 3 / 23:.4f} to {7 + 3 / 23:.4f} Å in x",
        f"{float(sigma[0, 0, 0]):.5f} per Å; from {box[0, 3]:.4f} to "
        f"{box[0, 3] + box[0, 0]:.4f} Å in x",
        abs(float(sigma[0, 0, 0]) + np.log(1 - 0.08) / voxel) < 1e-6
        and abs(box[0, 3] - (1 - 3 / 23)) < 1e-9
        and abs(box[0, 3] + box[0, 0] - (7 + 3 / 23)) < 1e-9
        and float(albedo.max()) <= 0.98 + 1e-6,
    )
    return ok


def environment_checks() -> bool:
    from lumacryst.visual import environments as env

    total = env.solid_angles(256).sum()
    ok = check(
        "solid angles of a 256-row map add up to 4π",
        f"{4 * math.pi:.5f} sr",
        f"{total:.5f} sr",
        abs(total - 4 * math.pi) < 1e-3,
    )
    means = [env.mean_radiance(env.environment(n, 128)) for n in env.ENVIRONMENTS]
    ok &= check(
        "each built-in environment has mean radiance 1",
        "1.0000 ×4",
        " ".join(f"{m:.4f}" for m in means),
        np.allclose(means, 1.0, atol=1e-4),
    )
    sky = env.environment("sky", 256)
    az, el = env.directions(256)
    row, col = np.unravel_index(np.argmax(sky.sum(axis=2)), sky.shape[:2])
    ok &= check(
        "the sun of the clear sky: over the viewer's left shoulder, 50° up",
        "azimuth −140°, elevation 50°",
        f"azimuth {math.degrees(az[row, col]):.0f}°, elevation {math.degrees(el[row, col]):.0f}°",
        abs(math.degrees(az[row, col]) + 140) < 2 and abs(math.degrees(el[row, col]) - 50) < 2,
    )
    return ok


def one_sphere(colour=(0.5, 0.5, 0.5), radius=1.0, more=()):
    from lumacryst.visual.scene import RenderScene, SphereBatch

    centres = np.array([[0.0, 0.0, 0.0], *[m[0] for m in more]])
    radii = np.array([radius, *[m[1] for m in more]])
    colours = np.array([[*colour, 1.0]] * len(radii))
    scene = RenderScene()
    scene.spheres.append(SphereBatch(centres, radii, colours, np.arange(len(radii))))
    return scene


def camera(forward, up, height=6.0, distance=20.0, target=(0.0, 0.0, 0.0)):
    from lumacryst.visual.scene import ViewCamera

    f = np.asarray(forward, float) / np.linalg.norm(forward)
    eye = np.asarray(target, float) - f * distance
    return ViewCamera(tuple(eye), tuple(f), tuple(up), ortho_height=height)


def have_mitsuba() -> bool:
    return importlib.util.find_spec("mitsuba") is not None


def trace(scene, cam, settings):
    """Render as the app does, in the child process: it survives the renderer's
    compiler failing on some Windows machines by falling back to the plain variant."""
    from lumacryst.render.pathtrace.process import render_in_process

    return render_in_process(scene, cam, settings)


def uniform_environment(folder) -> Path:
    """A picture of the same light from everywhere (any level: maps are normalised)."""
    from PIL import Image

    path = Path(folder) / "uniform.png"
    Image.new("RGB", (32, 16), (200, 200, 200)).save(path)
    return path


def furnace_checks() -> bool:
    name = "furnace test: a matte floor of albedo 0.8 in a uniform environment"
    if not have_mitsuba():
        return skipped(name, "the path tracer is not installed")
    from lumacryst.render.pathtrace import mitsuba_backend as mb

    ok = True
    scene = one_sphere((0.5, 0.5, 0.5))
    # looking down on the floor beside a small sphere; the floor fills the corner
    down = camera((0, 0.8, -0.6), (0, 0.6, 0.8), height=8.0)
    with tempfile.TemporaryDirectory() as tmp:
        path = uniform_environment(tmp)
        base = mb.PathTraceSettings(
            size=(96, 96),
            spp=64,
            material="matte",
            denoise=False,
            environment=str(path),
            show_environment=True,
            ground="shadow",
        )
        for strength in (1.0, 0.5):
            image = trace(scene, down, replace(base, environment_strength=strength))
            seen = float(linear(image[2:10, 2:10, :3]).mean())
            expected = mb.GROUND_ALBEDO * strength
            ok &= check(
                f"{name}, strength {strength}",
                f"radiance {expected:.4f} (albedo × strength)",
                f"{seen:.4f}",
                abs(seen - expected) < 0.03 * expected,
            )
    cam = camera((0, 1, 0), (0, 0, 1), height=3.0)
    # where the light of the sky comes from, and that turning it moves it
    side = []
    for turn in (0.0, 180.0):
        image = trace(
            scene,
            cam,
            mb.PathTraceSettings(
                size=(96, 96),
                spp=64,
                material="matte",
                denoise=False,
                environment="sky",
                environment_rotation=turn,
                background=None,
            ),
        )
        lum = linear(image[..., :3]).mean(axis=2) * (image[..., 3] > 0)
        bright = lum >= np.quantile(lum[lum > 0], 0.9)
        ys, xs = np.nonzero(bright)
        side.append((xs.mean() - 47.5, 47.5 - ys.mean()))
    ok &= check(
        "clear sky: the sphere is brightest upper left; turned 180° upper right",
        "left and up, then right and up",
        f"({side[0][0]:+.0f}, {side[0][1]:+.0f}) px, then ({side[1][0]:+.0f}, "
        f"{side[1][1]:+.0f}) px",
        side[0][0] < -5 and side[0][1] > 5 and side[1][0] > 5 and side[1][1] > 5,
    )
    return ok


# ------------------------------------------------------------------ the floor
def floor_checks() -> bool:
    name = "floor: shadow of a black sphere under uniform light"
    if not have_mitsuba():
        return skipped(name, "the path tracer is not installed")
    from lumacryst.render.pathtrace import mitsuba_backend as mb

    radius = 1.0
    scene = one_sphere((0.0, 0.0, 0.0), radius)
    forward, up = np.array([0.0, 0.8, -0.6]), np.array([0.0, 0.6, 0.8])
    height, size = 12.0, 240
    cam = camera(forward, up, height=height, target=(0.0, 0.0, -radius))
    with tempfile.TemporaryDirectory() as tmp:
        path = uniform_environment(tmp)
        settings = mb.PathTraceSettings(
            size=(size, size),
            spp=128,
            material="matte",
            environment=str(path),
            ground="shadow",
            denoise=False,
            max_depth=2,
            background=None,
        )
        image = trace(scene, cam, replace(settings, background=(1.0, 1.0, 1.0, 1.0)))
        plain = trace(scene, cam, replace(settings, ground="none"))
    ok = check(
        "the floor is under the structure, along the axis nearest the view's up",
        "z, at −1.000",
        f"{'xyz'[int(np.argmax(np.abs(mb.ground_normal(forward, up))))]}, "
        f"at {mb.ground_height(scene, mb.ground_normal(forward, up)):.3f}",
        abs(mb.ground_height(scene, np.array([0, 0, 1.0])) + 1) < 1e-6,
    )
    # where each pixel's ray meets the floor (z = −R), and how far that is from contact
    right = np.cross(forward, up)
    px = (np.arange(size) + 0.5) / size - 0.5
    sx, sy = np.meshgrid(px * height, -px * height)
    origin = np.asarray(cam.eye)[None, None, :] + sx[..., None] * right + sy[..., None] * up
    t = (-radius - origin[..., 2]) / forward[2]
    hit = origin + t[..., None] * forward
    x = np.hypot(hit[..., 0], hit[..., 1])
    floor_only = plain[..., 3] == 0  # not covered by the sphere
    factor = linear(image[..., :3]).mean(axis=2)
    worst, lines = 0.0, []
    for distance in (1.0, 1.5, 2.0, 3.0):
        ring = floor_only & (np.abs(x - distance) < 0.05)
        expected = 1 - radius**3 / (distance**2 + radius**2) ** 1.5
        seen = float(factor[ring].mean()) if ring.any() else float("nan")
        worst = max(worst, abs(seen - expected)) if ring.any() else 1.0
        lines.append(f"{seen:.3f} ({expected:.3f})")
    ok &= check(
        f"{name}: light left at 1, 1.5, 2, 3 R from where it touches",
        "1 − R³/(x² + R²)^1.5, within 0.03",
        ", ".join(lines),
        worst < 0.03,
    )
    far = floor_only & (x > 7.0)
    ok &= check(
        "... and far from the structure the background is untouched",
        "white (≥ 0.98)",
        f"{factor[far].mean():.4f} over {int(far.sum())} pixels",
        far.sum() > 100 and factor[far].mean() > 0.98,
    )
    return ok


# ------------------------------------------------------------------ depth of field
def lens_checks() -> bool:
    name = "depth of field: blur of a small sphere out of focus (thin lens)"
    if not have_mitsuba():
        return skipped(name, "the path tracer is not installed")
    from lumacryst.render.pathtrace import mitsuba_backend as mb
    from lumacryst.visual.scene import ViewCamera

    # the camera looks along +y from y = −30; the scene is centred on the origin
    rho = 0.15
    scene = one_sphere((0.9, 0.2, 0.2), rho, more=[((0.0, 8.0, 0.0), rho), ((0.0, -8.0, 0.0), rho)])
    lo, hi = scene.bounds()
    size_of_scene = float(np.linalg.norm(hi - lo) / 2)
    fov, n = 20.0, 240
    cam = ViewCamera((0.0, -30.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), fov_y=fov)
    aperture = 0.05
    lens = aperture * size_of_scene
    image = trace(
        scene,
        cam,
        mb.PathTraceSettings(
            size=(n, n), spp=128, denoise=False, aperture=aperture, background=None
        ),
    )
    sharp = trace(
        scene, cam, mb.PathTraceSettings(size=(n, n), spp=64, denoise=False, background=None)
    )
    per_unit = n / (2 * 30.0 * math.tan(math.radians(fov / 2)))  # pixels per Å at the focus

    # the three spheres are on the axis and overlap in the picture; the far one is the
    # widest blur, so the extent of the whole blot is its circle
    def radius_of(img, level=0.02):
        covered = img[..., 3] / 255.0 > level
        return math.sqrt(covered.sum() / math.pi)

    expected_sharp = rho * 30.0 / 22.0 * per_unit  # the near sphere looks largest
    ok = check(
        "sharp picture: radius of the nearest small sphere on the film",
        f"{expected_sharp:.1f} px",
        f"{radius_of(sharp, 0.5):.1f} px",
        abs(radius_of(sharp, 0.5) - expected_sharp) < 0.6,
    )
    near = (rho * 30.0 / 22.0 + lens * 8.0 / 22.0) * per_unit
    far = (rho * 30.0 / 38.0 + lens * 8.0 / 38.0) * per_unit
    blur = radius_of(image)
    ok &= check(
        f"{name}: the widest blot is the near sphere's circle, A·|d − d_f|/d",
        f"{max(near, far):.1f} px (within 8 %)",
        f"{blur:.1f} px",
        abs(blur / max(near, far) - 1) < 0.08,
    )
    centre = image[n // 2 - 1 : n // 2 + 1, n // 2 - 1 : n // 2 + 1, 3].mean() / 255
    ok &= check(
        "... and the sphere in focus is still solid at its centre",
        "opaque",
        f"alpha {centre:.2f}",
        centre > 0.9,
    )
    return ok


def gradient_checks() -> bool:
    name = "gradient background: the top and bottom rows"
    if not have_mitsuba():
        return skipped(name, "the path tracer is not installed")
    from lumacryst.render.pathtrace import mitsuba_backend as mb

    top, bottom = (0.2, 0.4, 0.8, 1.0), (1.0, 0.9, 0.6, 1.0)
    image = mb._to_srgba(np.zeros((64, 8, 4), np.float32), bottom, top)
    first, last, middle = image[0, 0, :3], image[-1, 0, :3], image[32, 0, :3]
    expected_middle = np.round((np.array(top[:3]) + bottom[:3]) / 2 * 255)
    return check(
        name,
        "(51, 102, 204) and (255, 230, 153)",
        f"{tuple(int(v) for v in first)} and {tuple(int(v) for v in last)}; middle "
        f"{tuple(int(v) for v in middle)}",
        np.abs(first - np.array([51, 102, 204])).max() <= 1
        and np.abs(last - np.array([255, 230, 153])).max() <= 1
        and np.abs(middle - expected_middle).max() <= 3,
    )


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):  # a Windows pipe is not UTF-8 by default
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = cloud_checks()
    ok &= cloud_render_checks()
    with tempfile.TemporaryDirectory() as folder:
        ok &= cloud_pathtrace_checks(folder)
    ok &= environment_checks()
    ok &= furnace_checks()
    ok &= floor_checks()
    ok &= lens_checks()
    ok &= gradient_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<44}  {ours:<48}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
