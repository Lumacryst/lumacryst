"""Publication path tracer (G03, G06, G10, G11, G12): RenderScene → Mitsuba 3 (+ OIDN).

* Spheres and cylinders are *instances* of one unit shape per colour, so scenes
  with tens of thousands of atoms load quickly.
* Lights are placed relative to the camera, so every view is lit the same way.
* The background is composited afterwards: the renderer hides emitters and
  returns alpha, which gives exact white, any colour or a transparent PNG.
* Albedo and normal images guide the denoiser (Intel Open Image Denoise).
* Rendering is progressive (passes of a few samples per pixel) so callers can
  show progress and cancel.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from lumacryst.visual.materials import LIBRARY, LIGHTING
from lumacryst.visual.scene import RenderScene, ViewCamera

log = logging.getLogger(__name__)

#: Materials a whole picture can be made of; :mod:`lumacryst.visual.materials` has
#: the library, and LIGHTING is shared with the viewport.
MATERIALS = tuple(LIBRARY)
QUALITY = {"preview": 16, "good": 64, "publication": 256}


def metal_mask_for(numbers) -> np.ndarray:
    """True for metal atoms (used by the "metallic" material)."""
    from lumacryst.analysis.bonding import NON_METALS

    return ~np.isin(np.asarray(numbers), list(NON_METALS))


class RenderCancelled(Exception):
    pass


class PathTraceUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class PathTraceSettings:
    size: tuple[int, int] = (1600, 1200)
    spp: int = 64
    material: str = "glossy"
    #: Material of each surface (G12), as (surface, material) pairs; what is not
    #: named here follows ``material`` for the atoms and bonds and the library's
    #: defaults for the rest. See :mod:`lumacryst.visual.materials`.
    materials: tuple[tuple[str, str], ...] = ()
    lighting: str = "studio"
    background: tuple[float, float, float, float] | None = (
        1.0,
        1.0,
        1.0,
        1.0,
    )  # None = transparent
    denoise: bool = True
    max_depth: int = 8
    #: G12: light the scene with an environment instead of the ``lighting`` preset:
    #: one of ``visual.environments.ENVIRONMENTS`` or the path of an .hdr / .exr
    #: (or any image) file. "" keeps the preset.
    environment: str = ""
    environment_rotation: float = 0.0  # degrees about the view's up; positive is to the right
    environment_strength: float = 1.0
    #: Show the environment behind the structure instead of ``background``.
    show_environment: bool = False
    #: G06: the colour at the top of the picture when the background is a gradient;
    #: ``background`` is then the colour at the bottom.
    background_top: tuple[float, float, float, float] | None = None
    #: G06, depth of field: radius of the lens as a fraction of the size of the
    #: structure (0 = everything sharp). 0.05 is gentle, 0.3 is strong.
    aperture: float = 0.0
    #: Distance from the camera, in Å, of what is in focus; None = the centre of the
    #: structure.
    focus: float | None = None
    #: G06, a floor under the structure: "none", "shadow" (it only catches the
    #: shadow) or "glossy" (it also reflects the structure).
    ground: str = "none"


GROUNDS = ("none", "shadow", "glossy")


# --------------------------------------------------------------------------- variant
_variant: dict[str, str | None] = {"name": None}


def available() -> bool:
    """Whether Mitsuba is installed. Does not import it, so the GUI process never loads
    the renderer (GUI renders run in a child process)."""
    import importlib.util

    return importlib.util.find_spec("mitsuba") is not None


VARIANT_ENV = "LUMACRYST_MITSUBA_VARIANT"
VARIANTS = ("cuda_ad_rgb", "llvm_ad_rgb", "scalar_rgb")


def select_variant() -> str:
    """Fastest working Mitsuba variant: CUDA (NVIDIA), then LLVM (CPU), then scalar.
    The environment variable ``LUMACRYST_MITSUBA_VARIANT`` forces one."""
    if _variant["name"]:
        return _variant["name"]
    try:
        import mitsuba as mi
    except ImportError as e:
        raise PathTraceUnavailable(
            "path tracing needs Mitsuba 3: pip install 'lumacryst[pathtrace]'"
        ) from e
    import os

    forced = os.environ.get(VARIANT_ENV, "").strip()
    if forced:
        if forced not in mi.variants():
            raise PathTraceUnavailable(f"{VARIANT_ENV}={forced} is not an installed variant")
        mi.set_variant(forced)
        _variant["name"] = forced
        return forced
    for v in VARIANTS:
        if v not in mi.variants():
            continue
        try:
            mi.set_variant(v)
            probe = {
                "type": "scene",
                "integrator": {"type": "path"},
                "sensor": {"type": "perspective",
                           "film": {"type": "hdrfilm", "width": 4, "height": 4}},
            }  # fmt: skip
            mi.render(mi.load_dict(probe), spp=1)
        except Exception as e:  # missing driver / LLVM library
            log.info("Mitsuba variant %s unavailable: %s", v, e)
            continue
        _variant["name"] = v
        log.info("Path tracing with Mitsuba variant %s", v)
        return v
    raise PathTraceUnavailable("no working Mitsuba variant on this machine")


# --------------------------------------------------------------------------- scene
def _srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _bsdf(rgb_srgb, material: str, metal: bool) -> dict:
    """The BSDF of one surface (G12). ``metal`` keeps the old rule that only metal
    elements are given a metallic finish when the whole picture asks for one."""
    from lumacryst.visual import materials as library

    chosen = library.of(material)
    if chosen.name == "metallic" and not metal:
        chosen = library.of("glossy")
    return library.bsdf(chosen, _srgb_to_linear(rgb_srgb[:3]))


def _orthonormal(forward, up):
    f = np.asarray(forward, float)
    f /= np.linalg.norm(f)
    u = np.asarray(up, float)
    u = u - (u @ f) * f
    u /= np.linalg.norm(u)
    r = np.cross(f, u)
    return f, u, r


def _rotation_to(direction) -> np.ndarray:
    """3×3 rotation taking +z to ``direction`` (unit)."""
    z = np.array([0.0, 0.0, 1.0])
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    v = np.cross(z, d)
    c = float(z @ d)
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


def build_mitsuba_scene(
    rs: RenderScene,
    cam: ViewCamera,
    settings: PathTraceSettings,
    metal_mask: np.ndarray | None = None,
    structure: bool = True,
    ground: bool | None = None,
) -> dict:
    """Mitsuba scene dict. ``metal_mask[atom]`` marks metals for the metallic material.
    ``structure=False`` leaves the atoms out and ``ground`` overrides whether the
    floor is there: the floor's shadow is found by rendering it with and without the
    structure (see :func:`render`)."""
    import mitsuba as mi

    T = mi.ScalarTransform4f
    w, h = settings.size
    lo, hi = rs.extent()
    centre = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo) / 2) or 1.0
    f, u, r = _orthonormal(cam.forward, cam.up)
    eye = np.asarray(cam.eye, float)

    if settings.ground not in GROUNDS:
        raise ValueError(f"unknown ground {settings.ground!r}; choose from {GROUNDS}")
    if settings.aperture > 0:
        # depth of field needs a lens, so an orthographic view becomes a narrow
        # perspective one that shows the same height at the plane in focus
        sensor = _lens(T, cam, settings, eye, f, u, centre, radius)
    elif cam.orthographic:
        # pygfx keeps orthographic cameras at the scene centre; back away for ray tracing.
        # Keep the lateral offset (panning), move the eye 4 radii behind the centre.
        eye = eye - f * (np.dot(eye - centre, f) + 4 * radius)
        half_h = cam.ortho_height / 2
        to_world = T().look_at(origin=eye.tolist(), target=(eye + f).tolist(), up=u.tolist())
        # Mitsuba's orthographic sensor already divides y by the film aspect ratio,
        # so both axes are scaled by the visible half-width.
        half_w = half_h * w / h
        sensor = {"type": "orthographic", "to_world": to_world @ T().scale([half_w, half_w, 1.0])}
    else:
        to_world = T().look_at(origin=eye.tolist(), target=(eye + f).tolist(), up=u.tolist())
        sensor = {"type": "perspective", "fov": float(cam.fov_y), "fov_axis": "y",
                  "to_world": to_world}  # fmt: skip
    sensor["film"] = {"type": "hdrfilm", "width": int(w), "height": int(h),
                      "pixel_format": "rgba", "rfilter": {"type": "gaussian"}}  # fmt: skip
    sensor["sampler"] = {"type": "multijitter", "sample_count": 16}  # stratified

    backdrop = bool(settings.environment and settings.show_environment)
    clouds = structure and bool(getattr(rs, "volumes", None))
    scene: dict = {
        "type": "scene",
        # Colour plus albedo and normal guide images for the denoiser.
        "integrator": {
            "type": "aov",
            "aovs": "albedo:albedo,nn:sh_normal",
            # a cloud is a participating medium, which only the volumetric tracer follows
            "inner": {"type": "volpath" if clouds else "path",
                      "max_depth": int(settings.max_depth), "hide_emitters": not backdrop},
        },
        "sensor": sensor,
    }  # fmt: skip
    if settings.environment:
        scene["env"] = _environment(mi, settings, f, u, r)
    else:
        scene.update(_lights(settings.lighting, centre, radius, f, u, r))
    if settings.ground != "none" if ground is None else ground:
        scene["ground"] = _ground(T, rs, settings, f, u, centre, radius)
    if not structure:
        return scene

    # ---- shapes: ONE shape per colour and material, however many atoms it holds.
    # Until 14 Dec 2026 every atom was an instance of a unit sphere. Mitsuba's
    # vectorised variants pay for every separate shape in the scene, and far more
    # for every instance: 512 atoms took 20 s before the first pass, 4096 took seven
    # minutes, and a polycrystal never started. All spheres of one material are now
    # one "ellipsoids" shape and all cylinders one triangle mesh, and the time no
    # longer depends on the number of atoms (46 000 spheres: 0.15 s a pass).
    from lumacryst.visual import materials as library

    surfaces = library.as_dict(settings.materials) if settings.materials else {}
    if not settings.materials:  # one material for the whole picture, as before
        surfaces = {"atoms": settings.material, "bonds": settings.material}
    balls: dict[tuple, list] = {}
    tubes: dict[tuple, list] = {}

    def group(store: dict, shape: str, rgba, metal: bool) -> list:
        name = surfaces.get("bonds" if shape == "cylinder" else "atoms", settings.material)
        key = (tuple(np.round(np.asarray(rgba[:3], float), 4)), bool(metal), name)
        if key not in store:
            store[key] = [_bsdf(rgba, name, metal), [], [], []]
        return store[key]

    for batch in rs.spheres:
        if batch.role != "atom":
            continue  # site markers etc. are not part of publication figures
        metal = np.zeros(len(batch), bool)
        if metal_mask is not None:
            metal = np.asarray(metal_mask, bool)[batch.ids]
        for c, rad, col, m in zip(batch.centers, batch.radii, batch.colors, metal, strict=True):
            entry = group(balls, "sphere", col, bool(m))
            entry[1].append(c)
            entry[2].append(rad)

    def cylinder(p, q, rad: float, rgba) -> None:
        if float(np.linalg.norm(np.asarray(q, float) - np.asarray(p, float))) < 1e-6:
            return
        entry = group(tubes, "cylinder", rgba, False)
        entry[1].append(p)
        entry[2].append(q)
        entry[3].append(rad)

    for cb in rs.cylinders:
        mid = (cb.p0 + cb.p1) / 2
        for a, b, col in ((cb.p0, mid, cb.colors0), (mid, cb.p1, cb.colors1)):
            for p, q, rad, cc in zip(a, b, cb.radii, col, strict=True):
                cylinder(p, q, float(rad), cc)
    # ---- unit-cell lines as thin dark cylinders
    line_r = max(0.012 * radius / 4, 0.02)
    for ls in rs.lines:
        if ls.on_top:  # screen overlays (measurements) are not part of the picture
            continue
        for a, b in ls.points.reshape(-1, 2, 3):
            cylinder(a, b, line_r, (0.12, 0.12, 0.12, 1.0))

    for k, (bsdf, centres, radii, _) in enumerate(balls.values()):
        scene[f"s{k}"] = _spheres(mi, np.asarray(centres, float), np.asarray(radii, float), bsdf)
    for k, (bsdf, starts, ends, radii) in enumerate(tubes.values()):
        scene[f"c{k}"] = _tubes(mi, np.asarray(starts, float), np.asarray(ends, float),
                                np.asarray(radii, float), bsdf)  # fmt: skip
    # ---- isosurfaces: in-memory triangle meshes; translucency as a stochastic mask,
    # which matches the viewport's blended look
    for j, m in enumerate(rs.meshes):
        if len(m):
            scene[f"m{j}"] = _mesh(mi, m, library.for_role(settings.materials or rs.materials,
                                                           m.role))  # fmt: skip
    # ---- fields drawn as clouds (F07): one box of scattering medium per copy
    for j, cloud in enumerate(getattr(rs, "volumes", None) or []):
        scene.update(_cloud(mi, cloud, f"v{j}"))
    if not backdrop and _version(mi) >= (3, 10):
        _hide_lights(scene)
    return scene


def _version(mi) -> tuple[int, int]:
    try:
        major, minor = mi.__version__.split(".")[:2]
        return int(major), int(minor)
    except (AttributeError, ValueError):
        return (0, 0)


def _hide_lights(scene: dict) -> None:
    """Keep the lights out of the picture while they still light the structure.

    Mitsuba 3.10 ignores ``hide_emitters`` inside the AOV integrator, so the lights
    filled the background and a transparent picture came out opaque (23 Dec). From
    3.10 each light, or the shape carrying it, takes ``visibility: "secondary"``:
    seen by reflections and lighting, not by the camera."""
    scene["integrator"]["inner"].pop("hide_emitters", None)
    for value in scene.values():
        if not isinstance(value, dict):
            continue
        if value.get("type") in ("constant", "envmap") or "emitter" in value:
            value["visibility"] = "secondary"


def _spheres(mi, centres: np.ndarray, radii: np.ndarray, bsdf: dict) -> dict:
    """Every sphere of one material as a single shape."""
    n = len(centres)
    turn = np.tile(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1))  # none: a sphere
    return {
        "type": "ellipsoids",
        "centers": mi.TensorXf(np.ascontiguousarray(centres, np.float32)),
        "scales": mi.TensorXf(np.repeat(radii.astype(np.float32)[:, None], 3, axis=1)),
        "quaternions": mi.TensorXf(turn),
        "extent": 1.0,  # the scales are the radii themselves
        "bsdf": bsdf,
    }


#: Sides of a cylinder drawn as a mesh; with smooth normals it reads as round.
TUBE_SIDES = 24


def tube_mesh(starts, ends, radii, sides: int = TUBE_SIDES):
    """(vertices, faces, normals) of capped cylinders from ``starts`` to ``ends``."""
    p, q = np.asarray(starts, float), np.asarray(ends, float)
    r = np.asarray(radii, float)
    axis = q - p
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    helper = np.where(np.abs(axis[:, [2]]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(axis, e1)
    angle = np.linspace(0.0, 2 * np.pi, sides, endpoint=False)
    ring = (np.cos(angle)[None, :, None] * e1[:, None, :]
            + np.sin(angle)[None, :, None] * e2[:, None, :])  # (n, sides, 3), unit  # fmt: skip
    wall = ring * r[:, None, None]
    along = np.broadcast_to(axis[:, None, :], ring.shape)
    # per cylinder: side rings at p and q, cap rings at p and q, cap centres p and q
    vertices = np.concatenate([p[:, None] + wall, q[:, None] + wall, p[:, None] + wall,
                               q[:, None] + wall, p[:, None], q[:, None]], axis=1)  # fmt: skip
    normals = np.concatenate([ring, ring, -along, along, -axis[:, None], axis[:, None]], axis=1)
    k = np.arange(sides)
    nxt = (k + 1) % sides
    one = np.concatenate([
        np.stack([k, nxt, sides + k], axis=1),
        np.stack([nxt, sides + nxt, sides + k], axis=1),
        np.stack([np.full(sides, 4 * sides), 2 * sides + nxt, 2 * sides + k], axis=1),
        np.stack([np.full(sides, 4 * sides + 1), 3 * sides + k, 3 * sides + nxt], axis=1),
    ])  # fmt: skip
    per = 4 * sides + 2
    faces = (one[None, :, :] + (np.arange(len(p)) * per)[:, None, None]).reshape(-1, 3)
    return vertices.reshape(-1, 3), faces, normals.reshape(-1, 3)


def _tubes(mi, starts, ends, radii, bsdf: dict):
    """Every cylinder of one material as a single triangle mesh."""
    vertices, faces, normals = tube_mesh(starts, ends, radii)
    return triangle_mesh(mi, f"tubes_{len(vertices)}_{id(bsdf)}", vertices, faces, normals,
                         bsdf)  # fmt: skip


def triangle_mesh(mi, name: str, vertices, faces, normals, bsdf: dict):
    """An in-memory triangle mesh with vertex normals and one material.

    Mitsuba 3.10 replaced the constructor ``Mesh(name, n_vertices, n_faces, props,
    has_vertex_normals)`` with one that takes the arrays themselves; both are used,
    whichever the installed Mitsuba has (path tracing failed with 3.10, 23 Dec)."""
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.uint32)
    normals = np.ascontiguousarray(normals, dtype=np.float32)
    material = mi.load_dict(bsdf)
    try:
        props = mi.Properties()
        props["bsdf"] = material
        mesh = mi.Mesh(name, len(vertices), len(faces), props=props, has_vertex_normals=True)
    except TypeError:  # Mitsuba 3.10 and later
        mesh = mi.Mesh(name, faces=mi.TensorXu(faces), positions=mi.TensorXf(vertices),
                       normals=mi.TensorXf(normals),
                       texcoords=mi.TensorXf(np.zeros((0, 2), dtype=np.float32)))  # fmt: skip
        mesh.set_bsdf(material)
        return mesh
    params = mi.traverse(mesh)
    for key, arr in (("vertex_positions", vertices), ("faces", faces), ("vertex_normals", normals)):
        params[key] = type(params[key])(arr.ravel())
    params.update()
    return mesh


def ground_normal(forward, up) -> np.ndarray:
    """Which way is up for the floor: the Cartesian axis nearest the camera's up, so
    the floor lies along the crystal rather than tilting with the view."""
    u = np.asarray(up, float)
    axis = int(np.argmax(np.abs(u)))
    n = np.zeros(3)
    n[axis] = 1.0 if u[axis] >= 0 else -1.0
    return n


def ground_height(rs: RenderScene, normal) -> float:
    """Where the floor is along ``normal``: touching the lowest atom."""
    lows = [float((b.centers @ normal - b.radii).min()) for b in rs.spheres
            if b.role in ("atom", "unseen") and len(b)]  # fmt: skip
    if lows:
        return min(lows)
    lo, hi = rs.extent()
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])])  # fmt: skip
    return float((corners @ normal).min())


def ground_notes(cam: ViewCamera, settings: PathTraceSettings) -> list[str]:
    """What the user should know about the floor before rendering."""
    if settings.ground == "none":
        return []
    f, u, _r = _orthonormal(cam.forward, cam.up)
    n = ground_normal(f, u)
    looking_down = float(-f @ n)
    name = "xyz"[int(np.argmax(np.abs(n)))]
    notes = [f"The floor is perpendicular to {name}, touching the lowest atom."]
    if looking_down < 0.05:
        notes.append("The view is level with the floor, so it is seen edge-on and its "
                     "shadow will not show: tilt the view to look down on it.")  # fmt: skip
    return notes


def _ground(T, rs, settings, f, u, centre, radius) -> dict:
    n = ground_normal(f, u)
    height = ground_height(rs, n)
    foot = centre - n * (centre @ n - height)
    size = 60.0 * radius
    m = np.eye(4)
    m[:3, :3] = _rotation_to(n) * size
    m[:3, 3] = foot
    if settings.ground == "glossy":
        bsdf = {"type": "roughplastic", "alpha": 0.06,
                "diffuse_reflectance": {"type": "rgb", "value": [GROUND_ALBEDO] * 3}}  # fmt: skip
    else:
        bsdf = {"type": "diffuse",
                "reflectance": {"type": "rgb", "value": [GROUND_ALBEDO] * 3}}  # fmt: skip
    return {"type": "disk", "to_world": T(m.tolist()), "bsdf": bsdf}


GROUND_ALBEDO = 0.8


def _lens(T, cam, settings, eye, f, u, centre, radius) -> dict:
    """A thin-lens camera (depth of field)."""
    eye = np.asarray(eye, float)
    if cam.orthographic:
        fov = 20.0
        distance = (cam.ortho_height / 2) / math.tan(math.radians(fov / 2))
        # keep the panning; put the eye so that the centre's plane is ``distance`` away
        eye = eye - f * (np.dot(eye - centre, f) + distance)
    else:
        fov = float(cam.fov_y)
    focus = settings.focus if settings.focus else float(np.dot(centre - eye, f))
    if cam.orthographic and settings.focus:
        # a focus distance was measured from the orthographic eye: keep the same plane
        focus = float(np.dot(np.asarray(cam.eye, float) + f * settings.focus - eye, f))
    to_world = T().look_at(origin=eye.tolist(), target=(eye + f).tolist(), up=u.tolist())
    return {"type": "thinlens", "fov": fov, "fov_axis": "y", "to_world": to_world,
            "aperture_radius": float(settings.aperture) * radius,
            "focus_distance": max(float(focus), 1e-3)}  # fmt: skip


def load_environment(name: str, height: int = 256) -> np.ndarray:
    """An environment as an (H, W, 3) float32 map of linear radiance with mean 1:
    one of the built-in ones, or an image file (.hdr, .exr; an ordinary picture is
    taken as sRGB)."""
    from pathlib import Path

    from lumacryst.visual import environments

    if environments.is_builtin(name):
        return environments.environment(name, height)
    path = Path(name).expanduser()
    if not path.is_file():
        raise ValueError(f"there is no environment called {name!r} and no such file")
    import mitsuba as mi

    try:
        bitmap = mi.Bitmap(str(path))
        bitmap = bitmap.convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32,
                                srgb_gamma=False)  # fmt: skip
        image = np.array(bitmap, dtype=np.float32)
    except Exception as e:
        raise ValueError(f"{path.name} could not be read as an image: {e}") from e
    try:
        return environments.normalised(image)
    except environments.EnvironmentError_ as e:
        raise ValueError(f"{path.name}: {e}") from e


def _environment(mi, settings: PathTraceSettings, f, u, r) -> dict:
    # Mitsuba's map has +y up and its middle column at −z, and its columns run the
    # other way round the compass than ours: mirror the picture, put up along the
    # camera's up and the middle where the camera looks, then turn it about up
    image = load_environment(settings.environment)[:, ::-1]
    frame = np.eye(4)
    frame[:3, 0], frame[:3, 1], frame[:3, 2] = r, u, -f
    T = mi.ScalarTransform4f
    turn = T().rotate(axis=[0, 1, 0], angle=float(settings.environment_rotation))
    return {"type": "envmap", "bitmap": mi.Bitmap(np.ascontiguousarray(image)),
            "scale": float(settings.environment_strength),
            "to_world": T(frame.tolist()) @ turn}  # fmt: skip


def cloud_medium(cloud) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What a :class:`VolumeCloud` is as a participating medium: the extinction per Å
    on its grid, the colour that survives a scattering (the albedo, linear RGB), and
    the 4×4 matrix taking the unit cube to the box the grid fills.

    The transfer function gives an opacity a per voxel length, so the extinction is
    −ln(1 − a) / voxel. As in the viewport, each grid point is the middle of a voxel,
    so the box reaches half a voxel beyond the first and last points."""
    values = np.asarray(cloud.values, float)
    table = np.asarray(cloud.table, float)
    index = np.clip(np.rint(values * (len(table) - 1)).astype(int), 0, len(table) - 1)
    shape = np.array(values.shape)
    edges = np.linalg.norm(cloud.cell, axis=1)
    voxel = float(np.mean(edges / (shape - 1)))
    alpha = np.clip(table[:, 3], 0.0, 0.999999)
    sigma = (-np.log1p(-alpha) / voxel)[index]
    albedo = np.clip(_srgb_to_linear(table[:, :3]), 0.0, 0.98)[index]
    grow = shape / (shape - 1.0)
    box = np.eye(4)
    box[:3, :3] = (cloud.cell * grow[:, None]).T  # columns: the box's edges
    box[:3, 3] = cloud.origin - (0.5 / (shape - 1.0)) @ cloud.cell
    return sigma.astype(np.float32), albedo.astype(np.float32), box


def _cloud(mi, cloud, name: str) -> dict:
    """Scene entries for one cloud: a box with no surface, filled with the medium."""
    T = mi.ScalarTransform4f
    sigma, albedo, box = cloud_medium(cloud)
    if not float(sigma.max()) > 0:
        return {}
    # Mitsuba's grids are indexed (z, y, x, channel)
    density = mi.VolumeGrid(np.ascontiguousarray(sigma.transpose(2, 1, 0)[..., None]))
    colour = mi.VolumeGrid(np.ascontiguousarray(albedo.transpose(2, 1, 0, 3)))
    out = {}
    for k, shift in enumerate(np.asarray(cloud.shifts, float)):
        placed = box.copy()
        placed[:3, 3] += shift
        to_world = T(placed)
        out[f"{name}_{k}"] = {
            "type": "cube",
            # the cube shape spans −1…1: bring it to 0…1 first
            "to_world": to_world @ T().translate([0.5, 0.5, 0.5]).scale(0.5),
            "bsdf": {"type": "null"},
            "interior": {
                "type": "heterogeneous",
                "sigma_t": {"type": "gridvolume", "grid": density, "to_world": to_world},
                "albedo": {"type": "gridvolume", "grid": colour, "to_world": to_world},
                "scale": 1.0,
            },
        }
    return out


def _mesh(mi, m, material=None):
    from lumacryst.visual import materials as library

    chosen = material or library.of("translucent")
    r, g, b, a = (float(x) for x in m.color)
    surface = library.bsdf(chosen, _srgb_to_linear((r, g, b)))
    surface = {"type": "twosided", "bsdf": surface}  # seen from inside through other lobes
    opacity = a if chosen.transmission else a * chosen.opacity
    bsdf = surface if opacity >= 0.999 else {"type": "mask", "opacity": opacity,
                                             "material": surface}  # fmt: skip
    return triangle_mesh(mi, f"mesh_{id(m)}", m.vertices, m.faces, m.normals, bsdf)


def _lights(preset: str, centre, radius, f, u, r) -> dict:
    """Area lights placed relative to the camera; radiance scaled with distance so the
    exposure does not depend on the size of the structure."""
    import mitsuba as mi

    T = mi.ScalarTransform4f
    # Calibrated so that a uniform environment of 1.0 reproduces the element colours
    # exactly; presets add directional light on top of a dimmer environment.
    presets = {
        # env radiance, [(direction in camera frame (right, up, toward camera), strength, size)]
        "studio": (0.32, [((-0.8, 1.0, 1.2), 1.05, 1.3), ((1.0, 0.2, 0.8), 0.18, 2.5)]),
        "soft": (0.85, [((0.0, 1.0, 0.6), 0.25, 3.0)]),
        "dramatic": (0.12, [((-1.2, 0.6, 0.4), 1.6, 1.3)]),
        # a bright overcast sky with the sun high and behind the camera
        "daylight": (1.05, [((-0.3, 1.4, 0.9), 0.55, 2.0)]),
        # dark, with the light behind the structure: the edges catch it
        "rim": (0.10, [((0.9, 0.5, -1.1), 1.4, 1.6), ((-0.6, 0.2, 1.0), 0.12, 3.0)]),
    }
    if preset not in presets:
        raise ValueError(f"unknown lighting {preset!r}; choose from {LIGHTING}")
    env, keys = presets[preset]
    out = {"env": {"type": "constant", "radiance": {"type": "rgb", "value": [env] * 3}}}
    for n, (d, irradiance, size) in enumerate(keys):
        direction = d[0] * r + d[1] * u - d[2] * f
        direction /= np.linalg.norm(direction)
        dist = 4.0 * radius
        pos = centre + direction * dist
        side = size * radius
        area = (2 * side) ** 2
        radiance = irradiance * dist**2 / area * math.pi
        frame = T().look_at(origin=pos.tolist(), target=centre.tolist(), up=u.tolist())
        out[f"light{n}"] = {
            "type": "rectangle",
            "to_world": frame @ T().scale([side, side, 1.0]),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [radiance] * 3}},
        }
    return out


# --------------------------------------------------------------------------- render
def _mix(over: np.ndarray, under: np.ndarray, left: float) -> np.ndarray:
    """``left`` of one sRGBA picture over another, mixed as light."""
    a, b = (np.asarray(p, np.float32) / 255.0 for p in (over, under))
    alpha = left * a[..., 3:] + (1.0 - left) * b[..., 3:]
    light = [np.where(p[..., :3] <= 0.04045, p[..., :3] / 12.92,
                      ((p[..., :3] + 0.055) / 1.055) ** 2.4) * p[..., 3:]
             for p in (a, b)]  # fmt: skip
    rgb = (left * light[0] + (1.0 - left) * light[1]) / np.maximum(alpha, 1e-6)
    out = np.concatenate([_linear_to_srgb(rgb), alpha], axis=-1)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def _render_veiled(rs, parts, cam, settings, metal_mask, progress, cancelled, pass_spp, preview):
    """Faded atoms (E19): the picture without them and the picture with them solid,
    mixed. Making them see-through instead would darken with every layer, and the
    impurities inside a crystal would not show."""
    left, bare, whole = parts
    # not drawn, but the lights and the floor stay where the whole structure puts them
    bare = replace(bare, spheres=bare.spheres + [replace(b, role="unseen", faded=False)
                                                 for b in rs.spheres if b.faded])  # fmt: skip
    half = replace(settings, spp=max(1, (int(settings.spp) + 1) // 2))

    def part(at):
        return progress and (lambda f: progress(0.5 * (at + f)))

    def mixed(image, fraction):
        preview(_mix(image, under, left), 0.5 * (1.0 + fraction))

    under = render(bare, cam, half, metal_mask, part(0), cancelled, pass_spp,
                   preview and (lambda image, f: preview(image, 0.5 * f)))  # fmt: skip
    over = render(whole, cam, half, metal_mask, part(1), cancelled, pass_spp,
                  preview and mixed)  # fmt: skip
    return _mix(over, under, left)


def render(
    rs: RenderScene,
    cam: ViewCamera,
    settings: PathTraceSettings,
    metal_mask: np.ndarray | None = None,
    progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    pass_spp: int = 16,
    preview: Callable[[np.ndarray, float], None] | None = None,
) -> np.ndarray:
    """Path-trace ``rs`` as seen by ``cam``; returns an (H, W, 4) uint8 sRGBA image.

    ``preview`` is given the picture so far after every pass (not denoised), which is
    what the live view shows (G11).

    **The floor (G06).** A floor that only catches the shadow cannot simply be put in
    the scene: it would be a grey plane with a horizon across the chosen background.
    Instead the floor is rendered twice, with the structure and alone, and the
    background is multiplied by their ratio. Where nothing shades or reflects onto the
    floor the ratio is 1 and the background is untouched, so there is no edge and no
    horizon; where the structure's shadow falls it is darker by exactly as much as a
    real floor would be. Light the structure adds to a glossy floor (its reflection)
    is added on top. A third, quick render of the structure alone tells floor pixels
    from structure pixels at the outlines. With the environment shown as the backdrop
    the floor is an ordinary part of the scene and none of this is needed."""
    from lumacryst.visual.scene import unveil

    parts = unveil(rs)
    if parts is not None:
        return _render_veiled(rs, parts, cam, settings, metal_mask, progress, cancelled,
                              pass_spp, preview)  # fmt: skip
    select_variant()
    import mitsuba as mi

    catcher = settings.ground != "none" and not (settings.environment
                                                 and settings.show_environment)  # fmt: skip
    share = 0.8 if catcher else 1.0
    scene = mi.load_dict(build_mitsuba_scene(rs, cam, settings, metal_mask))
    total = max(int(settings.spp), 1)

    def accumulate(scene, total, lo, hi, show=None):
        passes = max(1, math.ceil(total / pass_spp))
        acc, done = None, 0
        for k in range(passes):
            if cancelled and cancelled():
                raise RenderCancelled()
            spp = min(pass_spp, total - k * pass_spp)
            img = np.array(mi.render(scene, spp=spp, seed=k), dtype=np.float32)
            acc = img * spp if acc is None else acc + img * spp
            done += spp
            if progress:
                progress(lo + (hi - lo) * (k + 1) / passes)
            if show and k + 1 < passes:
                show(acc / done, (k + 1) / passes)
        return acc / total

    def show(channels, fraction):
        if preview is not None:
            preview(_to_srgba(channels[..., :4], settings.background, settings.background_top),
                    fraction)  # fmt: skip

    channels = accumulate(scene, total, 0.0, share, None if catcher else show)
    linear = channels[..., :4].copy()  # RGBA, then albedo (3) and normal (3)
    if settings.denoise:
        linear[..., :3] = _denoise(linear[..., :3], channels[..., 4:7], channels[..., 7:10])
    if not catcher:
        return _to_srgba(linear, settings.background, settings.background_top)

    del scene
    alone = mi.load_dict(build_mitsuba_scene(rs, cam, settings, metal_mask, structure=False))
    floor = accumulate(alone, min(total, 64), share, share + 0.12)[..., :4]
    del alone
    quick = replace(settings, max_depth=2)
    bare = mi.load_dict(build_mitsuba_scene(rs, cam, quick, metal_mask, ground=False))
    coverage = accumulate(bare, min(total, 16), share + 0.12, 1.0)[..., 3]
    return _to_srgba(_catch_shadow(linear, floor, coverage, settings.background is None),
                     settings.background, settings.background_top, catcher=True)  # fmt: skip


def _smooth(image: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(image, sigma=(sigma, sigma, 0))


def _catch_shadow(linear, floor, coverage, transparent: bool) -> np.ndarray:
    """Composite a render with a floor (see :func:`render`). Returns per pixel the
    premultiplied colour of the structure, the factor the background is multiplied
    by, the light to add on top, and the alphas the caller needs, packed as
    (H, W, 9): rgb, structure alpha, factor, added rgb, floor alpha."""
    with_structure = linear[..., :3]
    alpha_all = np.clip(linear[..., 3], 0.0, 1.0)
    structure = np.clip(coverage, 0.0, 1.0)
    structure = np.minimum(structure, alpha_all)
    on_floor = np.clip(alpha_all - structure, 0.0, 1.0)
    # the bare floor is smooth: blur it so its noise is not divided into the picture
    bare = _smooth(floor[..., :3], 2.0)
    luminance = np.array([0.2126, 0.7152, 0.0722])
    base = np.maximum(bare @ luminance, 1e-4)
    seen = alpha_all > 1e-3
    straight = np.where(seen[..., None], with_structure / np.maximum(alpha_all, 1e-3)[..., None],
                        0.0)  # fmt: skip
    factor = np.clip((straight @ luminance) / base, 0.0, 1.0)
    added = np.clip(straight - bare, 0.0, None)
    out = np.zeros((*alpha_all.shape, 9), dtype=np.float32)
    out[..., :3] = straight * structure[..., None]
    out[..., 3] = structure
    out[..., 4] = factor
    out[..., 5:8] = 0.0 if transparent else added
    out[..., 8] = on_floor
    return out


def _denoise(rgb: np.ndarray, albedo=None, normal=None) -> np.ndarray:
    """Intel Open Image Denoise, guided by albedo and normal images when given.
    Runs in HDR mode (linear radiance, highlights above 1 kept) when the binding's
    library handle lets us set the flag; otherwise LDR on colours clamped to [0, 1]."""
    oidn = _import_oidn()
    if oidn is None:
        return rgb
    try:
        set_bool = _oidn_set_bool(oidn)
        src = np.ascontiguousarray(rgb if set_bool else np.clip(rgb, 0, 1), dtype=np.float32)
        src = np.maximum(src, 0)
        out = np.zeros_like(src)
        dev = oidn.NewDevice()
        oidn.CommitDevice(dev)
        flt = oidn.NewFilter(dev, "RT")
        h, w = src.shape[:2]
        oidn.SetSharedFilterImage(flt, "color", src, oidn.FORMAT_FLOAT3, w, h)
        guides = []
        if albedo is not None and normal is not None:
            alb = np.ascontiguousarray(np.clip(albedo, 0, 1), dtype=np.float32)
            nrm = np.ascontiguousarray(np.clip(normal, -1, 1), dtype=np.float32)
            guides = [alb, nrm]  # keep references alive while the filter runs
            oidn.SetSharedFilterImage(flt, "albedo", alb, oidn.FORMAT_FLOAT3, w, h)
            oidn.SetSharedFilterImage(flt, "normal", nrm, oidn.FORMAT_FLOAT3, w, h)
        oidn.SetSharedFilterImage(flt, "output", out, oidn.FORMAT_FLOAT3, w, h)
        if set_bool:
            set_bool(flt, b"hdr", True)
        oidn.CommitFilter(flt)
        oidn.ExecuteFilter(flt)
        oidn.ReleaseFilter(flt)
        oidn.ReleaseDevice(dev)
        del guides
        return out
    except Exception as e:
        log.warning("Denoising failed, keeping the noisy image: %s", e)
        return rgb


def _import_oidn():
    """Import the ``oidn`` binding, or None. Its Linux wheel bundles ``libtbb.so.12.5``
    without the ``libtbb.so.12`` link the denoiser asks for, so we preload it; the
    loader then matches the dependency by soname."""
    try:
        import oidn

        return oidn
    except ImportError:
        return None
    except OSError:
        pass
    import ctypes
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.find_spec("oidn")
    if spec is None or not spec.submodule_search_locations or sys.platform != "linux":
        return None
    for lib in sorted(Path(spec.submodule_search_locations[0]).glob("lib.linux*/libtbb.so*")):
        try:
            ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            continue
    try:
        import oidn

        return oidn
    except (ImportError, OSError) as e:
        log.warning("Open Image Denoise is unavailable: %s", e)
        return None


def _oidn_set_bool(oidn):
    """``oidnSetFilter1b`` from the library the binding loaded (it does not wrap it)."""
    lib = getattr(oidn, "__lib_oidn", None)
    fn = getattr(lib, "oidnSetFilter1b", None) if lib is not None else None
    if fn is None:
        return None
    import ctypes

    fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
    fn.restype = None
    return fn


def _linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def _backdrop(shape, background, top) -> np.ndarray:
    """The background of every pixel, linear: flat, or a gradient from ``top`` (first
    row) to ``background`` (last row), blended in sRGB as the viewport does."""
    h, w = shape
    bottom = np.asarray(background[:3], float)
    if top is None:
        return np.broadcast_to(_srgb_to_linear(bottom), (h, w, 3))
    t = np.linspace(0.0, 1.0, h)[:, None]
    rows = (1 - t) * np.asarray(top[:3], float) + t * bottom
    return np.broadcast_to(_srgb_to_linear(rows)[:, None, :], (h, w, 3))


def _to_srgba(linear: np.ndarray, background, top=None, catcher: bool = False) -> np.ndarray:
    if catcher:
        return _composite_floor(linear, background, top)
    alpha = np.clip(linear[..., 3:4], 0.0, 1.0)
    rgb = linear[..., :3]  # Mitsuba's film output is already alpha-weighted (premultiplied)
    if background is None:
        straight = np.where(alpha > 1e-4, rgb / np.maximum(alpha, 1e-4), 0.0)
        out = np.concatenate([_linear_to_srgb(straight), alpha], axis=-1)
    else:
        bg = _backdrop(alpha.shape[:2], background, top)
        comp = rgb + (1 - alpha) * bg
        out = np.concatenate([_linear_to_srgb(comp), np.ones_like(alpha)], axis=-1)
    return np.round(out * 255).astype(np.uint8)


def _composite_floor(packed: np.ndarray, background, top=None) -> np.ndarray:
    """Put the structure and its shadow on the background (see :func:`_catch_shadow`)."""
    rgb, structure = packed[..., :3], packed[..., 3:4]
    factor, added, on_floor = packed[..., 4:5], packed[..., 5:8], packed[..., 8:9]
    if background is None:
        # a transparent picture: the shadow is black with as much alpha as it darkens
        shadow = on_floor * (1 - factor)
        alpha = np.clip(structure + shadow, 0.0, 1.0)
        straight = np.where(alpha > 1e-4, rgb / np.maximum(alpha, 1e-4), 0.0)
        out = np.concatenate([_linear_to_srgb(straight), alpha], axis=-1)
    else:
        bg = _backdrop(structure.shape[:2], background, top)
        floor = bg * factor + added
        comp = rgb + on_floor * floor + (1 - structure - on_floor) * bg
        out = np.concatenate([_linear_to_srgb(comp), np.ones_like(structure)], axis=-1)
    return np.round(out * 255).astype(np.uint8)
