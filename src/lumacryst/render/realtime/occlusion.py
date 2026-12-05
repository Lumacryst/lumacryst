"""Ambient occlusion for the viewport (G01).

Light does not reach into a crevice as well as it reaches a ridge. Drawing that
makes a structure readable: the gap between two shells of atoms, the channel through
a zeolite, the step edge on a slab all come forward without any change of colour.

This is screen-space occlusion from the depth buffer. For every pixel the depth is
compared with a ring of neighbours; where the neighbours sit in front of it, the
pixel is in a hollow and is darkened. The sampling radius is given in Å and
converted to pixels per pixel, using the camera's own projection, so a crevice looks
the same whether the camera is near or far, and two structures at different scales
get the same treatment.

The path tracer needs none of this: it computes where the light actually goes.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

#: How dark the deepest crevice gets at strength 1.
MAX_DARKENING = 0.85
#: Taps per ring and rings per sample: 12 taps is enough for the smooth, low-frequency
#: occlusion a structure needs, and it costs little on a software adapter.
TAPS = 12
RINGS = 2

WGSL = """
fn view_depth(depth: f32) -> f32 {
    // the distance in front of the camera that a depth value stands for
    let near = u_effect.near;
    let far = u_effect.far;
    if (u_effect.orthographic > 0.5) {
        return near + depth * (far - near);
    }
    return (near * far) / max(far - depth * (far - near), 1e-8);
}

@fragment
fn fs_main(varyings: Varyings) -> @location(0) vec4<f32> {
    let color = textureSample(colorTex, texSampler, varyings.texCoord);
    let size = vec2f(textureDimensions(depthTex));

    let texIndex = vec2i(varyings.position.xy);
    let depth = textureLoad(depthTex, texIndex, 0);
    if (depth >= 1.0) {
        return color;  // nothing was drawn here
    }
    let here = view_depth(depth);

    // the sampling radius in pixels: a fixed size in world units, projected
    var radius = u_effect.radius_px;
    if (u_effect.orthographic < 0.5) {
        radius = u_effect.radius_px * (u_effect.focus / max(here, 1e-6));
    }
    radius = clamp(radius, 1.5, 96.0);

    let golden = 2.39996323;
    var occlusion = 0.0;
    var weight = 0.0;
    for (var ring = 1; ring <= RINGS; ring = ring + 1) {
        let r = radius * f32(ring) / f32(RINGS);
        for (var k = 0; k < TAPS; k = k + 1) {
            let angle = golden * f32(k + ring * TAPS);
            let at = texIndex + vec2i(vec2f(cos(angle), sin(angle)) * r);
            if (at.x < 0 || at.y < 0 || at.x >= i32(size.x) || at.y >= i32(size.y)) {
                continue;
            }
            weight = weight + 1.0;
            let d = textureLoad(depthTex, at, 0);
            if (d >= 1.0) {
                continue;  // the background occludes nothing
            }
            // how far in front of this pixel the neighbour is, in world units
            let ahead = here - view_depth(d);
            if (ahead > u_effect.bias) {
                // a neighbour just in front shades; one far in front is another
                // object altogether and is ignored, so silhouettes stay clean
                let shade = 1.0 - (ahead - u_effect.bias) / u_effect.reach;
                occlusion = occlusion + clamp(shade, 0.0, 1.0);
            }
        }
    }
    if (weight <= 0.0) {
        return color;
    }
    let lit = 1.0 - MAX_DARKENING * u_effect.strength * (occlusion / weight);
    return vec4f(color.rgb * clamp(lit, 0.0, 1.0), color.a);
}
"""


_AVAILABLE: tuple[bool, str] | None = None


def no_depth_reason(subject: str) -> str:
    """Why a depth-reading pass cannot run here, in words for the status bar.

    Shared with :mod:`lumacryst.render.realtime.shadows`, which has the same
    requirement, so the user is told the same thing about both.
    """
    return (
        f"{subject} needs a graphics backend that can read the depth buffer. This "
        "machine is using the OpenGL fallback, which cannot; the rest of the view is "
        "unaffected, and a path-traced render computes the real thing."
    )


def available() -> tuple[bool, str]:
    """Whether this machine can do screen-space occlusion, and why not if it cannot.

    Reading the depth buffer in a post-processing pass is not supported when wgpu
    falls back to OpenGL, which is what happens on a machine with no usable GPU
    driver (and in CI). Everything else about the view works there, so this is
    reported and switched off rather than allowed to fail mid-frame.
    """
    global _AVAILABLE
    if _AVAILABLE is None:
        try:
            import wgpu

            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            backend = str(adapter.info.get("backend_type", ""))
            if backend.lower() == "opengl":
                _AVAILABLE = (False, no_depth_reason("Ambient occlusion"))
            else:
                _AVAILABLE = (True, "")
        except Exception as e:  # pragma: no cover - no graphics at all
            _AVAILABLE = (False, f"No graphics adapter to ask ({e}).")
    return _AVAILABLE


def make_pass():
    """An :class:`~pygfx.renderers.wgpu.EffectPass` that darkens the crevices.

    Built here rather than at import time so that nothing in this module needs a GPU
    until a view asks for one.
    """
    from pygfx.renderers.wgpu import EffectPass

    class AmbientOcclusionPass(EffectPass):
        """Screen-space ambient occlusion from the depth buffer (G01)."""

        USES_DEPTH = True
        uniform_type: ClassVar[dict] = dict(  # the shape pygfx builds the uniform from
            EffectPass.uniform_type,
            strength="f4",
            radius_px="f4",
            reach="f4",
            bias="f4",
            near="f4",
            far="f4",
            focus="f4",
            orthographic="f4",
        )
        wgsl = (
            WGSL.replace("RINGS", str(RINGS))
            .replace("TAPS", str(TAPS))
            .replace("MAX_DARKENING", f"{MAX_DARKENING:.3f}")
        )

    return AmbientOcclusionPass()


def depth_range(camera) -> tuple[float, float]:
    """What depths 0 and 1 mean in front of this camera, in world units.

    A camera's own ``depth_range`` is often None, meaning it works the range out from
    what it is looking at, so the honest place to read it is the projection the
    shader will actually see: undo it for the near and far planes.
    """
    inverse = np.linalg.inv(np.asarray(camera.projection_matrix, float))
    out = []
    for depth in (0.0, 1.0):
        point = inverse @ np.array([0.0, 0.0, depth, 1.0])
        out.append(float(-point[2] / point[3]))
    near, far = out
    if not np.isfinite(near) or not np.isfinite(far) or far <= near:
        return 0.1, 1000.0
    return near, far


def configure(effect, camera, radius: float = 2.5, strength: float = 0.6,
              pixel_ratio: float = 1.0, height: int = 900) -> None:  # fmt: skip
    """Point the pass at the camera it is being used with.

    ``radius`` is in Å: how far from a point a neighbour may be and still shade it.
    """
    state = camera.get_state()
    near, far = depth_range(camera)
    orthographic = float(state.get("fov", 0.0) or 0.0) < 1e-6

    if orthographic:
        # with no perspective, Å map to pixels by the height of the view
        world_height = float(state.get("height", 10.0) or 10.0)
        per_angstrom = height / max(world_height, 1e-6)
        radius_px = radius * per_angstrom
        focus = 1.0
    else:
        fov = float(state.get("fov", 50.0))
        # pixels per Å at one unit of depth; the shader divides by the depth
        focus = height / (2.0 * np.tan(np.radians(fov) / 2.0))
        radius_px = radius

    effect.strength = float(np.clip(strength, 0.0, 1.0))
    effect.radius_px = float(radius_px * pixel_ratio)
    effect.reach = float(max(radius, 1e-3) * 2.0)
    effect.bias = float(max(0.02, radius * 0.02))
    effect.near = near
    effect.far = far
    effect.focus = float(focus * pixel_ratio)
    effect.orthographic = 1.0 if orthographic else 0.0


def apply_to(renderer, camera, strength: float, radius: float = 2.5,
             pixel_ratio: float = 1.0, height: int = 900):  # fmt: skip
    """Add, update or remove the occlusion pass on a renderer. Returns the pass."""
    existing = [p for p in renderer.effect_passes if type(p).__name__ == "AmbientOcclusionPass"]
    if strength > 0 and not available()[0]:
        strength = 0.0
    if strength <= 0:
        if existing:
            renderer.effect_passes = tuple(p for p in renderer.effect_passes if p not in existing)
        return None
    effect = existing[0] if existing else make_pass()
    configure(effect, camera, radius, strength, pixel_ratio, height)
    if not existing:
        renderer.effect_passes = (*renderer.effect_passes, effect)
    return effect


def occlusion_from_depth(depth: np.ndarray, near: float, far: float, radius_px: float,
                         reach: float, bias: float = 0.05,
                         orthographic: bool = True) -> np.ndarray:  # fmt: skip
    """The same arithmetic as :data:`WGSL`, in NumPy, for one depth buffer.

    This is not used to draw anything: a shader cannot be run where there is no GPU
    to run it on (CI included), so this is how the algorithm is tested and read. It
    takes the depth buffer as the shader sees it — 0 at the near plane, 1 at the far
    one — and returns the occlusion of each pixel, from 0 (open) to 1 (buried).
    """
    depth = np.asarray(depth, float)
    drawn = depth < 1.0
    if orthographic:
        view = near + depth * (far - near)
    else:
        view = (near * far) / np.maximum(far - depth * (far - near), 1e-8)

    occlusion = np.zeros_like(depth)
    weight = np.zeros_like(depth)
    golden = 2.39996323
    height, width = depth.shape
    rows, cols = np.mgrid[0:height, 0:width]
    for ring in range(1, RINGS + 1):
        r = radius_px * ring / RINGS
        for k in range(TAPS):
            angle = golden * (k + ring * TAPS)
            dy, dx = int(np.sin(angle) * r), int(np.cos(angle) * r)
            at_r, at_c = rows + dy, cols + dx
            inside = (at_r >= 0) & (at_r < height) & (at_c >= 0) & (at_c < width)
            at_r = np.clip(at_r, 0, height - 1)
            at_c = np.clip(at_c, 0, width - 1)
            weight += inside
            neighbour = view[at_r, at_c]
            ahead = view - neighbour
            shade = np.clip(1.0 - (ahead - bias) / reach, 0.0, 1.0)
            counts = inside & (ahead > bias) & (depth[at_r, at_c] < 1.0)
            occlusion += np.where(counts, shade, 0.0)
    out = np.divide(occlusion, weight, out=np.zeros_like(occlusion), where=weight > 0)
    return np.where(drawn, out, 0.0)
