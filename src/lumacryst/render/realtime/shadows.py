"""Soft shadows for the viewport (G01).

pygfx can cast shadows from a light, but only for objects drawn with one of its own
shaders: atoms and bonds here are impostors with a shader of their own, and asking
pygfx to include them raises ``Shadows not supported for AtomSpheres``. Writing a
second, shadow-map variant of the impostor shader would mean maintaining the sphere
intersection twice and feeding pygfx's light bindings by hand.

So the shadows are computed where the occlusion already is: in screen space, from
the depth buffer. For every pixel the depth buffer is marched towards the light; if
something is found standing between the pixel and the light, the pixel is in shade.
Several marches at slightly different angles, and a shade that falls off with
distance, give the soft edge — a hard shadow from a single march looks like a bug.

What this gets right is contact: an atom resting on a slab darkens the slab under it,
a cage shades its own interior, a step edge throws a shadow along the terrace. What
it cannot do is shadow something off-screen or hidden behind another object, since
the depth buffer holds only what the camera can see. For a figure where that matters
the path tracer computes the real thing; this is the interactive view's stand-in, and
it costs one pass over the pixels.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

#: How dark a fully shadowed pixel gets at strength 1. Not black: a real scene has
#: bounce light, and a pure black shadow reads as a hole in the structure.
MAX_SHADOW = 0.7
#: Steps per march and marches per pixel. Four marches fanned around the light
#: direction give a penumbra without the cost of a proper soft-shadow filter.
STEPS = 16
MARCHES = 4
#: How wide the fan is, in radians: the apparent size of the light.
SPREAD = 0.16
#: The key light, in view space, exactly as the impostor shader has it
#: (``impostors.WGSL``): upper left, towards the viewer. Keeping one copy of this
#: vector is what makes a shadow fall where the shading says the light is. It is
#: fixed in view space, so the shadows turn with the camera, as the highlights do.
KEY_LIGHT = (-0.45, 0.6, 0.66)
#: Where the key light stands for a matte solid (``Shading.frontal`` = 1): nearly beside
#: the camera. The shader mixes the two directions, and so does :func:`key_light`.
FRONTAL_LIGHT = (-0.22, 0.2, 1.0)


def key_light(frontal: float = 0.0) -> tuple[float, float, float]:
    """The key light in view space, as the impostor shader has it for this shading."""
    if frontal <= 0.0:
        return KEY_LIGHT
    mixed = (1.0 - frontal) * np.asarray(KEY_LIGHT) + frontal * np.asarray(FRONTAL_LIGHT)
    x, y, z = mixed / np.linalg.norm(mixed)
    return float(x), float(y), float(z)


WGSL = """
fn view_depth(depth: f32) -> f32 {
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
        return color;  // the background takes no shadow
    }
    let here = view_depth(depth);

    // the light direction in view space: x and y sweep the screen, z moves in depth
    let light = normalize(vec3f(u_effect.light_x, u_effect.light_y, u_effect.light_z));
    if (abs(light.x) + abs(light.y) < 1e-4) {
        return color;  // the light is behind the camera: nothing to cast across pixels
    }

    // pixels per world unit at this depth
    var per_unit = u_effect.focus;
    if (u_effect.orthographic < 0.5) {
        per_unit = u_effect.focus / max(here, 1e-6);
    }
    let reach = u_effect.reach;  // how far along the ray to look, in world units
    let dt = reach / f32(STEPS);

    var shade = 0.0;
    for (var m = 0; m < MARCHES; m = m + 1) {
        // fan the marches around the light so the edge of the shadow is soft
        let turn = SPREAD * (f32(m) / f32(MARCHES - 1) - 0.5);
        let c = cos(turn);
        let s = sin(turn);
        let dir = vec3f(light.x * c - light.y * s, light.x * s + light.y * c, light.z);
        var found = 0.0;
        for (var k = 1; k <= STEPS; k = k + 1) {
            let t = dt * f32(k);
            let along = here - dir.z * t;  // where the ray is, in depth
            let offset = vec2f(dir.x, -dir.y) * (t * per_unit);
            let at = texIndex + vec2i(offset);
            if (at.x < 0 || at.y < 0 || at.x >= i32(size.x) || at.y >= i32(size.y)) {
                break;
            }
            let d = textureLoad(depthTex, at, 0);
            if (d >= 1.0) {
                continue;  // open sky along the way
            }
            let there = view_depth(d);
            let ahead = along - there;  // positive: something stands in the light's way
            if (ahead > u_effect.bias && ahead < u_effect.thickness) {
                // nearer blockers cast a firmer shadow than distant ones
                found = max(found, 1.0 - t / reach);
            }
        }
        shade = shade + found;
    }
    shade = shade / f32(MARCHES);
    let lit = 1.0 - MAX_SHADOW * u_effect.strength * clamp(shade, 0.0, 1.0);
    return vec4f(color.rgb * lit, color.a);
}
"""


def available() -> tuple[bool, str]:
    """Whether this machine can read the depth buffer in a post pass, and why not.

    The same restriction as the occlusion pass, so the answer comes from there: one
    place decides, and the message the user sees stays consistent.
    """
    from lumacryst.render.realtime import occlusion

    ok, why = occlusion.available()
    if ok:
        return True, ""
    if "depth buffer" in why:
        return False, occlusion.no_depth_reason("Soft shadows")
    return False, why


def make_pass():
    """An :class:`~pygfx.renderers.wgpu.EffectPass` that lays shadows over the frame."""
    from pygfx.renderers.wgpu import EffectPass

    class SoftShadowPass(EffectPass):
        """Screen-space soft shadows from the depth buffer (G01)."""

        USES_DEPTH = True
        uniform_type: ClassVar[dict] = dict(
            EffectPass.uniform_type,
            strength="f4",
            reach="f4",
            thickness="f4",
            bias="f4",
            near="f4",
            far="f4",
            focus="f4",
            orthographic="f4",
            light_x="f4",
            light_y="f4",
            light_z="f4",
        )
        wgsl = (
            WGSL.replace("STEPS", str(STEPS))
            .replace("MARCHES", str(MARCHES))
            .replace("SPREAD", f"{SPREAD:.3f}")
            .replace("MAX_SHADOW", f"{MAX_SHADOW:.3f}")
        )

    return SoftShadowPass()


def light_in_view(camera, direction) -> tuple[float, float, float]:
    """A world-space light direction, as the camera sees it.

    ``direction`` points from the scene towards the light, which is how the key light
    is described everywhere else in the app. Only the rotation of the camera matters:
    a direction has no position.
    """
    view = np.asarray(camera.view_matrix, float)[:3, :3]
    world = np.asarray(direction, float)
    length = float(np.linalg.norm(world))
    if length < 1e-9:
        return 0.0, 0.0, 1.0
    seen = view @ (world / length)
    return float(seen[0]), float(seen[1]), float(seen[2])


def configure(effect, camera, strength: float = 0.5, reach: float = 6.0,
              pixel_ratio: float = 1.0, height: int = 900,
              world_direction=None, frontal: float = 0.0) -> None:  # fmt: skip
    """Point the pass at the camera and the light it is being used with.

    ``reach`` is in Å: how far a blocker may stand from a point and still shade it.
    The light is :func:`key_light` of the shading's ``frontal`` unless
    ``world_direction`` names one in world space, which is then expressed in view space.
    """
    from lumacryst.render.realtime.occlusion import depth_range

    state = camera.get_state()
    near, far = depth_range(camera)
    orthographic = float(state.get("fov", 0.0) or 0.0) < 1e-6

    if orthographic:
        world_height = float(state.get("height", 10.0) or 10.0)
        focus = height / max(world_height, 1e-6)
    else:
        fov = float(state.get("fov", 50.0))
        focus = height / (2.0 * np.tan(np.radians(fov) / 2.0))

    effect.strength = float(np.clip(strength, 0.0, 1.0))
    effect.reach = float(max(reach, 1e-3))
    # a blocker further behind than this is a different object, not a caster
    effect.thickness = float(max(reach, 1e-3) * 1.5)
    effect.bias = float(max(0.03, reach * 0.01))
    effect.near = near
    effect.far = far
    effect.focus = float(focus * pixel_ratio)
    effect.orthographic = 1.0 if orthographic else 0.0
    if world_direction is None:
        x, y, z = key_light(frontal)
    else:
        x, y, z = light_in_view(camera, world_direction)
    effect.light_x = x
    effect.light_y = y
    effect.light_z = z


def apply_to(renderer, camera, strength: float, reach: float = 6.0,
             pixel_ratio: float = 1.0, height: int = 900,
             world_direction=None, frontal: float = 0.0):  # fmt: skip
    """Add, update or remove the shadow pass on a renderer. Returns the pass.

    The pass goes on after the occlusion pass when both are on: occlusion is about
    how much sky a point can see, shadows about one light, and applying them in that
    order keeps a shadowed crevice from going black.
    """
    existing = [p for p in renderer.effect_passes if type(p).__name__ == "SoftShadowPass"]
    if strength > 0 and not available()[0]:
        strength = 0.0
    if strength <= 0:
        if existing:
            renderer.effect_passes = tuple(p for p in renderer.effect_passes if p not in existing)
        return None
    effect = existing[0] if existing else make_pass()
    configure(effect, camera, strength, reach, pixel_ratio, height, world_direction,
              frontal)  # fmt: skip
    if not existing:
        renderer.effect_passes = (*renderer.effect_passes, effect)
    return effect


def shadow_from_depth(depth: np.ndarray, near: float, far: float, light,
                      focus: float, reach: float, bias: float = 0.05,
                      thickness: float | None = None,
                      orthographic: bool = True) -> np.ndarray:  # fmt: skip
    """The same arithmetic as :data:`WGSL`, in NumPy, for one depth buffer.

    The WGSL above cannot run where there is no GPU that can read a depth texture in
    a post pass — CI, for one — so the algorithm is written twice and the tests check
    this one. Keep them in step: a change to the shader belongs here too.

    ``light``: the direction towards the light, in view space (x, y to the right and
    up the screen, z towards the camera). Returns the shadowed fraction per pixel,
    0 (lit) to 1 (fully shaded).
    """
    depth = np.asarray(depth, dtype=np.float64)
    height, width = depth.shape
    thickness = reach * 1.5 if thickness is None else thickness
    light = np.asarray(light, dtype=np.float64)
    norm = float(np.linalg.norm(light))
    if norm < 1e-9 or abs(light[0]) + abs(light[1]) < 1e-4:
        return np.zeros_like(depth)
    light = light / norm

    def to_view(d: np.ndarray) -> np.ndarray:
        if orthographic:
            return near + d * (far - near)
        return (near * far) / np.maximum(far - d * (far - near), 1e-8)

    here = to_view(depth)
    drawn = depth < 1.0
    ys, xs = np.mgrid[0:height, 0:width]
    shade = np.zeros_like(depth)
    for m in range(MARCHES):
        turn = SPREAD * (m / max(MARCHES - 1, 1) - 0.5)
        c, s = np.cos(turn), np.sin(turn)
        dir_x = light[0] * c - light[1] * s
        dir_y = light[0] * s + light[1] * c
        found = np.zeros_like(depth)
        for k in range(1, STEPS + 1):
            t = reach * k / STEPS
            per_unit = focus if orthographic else focus / np.maximum(here, 1e-6)
            at_x = (xs + dir_x * t * per_unit).astype(np.int64)
            at_y = (ys - dir_y * t * per_unit).astype(np.int64)
            inside = (at_x >= 0) & (at_x < width) & (at_y >= 0) & (at_y < height)
            sx = np.clip(at_x, 0, width - 1)
            sy = np.clip(at_y, 0, height - 1)
            there = here[sy, sx]
            solid = depth[sy, sx] < 1.0
            along = here - light[2] * t
            ahead = along - there
            blocks = inside & solid & (ahead > bias) & (ahead < thickness)
            found = np.where(blocks, np.maximum(found, 1.0 - t / reach), found)
        shade += found
    return np.where(drawn, np.clip(shade / MARCHES, 0.0, 1.0), 0.0)
