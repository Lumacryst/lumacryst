"""Soft shadows in the viewport (G01).

There is no depth-capable GPU in CI, so the shader's arithmetic is checked through
:func:`shadows.shadow_from_depth`, the NumPy twin of the WGSL, on depth buffers whose
geometry is known. The two must stay in step.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pygfx")

from lumacryst.render.realtime import shadows

NEAR, FAR = 1.0, 11.0
FOCUS = 8.0  # pixels per Å, orthographic


def _scene_with_a_block() -> np.ndarray:
    """A flat floor with a slab standing in front of it, as depth values."""
    depth = np.full((64, 64), (7.0 - NEAR) / (FAR - NEAR))  # floor at 7 Å
    depth[26:38, 26:38] = (4.0 - NEAR) / (FAR - NEAR)  # slab at 4 Å
    return depth


def test_a_block_shades_the_floor_away_from_the_light() -> None:
    depth = _scene_with_a_block()
    # light from the upper right of the screen, tilted towards the camera
    shade = shadows.shadow_from_depth(depth, NEAR, FAR, (0.7, 0.7, 0.14), FOCUS, reach=6.0)
    assert shade.max() > 0.5, "the slab cast nothing"
    away = float(shade[42:50, 16:24].mean())  # down and to the left: the shadow side
    towards = float(shade[14:22, 42:50].mean())  # up and to the right: the lit side
    assert away > 0.4
    assert towards < 0.05, "the lit side of the slab must not be shaded"


def test_an_empty_floor_casts_nothing() -> None:
    flat = np.full((48, 48), 0.5)
    shade = shadows.shadow_from_depth(flat, NEAR, FAR, (0.7, 0.7, 0.14), FOCUS, reach=6.0)
    assert shade.max() == 0.0


def test_the_background_takes_no_shadow() -> None:
    depth = _scene_with_a_block()
    depth[:8, :] = 1.0  # nothing drawn along the top
    shade = shadows.shadow_from_depth(depth, NEAR, FAR, (0.7, 0.7, 0.14), FOCUS, reach=6.0)
    assert shade[:8, :].max() == 0.0


def test_a_light_down_the_view_axis_casts_nothing_across_the_screen() -> None:
    """With the light behind the camera there is no direction to march in."""
    depth = _scene_with_a_block()
    shade = shadows.shadow_from_depth(depth, NEAR, FAR, (0.0, 0.0, 1.0), FOCUS, reach=6.0)
    assert shade.max() == 0.0


def test_the_shadow_fades_with_distance_from_the_blocker() -> None:
    depth = _scene_with_a_block()
    shade = shadows.shadow_from_depth(depth, NEAR, FAR, (0.7, 0.7, 0.14), FOCUS, reach=6.0)
    near_edge = float(shade[40:43, 22:25].mean())
    far_away = float(shade[56:60, 4:8].mean())
    assert near_edge > far_away


def test_reach_bounds_how_far_a_shadow_falls() -> None:
    depth = _scene_with_a_block()
    short = shadows.shadow_from_depth(depth, NEAR, FAR, (0.7, 0.7, 0.14), FOCUS, reach=1.0)
    long = shadows.shadow_from_depth(depth, NEAR, FAR, (0.7, 0.7, 0.14), FOCUS, reach=6.0)
    assert long.sum() > short.sum()


def test_the_shade_is_bounded() -> None:
    depth = _scene_with_a_block()
    shade = shadows.shadow_from_depth(depth, NEAR, FAR, (0.7, 0.7, 0.14), FOCUS, reach=6.0)
    assert shade.min() >= 0.0 and shade.max() <= 1.0


def test_the_key_light_matches_the_impostor_shader() -> None:
    """The shadow must fall where the shading says the light is."""
    from lumacryst.render.realtime import impostors

    for light in (shadows.KEY_LIGHT, shadows.FRONTAL_LIGHT):  # the shader mixes the two
        x, y, z = light
        expected = f"vec3<f32>({x}, {y}, {z})"
        assert expected in impostors._COMMON_WGSL, "the shadow light has drifted from the shading"
    assert shadows.key_light(0.0) == shadows.KEY_LIGHT
    towards = np.asarray(shadows.FRONTAL_LIGHT) / np.linalg.norm(shadows.FRONTAL_LIGHT)
    assert np.allclose(shadows.key_light(1.0), towards)


def test_a_world_direction_is_expressed_in_view_space() -> None:
    import pygfx as gfx

    camera = gfx.PerspectiveCamera(50)
    camera.local.position = (0, 0, 10)
    camera.look_at((0, 0, 0))
    straight = shadows.light_in_view(camera, (0, 0, 1))  # towards the camera
    assert straight[2] == pytest.approx(1.0, abs=1e-5)
    up = shadows.light_in_view(camera, (0, 1, 0))
    assert up[1] == pytest.approx(1.0, abs=1e-5)
    assert shadows.light_in_view(camera, (0, 0, 0)) == (0.0, 0.0, 1.0)


def test_the_pass_is_skipped_with_a_reason_where_depth_cannot_be_read() -> None:
    import pygfx as gfx
    from rendercanvas.offscreen import RenderCanvas

    from lumacryst.render.realtime import gpu

    gpu.configure(False)
    renderer = gfx.renderers.WgpuRenderer(RenderCanvas(size=(32, 32), pixel_ratio=1))
    camera = gfx.PerspectiveCamera(50)
    camera.local.position = (0, 0, 8)
    camera.look_at((0, 0, 0))

    usable, why = shadows.available()
    effect = shadows.apply_to(renderer, camera, strength=0.6, reach=6.0, height=32)
    if usable:
        assert effect is not None
        assert any(type(p).__name__ == "SoftShadowPass" for p in renderer.effect_passes)
        assert shadows.apply_to(renderer, camera, strength=0.0) is None
        assert not any(type(p).__name__ == "SoftShadowPass" for p in renderer.effect_passes)
    else:
        assert effect is None, "the pass must not be attached where it cannot run"
        assert "Soft shadows" in why and "depth buffer" in why
        assert not any(type(p).__name__ == "SoftShadowPass" for p in renderer.effect_passes)


def test_pygfx_cannot_shadow_the_impostors_which_is_why_this_module_exists() -> None:
    """The reason for a screen-space pass, recorded so a change of pygfx shows up here.

    If this ever stops raising, pygfx has learned to include a custom shader in its
    shadow maps and real shadow maps become an option worth taking.
    """
    import pygfx as gfx
    from rendercanvas.offscreen import RenderCanvas

    from lumacryst.render.realtime import gpu
    from lumacryst.render.realtime.impostors import AtomSpheres

    gpu.configure(False)
    canvas = RenderCanvas(size=(32, 32), pixel_ratio=1)
    renderer = gfx.renderers.WgpuRenderer(canvas)
    scene = gfx.Scene()
    atoms = AtomSpheres(
        np.zeros((1, 3), np.float32),
        np.ones(1, np.float32),
        np.array([[0.8, 0.3, 0.2, 1.0]], np.float32),
    )
    atoms.cast_shadow = True
    scene.add(atoms)
    light = gfx.DirectionalLight("#ffffff", 2.0)
    light.local.position = (0, 5, 5)
    light.cast_shadow = True
    scene.add(light)
    camera = gfx.PerspectiveCamera(50)
    camera.local.position = (0, 0, 6)
    camera.look_at((0, 0, 0))
    with pytest.raises(Exception, match=r"[Ss]hadow"):
        renderer.render(scene, camera)


def test_the_style_carries_the_shadows_into_a_saved_picture() -> None:
    from lumacryst.visual.build import Style, remembered

    style = Style(shadows=0.4, shadow_reach=7.5)
    kept = remembered(style)
    assert kept["shadows"] == pytest.approx(0.4)
    assert kept["shadow_reach"] == pytest.approx(7.5)


@pytest.mark.parametrize("module", ["occlusion", "shadows"])
def test_every_uniform_the_shader_reads_is_declared(module: str) -> None:
    """The shader and the uniform struct must agree (G01).

    No GPU here can compile a pass that reads the depth buffer, so the mistake that
    would otherwise only show as a shader-compile error on the user's machine —
    reading ``u_effect.something`` that the struct has no field for — is caught here.
    """
    import re

    from lumacryst.render.realtime import occlusion
    from lumacryst.render.realtime import shadows as soft

    chosen = occlusion if module == "occlusion" else soft
    effect_pass = chosen.make_pass()
    code = type(effect_pass).wgsl
    assert code.count("{") == code.count("}"), "unbalanced braces"
    declared = set(type(effect_pass).uniform_type)
    used = set(re.findall(r"u_effect\.(\w+)", code))
    assert used <= declared, f"not declared: {sorted(used - declared)}"
    for placeholder in ("STEPS", "MARCHES", "SPREAD", "MAX_SHADOW", "RINGS", "TAPS",
                        "MAX_DARKENING"):  # fmt: skip
        assert placeholder not in code, f"{placeholder} was never substituted"
