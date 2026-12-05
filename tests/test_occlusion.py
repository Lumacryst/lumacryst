"""Ambient occlusion in the viewport (G01)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("pygfx")

from lumacryst.render.realtime import occlusion

NEAR, FAR = 1.0, 11.0


def _depth(distance) -> np.ndarray:
    """A world distance as the orthographic depth the shader would read."""
    return (np.asarray(distance, float) - NEAR) / (FAR - NEAR)


def test_a_crevice_is_darkened_and_a_flat_face_is_not():
    """The arithmetic of the shader, run on depth buffers whose shape is known.

    There is no GPU in CI, so the algorithm is checked here rather than by looking
    at a picture; :func:`occlusion.occlusion_from_depth` is the same arithmetic.
    """
    h = w = 64

    flat = occlusion.occlusion_from_depth(_depth(np.full((h, w), 5.0)), NEAR, FAR, 8, 1.0)
    assert flat.max() == 0.0, "a flat face has nothing to shade it"

    # a V-shaped groove: deepest in the middle of the picture
    across = np.abs(np.arange(w) - w / 2) / (w / 2)
    groove = np.repeat((5.0 + (1 - across))[None, :], h, axis=0)
    shaded = occlusion.occlusion_from_depth(_depth(groove), NEAR, FAR, 8, 1.0)
    assert shaded[:, w // 2].mean() > 3 * shaded[:, 2].mean()
    assert shaded.max() <= 1.0

    # a step: the lower side is shaded near the edge, the upper side is not
    step = np.where(np.arange(w) < w // 2, 5.0, 6.0)
    edge = occlusion.occlusion_from_depth(_depth(np.repeat(step[None, :], h, 0)), NEAR, FAR, 8, 1.0)
    assert edge[:, w // 2 + 2].mean() > 0
    assert edge[:, w // 2 - 2].mean() == 0
    assert edge[:, -2].mean() == 0, "far from the edge there is nothing to shade"

    # where nothing was drawn, nothing is darkened
    assert occlusion.occlusion_from_depth(np.ones((h, w)), NEAR, FAR, 8, 1.0).max() == 0.0

    # a wider reach shades more of the groove
    wide = occlusion.occlusion_from_depth(_depth(groove), NEAR, FAR, 8, 4.0)
    assert wide.mean() > shaded.mean()


def test_depth_range_is_read_from_the_projection():
    """A camera's own depth_range is often None: the projection is the honest source."""
    import pygfx as gfx

    near, far = occlusion.depth_range(gfx.PerspectiveCamera(50, 4 / 3, depth_range=(0.5, 250.0)))
    assert (near, far) == pytest.approx((0.5, 250.0), rel=1e-6)

    near, far = occlusion.depth_range(gfx.OrthographicCamera(10, 7.5, depth_range=(1.0, 60.0)))
    assert (near, far) == pytest.approx((1.0, 60.0), rel=1e-6)

    automatic = gfx.PerspectiveCamera(50, 4 / 3)  # works its own range out
    assert automatic.depth_range is None
    near, far = occlusion.depth_range(automatic)
    assert 0 < near < far


def test_the_pass_is_added_and_removed_or_skipped_with_a_reason():
    import pygfx as gfx
    from rendercanvas.offscreen import RenderCanvas

    from lumacryst.render.realtime import gpu

    gpu.configure(False)
    renderer = gfx.renderers.WgpuRenderer(RenderCanvas(size=(64, 48), pixel_ratio=1))
    camera = gfx.PerspectiveCamera(50, 4 / 3, depth_range=(0.5, 100.0))
    before = len(renderer.effect_passes)

    usable, why = occlusion.available()
    assert isinstance(usable, bool)
    effect = occlusion.apply_to(renderer, camera, strength=0.7, radius=2.5, height=48)
    if not usable:
        # a machine without a GPU backend says why rather than failing mid-frame
        assert why and "occlusion" in why.lower()
        assert effect is None and len(renderer.effect_passes) == before
        return

    assert effect is not None
    assert len(renderer.effect_passes) == before + 1
    assert effect.strength == pytest.approx(0.7)
    assert effect.near == pytest.approx(0.5) and effect.far == pytest.approx(100.0)

    again = occlusion.apply_to(renderer, camera, strength=0.3, radius=1.0, height=48)
    assert again is effect, "the same pass is kept and updated"
    assert len(renderer.effect_passes) == before + 1
    assert effect.strength == pytest.approx(0.3)

    assert occlusion.apply_to(renderer, camera, strength=0.0) is None
    assert len(renderer.effect_passes) == before


def test_a_saved_picture_can_carry_it():
    """``render_image`` takes the same settings, so a saved picture matches the window."""
    from ase.build import bulk

    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.render.realtime.view import render_image
    from lumacryst.visual.build import Style, build_scene

    structure = Structure.from_ase(bulk("Cu", cubic=True) * (2, 2, 2))
    scene = build_scene(DataCollection(structure=structure, bonds=detect_bonds(structure)), Style())
    image = render_image(scene, size=(96, 72), ambient_occlusion=0.8, ao_radius=2.0)
    assert image.shape == (72, 96, 4)
    assert image[..., :3].std() > 1  # something was drawn, with or without the shading
