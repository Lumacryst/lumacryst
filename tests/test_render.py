"""Real-time renderer tests. Skipped when pygfx is not installed or no GPU adapter
(hardware or software) is available."""

import numpy as np
import pytest

pytest.importorskip("pygfx")
wgpu = pytest.importorskip("wgpu")

from ase.build import bulk, molecule  # noqa: E402

from lumacryst.analysis.bonding import detect_bonds  # noqa: E402
from lumacryst.core.data import DataCollection, Structure  # noqa: E402
from lumacryst.visual.build import Style, build_scene  # noqa: E402


def _has_adapter() -> bool:
    try:
        return wgpu.gpu.request_adapter_sync() is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_adapter(), reason="no GPU adapter available")


def scene_of(atoms, **style):
    s = Structure.from_ase(atoms)
    return build_scene(DataCollection(structure=s, bonds=detect_bonds(s)), Style(**style))


@pytest.fixture(scope="module")
def render():
    from lumacryst.render.realtime.view import render_image

    return render_image


def test_renders_atoms_in_element_colours(render):
    img = render(scene_of(molecule("H2O"), show_cell=False), size=(320, 240))
    assert img.shape == (240, 320, 4) and img.dtype == np.uint8
    rgb = img[..., :3].astype(int)
    background = np.all(rgb > 250, axis=-1)
    assert 0.02 < 1 - background.mean() < 0.9  # something drawn, not everything
    red = (rgb[..., 0] > 150) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)
    assert red.sum() > 50  # the oxygen atom


def test_styles_differ(render):
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    a = render(scene_of(atoms, mode="ball-and-stick"), size=(200, 150))
    b = render(scene_of(atoms, mode="space-filling"), size=(200, 150))
    filled = lambda im: (im[..., :3].astype(int).sum(-1) < 700).mean()  # noqa: E731
    assert filled(b) > filled(a)


def test_transparent_background(render):
    img = render(scene_of(molecule("CH4"), show_cell=False), size=(200, 150), transparent=True)
    assert img[0, 0, 3] == 0 and img[75, 100, 3] == 255


def test_high_resolution(render):
    img = render(scene_of(molecule("CH4")), size=(1600, 1200))
    assert img.shape[:2] == (1200, 1600)
