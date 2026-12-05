import json

import pytest

from lumacryst.core import diagnostics as d


def test_package_versions_reports_missing_as_none():
    v = d.package_versions(("numpy", "definitely-not-a-real-package-xyz"))
    assert v["numpy"]
    assert v["definitely-not-a-real-package-xyz"] is None


def test_collect_without_gpu_and_format():
    info = d.collect(include_gpu=False)
    text = d.format_markdown(info)
    assert info.lumacryst_version in text
    assert "- Python:" in text
    assert "not probed" in text
    json.dumps(info.to_dict())  # serializable


def test_gpu_probe_never_raises():
    result = d.probe_gpu(timeout=60)
    assert isinstance(result, dict) and "ok" in result
    if result["ok"]:
        assert isinstance(result["adapters"], list)


def test_gpu_probe_timeout_is_reported():
    assert "timed out" in d.probe_gpu(timeout=0.001)["error"]


def test_hard_exit_returns_the_code():
    import subprocess
    import sys

    code = "from lumacryst.core.exit import hard_exit; print('bye', flush=True); hard_exit(7)"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 7 and p.stdout.strip() == "bye"


# ------------------------------------------------- Q03: does it actually draw?
def test_the_self_test_draws_a_frame_it_can_check() -> None:
    """Listing adapters says what the driver claims; this says whether a frame came."""
    pytest.importorskip("pygfx")
    from lumacryst.render.realtime import selftest

    result = selftest.run()
    assert result.ok, result.why
    assert result.coverage > selftest.MIN_COVERAGE
    assert result.seconds > 0
    assert "drew a test frame" in result.describe()
    assert result.backend


def test_the_test_scene_has_a_known_answer() -> None:
    pytest.importorskip("pygfx")
    from lumacryst.render.realtime import selftest

    scene = selftest.scene()
    assert scene.n_spheres == 2
    assert scene.camera is not None
    assert scene.background == selftest.BACKGROUND


def test_a_blank_frame_is_reported_as_a_failure(monkeypatch) -> None:
    """The failure that brings people to the bug tracker: the adapter looks fine and
    the window is black."""
    pytest.importorskip("pygfx")
    import numpy as np

    from lumacryst.render.realtime import selftest, view

    monkeypatch.setattr(
        view, "render_image", lambda *a, **k: np.full((72, 96, 4), 255, dtype=np.uint8)
    )
    result = selftest.run()
    assert not result.ok
    assert "blank" in result.why


def test_a_renderer_that_raises_is_reported_not_raised(monkeypatch) -> None:
    pytest.importorskip("pygfx")
    from lumacryst.render.realtime import selftest, view

    def boom(*a, **k):
        raise RuntimeError("device lost")

    monkeypatch.setattr(view, "render_image", boom)
    result = selftest.run()
    assert not result.ok
    assert "device lost" in result.why
    assert "could not draw" in result.describe()
