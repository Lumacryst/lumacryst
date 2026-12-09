"""Helper processes, in an ordinary install and as a packaged app starts them.

In an installer there is no ``python``: ``sys.executable`` is the application. The
first users' Path Trace opened a second window and said "File not found:
lumacryst.render.pathtrace.process". ``LUMACRYST_CHILD_COMMAND`` makes these tests
start children the packaged way, through the application's own entry point."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys

import pytest

from lumacryst.core import child

PACKAGED = json.dumps([sys.executable, "-m", "lumacryst"])


def test_a_real_interpreter_runs_a_module_directly(monkeypatch):
    monkeypatch.delenv(child.COMMAND_ENV, raising=False)
    assert not child.packaged() and child.launcher() is None
    assert child.command("lumacryst.core.gpu_probe", "x") == [
        sys.executable, "-m", "lumacryst.core.gpu_probe", "x",
    ]  # fmt: skip


def test_a_packaged_app_asks_its_own_launcher(monkeypatch):
    monkeypatch.setattr(sys, "executable", "/usr/bin/lumacryst")
    monkeypatch.delenv(child.COMMAND_ENV, raising=False)
    assert child.packaged()
    assert child.command("lumacryst.core.gpu_probe", "x") == [
        "/usr/bin/lumacryst", child.CHILD_FLAG, "lumacryst.core.gpu_probe", "x",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "executable", r"C:\Program Files\LumaCryst\LumaCryst.exe")
    assert child.packaged()
    monkeypatch.setattr(sys, "executable", r"C:\Python313\pythonw.exe")
    assert not child.packaged()


def test_dispatch_leaves_an_ordinary_start_alone_and_refuses_foreign_modules():
    assert child.dispatch(["lumacryst", "structure.cif", "--safe-mode"]) is None
    assert child.dispatch(["lumacryst", child.CHILD_FLAG]) == 2
    assert child.dispatch(["lumacryst", child.CHILD_FLAG, "os"]) == 2


def test_the_entry_point_runs_a_helper_and_opens_no_window(tmp_path):
    """`LumaCryst --lumacryst-child module args`: the module runs, Qt is never loaded."""
    result = tmp_path / "gpu.json"
    code = (
        "import sys, runpy\n"
        f"sys.argv = ['lumacryst', {child.CHILD_FLAG!r}, 'lumacryst.core.gpu_probe', "
        f"{str(result)!r}]\n"
        "try:\n    runpy.run_module('lumacryst', run_name='__main__')\n"
        "except SystemExit as e:\n    assert not e.code, e.code\n"
        "assert not any(m.startswith('PySide6') for m in sys.modules), 'Qt was imported'\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "ok" in json.loads(result.read_text(encoding="utf-8"))


@pytest.mark.parametrize("packaged", [False, True], ids=["interpreter", "packaged"])
def test_the_graphics_probe_answers_either_way(monkeypatch, packaged):
    from lumacryst.core import diagnostics

    if packaged:
        monkeypatch.setenv(child.COMMAND_ENV, PACKAGED)
    else:
        monkeypatch.delenv(child.COMMAND_ENV, raising=False)
    answer = diagnostics.probe_gpu(timeout=120)
    assert "ok" in answer and "timed out" not in answer.get("error", "")


def test_a_packaged_app_does_not_start_an_interpreter_for_the_space_group(monkeypatch):
    from lumacryst.analysis import symmetry

    monkeypatch.setenv(child.COMMAND_ENV, PACKAGED)
    assert not symmetry._can_spawn()
    monkeypatch.delenv(child.COMMAND_ENV)
    assert symmetry._can_spawn()


@pytest.mark.skipif(importlib.util.find_spec("mitsuba") is None, reason="needs Mitsuba")
@pytest.mark.parametrize("packaged", [False, True], ids=["interpreter", "packaged"])
def test_a_render_comes_back_from_the_helper_either_way(monkeypatch, packaged):
    from ase.build import molecule

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.render.pathtrace import mitsuba_backend as mb
    from lumacryst.render.pathtrace.process import render_in_process
    from lumacryst.render.realtime.view import camera_for, view_camera
    from lumacryst.visual.build import Style, build_scene

    if packaged:
        monkeypatch.setenv(child.COMMAND_ENV, PACKAGED)
    else:
        monkeypatch.delenv(child.COMMAND_ENV, raising=False)
    scene = build_scene(DataCollection(structure=Structure.from_ase(molecule("H2O"))), Style())
    size = (32, 24)
    camera = view_camera(camera_for(scene, size), size)
    seen = []
    image = render_in_process(
        scene, camera, mb.PathTraceSettings(size=size, spp=4, denoise=False), progress=seen.append
    )
    assert image.shape == (24, 32, 4) and seen and seen[-1] == pytest.approx(1.0)
