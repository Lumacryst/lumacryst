"""A file on slow storage is read once, and a slow frame never freezes the window (A05, A09)."""

import os
import time
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from ase.io import read, write

from lumacryst.io import trajectory as tr
from lumacryst.io.readers import read_structure


def _frames(n: int, repeat: int = 4):
    out = []
    for k in range(n):
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(repeat)
        atoms.rattle(0.05, seed=k)
        out.append(atoms)
    return out


def test_single_frame_is_parsed_from_the_index_pass(tmp_path, monkeypatch):
    path = tmp_path / "one.xyz"
    write(path, _frames(1)[0], format="extxyz")
    expected = read(path)
    opened = []
    real_open = open

    def counting_open(file, *args, **kwargs):
        if os.fspath(file) == os.fspath(path):
            opened.append(args[:1])
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", counting_open)
    import ase.io

    def no_second_read(*_a, **_k):
        raise AssertionError("the file was read again by the plain reader")

    monkeypatch.setattr(ase.io, "read", no_second_read)
    data = read_structure(path)
    assert data.trajectory is None and data.metadata["format"] == "extxyz"
    assert np.allclose(data.structure.positions, expected.positions)
    assert list(data.structure.symbols) == expected.get_chemical_symbols()
    # the format sniff (a few KB) and the one pass over the file; nothing else
    assert len(opened) <= 2


def test_frames_come_from_memory_for_a_small_file(tmp_path):
    path = tmp_path / "run.xyz"
    frames = _frames(5)
    write(path, frames, format="extxyz")
    reader = tr.TrajectoryReader(path)
    assert all(reader.in_memory(k) for k in range(5)) and reader.quick(4)
    reader.source = Path(tmp_path / "gone.xyz")  # any read of the file would now fail
    for k in (4, 0, 2):
        assert np.allclose(reader[k].positions, frames[k].positions)
    reader.close()
    assert not reader._kept


def test_only_the_start_of_a_large_slow_file_is_kept(tmp_path, monkeypatch):
    from lumacryst.core import settings

    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path / "cfg"))
    path = tmp_path / "run.xyz"
    write(path, _frames(8), format="extxyz")
    size = path.stat().st_size
    monkeypatch.setattr(tr, "KEEP_SMALL", 0)  # treat it as a large file
    monkeypatch.setattr(tr, "INDEX_CHUNK", size // 8)

    fast = tr.TrajectoryReader(path)  # a local disk: nothing is held
    assert fast.rate is not None and not fast.slow
    assert not fast.in_memory(0) and fast.quick(7)
    fast.close()

    monkeypatch.setattr(tr, "SLOW_SOURCE", float("inf"))  # every storage counts as slow
    settings.set(tr.KEEP_SLOW_SETTING, size // 2)
    slow = tr.TrajectoryReader(path)
    assert slow.slow and slow.in_memory(0) and not slow.in_memory(7)
    assert not slow.quick(7)
    assert 0 < slow._kept_end <= size // 2
    assert np.allclose(slow[7].positions, read(path, index=7).positions)  # read from the file
    assert slow.quick(7)  # parsed now, so in memory
    slow.close()


def test_cones_are_built_without_a_loop():
    from lumacryst.visual.vectors import cones

    rng = np.random.default_rng(1)
    axis = rng.normal(size=(40, 3))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    verts, faces, normals = cones(rng.normal(size=(40, 3)), axis, np.full(40, 0.3), 0.1, n=12)
    assert verts.shape == normals.shape == (40 * 37, 3) and faces.shape == (40 * 24, 3)
    assert faces.max() == len(verts) - 1
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    started = time.perf_counter()
    axis = np.tile(axis, (2500, 1))
    cones(np.zeros((100_000, 3)), axis, np.full(100_000, 0.3), 0.1)
    assert time.perf_counter() - started < 5.0  # the loop took 6 s for 88k


# --------------------------------------------------------------------- the window
@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.resize(800, 600)
    win.show()
    app.processEvents()
    yield win
    win.close()


def _pump(window, until, seconds: float = 20.0) -> bool:
    from PySide6.QtWidgets import QApplication

    deadline = time.time() + seconds
    while time.time() < deadline:
        QApplication.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


def test_a_slow_frame_is_fetched_off_the_window_thread(window, tmp_path):
    path = tmp_path / "run.xyz"
    write(path, _frames(6, repeat=3), format="extxyz")
    window.open_file(path)
    assert _pump(window, lambda: window.document.n_frames == 6)
    reader = window._trajectory_reader()
    reader.wait_indexed()
    # make the storage slow: nothing held, and every read takes a while
    reader.rate = 1.0
    with reader._lock:
        reader._kept, reader._kept_end = [], 0
        reader._cache.clear()
    real = reader._read

    def slow_read(k):
        time.sleep(0.4)
        return real(k)

    reader._read = slow_read
    started = time.perf_counter()
    window.set_frame(3)
    assert time.perf_counter() - started < 0.2  # came straight back
    assert window.document.frame == 0 and window._frame_fetch is not None
    window.set_frame(5)  # the slider moved on while frame 3 was on its way
    assert _pump(window, lambda: window.document.frame == 5 and window._frame_fetch is None)
    # frames now in memory are shown at once, with no worker
    window.set_frame(3)
    assert window.document.frame == 3 and window._frame_fetch is None
