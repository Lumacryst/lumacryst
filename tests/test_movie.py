"""Movies of a run or a rotation (G05)."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.analysis.bonding import detect_bonds
from lumacryst.core.data import DataCollection, Structure
from lumacryst.render.export import movie as movies
from lumacryst.visual.build import Style, build_scene

pytest.importorskip("PIL")


def _scene():
    structure = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    data = DataCollection(structure=structure, bonds=detect_bonds(structure))
    return build_scene(data, Style())


def _painter(size=(40, 30)):
    """A renderer that paints the camera direction, so frames can be told apart."""
    width, height = size

    def draw(scene):
        direction = np.asarray(scene.camera.view_dir, float)
        frame = np.zeros((height, width, 4), np.uint8)
        frame[..., 3] = 255
        frame[..., 0] = int(127 * (direction[0] + 1))
        frame[..., 1] = int(127 * (direction[1] + 1))
        return frame

    return draw


def test_a_turn_moves_the_camera_not_the_structure():
    scene = _scene()
    start = np.asarray(scene.camera.view_dir, float)
    spec = movies.MovieSpec(size=(40, 30), turns=1.0)

    cameras = movies.rotation_cameras(scene.camera, spec)
    assert len(cameras) == spec.rotation_steps
    directions = np.array([c.view_dir for c in cameras])
    # the camera keeps its distance and comes back to where it started
    assert np.allclose(np.linalg.norm(directions, axis=1), np.linalg.norm(start))
    assert np.allclose(directions[0], start)
    assert not np.allclose(directions[len(cameras) // 2], start)
    assert np.allclose([c.center for c in cameras], scene.camera.center)

    half = movies.rotation_cameras(scene.camera, movies.MovieSpec(turns=0.5))
    assert len(half) == spec.rotation_steps // 2

    # turning about the viewing direction rolls the picture instead
    rolled = movies.rotation_cameras(scene.camera, movies.MovieSpec(turns=1.0, axis="view"))
    assert np.allclose(rolled[len(rolled) // 4].view_dir, scene.camera.view_dir, atol=1e-9)


def test_frames_of_a_turn_and_of_a_run():
    scene = _scene()
    spec = movies.MovieSpec(size=(40, 30), turns=0.5)
    seen = []
    frames = list(movies.rotation_frames(scene, spec, render=_painter(),
                                         progress=lambda a, b: seen.append((a, b))))  # fmt: skip
    assert len(frames) == spec.rotation_steps
    assert seen[-1] == (len(frames), len(frames))
    assert not np.array_equal(frames[0], frames[len(frames) // 2]), "the view must change"

    # a run is filmed from one camera, so the structure does not jump about
    scenes = [_scene() for _ in range(4)]
    scenes[2].camera = scenes[2].camera.__class__(center=(9, 9, 9), radius=99)
    out = list(movies.trajectory_frames(scenes, spec, render=_painter()))
    assert len(out) == 4
    assert all(s.camera == scenes[0].camera for s in scenes)


def test_gif_holds_the_frames(tmp_path):
    from PIL import Image, ImageSequence

    spec = movies.MovieSpec(size=(40, 30), fps=10, turns=0.25)
    frames = list(movies.rotation_frames(_scene(), spec, render=_painter()))
    path = movies.write(frames, tmp_path / "turn.gif", spec)

    with Image.open(path) as gif:
        assert gif.size == (40, 30)
        assert sum(1 for _ in ImageSequence.Iterator(gif)) == len(frames)
        assert gif.info["duration"] == 100  # 10 frames a second
        assert gif.info["loop"] == 0  # for ever

    once = movies.write(frames, tmp_path / "once.gif", movies.MovieSpec(fps=10, loop=False))
    with Image.open(once) as gif:
        assert gif.info["loop"] == 1


def test_png_sequence_and_refusals(tmp_path):
    spec = movies.MovieSpec(size=(40, 30))
    frames = list(movies.rotation_frames(_scene(), movies.MovieSpec(turns=0.1),
                                         render=_painter()))  # fmt: skip
    first = movies.write(frames, tmp_path / "shot.png", spec)
    written = sorted(tmp_path.glob("shot_*.png"))
    assert first == written[0] and len(written) == len(frames)

    with pytest.raises(movies.MovieError, match="not a movie format"):
        movies.write(frames, tmp_path / "turn.avi", spec)
    with pytest.raises(movies.MovieError, match="no frames"):
        movies.write([], tmp_path / "turn.gif", spec)


def test_mp4_only_when_the_machine_has_an_encoder(tmp_path, monkeypatch):
    """We do not ship ffmpeg: it is GPL and this project is BSD (see CLAUDE.md)."""
    monkeypatch.setattr(movies, "ffmpeg_exe", lambda: None)
    assert "mp4" not in movies.formats()
    assert "gif" in movies.formats() and "png" in movies.formats()
    with pytest.raises(movies.MovieError, match="does not ship one"):
        movies.write([np.zeros((4, 4, 4), np.uint8)], tmp_path / "x.mp4", movies.MovieSpec())


@pytest.mark.skipif(movies.ffmpeg_exe() is None, reason="no ffmpeg on this machine")
def test_mp4_is_written_when_ffmpeg_is_there(tmp_path):
    spec = movies.MovieSpec(size=(40, 30), fps=8, turns=0.25)
    frames = list(movies.rotation_frames(_scene(), spec, render=_painter()))
    path = movies.write(frames, tmp_path / "turn.mp4", spec)
    assert path.exists() and path.stat().st_size > 500
    assert path.read_bytes()[4:8] == b"ftyp"  # an MP4 container

    # an odd number of pixels is trimmed rather than refused (H.264 wants even sides)
    odd = [np.zeros((31, 41, 4), np.uint8) for _ in range(3)]
    assert movies.write(odd, tmp_path / "odd.mp4", spec).exists()
