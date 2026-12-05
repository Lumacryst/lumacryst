"""Movies of a trajectory playing or a structure turning (G05).

Two things people ask a viewer for: *this run, as it happened*, and *this structure,
from every side*. Both are a list of frames rendered at one size with one camera, so
they share everything but how the frames are made.

**GIF** is always available: Pillow writes it, and Pillow is already here. **MP4**
needs an encoder, and LumaCryst does not ship one — ffmpeg is GPL in most builds and
this project is BSD, so bundling it is out. If an ``ffmpeg`` is already on the machine
(on the PATH, or the one ``imageio-ffmpeg`` installs) it is run as a separate program
with explicit arguments, which is arm's length: the user's ffmpeg, the user's licence.
Where there is none, :func:`formats` leaves MP4 out and the dialog says why.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: What a movie can be written as, in the order they are offered.
FORMATS = ("gif", "mp4", "png")
SUFFIXES = {".gif": "gif", ".mp4": "mp4", ".m4v": "mp4", ".png": "png"}
#: Frames per second a movie starts at.
FPS = 12
#: Rotation steps per full turn, before the frame rate is taken into account.
TURN_STEPS = 72


class MovieError(Exception):
    """A movie that cannot be made, with the reason."""


@dataclass(frozen=True)
class MovieSpec:
    """How the movie is made, apart from what is in it."""

    size: tuple[int, int] = (960, 720)
    fps: int = FPS
    loop: bool = True
    #: x264 constant rate factor: lower is better and bigger (18 is visually lossless).
    quality: int = 20
    transparent: bool = False
    #: Rotation movies: how many full turns, and about which axis of the view.
    turns: float = 1.0
    axis: str = "up"

    @property
    def rotation_steps(self) -> int:
        return max(2, round(TURN_STEPS * self.turns))


def ffmpeg_exe() -> str | None:
    """An ffmpeg to run, or None. The user's own comes first."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:  # installed by the user, not by us
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def formats() -> tuple[str, ...]:
    """The formats this machine can write right now."""
    return tuple(f for f in FORMATS if f != "mp4" or ffmpeg_exe() is not None)


def format_of(path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix not in SUFFIXES:
        raise MovieError(f"{suffix or 'that'} is not a movie format; use "
                         f"{', '.join('.' + f for f in FORMATS)}")  # fmt: skip
    return SUFFIXES[suffix]


# ------------------------------------------------------------------------- frames
def _rotate(vector, axis, angle: float) -> tuple[float, float, float]:
    """Rodrigues' rotation of ``vector`` about a unit ``axis``."""
    v = np.asarray(vector, float)
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    c, s = np.cos(angle), np.sin(angle)
    turned = v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1 - c)
    return tuple(float(x) for x in turned)


def rotation_cameras(camera, spec: MovieSpec) -> list:
    """The camera at each step of a turn around the structure.

    The camera orbits; the structure does not move, so bonds and labels stay where
    the viewer put them.
    """
    steps = spec.rotation_steps
    axis = np.asarray(camera.up, float)
    if spec.axis == "view":
        axis = np.asarray(camera.view_dir, float)
    if not np.linalg.norm(axis):
        raise MovieError("the camera has no axis to turn about")
    out = []
    for k in range(steps):
        angle = 2 * np.pi * spec.turns * k / steps
        out.append(replace(camera, view_dir=_rotate(camera.view_dir, axis, angle)))
    return out


def _renderer(spec: MovieSpec, safe_mode: bool, render=None):
    if render is not None:
        return render
    from lumacryst.render.realtime.view import render_image

    def draw(scene):
        return render_image(scene, size=spec.size, transparent=spec.transparent,
                            safe_mode=safe_mode)  # fmt: skip

    return draw


def rotation_frames(scene, spec: MovieSpec, safe_mode: bool = False, render=None,
                    progress=None):  # fmt: skip
    """Frames of the structure turning once (or ``spec.turns`` times)."""
    draw = _renderer(spec, safe_mode, render)
    cameras = rotation_cameras(scene.camera, spec)
    for k, camera in enumerate(cameras):
        scene.camera = camera
        yield draw(scene)
        if progress is not None:
            progress(k + 1, len(cameras))


def trajectory_frames(scenes, spec: MovieSpec, safe_mode: bool = False, render=None,
                      progress=None, camera=None):  # fmt: skip
    """Frames of a run playing, all seen from the same camera.

    ``scenes`` is an iterable of built scenes — one per frame of the run — so the
    caller decides which frames and what style; the camera of the first is used for
    all of them unless one is given, so the structure does not jump about.
    """
    draw = _renderer(spec, safe_mode, render)
    fixed = camera
    scenes = list(scenes)
    for k, scene in enumerate(scenes):
        if fixed is None:
            fixed = scene.camera
        scene.camera = fixed
        yield draw(scene)
        if progress is not None:
            progress(k + 1, len(scenes))


# ------------------------------------------------------------------------- writing
def write(frames, path, spec: MovieSpec | None = None) -> Path:
    """Write frames to ``path``; the suffix decides the format."""
    spec = spec or MovieSpec()
    path = Path(path)
    kind = format_of(path)
    frames = [np.asarray(f) for f in frames]
    if not frames:
        raise MovieError("there are no frames to write")
    if kind == "gif":
        return write_gif(frames, path, spec)
    if kind == "mp4":
        return write_mp4(frames, path, spec)
    return write_png(frames, path, spec)


def write_gif(frames, path, spec: MovieSpec) -> Path:
    """An animated GIF, with Pillow. Transparent frames keep their transparency."""
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - Pillow comes with matplotlib
        raise MovieError("writing a GIF needs Pillow") from e

    images = [Image.fromarray(np.asarray(f, np.uint8), "RGBA") for f in frames]
    if spec.transparent:
        images = [im.convert("P", palette=Image.Palette.ADAPTIVE, colors=255) for im in images]
        transparency = {"transparency": 255, "disposal": 2}
    else:
        images = [im.convert("RGB") for im in images]
        transparency = {}
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=max(10, round(1000 / max(1, spec.fps))),
                   loop=0 if spec.loop else 1, optimize=False, **transparency)  # fmt: skip
    return path


def write_png(frames, path, spec: MovieSpec) -> Path:
    """A numbered sequence beside ``path``, for an encoder of the user's choosing."""
    from PIL import Image

    path = Path(path)
    stem = path.with_suffix("")
    written = []
    for k, frame in enumerate(frames):
        out = Path(f"{stem}_{k:04d}.png")
        Image.fromarray(np.asarray(frame, np.uint8), "RGBA").save(out)
        written.append(out)
    return written[0] if written else path


def write_mp4(frames, path, spec: MovieSpec) -> Path:
    """H.264 in an MP4, through whichever ffmpeg the machine already has."""
    exe = ffmpeg_exe()
    if exe is None:
        raise MovieError(
            "No ffmpeg on this machine, so an MP4 cannot be written. LumaCryst does "
            "not ship one (ffmpeg is GPL and this is BSD-licensed). Install ffmpeg, "
            "or `pip install imageio-ffmpeg`, or save a GIF instead."
        )
    height, width = np.asarray(frames[0]).shape[:2]
    if width % 2 or height % 2:  # H.264 wants even sides
        frames = [np.asarray(f)[: height - height % 2, : width - width % 2] for f in frames]
        height, width = height - height % 2, width - width % 2
    command = [
        exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}",
        "-r", str(max(1, int(spec.fps))), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", str(int(np.clip(spec.quality, 0, 51))), "-movflags", "+faststart",
        str(path),
    ]  # fmt: skip
    try:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE)  # fmt: skip
    except OSError as e:
        raise MovieError(f"could not start ffmpeg ({e})") from e
    try:
        for frame in frames:
            proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    _, errors = proc.communicate()
    if proc.returncode != 0:
        message = (errors or b"").decode("utf-8", "replace").strip().splitlines()
        raise MovieError("ffmpeg could not write the movie"
                         + (f": {message[-1]}" if message else ""))  # fmt: skip
    return Path(path)


def record(frames, path, spec: MovieSpec | None = None, progress=None) -> Path:
    """Render and write in one go, reporting progress as the frames arrive."""
    spec = spec or MovieSpec()
    collected = []
    for frame in frames:
        collected.append(frame)
        if progress is not None:
            progress(len(collected), 0)
    return write(collected, path, spec)
