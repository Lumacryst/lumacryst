"""Does this machine actually draw? (Q03)

Listing GPU adapters says what the driver claims. It does not say whether a frame
comes out, and the failures that bring people to the bug tracker are the ones where
the adapter looks fine and the window is black. So this renders a scene whose answer
is known — two atoms of known colour on a known background — and checks the pixels.

It lives here rather than in :mod:`lumacryst.core.diagnostics` because it needs pygfx,
and only ``lumacryst.render.*`` may import that. The diagnostics report calls it when
a GUI is installed and leaves the line out when there is none.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

#: Size of the test frame. Small: this is a check, not a picture.
SIZE = (96, 72)
#: The background the test draws on, so a wrong pixel is unambiguous.
BACKGROUND = (1.0, 1.0, 1.0, 1.0)
#: How much of the frame the atoms should cover, at least, for the frame to be
#: believable. Two big spheres in a small frame cover far more than this.
MIN_COVERAGE = 0.02


@dataclass(frozen=True)
class Result:
    """What the self-test found."""

    ok: bool
    why: str = ""
    seconds: float = 0.0
    #: Fraction of the frame that was not the background.
    coverage: float = 0.0
    backend: str = ""

    def describe(self) -> str:
        if self.ok:
            return (
                f"drew a test frame in {self.seconds:.2f} s "
                f"({self.coverage * 100:.0f}% covered, {self.backend or 'unknown backend'})"
            )
        return f"could not draw a test frame: {self.why}"


def scene():
    """A scene with a known answer: two large atoms on a white background."""
    import numpy as np

    from lumacryst.visual.scene import CameraSpec, RenderScene, SphereBatch

    centers = np.array([[-1.2, 0.0, 0.0], [1.2, 0.0, 0.0]], dtype=np.float32)
    radii = np.array([1.0, 1.0], dtype=np.float32)
    colors = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
    ids = np.array([0, 1])
    out = RenderScene(background=BACKGROUND)
    out.spheres.append(SphereBatch(centers, radii, colors, ids))
    out.camera = CameraSpec(center=(0.0, 0.0, 0.0), radius=2.6, projection="orthographic")
    return out


def run(size: tuple[int, int] = SIZE, safe_mode: bool = False) -> Result:
    """Render the test scene and check what came back. Never raises."""
    started = time.perf_counter()
    try:
        from lumacryst.render.realtime import gpu
        from lumacryst.render.realtime.view import render_image

        active = gpu.configure(safe_mode)
        image = render_image(scene(), size=size, safe_mode=safe_mode)
    except Exception as error:  # a driver can fail in any way at all
        return Result(False, f"{type(error).__name__}: {error}", time.perf_counter() - started)
    spent = time.perf_counter() - started
    backend = "safe mode (software)" if active else "GPU"

    frame = np.asarray(image)
    if frame.ndim != 3 or frame.shape[0] != size[1] or frame.shape[1] != size[0]:
        return Result(False, f"the frame came back as {frame.shape}", spent, backend=backend)
    white = np.array([255, 255, 255], dtype=np.int16)
    drawn = (np.abs(frame[:, :, :3].astype(np.int16) - white) > 24).any(axis=2)
    coverage = float(drawn.mean())
    if coverage < MIN_COVERAGE:
        return Result(
            False, f"the frame was blank ({coverage * 100:.1f}% drawn)", spent,
            coverage, backend,
        )  # fmt: skip
    # the two atoms are red and blue: a frame with neither is not this scene
    reds = ((frame[:, :, 0] > 120) & (frame[:, :, 2] < 120) & drawn).sum()
    blues = ((frame[:, :, 2] > 120) & (frame[:, :, 0] < 120) & drawn).sum()
    if not reds or not blues:
        return Result(
            False, f"the colours were wrong ({reds} red, {blues} blue pixels)", spent,
            coverage, backend,
        )  # fmt: skip
    return Result(True, "", spent, coverage, backend)


def describe() -> str:
    """One line for the diagnostics report (Q03)."""
    return run().describe()
