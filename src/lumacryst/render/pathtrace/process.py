"""Run a path-traced render in a separate process.

Why a process and not a thread: Mitsuba aborted when called from a Qt worker thread on
Windows, a native crash in the renderer would otherwise take the whole application (and
unsaved work) with it, and terminating a process is the only way to stop a render in the
middle of a pass. The child renders on its own main thread, exactly like the CLI.

The child is ``python -m lumacryst.render.pathtrace.process``, or in a packaged app
the app's own launcher asked to run this module (``lumacryst.core.child``); it is not
a ``multiprocessing`` process, whose ``spawn`` start method re-imports the parent's
``__main__`` and fails in Jupyter, for scripts read from stdin and in packaged apps.

Parent and child exchange pickled messages **as files in a temporary folder**: the
request is ``request.pkl`` and the child answers with ``000000.msg``, ``000001.msg``
and so on, each written under another name and renamed, so the parent never reads
half a message. Standard input and output are not used: a windowed launcher on
Windows may have neither, and native libraries print to them.
"""

from __future__ import annotations

import contextlib
import logging
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from lumacryst.render.pathtrace.mitsuba_backend import (
    VARIANT_ENV,
    PathTraceSettings,
    RenderCancelled,
)
from lumacryst.visual.scene import RenderScene, ViewCamera

log = logging.getLogger(__name__)

#: Set by tests to make a child using this variant abort, as Dr.Jit's LLVM backend does
#: on Windows when it finds an incompatible system LLVM.
TEST_ABORT_ENV = "LUMACRYST_TEST_ABORT_VARIANT"

#: The file the parent writes its request to, in the folder it hands the child.
REQUEST = "request.pkl"

# After the LLVM backend crashed once, the rest of the session uses the scalar variant.
_session = {"variant": None}


class RenderProcessError(RuntimeError):
    """The render process failed or exited without a result."""

    def __init__(self, message: str, crashed: bool = False, variant: str | None = None):
        super().__init__(message)
        self.crashed = crashed  # died without reporting (native crash) vs a Python error
        self.variant = variant


def render_in_process(
    scene: RenderScene,
    camera: ViewCamera,
    settings: PathTraceSettings,
    metal_mask=None,
    progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    poll_s: float = 0.1,
    preview: Callable[[np.ndarray, float], None] | None = None,
    pass_spp: int | None = None,
) -> np.ndarray:
    """Like :func:`mitsuba_backend.render`, but in a child process.

    With ``preview`` the child sends the picture so far after each pass of
    ``pass_spp`` samples (the live view, G11).

    Blocks until the image is ready. Raises :class:`RenderCancelled` when ``cancelled()``
    turns true (the child is killed at once) and :class:`RenderProcessError` when the
    child fails or dies.

    Dr.Jit's LLVM (CPU) backend compiles with whatever LLVM library it finds, and some
    system LLVM builds on Windows abort with "Failed to materialize symbols". If a child
    on that variant crashes, the render is retried once with ``scalar_rgb``, which is
    kept for the rest of the session."""
    args = (scene, camera, settings, metal_mask, progress, cancelled, poll_s)
    extra = {"preview": preview, "pass_spp": pass_spp}
    try:
        return _run(*args, variant=_session["variant"], **extra)
    except RenderProcessError as e:
        if not (e.crashed and e.variant == "llvm_ad_rgb" and _session["variant"] is None):
            raise
        log.warning("The LLVM render backend crashed; using the scalar variant from now on.")
        _session["variant"] = "scalar_rgb"
        return _run(*args, variant="scalar_rgb", **extra)


def _run(
    scene: RenderScene,
    camera: ViewCamera,
    settings: PathTraceSettings,
    metal_mask=None,
    progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    poll_s: float = 0.1,
    variant: str | None = None,
    preview: Callable[[np.ndarray, float], None] | None = None,
    pass_spp: int | None = None,
) -> np.ndarray:
    from lumacryst.core import child

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    env = dict(os.environ)
    if variant:
        env[VARIANT_ENV] = variant
    folder = Path(tempfile.mkdtemp(prefix="lumacryst-render-"))
    options = {"preview": preview is not None, "pass_spp": pass_spp}
    with open(folder / REQUEST, "wb") as f:
        pickle.dump((scene, camera, settings, metal_mask, options), f)
    proc = subprocess.Popen(
        child.command(__name__, str(folder)),
        stdin=subprocess.DEVNULL,
        creationflags=flags,
        env=env,
    )
    used = variant
    serial = 0
    try:
        while True:
            if cancelled is not None and cancelled():
                raise RenderCancelled
            message = _take(folder, serial)
            if message is None:
                if proc.poll() is None:
                    time.sleep(poll_s)
                    continue
                message = _take(folder, serial)  # written just before it left
                if message is None:
                    raise RenderProcessError(
                        f"the renderer stopped unexpectedly (exit code {proc.returncode})",
                        crashed=True,
                        variant=used,
                    )
            serial += 1
            kind, value = message
            if kind == "progress":
                if progress is not None:
                    progress(value)
            elif kind == "preview":
                if preview is not None:
                    preview(*value)
            elif kind == "variant":
                used = value
            elif kind == "done":
                return value
            elif kind == "error":
                raise RenderProcessError(value, variant=used)
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)
        shutil.rmtree(folder, ignore_errors=True)


def _take(folder: Path, serial: int):
    """Message number ``serial`` from the child, or None if it is not there yet."""
    path = folder / f"{serial:06d}.msg"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            message = pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError):
        return None
    with contextlib.suppress(OSError):  # Windows may hold it for a moment; the
        path.unlink()  # folder is removed at the end anyway
    return message


def _child(folder: Path) -> int:
    sent = 0

    def send(kind, value) -> None:
        nonlocal sent
        part = folder / f"{sent:06d}.part"
        with open(part, "wb") as f:
            pickle.dump((kind, value), f)
        os.replace(part, folder / f"{sent:06d}.msg")
        sent += 1

    try:
        with open(folder / REQUEST, "rb") as f:
            scene, camera, settings, metal_mask, options = pickle.load(f)
        from lumacryst.render.pathtrace.mitsuba_backend import render, select_variant

        variant = select_variant()
        log.info("Mitsuba variant: %s", variant)
        send("variant", variant)
        if os.environ.get(TEST_ABORT_ENV) == variant:
            os.abort()

        extra = {}
        if options.get("pass_spp"):
            extra["pass_spp"] = int(options["pass_spp"])
        if options.get("preview"):
            extra["preview"] = lambda image, fraction: send("preview", (image, fraction))
        img = render(scene, camera, settings, metal_mask,
                     progress=lambda f: send("progress", f), **extra)  # fmt: skip
    except Exception as e:
        send("error", f"{type(e).__name__}: {e}")
        return 1
    send("done", img)
    return 0


if __name__ == "__main__":
    # Leave without running interpreter shutdown: the result is already delivered, and
    # renderer libraries have been seen to fail during teardown on Windows.
    from lumacryst.core.exit import hard_exit

    hard_exit(_child(Path(sys.argv[1])))
