"""Run a path-traced render in a separate process.

Why a process and not a thread: Mitsuba aborted when called from a Qt worker thread on
Windows, a native crash in the renderer would otherwise take the whole application (and
unsaved work) with it, and terminating a process is the only way to stop a render in the
middle of a pass. The child renders on its own main thread, exactly like the CLI.

The child is ``python -m lumacryst.render.pathtrace.process``, not a ``multiprocessing``
process: the ``spawn`` start method re-imports the parent's ``__main__``, which fails in
Jupyter, for scripts read from stdin and in frozen apps. Parent and child exchange pickled
messages over the child's stdin and stdout; the child moves its own stdout to stderr so
that native libraries printing to it cannot corrupt the stream.
"""

from __future__ import annotations

import logging
import os
import pickle
import queue as queue_mod
import subprocess
import sys
import threading
from collections.abc import Callable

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
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    env = dict(os.environ)
    if variant:
        env[VARIANT_ENV] = variant
    proc = subprocess.Popen(
        [sys.executable, "-m", __name__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        creationflags=flags,
        env=env,
    )
    used = variant
    messages: queue_mod.Queue = queue_mod.Queue()

    def read() -> None:
        try:
            while True:
                messages.put(pickle.load(proc.stdout))
        except (EOFError, OSError, pickle.UnpicklingError, ValueError):
            messages.put(("eof", None))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        try:
            options = {"preview": preview is not None, "pass_spp": pass_spp}
            pickle.dump((scene, camera, settings, metal_mask, options), proc.stdin)
            proc.stdin.close()
        except OSError:
            pass  # the child already died; reported below
        while True:
            if cancelled is not None and cancelled():
                raise RenderCancelled
            try:
                kind, value = messages.get(timeout=poll_s)
            except queue_mod.Empty:
                continue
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
            else:  # stream closed without a result
                code = proc.wait(10)
                raise RenderProcessError(
                    f"the renderer stopped unexpectedly (exit code {code})",
                    crashed=True,
                    variant=used,
                )
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)
        reader.join(5)
        proc.stdout.close()


def _child() -> int:
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # anything printed to stdout from here on goes to stderr
    sys.stdout = sys.stderr

    def send(kind, value) -> None:
        pickle.dump((kind, value), out)
        out.flush()

    try:
        scene, camera, settings, metal_mask, options = pickle.load(sys.stdin.buffer)
        from lumacryst.render.pathtrace.mitsuba_backend import render, select_variant

        variant = select_variant()
        print(f"Mitsuba variant: {variant}", file=sys.stderr)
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
    out.close()
    return 0


if __name__ == "__main__":
    # Leave without running interpreter shutdown: the result is already delivered, and
    # renderer libraries have been seen to fail during teardown on Windows.
    from lumacryst.core.exit import hard_exit

    hard_exit(_child())
