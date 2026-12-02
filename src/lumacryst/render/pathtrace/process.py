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

import os
import pickle
import queue as queue_mod
import subprocess
import sys
import threading
from collections.abc import Callable

import numpy as np

from lumacryst.render.pathtrace.mitsuba_backend import PathTraceSettings, RenderCancelled
from lumacryst.visual.scene import RenderScene, ViewCamera


class RenderProcessError(RuntimeError):
    """The render process failed or exited without a result."""


def render_in_process(
    scene: RenderScene,
    camera: ViewCamera,
    settings: PathTraceSettings,
    metal_mask=None,
    progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    poll_s: float = 0.1,
) -> np.ndarray:
    """Like :func:`mitsuba_backend.render`, but in a child process.

    Blocks until the image is ready. Raises :class:`RenderCancelled` when ``cancelled()``
    turns true (the child is killed at once) and :class:`RenderProcessError` when the
    child fails or dies."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    proc = subprocess.Popen(
        [sys.executable, "-m", __name__],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        creationflags=flags,
    )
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
            pickle.dump((scene, camera, settings, metal_mask), proc.stdin)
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
            elif kind == "done":
                return value
            elif kind == "error":
                raise RenderProcessError(value)
            else:  # stream closed without a result
                code = proc.wait(10)
                raise RenderProcessError(f"the renderer stopped unexpectedly (exit code {code})")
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
        scene, camera, settings, metal_mask = pickle.load(sys.stdin.buffer)
        from lumacryst.render.pathtrace.mitsuba_backend import render, select_variant

        print(f"Mitsuba variant: {select_variant()}", file=sys.stderr)

        img = render(scene, camera, settings, metal_mask, progress=lambda f: send("progress", f))
    except Exception as e:
        send("error", f"{type(e).__name__}: {e}")
        return 1
    send("done", img)
    out.close()
    return 0


if __name__ == "__main__":
    # Leave without running interpreter shutdown: the result is already delivered, and
    # renderer libraries have been seen to fail during teardown on Windows.
    code = _child()
    sys.stderr.flush()
    os._exit(code)
