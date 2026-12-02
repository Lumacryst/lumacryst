"""Run a path-traced render in a separate process.

Why a process and not a thread: Mitsuba aborted when called from a Qt worker thread on
Windows, a native crash in the renderer would otherwise take the whole application (and
unsaved work) with it, and terminating a process is the only way to stop a render in the
middle of a pass. The child renders on its own main thread, exactly like the CLI.
"""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_mod
from collections.abc import Callable

import numpy as np

from lumacryst.render.pathtrace.mitsuba_backend import (
    PathTraceSettings,
    RenderCancelled,
    render,
)
from lumacryst.visual.scene import RenderScene, ViewCamera


class RenderProcessError(RuntimeError):
    """The render process failed or exited without a result."""


def _child(scene, camera, settings, metal_mask, out) -> None:
    try:
        img = render(
            scene, camera, settings, metal_mask, progress=lambda f: out.put(("progress", f))
        )
    except Exception as e:  # reported to the parent; the traceback stays in the child's log
        out.put(("error", f"{type(e).__name__}: {e}"))
        return
    out.put(("done", img))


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
    turns true (the child is terminated at once) and :class:`RenderProcessError` when the
    child fails or dies."""
    ctx = mp.get_context("spawn")  # fork is unsafe with Qt, GPU drivers and LLVM threads
    out = ctx.Queue()
    proc = ctx.Process(target=_child, args=(scene, camera, settings, metal_mask, out), daemon=True)
    proc.start()
    finished = False
    try:
        while True:
            if cancelled is not None and cancelled():
                raise RenderCancelled
            try:
                kind, value = out.get(timeout=poll_s)
            except queue_mod.Empty:
                if not proc.is_alive():
                    raise RenderProcessError(
                        f"the renderer stopped unexpectedly (exit code {proc.exitcode})"
                    ) from None
                continue
            if kind == "progress":
                if progress is not None:
                    progress(value)
            elif kind == "done":
                finished = True
                return value
            else:
                raise RenderProcessError(value)
    finally:
        if finished:
            proc.join(10)  # let the child exit on its own
        if proc.is_alive():
            proc.terminate()
        proc.join(5)
        out.close()
