"""Leaving the process without library teardown."""

from __future__ import annotations

import contextlib
import logging
import os
import sys


def hard_exit(code: int = 0) -> None:
    """Flush output and end the process at once, skipping interpreter and DLL teardown.

    Needed after Dr.Jit (Mitsuba) has been loaded: on Windows, Dr.Jit 1.5 crashes during
    process teardown, which turns a successful run into a failing exit code. ``os._exit``
    is not enough there, because Windows still runs every DLL's detach routine; the
    process is terminated directly instead."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
    logging.shutdown()
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), int(code) & 0xFFFFFFFF)
    os._exit(code)
