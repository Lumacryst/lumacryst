"""Stopping long work.

A reader or an analysis that takes a long time is given a ``progress`` callback. The
callback raises :class:`Cancelled` when the user has asked to stop, so the work ends
wherever it happens to be; everything in between must let that exception through
rather than treating it as a failure of the file or the data.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar


class Cancelled(Exception):
    """Raised through a progress callback when the user asks to stop."""


#: Who hears how far the work in this thread has come: ``report(done, total, what)``.
_reporter: ContextVar = ContextVar("lumacryst_reporter", default=None)


@contextmanager
def reporting(report):
    """While this is open, every :func:`tracked` loop in this thread tells ``report`` how
    far it is. ``report`` raises :class:`Cancelled` to end the work there."""
    token = _reporter.set(report)
    try:
        yield
    finally:
        _reporter.reset(token)


def tracked(items, name=None):
    """Go through ``items``, reporting each one: the loop of anything that writes or
    reads one folder after another. ``name(item)`` says what is being done.

    Inside another such loop only the outer one is counted, and the inner one still
    notices a stop. Without :func:`reporting` it is a plain loop."""
    report = _reporter.get()
    if report is None:
        yield from items
        return
    items = list(items)
    for k, item in enumerate(items):
        what = name(item) if name is not None else ""
        report(k, len(items), what)

        def inner(*_ignored, k=k, what=what):
            report(k, len(items), what)

        inner.nested = True
        _reporter.set(inner)
        try:
            yield item
        finally:
            _reporter.set(report)
    # a nested loop leaves this to the outer one, which then counts the item as done
    if items and not getattr(report, "nested", False):
        report(len(items), len(items), "")


def each_frame(frames):
    """The frames of a run, counted; a single frame leaves the counting to what is done
    with it."""
    return frames if len(frames) == 1 else tracked(frames, lambda _frame: "frames")
