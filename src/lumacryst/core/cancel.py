"""Stopping long work.

A reader or an analysis that takes a long time is given a ``progress`` callback. The
callback raises :class:`Cancelled` when the user has asked to stop, so the work ends
wherever it happens to be; everything in between must let that exception through
rather than treating it as a failure of the file or the data.
"""

from __future__ import annotations


class Cancelled(Exception):
    """Raised through a progress callback when the user asks to stop."""
