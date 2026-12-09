"""Starting a second process of LumaCryst's own code.

A few jobs run in a process of their own: a path-traced render (a renderer crash
must not take the window with it), the graphics probe, a long symmetry search. In an
ordinary install that is ``python -m some.module``.

**In a packaged app there is no ``python``.** The installers (Briefcase) ship a small
launcher that embeds the interpreter and always runs the application, so
``sys.executable`` is the application itself: ``sys.executable -m module`` opened a
second window and reported "File not found: module" (the first users' report of Path
Trace, 9 Dec 2026). There the child is the launcher with ``--lumacryst-child module``,
which :func:`dispatch` turns into running that module, before anything graphical is
imported.

A child must not rely on its standard input and output either: a windowed launcher
on Windows may have none. Callers pass file paths instead.
"""

from __future__ import annotations

import json
import os
import runpy
import sys

#: The launcher argument that means "run this module instead of opening the window".
CHILD_FLAG = "--lumacryst-child"

#: Modules other than our own that the launcher may be asked to run: the add-on
#: installer, and the model downloader of an add-on (see ``core.addons``).
ALLOWED = frozenset({"pip", "ilmlip.pretrained"})

#: A JSON list to use as the launcher. Tests set it to ``[python, "-m", "lumacryst"]``
#: so the packaged route is exercised without building an installer.
COMMAND_ENV = "LUMACRYST_CHILD_COMMAND"


def packaged() -> bool:
    """Whether this is a packaged app, whose executable is not a Python interpreter."""
    name = (sys.executable or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return not name.startswith(("python", "pypy"))


def launcher() -> list[str] | None:
    """The command that starts the app's launcher, or None with a real interpreter."""
    override = os.environ.get(COMMAND_ENV)
    if override:
        return [str(part) for part in json.loads(override)]
    if packaged():
        return [sys.executable or sys.argv[0]]
    return None


def command(module: str, *args: str) -> list[str]:
    """The command line that runs ``module`` as ``__main__`` in a new process."""
    start = launcher()
    if start is not None:
        return [*start, CHILD_FLAG, module, *args]
    return [sys.executable, "-m", module, *args]


def dispatch(argv: list[str]) -> int | None:
    """Run the module a parent asked for, if ``argv`` asks for one.

    Returns None when this is an ordinary start (open the window), otherwise the exit
    code after the module has run. Called first thing by the application's entry
    point, so a child never imports Qt or opens a window."""
    if CHILD_FLAG not in argv:
        return None
    at = argv.index(CHILD_FLAG)
    if at + 1 >= len(argv):
        return 2
    module = argv[at + 1]
    if not module.startswith("lumacryst.") and module not in ALLOWED:
        return 2  # only our own modules and what the add-on installer needs
    sys.argv = [module, *argv[at + 2 :]]
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0
