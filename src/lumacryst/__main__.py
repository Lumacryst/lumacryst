"""What runs when LumaCryst is started as an application.

A packaged build (Briefcase: MSI, .dmg, AppImage) has no command line to parse —
the user double-clicked an icon, or dropped files on it — so this is the entry
point the installers call, and it goes straight to the window.

``python -m lumacryst`` lands here too and is the same thing. The ``lumacryst``
command on a pip install is ``cli.main:main`` instead, which parses subcommands
and only then opens the window; both reach the same ``gui.app.run``.
"""

from __future__ import annotations

import sys


def main() -> int:
    """Open the window, with any files the launcher passed us."""
    # A helper process of ours (a render, the graphics probe) is this same program
    # started with a flag: run what it asks for and never open a window.
    from lumacryst.core import addons
    from lumacryst.core.child import dispatch

    addons.activate()  # packages added from Help -> Add-ons, also for a helper
    code = dispatch(sys.argv)
    if code is not None:
        return code
    # A file association or a drop hands the paths in argv; anything starting
    # with "-" belongs to the shell or the OS (macOS adds -psn_... when an app
    # is launched from Finder), so it is not a file and is left alone.
    files = [a for a in sys.argv[1:] if not a.startswith("-")]
    # run() also checks the environment and the Shift key; this is the flag for
    # anyone who does have a command line.
    safe_mode = "--safe-mode" in sys.argv[1:]
    try:
        from lumacryst.gui.app import run
    except ImportError as e:  # a packaged build always has the GUI extras
        print(
            "error: the graphical interface needs extra packages: "
            f"pip install 'lumacryst[gui]' ({e})",
            file=sys.stderr,
        )
        return 1
    return run(files=files, safe_mode=safe_mode)


if __name__ == "__main__":
    raise SystemExit(main())
