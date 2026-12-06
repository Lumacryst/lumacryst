"""Application entry point for the GUI."""

from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger(__name__)


#: Set this in the environment to start in safe mode (Q04). An installed app has
#: no command line, so ``--safe-mode`` cannot be reached from a desktop icon.
SAFE_MODE_ENV = "LUMACRYST_SAFE_MODE"


def safe_mode_asked_for() -> bool:
    """Whether a *launch* asked for safe mode, other than by the CLI flag (Q04).

    Safe mode exists for a machine whose GPU driver crashes the window, and on
    such a machine the usual ways of asking are no help: someone who installed
    the MSI has no ``lumacryst`` command to pass ``--safe-mode`` to, and the app
    they would change a setting in is the one that will not open. So a launch
    also honours the environment variable and the Shift key.

    This is called from ``run()`` and from ``__main__``, deliberately not from
    ``create_window()``: the tests build their windows through that function,
    and reading the physical keyboard there made the whole suite depend on what
    the machine's Shift key happened to be doing. On a Windows CI agent that
    turned the renderer over to a software adapter mid-run and the process died
    with an access violation. A constructor does what it is told; working out
    what was asked for belongs at the entry point.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication

    if os.environ.get(SAFE_MODE_ENV, "").strip().lower() not in ("", "0", "false", "no"):
        log.info("safe mode: asked for by %s", SAFE_MODE_ENV)
        return True
    try:
        held = QGuiApplication.queryKeyboardModifiers()
    except Exception:
        return False
    if held & Qt.KeyboardModifier.ShiftModifier:
        log.info("safe mode: Shift was held at startup")
        return True
    return False


def create_window(files=(), safe_mode: bool = False):
    """Create QApplication (if needed) and the main window, without entering the event loop."""
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("LumaCryst")
    app.setOrganizationName("LumaCryst")

    from lumacryst.gui import crash, language, theme
    from lumacryst.render.realtime import gpu

    crash.install()
    theme.apply_mode()  # the light or dark window chrome the user chose (O11)
    language.apply_language()  # and the language, before any widget is built (O11)

    from lumacryst.core import plugins

    plugins.load_all()  # third-party tools, readers and steps (O04)
    active = gpu.configure(safe_mode)
    log.info("Starting GUI (safe mode: %s)", active)

    from lumacryst.gui.main_window import MainWindow

    window = MainWindow()
    for f in files:
        window.open_file(f)
    return app, window


def run(files=(), safe_mode: bool = False) -> int:
    """Open the main window and run Qt's event loop until it is closed.

    We create the QApplication ourselves, so rendercanvas treats the session as
    interactive and its ``loop.run()`` returns at once; the Qt loop drives the
    render widgets either way, so we run it directly.
    """
    from PySide6.QtWidgets import QApplication

    # The QApplication has to exist before the keyboard can be asked anything,
    # and the answer has to be in hand before create_window configures the GPU.
    # create_window reuses this instance rather than making a second one.
    QApplication.instance() or QApplication(sys.argv[:1])
    app, window = create_window(files, safe_mode or safe_mode_asked_for())
    window.show()
    return int(app.exec())
