"""Application entry point for the GUI."""

from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger(__name__)


#: Set this in the environment to start in safe mode (Q04). An installed app has
#: no command line, so ``--safe-mode`` cannot be reached from a desktop icon.
SAFE_MODE_ENV = "LUMACRYST_SAFE_MODE"


def _safe_mode_asked_for(app) -> bool:
    """Whether to start in safe mode, by any of the three ways of asking (Q04).

    Safe mode exists for a machine whose GPU driver crashes the window, and on
    such a machine the usual ways of asking are no help: someone who installed
    the MSI has no ``lumacryst`` command to pass ``--safe-mode`` to, and the app
    they would change a setting in is the one that will not open. So the
    environment variable and the Shift key are read here too. Shift is checked
    after the QApplication exists but before the GPU is touched, which is the
    only window in which it can still make a difference.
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
    safe_mode = safe_mode or _safe_mode_asked_for(app)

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
    app, window = create_window(files, safe_mode)
    window.show()
    return int(app.exec())
