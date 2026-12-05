"""Application entry point for the GUI."""

from __future__ import annotations

import logging
import sys

log = logging.getLogger(__name__)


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
    app, window = create_window(files, safe_mode)
    window.show()
    return int(app.exec())
