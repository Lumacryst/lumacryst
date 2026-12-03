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

    from lumacryst.gui import crash
    from lumacryst.render.realtime import gpu

    crash.install()
    active = gpu.configure(safe_mode)
    log.info("Starting GUI (safe mode: %s)", active)

    from lumacryst.gui.main_window import MainWindow

    window = MainWindow()
    for f in files:
        window.open_file(f)
    return app, window


def run(files=(), safe_mode: bool = False) -> int:
    # rendercanvas.qt refuses to import before a Qt binding is loaded, so the
    # window (which imports PySide6) is created first.
    _app, window = create_window(files, safe_mode)
    from rendercanvas.qt import loop

    window.show()
    loop.run()
    return 0
