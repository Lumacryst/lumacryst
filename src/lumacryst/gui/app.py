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


#: What Windows groups the taskbar buttons by. Without it a Python program is shown
#: under the launcher's identity and icon, not its own.
APP_ID = "org.lumacryst.LumaCryst"


def app_icon():
    """The LumaCryst icon, or None when the file cannot be read."""
    from importlib import resources

    from PySide6.QtGui import QIcon

    icon = QIcon(str(resources.files("lumacryst.gui") / "icons" / "lumacryst-256.png"))
    return None if icon.isNull() or not icon.availableSizes() else icon


def set_app_icon(app) -> bool:
    """Give every window the LumaCryst icon (title bar, taskbar, Alt+Tab).

    On Windows the title bar showed the blank default icon: the installer's icon
    belongs to the program file, and a Qt window has none until it is given one."""
    icon = app_icon()
    if icon is None:
        return False
    app.setWindowIcon(icon)
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:  # an older Windows, or no shell: the title bar still has it
            log.debug("could not set the taskbar identity", exc_info=True)
    return True


#: Seconds a thread may hold the interpreter lock before another may take it.
GIL_TURN = 0.001


def create_window(files=(), safe_mode: bool = False, note=None):
    """Create QApplication (if needed) and the main window, without entering the event loop.

    ``note(text)`` is told what is being loaded, for the splash screen."""
    from PySide6.QtWidgets import QApplication

    note = note or (lambda text: None)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    # A background job (Quick Relax, phonons, MD) runs Python in a thread, and the
    # window has to win the interpreter lock back for every event and frame. With
    # Python's default 5 ms turns, turning the view while a relaxation ran stuttered
    # (owner, 21 Dec); 1 ms turns keep the window smooth for a small cost to the job.
    sys.setswitchinterval(GIL_TURN)
    app.setApplicationName("LumaCryst")
    app.setOrganizationName("LumaCryst")
    set_app_icon(app)

    from lumacryst.gui import crash, language, theme
    from lumacryst.render.realtime import gpu

    crash.install()
    theme.apply_mode()  # the light or dark window chrome the user chose (O11)
    language.apply_language()  # and the language, before any widget is built (O11)

    from lumacryst.core import plugins

    plugins.load_all()  # third-party tools, readers and steps (O04)
    note("Starting the graphics…")
    active = gpu.configure(safe_mode)
    log.info("Starting GUI (safe mode: %s)", active)

    note("Loading the structure libraries…")
    from lumacryst.gui.main_window import MainWindow

    note("Building the window…")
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

    from lumacryst.analysis import calculators

    # loading PyTorch would hold up the window, whatever thread it is done on
    calculators.IN_A_PROCESS = True

    # The QApplication has to exist before the keyboard can be asked anything,
    # and the answer has to be in hand before create_window configures the GPU.
    # create_window reuses this instance rather than making a second one.
    first = QApplication.instance() or QApplication(sys.argv[:1])
    # One LumaCryst per user: a second start gives its files to the one that is
    # running and leaves (gui/single_instance.py). Nothing is drawn before this.
    from lumacryst.gui import single_instance

    listener = None
    if not single_instance.allowed_second():
        if single_instance.hand_over(files):
            return 0
        listener = single_instance.Listener(first)
    clock = _StartClock()
    splash = _splash(first)
    clock.mark("splash")

    def note(text: str) -> None:
        clock.mark(text)
        _splash_note(splash, first, text)

    app, window = create_window(files, safe_mode or safe_mode_asked_for(), note=note)
    if listener is not None:
        listener.asked.connect(window.second_start)
    window.show()
    if splash is not None:
        splash.finish(window)
    clock.mark("shown")
    log.info("start-up: %s", clock.report())
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, window.offer_recovery)  # tabs a crash left unsaved (R31)
    code = int(app.exec())
    from lumacryst.analysis import calculator_process

    calculator_process.shutdown()
    return code


def _splash(app):
    """Something on screen at once: the libraries behind the window take seconds to
    load, and until now a start looked like nothing had happened. Never a reason
    not to start, so any failure simply means no splash."""
    try:
        from importlib import resources

        from PySide6.QtCore import Qt
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QSplashScreen

        import lumacryst

        icon = resources.files("lumacryst.gui") / "icons" / "lumacryst-256.png"
        pixmap = QPixmap(str(icon))
        if pixmap.isNull():
            return None
        splash = QSplashScreen(pixmap, Qt.WindowType.WindowStaysOnTopHint)
        splash.showMessage(
            f"LumaCryst {lumacryst.__version__}",
            int(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter),
            Qt.GlobalColor.white,  # the picture is dark; the default is black
        )
        splash.show()
        _let_it_show(app, splash)
        return splash
    except Exception:
        log.debug("no splash screen", exc_info=True)
        return None


def _let_it_show(app, splash, seconds: float = 0.4) -> None:
    """Run the event loop until the splash is really on screen.

    One ``processEvents`` is enough on Windows. On Linux (Wayland above all) and macOS
    a window is only drawn after the display has answered, several events later; the
    long imports that follow then kept it from ever appearing, and the program
    seemed not to have started."""
    import time

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        handle = splash.windowHandle()
        if handle is not None and handle.isExposed():
            splash.repaint()
            app.processEvents()
            return
        time.sleep(0.01)


class _StartClock:
    """How long each stage of start-up took, from when the process started, for the
    log (the owner measured 5-7 s on Windows against about 1.3 s here). ``mark``
    names the stage that starts now."""

    def __init__(self):
        import time

        self._now = time.time
        try:
            import psutil

            start = psutil.Process().create_time()
        except Exception:
            start = time.time()
        self.marks: list[tuple[str, float]] = [("Python and Qt", start)]

    def mark(self, stage: str) -> None:
        self.marks.append((stage.rstrip("…."), self._now()))

    def report(self) -> str:
        parts = [f"{stage} {after - when:.2f} s" for (stage, when), (_, after)
                 in zip(self.marks, self.marks[1:], strict=False)]  # fmt: skip
        total = self.marks[-1][1] - self.marks[0][1]
        return f"{total:.2f} s in all (" + "; ".join(parts) + ")"


def _splash_note(splash, app, text: str) -> None:
    """Say on the splash what is being loaded."""
    if splash is None:
        return
    try:
        from PySide6.QtCore import Qt

        import lumacryst
        from lumacryst.core.i18n import tr

        splash.showMessage(
            f"LumaCryst {lumacryst.__version__}\n{tr(text)}",
            int(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter),
            Qt.GlobalColor.white,  # the picture is dark; the default is black
        )
        app.processEvents()
    except Exception:
        log.debug("no splash message", exc_info=True)
