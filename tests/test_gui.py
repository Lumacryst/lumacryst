"""GUI smoke tests on an offscreen Qt platform. Skipped without PySide6 or a GPU adapter."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pygfx")
wgpu = pytest.importorskip("wgpu")

from ase.build import molecule  # noqa: E402
from ase.io import write  # noqa: E402


def _has_adapter() -> bool:
    try:
        return wgpu.gpu.request_adapter_sync() is not None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_adapter(), reason="no GPU adapter available")


@pytest.fixture(scope="module")
def window():
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.resize(800, 600)
    win.show()
    app.processEvents()
    yield win
    win.close()


@pytest.fixture
def h2o_file(tmp_path):
    path = tmp_path / "water.xyz"
    write(path, molecule("H2O"))
    return path


def test_open_file_updates_status(window, h2o_file):
    assert window.open_file(h2o_file)
    text = window.status_label.text()
    assert "H2O" in text and "3 atoms" in text and "2 bonds" in text
    assert "water.xyz" in window.windowTitle()


def test_open_bad_file_shows_warning(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    bad = tmp_path / "bad.cif"
    bad.write_text("nonsense")
    assert not window.open_file(bad)
    assert shown


def test_style_changes_and_export(window, h2o_file, tmp_path):
    from PIL import Image

    window.open_file(h2o_file)
    for mode in ("space-filling", "stick", "ball-and-stick"):
        window.set_style(mode=mode)
    window.set_style(projection="orthographic")
    window.set_style(projection="perspective")
    out = window.export_image(tmp_path / "shot.png", scale=2, transparent=True)
    w, h = window.canvas.get_logical_size()
    img = Image.open(out)
    assert img.size == (int(w * 2), int(h * 2)) and img.mode == "RGBA"


def test_bug_dialog_builds_report(window, monkeypatch):
    from PySide6.QtGui import QDesktopServices

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    from lumacryst.gui.bug_dialog import BugReportDialog

    dlg = BugReportDialog(window, logs="log line")
    dlg.load_system_info(include_gpu=False)
    dlg.title.setText("Viewer froze")
    dlg.description.setPlainText("It froze after rotating")
    dlg.open_report()
    assert opened and opened[0].startswith("https://github.com/Lumacryst/lumacryst/issues/new?")
    assert "Viewer" in opened[0] and "LumaCryst" in opened[0]


def test_crash_handler_writes_report(tmp_path, monkeypatch):
    from lumacryst.gui import crash

    monkeypatch.setattr(crash, "log_dir", lambda: tmp_path)
    monkeypatch.setattr(crash, "_show_dialog", lambda text, path: None)
    try:
        raise RuntimeError("boom")
    except RuntimeError as e:
        crash.handle_exception(type(e), e, e.__traceback__)
    reports = list(tmp_path.glob("crash-*.txt"))
    assert reports and "RuntimeError: boom" in reports[0].read_text()


def test_ribbon_has_all_tabs_and_groups(window):
    from lumacryst.commands.registry import TABS

    tabs = [window.ribbon.tabs.tabText(i) for i in range(window.ribbon.tabs.count())]
    assert tabs == list(TABS)
    assert len(window.ribbon.buttons()) == len(window.registry)


def test_tools_enable_with_context(window, h2o_file, tmp_path):
    from ase.build import fcc111

    window.data = None
    window.update_commands()
    assert window.actions["file.open"].isEnabled()
    assert not window.actions["file.export_image"].isEnabled()
    assert "Open or build" in window.actions["file.export_image"].toolTip()

    window.open_file(h2o_file)  # molecule: no cell
    assert window.actions["file.export_image"].isEnabled()
    assert not window.actions["view.along_c"].isEnabled()
    assert "unit cell" in window.actions["view.along_c"].toolTip()

    slab = tmp_path / "slab.vasp"
    write(slab, fcc111("Pt", (3, 3, 3), vacuum=7.0), format="vasp")
    window.open_file(slab)
    assert "slab" in window.status_label.text()
    assert window.actions["view.along_c"].isEnabled()
    window.actions["view.along_c"].trigger()  # top view, must not raise
    # Placeholders follow the context rules and say they are coming.
    sites = window.actions["surface.sites"]
    assert sites.isEnabled() and "D04" in sites.toolTip()
    sites.trigger()
    assert "coming in a future version" in window.statusBar().currentMessage()

    window.open_file(h2o_file)  # a molecule: surface tools don't apply
    assert not sites.isEnabled() and "slab or cluster" in sites.toolTip()


def test_checkable_tools_follow_style(window, h2o_file):
    window.open_file(h2o_file)
    window.actions["view.style.space-filling"].trigger()
    assert window.style_.mode == "space-filling"
    assert window.actions["view.style.space-filling"].isChecked()
    assert not window.actions["view.style.ball-and-stick"].isChecked()
    window.actions["view.bonds"].trigger()
    assert window.style_.show_bonds is False and not window.actions["view.bonds"].isChecked()
    window.actions["view.bonds"].trigger()
    window.actions["view.style.ball-and-stick"].trigger()


def test_ribbon_collapses(window):
    window.ribbon.set_collapsed(True)
    assert window.ribbon.collapsed and not window.ribbon.pages.isVisible()
    window.ribbon.set_collapsed(False)
    assert not window.ribbon.collapsed


def test_menus_built_from_registry(window):
    titles = [a.text() for a in window.menuBar().actions()]
    assert titles == ["&File", "&Edit", "&View", "&Tools", "&Help"]
