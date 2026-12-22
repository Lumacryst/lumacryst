"""The plot toolbar (22 Dec report): Save keeps the file type chosen, and Configure
Subplots no longer fails on a figure that lays itself out and has a colour bar."""

import numpy as np
import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def toolbar(tmp_path):
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui.plot_toolbar import PlotToolbar

    QApplication.instance() or QApplication([])
    figure = Figure(figsize=(4, 3), layout="constrained")
    ax = figure.add_subplot()
    figure.colorbar(ax.imshow(np.arange(16.0).reshape(4, 4)), ax=ax)
    canvas = FigureCanvasQTAgg(figure)
    bar = PlotToolbar(canvas, None)
    yield bar
    bar.deleteLater()


def test_matplotlib_alone_fails_as_reported(toolbar):
    with pytest.raises(RuntimeError, match="Colorbar layout"):
        toolbar.canvas.figure.tight_layout()


def test_configure_subplots_explains_instead_of_failing(toolbar, monkeypatch):
    from lumacryst.gui import plot_toolbar as pt

    said = []
    monkeypatch.setattr(pt.QMessageBox, "information", lambda *a: said.append(a[2]))
    assert toolbar.configure_subplots() is None and "sets its own margins" in said[0]


def test_save_keeps_the_type_chosen(toolbar, tmp_path, monkeypatch):
    from lumacryst.gui import plot_toolbar as pt

    typed = tmp_path / "figure.png"
    monkeypatch.setattr(pt.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(typed), "PDF (*.pdf)"))  # fmt: skip
    saved = toolbar.save_figure()
    assert saved.endswith("figure.pdf") and (tmp_path / "figure.pdf").read_bytes()[:4] == b"%PDF"
    assert not typed.exists()
    monkeypatch.setattr(pt.QFileDialog, "getSaveFileName",
                        lambda *a, **k: (str(typed), "PNG image (*.png)"))  # fmt: skip
    assert toolbar.save_figure().endswith("figure.png") and typed.exists()


def test_every_plot_window_uses_it():
    from pathlib import Path

    gui = Path(__file__).resolve().parents[1] / "src" / "lumacryst" / "gui"
    direct = [
        p.name
        for p in gui.glob("*.py")
        if p.name != "plot_toolbar.py" and "NavigationToolbar2QT(" in p.read_text("utf-8")
    ]
    assert direct == []
