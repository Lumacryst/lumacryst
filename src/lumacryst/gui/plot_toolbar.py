"""The toolbar above every plot: matplotlib's, with two of its buttons put right.

* **Save** went by the name typed, not by the file type chosen: ``plot.png`` with
  "PDF" chosen wrote a PNG (the same fault #169 fixed in Export Image). Here the type
  chosen wins (``io.images.suffix_for_filter``), PDF comes first, and pictures are
  written at :data:`SAVE_DPI` and cropped to what is drawn.
* **Configure subplots** offered *Tight layout*, which fails with a traceback on a
  figure that lays itself out (``layout="constrained"``) and has a colour bar, as
  the slice, STM and diffraction maps do: matplotlib cannot switch such a figure to
  another layout engine. Those figures already set their own margins, so the button
  says so instead of opening sliders that would do nothing.
"""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.layout_engine import ConstrainedLayoutEngine
from PySide6.QtWidgets import QFileDialog, QMessageBox

#: The file types offered, PDF first.
SAVE_FILTERS = "PDF (*.pdf);;PNG image (*.png);;SVG drawing (*.svg);;EPS (*.eps)"
#: Pixels per inch for pictures (PNG); vector files are drawn, not sampled.
SAVE_DPI = 300


def lays_itself_out(figure) -> bool:
    return isinstance(figure.get_layout_engine(), ConstrainedLayoutEngine)


class PlotToolbar(NavigationToolbar2QT):
    """``NavigationToolbar2QT`` with a Save that keeps the type chosen and a
    Configure Subplots that does not fail on a figure that lays itself out."""

    def save_figure(self, *args):
        from lumacryst.io.images import suffix_for_filter

        name = Path(self.canvas.get_default_filename()).with_suffix(".pdf").name
        path, chosen = QFileDialog.getSaveFileName(self.canvas.parent(), "Save Figure", name,
                                                   SAVE_FILTERS)  # fmt: skip
        if not path:
            return None
        target = suffix_for_filter(path, chosen, SAVE_FILTERS)
        try:
            self.canvas.figure.savefig(target, dpi=SAVE_DPI, bbox_inches="tight")
        except Exception as error:  # a full disk or a read-only folder: say so
            QMessageBox.warning(self, "Save Figure", f"{target.name} was not saved: {error}")
            return None
        return str(target)

    def configure_subplots(self, *args):
        if lays_itself_out(self.canvas.figure):
            QMessageBox.information(
                self, "Margins",
                "This plot sets its own margins and spacing, and keeps them right when the "
                "window is resized, so there is nothing to adjust here.")  # fmt: skip
            return None
        return super().configure_subplots(*args)
