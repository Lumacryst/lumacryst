"""Electronic Structure window (J01, J02, J03): band structure, DOS/PDOS and band gap
from DFT output, with publication-quality export."""

from __future__ import annotations

import logging
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.electronic import describe_gap
from lumacryst.core.electronic import ElectronicStructure
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.visual import plots
from lumacryst.visual.plots import PlotSettings

log = logging.getLogger(__name__)

KIND_LABELS = {"both": "Bands + DOS", "bands": "Band structure", "dos": "Density of states"}
REFERENCES = {"auto": "Auto (VBM, or E_F for metals)", "fermi": "Fermi level", "vbm": "VBM"}
SPINS = {"both": "Both", "up": "Spin up", "down": "Spin down"}
FIGURE_FILTER = "PNG image (*.png);;PDF (*.pdf);;SVG (*.svg)"


class ElectronicWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Electronic Structure")
        self.resize(1100, 680)
        self.es: ElectronicStructure | None = None
        self.base: ElectronicStructure | None = None
        self.title = ""
        self._syncing = False

        # --- summary
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_box = QGroupBox("Summary")
        QVBoxLayout(summary_box).addWidget(self.summary)

        # --- controls
        self.kind = QComboBox()
        self.reference = QComboBox()
        for key, label in REFERENCES.items():
            self.reference.addItem(label, key)
        self.emin = QDoubleSpinBox()
        self.emax = QDoubleSpinBox()
        for box, value in ((self.emin, -4.0), (self.emax, 4.0)):
            box.setRange(-100, 100)
            box.setSingleStep(0.5)
            box.setDecimals(2)
            box.setSuffix(" eV")
            box.setValue(value)
            box.setKeyboardTracking(False)
        self.spin = QComboBox()
        for key, label in SPINS.items():
            self.spin.addItem(label, key)
        self.broadening = QDoubleSpinBox()
        self.broadening.setRange(0, 1)
        self.broadening.setSingleStep(0.02)
        self.broadening.setDecimals(3)
        self.broadening.setSuffix(" eV")
        self.broadening.setKeyboardTracking(False)
        self.projections = QListWidget()
        self.projections.setMinimumHeight(140)
        energy = QHBoxLayout()
        energy.addWidget(self.emin)
        energy.addWidget(QLabel("to"))
        energy.addWidget(self.emax)
        form = QFormLayout()
        form.addRow("Plot", self.kind)
        form.addRow("Energy zero", self.reference)
        form.addRow("Window", energy)
        form.addRow("Spin", self.spin)
        form.addRow("DOS broadening", self.broadening)
        self.total_dos = QCheckBox("Total DOS")
        self.total_dos.setChecked(True)
        self.total_dos.setToolTip(
            "Draw the total density of states. Untick it to see only the projections "
            "ticked below, on their own scale."
        )
        form.addRow("", self.total_dos)
        form.addRow(QLabel("Projections (fat bands, PDOS)"))
        form.addRow(self.projections)

        self.load_dos_button = QPushButton("Load DOS from…")
        self.load_dos_button.setToolTip(
            "Add the DOS of the self-consistent run this band path was computed from"
        )
        self.masses_button = QPushButton("Effective Masses…")
        self.masses_button.setToolTip("Parabolic fits at the band edges along the path (J04)")
        self.export_figure_button = QPushButton("Export Figure…")
        self.export_data_button = QPushButton("Export Data…")
        buttons = QVBoxLayout()
        for b in (self.load_dos_button, self.masses_button, self.export_figure_button,
                  self.export_data_button):  # fmt: skip
            buttons.addWidget(b)

        left = QVBoxLayout()
        left.addWidget(summary_box)
        left.addLayout(form)
        left.addLayout(buttons)
        left.addStretch(1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(300)

        # --- figure
        # Fixed screen dpi: other libraries may change the global matplotlib defaults.
        self.figure = Figure(figsize=(7, 5), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)
        self.message = QLabel("")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        right.addWidget(self.message)

        outer = QHBoxLayout(self)
        outer.addWidget(left_widget)
        outer.addLayout(right, 1)

        for w in (self.kind, self.reference, self.spin):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.emin, self.emax, self.broadening):
            w.valueChanged.connect(self.redraw)
        self.projections.itemChanged.connect(self.redraw)
        self.total_dos.toggled.connect(self.redraw)
        self.load_dos_button.clicked.connect(self.load_dos_dialog)
        self.masses_button.clicked.connect(self.show_masses)
        self.export_figure_button.clicked.connect(self.export_figure_dialog)
        self.export_data_button.clicked.connect(self.export_data_dialog)

    # ------------------------------------------------------------------ data
    def set_data(self, es: ElectronicStructure | None, title: str = "", kind: str | None = None,
                 base: ElectronicStructure | None = None):  # fmt: skip
        """Show ``es``. ``base`` is the document's data it derives from (differs when a
        DOS from another run was added)."""
        same = es is self.es
        self.es, self.title = es, title or self.title
        self.base = base if base is not None else es
        if es is None:
            self.summary.setText("Open a vasprun.xml to see bands and DOS.")
            self.figure.clear()
            self.canvas.draw_idle()
            return
        if not same:
            self._populate()
        if kind and self.kind.findData(kind) >= 0:
            self.kind.setCurrentIndex(self.kind.findData(kind))
        self.redraw()

    def _populate(self) -> None:
        es = self.es
        self._syncing = True
        try:
            current = self.kind.currentData()
            self.kind.clear()
            for k in plots.available_kinds(es):
                self.kind.addItem(KIND_LABELS[k], k)
            if current and self.kind.findData(current) >= 0:
                self.kind.setCurrentIndex(self.kind.findData(current))
            two_spins = es.nspin == 2 and not plots.spins_identical(es)
            self.spin.setEnabled(two_spins)
            if not two_spins:
                self.spin.setCurrentIndex(0)
            self.projections.clear()
            for key in es.projection_keys:
                item = QListWidgetItem(key)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Unchecked)
                self.projections.addItem(item)
            has_path = es.bands is not None and es.bands.path
            self.load_dos_button.setEnabled(has_path)
            gapped = es.gap is not None and not es.gap.is_metal
            self.masses_button.setEnabled(has_path and gapped)
            self.masses_button.setToolTip(
                "Parabolic fits at the band edges along the path (J04)" if has_path and gapped
                else "Needs a band-structure path of a semiconductor or insulator"
            )  # fmt: skip
        finally:
            self._syncing = False
        self._update_summary()

    def _update_summary(self) -> None:
        es = self.es
        lines = []
        if self.title:
            lines.append(f"<b>{self.title}</b>")
        lines.append(describe_gap(es.gap, es.bands))
        lines.append(f"E<sub>F</sub> = {es.efermi:.4f} eV")
        if es.gap is not None and not es.gap.is_metal:
            lines.append(f"VBM {es.gap.vbm:.4f} eV, CBM {es.gap.cbm:.4f} eV")
        if es.nelect is not None:
            lines.append(f"Electrons: {es.nelect:g}")
        if es.nspin == 2:
            lines.append("Spin polarised, " + ("non-magnetic" if plots.spins_identical(es)
                                                else "magnetic"))  # fmt: skip
        b = es.bands
        if b is not None:
            what = "band path" if b.path else "k-point mesh"
            lines.append(f"{b.nk} k-points ({what}), {b.nbands} bands")
        source = es.details.get("dos source")
        if source:
            lines.append(f"DOS from {source}")
        run = es.details.get("run type")
        if run and run != "?":
            lines.append(f"{es.code} {run}")
        self.summary.setText("<br>".join(lines))

    def settings(self) -> PlotSettings:
        keys = tuple(
            self.projections.item(i).text()
            for i in range(self.projections.count())
            if self.projections.item(i).checkState() == Qt.CheckState.Checked
        )
        return PlotSettings(
            reference=self.reference.currentData() or "auto",
            emin=self.emin.value(),
            emax=self.emax.value(),
            spins=self.spin.currentData() if self.spin.isEnabled() else "both",
            projections=keys,
            dos_smearing=self.broadening.value(),
            show_total_dos=self.total_dos.isChecked(),
        )

    def kind_shown(self) -> str:
        return self.kind.currentData() or "auto"

    # ------------------------------------------------------------------ drawing
    def redraw(self, *_args) -> None:
        if self._syncing or self.es is None:
            return
        s = self.settings()
        if s.emax <= s.emin:
            self.message.setText("The energy window is empty.")
            return
        try:
            plots.draw(self.figure, self.es, s, self.kind_shown())
            self.message.setText("")
        except ValueError as e:
            self.figure.clear()
            self.message.setText(str(e))
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ actions
    def show_masses(self):
        """Table of effective masses (J04)."""
        from lumacryst.analysis.effective_mass import effective_masses

        try:
            masses = effective_masses(self.es)
        except ValueError as e:
            QMessageBox.information(self, "Effective Masses", str(e))
            return None
        magnetic = self.es.nspin == 2 and not plots.spins_identical(self.es)
        dlg = MassesDialog(masses, 2 if magnetic else 1, self)
        dlg.show()
        self._masses_dialog = dlg
        return dlg

    def load_dos_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "DOS from the self-consistent run", "", "VASP output (vasprun*.xml*)"
        )
        if path:
            self.load_dos(path)

    def load_dos(self, path: str | Path) -> bool:
        from lumacryst.io.electronic import ElectronicReadError, read_vasprun

        try:
            _s, other = read_vasprun(path, projections=False)
            es = self.es.with_dos(other, Path(path).parent.name + "/" + Path(path).name)
        except (ElectronicReadError, ValueError) as e:
            QMessageBox.warning(self, "Could not load the DOS", str(e))
            return False
        ticked = self.settings().projections
        self.set_data(es, kind="both", base=self.base)
        self.set_projections(ticked)  # keep the user's choice
        return True

    def export_figure_dialog(self) -> None:
        stem = (self.title or "electronic").split()[0]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Figure", f"{stem}-{self.kind_shown()}.png", FIGURE_FILTER
        )
        if path:
            self.export_figure(path)

    def export_figure(self, path: str | Path, dpi: int = 300) -> Path:
        path = Path(path)
        self.figure.savefig(path, dpi=dpi, bbox_inches="tight")
        return path

    def export_data_dialog(self) -> None:
        kind = "bands" if self.kind_shown() in ("bands", "both") else "dos"
        stem = (self.title or "electronic").split()[0]
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Data", f"{stem}-{kind}.csv", "CSV (*.csv)"
        )
        if path:
            self.export_data(path, kind)

    def export_data(self, path: str | Path, kind: str) -> Path:
        return plots.export_csv(self.es, self.settings(), path, kind)

    def set_projections(self, keys) -> None:
        """Tick these projections (used by tests and scripts)."""
        wanted = set(keys)
        self._syncing = True
        for i in range(self.projections.count()):
            item = self.projections.item(i)
            item.setCheckState(Qt.CheckState.Checked if item.text() in wanted
                               else Qt.CheckState.Unchecked)  # fmt: skip
        self._syncing = False
        self.redraw()


class MassesDialog(QWidget):
    COLUMNS = ("Carrier", "Band", "Spin", "Direction", "m*/mₑ", "Points", "Span (Å⁻¹)",
               "Fit RMS (meV)")  # fmt: skip

    def __init__(self, masses, nspin: int, parent=None):
        from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Effective Masses")
        self.resize(720, 360)
        self.masses = masses
        table = QTableWidget(len(masses), len(self.COLUMNS))
        table.setHorizontalHeaderLabels(self.COLUMNS)
        for r, m in enumerate(masses):
            cells = (m.carrier, str(m.band + 1), ("↑", "↓")[m.spin] if nspin == 2 else "",
                     m.direction, f"{m.mass:.3f}", str(m.n_points), f"{m.span:.3f}",
                     f"{m.residual * 1000:.1f}")  # fmt: skip
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c >= 4:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                table.setItem(r, c, item)
        table.resizeColumnsToContents()
        table.setColumnHidden(2, nspin != 2)  # spin only matters for magnetic runs
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table = table
        note = QLabel(
            "Parabolic fits E = E₀ + ħ²k²/2m* at the VBM (holes) and CBM (electrons) along "
            "the band path; m* is along that direction only, holes reported positive. "
            "Check the span: for strongly non-parabolic bands (e.g. GaAs-like) a k-spacing "
            "of 0.04 Å⁻¹ already overestimates m* by ~20 %; use a denser path near the "
            "band edges for publication values."
        )
        note.setWordWrap(True)
        copy = QPushButton("Copy Table")
        copy.clicked.connect(self.copy)
        col = QVBoxLayout(self)
        col.addWidget(table, 1)
        col.addWidget(note)
        col.addWidget(copy, 0, Qt.AlignmentFlag.AlignRight)

    def as_text(self) -> str:
        lines = ["\t".join(self.COLUMNS)]
        for r in range(self.table.rowCount()):
            lines.append("\t".join(self.table.item(r, c).text() for c in range(len(self.COLUMNS))))
        return "\n".join(lines)

    def copy(self) -> None:
        from PySide6.QtGui import QGuiApplication

        QGuiApplication.clipboard().setText(self.as_text())
