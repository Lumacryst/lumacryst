"""Potential alignment for defects and band offsets (F13)."""

from __future__ import annotations

from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.alignment import (
    DEFAULT_RADIUS,
    AlignmentError,
    band_offset,
    defect_alignment,
)
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme
from lumacryst.gui.plot_toolbar import PlotToolbar
from lumacryst.io.volumetric import VolumetricReadError, read_volumetric


def _spin(lo, hi, value, step=0.1, suffix="", decimals=3) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    return s


class AlignmentWindow(QWidget):
    """ΔV between a defect cell and the perfect one, and band offsets (F13)."""

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle("Potential Alignment")
        self.resize(820, 620)
        self.data: DataCollection | None = None
        self.result = None
        self.deformation = None
        self._bulk = None  # (structure, grid) of the perfect supercell

        self.reference = QLineEdit()
        self.reference.setPlaceholderText("LOCPOT of the perfect supercell")
        browse = QPushButton("Choose…")
        browse.clicked.connect(self.choose_reference)
        row = QHBoxLayout()
        row.addWidget(self.reference, 1)
        row.addWidget(browse)
        self.radius = _spin(0.2, 5.0, DEFAULT_RADIUS, 0.1, " Å")
        self.far = _spin(0.0, 50.0, 0.0, 0.5, " Å")
        self.far.setSpecialValueText("a quarter of the cell")
        self.charge = _spin(-8.0, 8.0, 0.0, 1.0, " e", decimals=2)
        for widget in (self.radius, self.far, self.charge):
            widget.valueChanged.connect(self.recompute)
        form = QFormLayout()
        form.addRow("Averaging radius", self.radius)
        form.addRow("Sites counted from", self.far)
        form.addRow("Defect charge", self.charge)

        self.summary = QPlainTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(120)
        self.figure = Figure(figsize=(5, 3), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = PlotToolbar(self.canvas, self)

        defects = QGroupBox("Defect alignment")
        box = QVBoxLayout(defects)
        box.addWidget(QLabel("Perfect supercell"))
        box.addLayout(row)
        box.addLayout(form)
        box.addWidget(self.summary)

        # -- band offsets
        self.a_edge = _spin(-30.0, 30.0, 0.0, 0.1, " eV")
        self.a_reference = _spin(-100.0, 100.0, 0.0, 0.1, " eV")
        self.b_edge = _spin(-30.0, 30.0, 0.0, 0.1, " eV")
        self.b_reference = _spin(-100.0, 100.0, 0.0, 0.1, " eV")
        self.lineup = _spin(-50.0, 50.0, 0.0, 0.1, " eV")
        self.offset_note = QLabel()
        self.offset_note.setWordWrap(True)
        for widget in (self.a_edge, self.a_reference, self.b_edge, self.b_reference,
                       self.lineup):  # fmt: skip
            widget.valueChanged.connect(self.recompute_offset)
        offsets = QGroupBox("Band offset")
        offset_form = QFormLayout(offsets)
        offset_form.addRow("A: band edge", self.a_edge)
        offset_form.addRow("A: average potential", self.a_reference)
        offset_form.addRow("B: band edge", self.b_edge)
        offset_form.addRow("B: average potential", self.b_reference)
        offset_form.addRow("Lineup V̄(A) − V̄(B)", self.lineup)
        offset_form.addRow(self.offset_note)

        # ---- deformation potentials (J11)
        self.strain_table = QTableWidget(5, 2)
        self.strain_table.setHorizontalHeaderLabels(["Strain (%)", "Band edge (eV)"])
        self.strain_table.verticalHeader().setVisible(False)
        self.strain_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.strain_table.setMaximumHeight(170)
        for row in range(self.strain_table.rowCount()):
            for column in range(2):
                self.strain_table.setItem(row, column, QTableWidgetItem(""))
        self.strain_table.itemChanged.connect(lambda *_: self.recompute_deformation())
        self.deformation_note = QLabel(
            "Enter a band edge at several strains — from the same calculation repeated "
            "on strained cells — to fit dE/dstrain."
        )
        self.deformation_note.setWordWrap(True)
        deformation = QGroupBox("Deformation potential")
        deformation_form = QFormLayout(deformation)
        deformation_form.addRow(self.strain_table)
        deformation_form.addRow(self.deformation_note)

        copy = QPushButton("Copy Report")
        copy.clicked.connect(self.copy)
        note = QLabel(theme.span(
            "The alignment comes from the sites far from the defect; the formation "
            "energy of a defect of charge q gains qΔV. The lineup for a band offset is "
            "the difference of the macroscopic averages deep inside each side (Work "
            "Function window)."))  # fmt: skip
        note.setWordWrap(True)
        left = QVBoxLayout()
        left.addWidget(defects)
        left.addWidget(offsets)
        left.addWidget(deformation)
        left.addWidget(note)
        left.addWidget(copy)
        left.addStretch(1)
        right = QVBoxLayout()
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        lay = QHBoxLayout(self)
        lay.addLayout(left, 2)
        lay.addLayout(right, 3)
        self.recompute_offset()
        self.recompute_deformation()

    # -- data
    def set_data(self, data: DataCollection | None) -> None:
        self.data = data
        self.recompute()

    def choose_reference(self) -> str:
        path, _ = QFileDialog.getOpenFileName(self, "Perfect supercell potential", "",
                                              "Volumetric data (LOCPOT* CHGCAR* *.cube *.xsf);;"
                                              "All files (*)")  # fmt: skip
        return self.load_reference(path) if path else ""

    def load_reference(self, path) -> str:
        try:
            structure, grid = read_volumetric(path)
        except (VolumetricReadError, OSError, ValueError) as e:
            self.summary.setPlainText(str(e))
            return ""
        if structure is None:
            self.summary.setPlainText("That file has no structure in it.")
            return ""
        self._bulk = (structure, grid)
        self.reference.setText(str(path))
        self.recompute()
        return str(path)

    # -- the work
    def recompute(self) -> bool:
        self.figure.clear()
        self.result = None
        data = self.data
        if data is None or data.volumetric is None:
            self.summary.setPlainText("Open the defect supercell's LOCPOT first.")
            self.canvas.draw_idle()
            return False
        if self._bulk is None:
            self.summary.setPlainText("Choose the perfect supercell's potential file.")
            self.canvas.draw_idle()
            return False
        try:
            self.result = defect_alignment(
                data.structure, data.volumetric, self._bulk[0], self._bulk[1],
                radius=float(self.radius.value()),
                far=float(self.far.value()) or None,
            )  # fmt: skip
        except AlignmentError as e:
            self.summary.setPlainText(str(e))
            self.canvas.draw_idle()
            return False
        charge = float(self.charge.value())
        text = self.result.text
        if charge:
            text += (
                f"\nCorrection for q = {charge:+g}: qΔV = {self.result.correction(charge):+.4f} eV"
            )
        self.summary.setPlainText(text)
        self.redraw()
        return True

    def redraw(self) -> None:
        self.figure.clear()
        if self.result is None:
            self.canvas.draw_idle()
            return
        axes = self.figure.add_subplot(111)
        r = self.result
        axes.axhline(r.shift, color="#009E73", lw=1.2, label=f"ΔV = {r.shift:+.4f} eV")
        axes.plot(r.distances[~r.far], r.differences[~r.far], "o", ms=4, color="#999999",
                  label="near the defect")  # fmt: skip
        axes.plot(r.distances[r.far], r.differences[r.far], "o", ms=4, color="#0072B2",
                  label="far (used)")  # fmt: skip
        axes.set_xlabel("Distance from the defect (Å)")
        axes.set_ylabel("Site potential, defect − perfect (eV)")
        axes.legend(fontsize=8, frameon=False)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def recompute_offset(self) -> float:
        offset = band_offset(self.a_edge.value(), self.a_reference.value(),
                             self.b_edge.value(), self.b_reference.value(),
                             self.lineup.value())  # fmt: skip
        self.offset_note.setText(offset.text.replace("\n", "<br>"))
        return offset.offset

    def strain_points(self) -> tuple[list[float], list[float]]:
        """The (strain, energy) rows that have both numbers filled in."""
        strains: list[float] = []
        energies: list[float] = []
        for row in range(self.strain_table.rowCount()):
            cells = [self.strain_table.item(row, column) for column in range(2)]
            if any(cell is None or not cell.text().strip() for cell in cells):
                continue
            try:
                strains.append(float(cells[0].text()) / 100.0)  # the column is per cent
                energies.append(float(cells[1].text()))
            except ValueError:
                continue
        return strains, energies

    def recompute_deformation(self):
        """Fit the deformation potential through the rows the user has filled in (J11)."""
        from lumacryst.analysis.alignment import deformation_potential

        strains, energies = self.strain_points()
        if len(strains) < 2:
            self.deformation = None
            self.deformation_note.setText(
                "Enter a band edge at two or more strains to fit dE/dstrain; three or "
                "more let the fit be judged."
            )
            return None
        try:
            self.deformation = deformation_potential(strains, energies)
        except AlignmentError as error:
            self.deformation = None
            self.deformation_note.setText(str(error))
            return None
        lines = [self.deformation.text, *self.deformation.warnings]
        self.deformation_note.setText("  ".join(lines))
        return self.deformation

    def report(self) -> str:
        lines = []
        if self.result is not None:
            lines.append(self.result.text)
            charge = float(self.charge.value())
            if charge:
                lines.append(f"qΔV = {self.result.correction(charge):+.4f} eV at q = {charge:+g}")
            lines.append("")
            lines.append("distance (Å),defect - perfect (eV),far")
            for d, v, far in zip(self.result.distances, self.result.differences,
                                 self.result.far, strict=True):  # fmt: skip
                lines.append(f"{d:.4f},{v:.6f},{'yes' if far else 'no'}")
        lines.append(band_offset(self.a_edge.value(), self.a_reference.value(),
                                 self.b_edge.value(), self.b_reference.value(),
                                 self.lineup.value()).text)  # fmt: skip
        return "\n".join(lines)

    def copy(self) -> str:
        text = self.report()
        QApplication.clipboard().setText(text)
        return text

    def export_csv(self, path) -> Path:
        path = Path(path)
        path.write_text(self.report(), encoding="utf-8")
        return path
