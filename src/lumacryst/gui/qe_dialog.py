"""QE Inputs window (R50): Quantum ESPRESSO inputs as VASP Inputs writes VASP's: task,
functional, spin and +U, magnetic order, k-points and pseudopotentials from the
user's folder, with a preview of every input (editable) and one button to write the
run folder."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis.magnetic_order import (
    LARGE_CELL,
    ORDER_LIMIT,
    MagneticOrder,
    enumerate_orders,
)
from lumacryst.core import settings as user_settings
from lumacryst.core.data import DataCollection
from lumacryst.gui import theme
from lumacryst.gui.background import run_files
from lumacryst.gui.vasp_dialog import DIPOLE, HUBBARD, SPIN, _combo
from lumacryst.io import pseudopotentials as pp
from lumacryst.io.qe_inputs import (
    FUNCTIONALS,
    TASKS,
    VDW,
    QeRun,
    QeSettings,
    mesh_card,
    prepare,
    run_script,
    write_inputs,
)


class QeInputsWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("QE Inputs")
        self.resize(1180, 760)
        self.data: DataCollection | None = None
        self.library: pp.PseudoLibrary | None = None
        self.run: QeRun | None = None
        self.edited: dict[str, str] = {}
        self._syncing = False

        # --- calculation
        self.task = _combo(TASKS, "relax")
        self.functional = _combo(FUNCTIONALS, "PBE")
        self.spin = _combo(SPIN, "auto")
        self.order = QComboBox()
        self.order.setToolTip("Collinear antiferromagnetic orders of this cell and of its "
                              "doubled cells; atoms of one element with opposite moments "
                              "become two species (Fe1, Fe2)")  # fmt: skip
        self._order_tip = self.order.toolTip()
        self.orders: list[MagneticOrder] = []
        self.hubbard = _combo(HUBBARD, "auto")
        self.vdw = _combo(VDW, "none")
        self.dipole = _combo(DIPOLE, "auto")
        self.kspacing = QDoubleSpinBox()
        self.kspacing.setRange(0.03, 1.5)
        self.kspacing.setDecimals(3)
        self.kspacing.setSingleStep(0.01)
        self.kspacing.setValue(0.25)
        self.kspacing.setSuffix(" Å⁻¹")
        self.kspacing.setToolTip("Spacing between k-points, with the 2π (as VASP's "
                                 "KSPACING, so both codes get the same mesh)")  # fmt: skip
        self.mesh_label = QLabel("")
        self.ecutwfc = QDoubleSpinBox()
        self.ecutwfc.setRange(0, 400)
        self.ecutwfc.setDecimals(0)
        self.ecutwfc.setSingleStep(5)
        self.ecutwfc.setSuffix(" Ry")
        self.ecutwfc.setSpecialValueText("Auto (pseudopotentials)")
        self.ecutwfc.setToolTip("Wavefunction cutoff; Auto takes the largest suggested by "
                                "the pseudopotentials (SSSP, PseudoDojo or the file)")  # fmt: skip
        self.charge = QDoubleSpinBox()
        self.charge.setRange(-20.0, 20.0)
        self.charge.setDecimals(2)
        self.charge.setSingleStep(1.0)
        self.charge.setPrefix("q = ")
        self.charge.setToolTip("Charge of the cell in units of |e|: +1 is one electron "
                               "removed (tot_charge)")  # fmt: skip
        k_row = QHBoxLayout()
        k_row.addWidget(self.kspacing)
        k_row.addWidget(self.mesh_label)
        calc = QFormLayout()
        calc.addRow("Task", self.task)
        calc.addRow("Functional", self.functional)
        calc.addRow("Spin", self.spin)
        calc.addRow("Magnetic order", self.order)
        calc.addRow("DFT+U", self.hubbard)
        calc.addRow("van der Waals", self.vdw)
        calc.addRow("Dipole correction", self.dipole)
        calc.addRow("k-point spacing", k_row)
        calc.addRow("ecutwfc", self.ecutwfc)
        calc.addRow("Cell charge", self.charge)
        calc_box = QGroupBox("Calculation")
        calc_box.setLayout(calc)

        # --- pseudopotentials
        self.library_label = QLabel("")
        self.library_label.setWordWrap(True)
        self.library_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.choose_library = QPushButton("Choose Folder…")
        self.clear_library = QPushButton("Forget")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("Element", "File", "Kind", "Cutoffs (Ry)"))
        self.table.verticalHeader().setVisible(False)
        lib_row = QHBoxLayout()
        lib_row.addWidget(self.choose_library)
        lib_row.addWidget(self.clear_library)
        lib_row.addStretch(1)
        potf = QFormLayout()
        potf.addRow(self.library_label)
        potf.addRow(lib_row)
        potf.addRow(self.table)
        pot_box = QGroupBox("Pseudopotentials (your own folder)")
        pot_box.setLayout(potf)

        left = QVBoxLayout()
        left.addWidget(calc_box)
        left.addWidget(pot_box, 1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(460)

        # --- previews
        self.mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.previews = QTabWidget()
        self.views: dict[str, QPlainTextEdit] = {}
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.write_button = QPushButton("Write Files…")
        self.write_button.setDefault(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.write_button)
        right = QVBoxLayout()
        right.addWidget(self.previews, 1)
        right.addLayout(buttons)
        outer = QHBoxLayout(self)
        outer.addWidget(left_widget)
        outer.addLayout(right, 1)

        for box in (self.task, self.functional, self.spin, self.order, self.hubbard, self.vdw,
                    self.dipole):  # fmt: skip
            box.currentIndexChanged.connect(self.regenerate)
        for spin in (self.kspacing, self.ecutwfc, self.charge):
            spin.valueChanged.connect(self.regenerate)
        self.choose_library.clicked.connect(lambda: self.choose_library_dialog())
        self.clear_library.clicked.connect(lambda: self.set_library(None))
        self.write_button.clicked.connect(lambda: self.write_dialog())
        self.library = pp.configured_library()
        self._refresh_library()

    # ------------------------------------------------------------------ library
    def set_library(self, folder: str | Path | None) -> bool:
        """Remember the pseudopotential folder (None forgets it)."""
        if folder is None:
            user_settings.set(pp.SETTINGS_KEY, None)
            self.library = None
        else:
            try:
                library = pp.PseudoLibrary(folder)
            except pp.PseudoError as e:
                QMessageBox.warning(self, "Pseudopotential folder", str(e))
                return False
            user_settings.set(pp.SETTINGS_KEY, str(Path(folder).expanduser()))
            self.library = library
        self._refresh_library()
        self._fill_table()
        self.regenerate()
        return True

    def choose_library_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Your pseudopotential folder")
        if folder:
            self.set_library(folder)

    def _refresh_library(self) -> None:
        if self.library is None:
            self.library_label.setText(
                "No pseudopotential folder set. The inputs then name El.UPF for each "
                "element, with placeholder cutoffs. Choose a folder of UPF files (SSSP, "
                "PseudoDojo, pslibrary or your own); it is remembered for next time.")  # fmt: skip
            self.clear_library.setEnabled(False)
            return
        extra = f", cutoffs from {self.library.table_name}" if self.library.table_name else ""
        self.library_label.setText(f"<b>{self.library.root}</b> ({len(self.library.elements())}"
                                   f" elements{extra})")  # fmt: skip
        self.clear_library.setEnabled(True)

    # ------------------------------------------------------------------ data
    def set_data(self, data: DataCollection) -> None:
        self.data = data
        self.edited = {}
        self._fill_table()
        self._fill_orders()
        self.regenerate()

    def _fill_orders(self) -> None:
        structure = self.data.structure if self.data else None
        try:
            self.orders = enumerate_orders(structure) if structure is not None else []
        except Exception:  # unusual cells: ferromagnetic only
            self.orders = []
        self._syncing = True
        try:
            self.order.clear()
            self.order.addItem("Ferromagnetic", -1)
            for k, o in enumerate(self.orders):
                self.order.addItem(f"{o.name} ({o.n_atoms} atoms)", k)
                self.order.setItemData(k + 1, o.description, Qt.ItemDataRole.ToolTipRole)
            self.order.setEnabled(bool(self.orders))
            big = structure is not None and len(structure) > ORDER_LIMIT
            self.order.setToolTip(LARGE_CELL if big else self._order_tip)
        finally:
            self._syncing = False

    def _fill_table(self) -> None:
        elements = list(dict.fromkeys(self.data.structure.symbols)) if self.data else []
        self._syncing = True
        try:
            self.table.setRowCount(len(elements))
            for r, el in enumerate(elements):
                self.table.setItem(r, 0, QTableWidgetItem(el))
                box = QComboBox()
                files = self.library.choices(el) if self.library is not None else []
                for p in files:
                    box.addItem(p.name, p.name)
                if not files:
                    box.addItem(f"{el}.UPF (not found)", None)
                box.currentIndexChanged.connect(self.regenerate)
                self.table.setCellWidget(r, 1, box)
        finally:
            self._syncing = False

    def settings(self) -> QeSettings:
        choices = {}
        for r in range(self.table.rowCount()):
            box = self.table.cellWidget(r, 1)
            if box is not None and box.currentData():
                choices[self.table.item(r, 0).text()] = box.currentData()
        return QeSettings(task=self.task.currentData(),
                          functional=self.functional.currentData(),
                          spin=self.spin.currentData(), hubbard_u=self.hubbard.currentData(),
                          vdw=self.vdw.currentData(), dipole=self.dipole.currentData(),
                          kspacing=self.kspacing.value(),
                          ecutwfc=float(self.ecutwfc.value()) or None, pseudos=choices,
                          magnetic_order=self.selected_order(),
                          charge=self.charge.value())  # fmt: skip

    def selected_order(self) -> MagneticOrder | None:
        k = self.order.currentData()
        if k is None or k < 0 or k >= len(self.orders) or self.spin.currentData() == "off":
            return None
        return self.orders[k]

    # ------------------------------------------------------------------ previews
    def regenerate(self, *_args) -> None:
        if self._syncing or self.data is None:
            return
        s = self.settings()
        self.order.setEnabled(bool(self.orders) and s.spin != "off")
        try:
            self.run = prepare(self.data, s, self.library)
        except Exception as e:
            self.run = None
            self.status.setText(theme.span(str(e), "error"))
            self.write_button.setEnabled(False)
            return
        _card, mesh = mesh_card(self.run.structure, s.kspacing)
        self.mesh_label.setText(f"mesh {mesh[0]} × {mesh[1]} × {mesh[2]}")
        self._show_pseudos()
        self.edited = {}
        current = self.previews.tabText(self.previews.currentIndex())
        self._syncing = True
        self.previews.clear()
        self.views = {}
        for name, text in [*self.run.inputs.items(), ("run.sh", run_script(self.run)),
                           ("Notes", "\n".join(self.run.notes))]:  # fmt: skip
            view = QPlainTextEdit(text)
            view.setFont(self.mono)
            view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            if name in self.run.inputs:
                view.textChanged.connect(lambda n=name, v=view: self._edited(n, v))
                view.setToolTip("You can edit this input before writing it; changing a "
                                "setting on the left writes it again.")  # fmt: skip
            else:
                view.setReadOnly(True)
            self.views[name] = view
            self.previews.addTab(view, name)
        for i in range(self.previews.count()):
            if self.previews.tabText(i) == current:
                self.previews.setCurrentIndex(i)
        self._syncing = False
        self.write_button.setEnabled(True)
        pseudo = "pseudo/ with the pseudopotentials" if self.library else "an empty pseudo/"
        self.status.setText(f"Writes {', '.join(self.run.inputs)}, run.sh, README.txt and "
                            f"{pseudo}")  # fmt: skip

    def _edited(self, name: str, view: QPlainTextEdit) -> None:
        if not self._syncing:
            self.edited[name] = view.toPlainText()

    def _show_pseudos(self) -> None:
        for r in range(self.table.rowCount()):
            el = self.table.item(r, 0).text()
            p = self.run.pseudos.get(el) if self.run else None
            kind = p.kind if p else "—"
            cut = (f"{p.wfc_cutoff or 0:.0f} / {p.rho_cutoff or 0:.0f}" if p and p.wfc_cutoff
                   else "—")  # fmt: skip
            self.table.setItem(r, 2, QTableWidgetItem(kind))
            item = QTableWidgetItem(cut)
            if p:
                item.setToolTip(p.describe())
            self.table.setItem(r, 3, item)
        self.table.resizeColumnsToContents()

    # ------------------------------------------------------------------ writing
    def write_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Write Quantum ESPRESSO inputs into")
        if folder:
            self.write(folder)

    def write(self, folder: str | Path) -> Path | None:
        if self.run is None:
            return None
        try:
            run, edited = self.run, self.edited
            written = run_files(self, "Writing the inputs",
                                lambda: write_inputs(run, folder, edited))  # fmt: skip
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Could not write", str(e))
            return None
        self.status.setText(f"Written to {written}")
        return written
