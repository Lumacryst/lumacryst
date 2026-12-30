"""VASP Inputs window (I01-I04): task, functional, spin/+U, magnetic order, k-points and
POTCARs, with live previews of every file and one button to write the folder(s)."""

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
    QSpinBox,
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
from lumacryst.io import potcar as pot
from lumacryst.io.vasp_inputs import (
    FUNCTIONALS,
    TASKS,
    VDW,
    InputFiles,
    VaspSettings,
    kpoint_mesh,
    prepare,
    write_inputs,
)

SPIN = {"auto": "Auto (magnetic elements)", "on": "On", "off": "Off"}
HUBBARD = {"auto": "Auto (Materials Project U)", "off": "Off"}
DIPOLE = {"auto": "Auto (slabs)", "on": "On", "off": "Off"}


def _combo(options: dict, default: str) -> QComboBox:
    box = QComboBox()
    for key, label in options.items():
        box.addItem(label, key)
    box.setCurrentIndex(list(options).index(default))
    return box


class VaspInputsWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("VASP Inputs")
        self.resize(1180, 760)
        self.data: DataCollection | None = None
        self.library: pot.PotcarLibrary | None = None
        self.files: list[InputFiles] = []
        self._syncing = False
        self._incar_edited = False

        # --- calculation
        self.task = _combo(TASKS, "relax")
        self.functional = _combo(FUNCTIONALS, "PBE")
        self.spin = _combo(SPIN, "auto")
        self.order = QComboBox()
        self.order.setToolTip(
            "Collinear antiferromagnetic orders of this cell and of its doubled cells, "
            "one per symmetry-distinct arrangement. The inputs are written for the "
            "magnetic cell; compare total energies with the ferromagnetic run."
        )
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
        self.kspacing.setToolTip(
            "Spacing between k-points, with the 2π (VASP's KSPACING). "
            "Smaller is denser: 0.25 is good for most relaxations."
        )
        self.mesh_label = QLabel("")
        self.encut = QSpinBox()
        self.encut.setRange(0, 2000)
        self.encut.setSingleStep(10)
        self.encut.setSuffix(" eV")
        self.encut.setSpecialValueText("Auto (1.3 × ENMAX)")
        self.charge = QDoubleSpinBox()
        self.charge.setRange(-20.0, 20.0)
        self.charge.setDecimals(2)
        self.charge.setSingleStep(1.0)
        self.charge.setPrefix("q = ")
        self.charge.setToolTip(
            "Charge of the cell in units of |e|, for a charged defect: +1 is one electron "
            "removed. Written as NELECT, from the POTCARs' valence electrons."
        )
        self.charge.valueChanged.connect(lambda _v: self.regenerate())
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
        calc.addRow("ENCUT", self.encut)
        calc.addRow("Cell charge", self.charge)
        calc_box = QGroupBox("Calculation")
        calc_box.setLayout(calc)

        # --- POTCARs
        self.library_label = QLabel("")
        self.library_label.setWordWrap(True)
        self.library_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.choose_library = QPushButton("Choose Folder…")
        self.clear_library = QPushButton("Forget")
        self.potcar_set = QComboBox()
        self.preset = QComboBox()
        for key, (label, _cfg) in pot.PRESETS.items():
            self.preset.addItem(label, key)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(("Element", "POTCAR", "ENMAX (eV)", "ZVAL"))
        self.table.verticalHeader().setVisible(False)
        lib_row = QHBoxLayout()
        lib_row.addWidget(self.choose_library)
        lib_row.addWidget(self.clear_library)
        lib_row.addStretch(1)
        potf = QFormLayout()
        potf.addRow(self.library_label)
        potf.addRow(lib_row)
        potf.addRow("Set", self.potcar_set)
        potf.addRow("Choices", self.preset)
        potf.addRow(self.table)
        pot_box = QGroupBox("POTCAR (your own VASP library)")
        pot_box.setLayout(potf)

        left = QVBoxLayout()
        left.addWidget(calc_box)
        left.addWidget(pot_box, 1)
        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(440)

        # --- previews
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.folder = QComboBox()
        self.previews = QTabWidget()
        self.incar_view = QPlainTextEdit()
        self.kpoints_view = QPlainTextEdit()
        self.poscar_view = QPlainTextEdit()
        self.notes_view = QPlainTextEdit()
        for view, name in ((self.incar_view, "INCAR"), (self.kpoints_view, "KPOINTS"),
                           (self.poscar_view, "POSCAR"), (self.notes_view, "Notes")):  # fmt: skip
            view.setFont(mono)
            view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
            if view is not self.incar_view:
                view.setReadOnly(True)
            self.previews.addTab(view, name)
        self.incar_view.setToolTip("You can edit the INCAR here before writing it. Changing a "
                                   "setting on the left regenerates it.")  # fmt: skip
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.write_button = QPushButton("Write Files…")
        self.write_button.setDefault(True)
        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("Folder"))
        folder_row.addWidget(self.folder, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.write_button)
        right = QVBoxLayout()
        right.addLayout(folder_row)
        right.addWidget(self.previews, 1)
        right.addLayout(buttons)

        outer = QHBoxLayout(self)
        outer.addWidget(left_widget)
        outer.addLayout(right, 1)

        for box in (self.task, self.functional, self.spin, self.order, self.hubbard, self.vdw,
                    self.dipole, self.preset, self.potcar_set):  # fmt: skip
            box.currentIndexChanged.connect(self.regenerate)
        self.kspacing.valueChanged.connect(self.regenerate)
        self.encut.valueChanged.connect(self.regenerate)
        self.folder.currentIndexChanged.connect(self._show_folder)
        self.incar_view.textChanged.connect(self._incar_changed)
        self.choose_library.clicked.connect(self.choose_library_dialog)
        self.clear_library.clicked.connect(lambda: self.set_library(None))
        self.write_button.clicked.connect(self.write_dialog)
        self._load_library()

    # ------------------------------------------------------------------ library
    def _load_library(self) -> None:
        self.library = pot.configured_library()
        self._refresh_library()

    def set_library(self, folder: str | Path | None) -> bool:
        """Remember the POTCAR folder (None forgets it)."""
        if folder is None:
            user_settings.set(pot.SETTINGS_KEY, None)
            self.library = None
        else:
            try:
                library = pot.PotcarLibrary(folder)
            except pot.PotcarError as e:
                QMessageBox.warning(self, "POTCAR folder", str(e))
                return False
            user_settings.set(pot.SETTINGS_KEY, str(Path(folder).expanduser()))
            self.library = library
        self._refresh_library()
        self.regenerate()
        return True

    def choose_library_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Your VASP POTCAR folder")
        if folder:
            self.set_library(folder)

    def _refresh_library(self) -> None:
        self._syncing = True
        try:
            self.potcar_set.clear()
            if self.library is None:
                self.library_label.setText(
                    "No POTCAR folder set. LumaCryst writes POTCAR.spec (the symbols in "
                    "order) instead; choose the folder with your POTCARs to assemble them "
                    "here. It is remembered for next time."
                )
                self.potcar_set.setEnabled(False)
                self.clear_library.setEnabled(False)
                return
            self.library_label.setText(f"<b>{self.library.root}</b>")
            for name in self.library.sets:
                self.potcar_set.addItem(name, name)
            self.potcar_set.setCurrentIndex(self.potcar_set.findData(self.library.default_set()))
            self.potcar_set.setEnabled(len(self.library.sets) > 1)
            self.clear_library.setEnabled(True)
        finally:
            self._syncing = False

    # ------------------------------------------------------------------ data
    def set_data(self, data: DataCollection) -> None:
        self.data = data
        self._incar_edited = False
        self._fill_table()
        self._fill_orders()
        self.regenerate()

    def _fill_orders(self) -> None:
        structure = self.data.structure if self.data else None
        try:
            self.orders = enumerate_orders(structure) if structure is not None else []
        except Exception:  # unusual cells: offer ferromagnetic only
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
        from lumacryst.io.potcar import element_order

        elements = element_order(self.data.structure.symbols) if self.data else []
        self._syncing = True
        try:
            self.table.setRowCount(len(elements))
            for r, el in enumerate(elements):
                self.table.setItem(r, 0, QTableWidgetItem(el))
                box = QComboBox()
                box.currentIndexChanged.connect(self.regenerate)
                self.table.setCellWidget(r, 1, box)
            self._fill_variants()
        finally:
            self._syncing = False

    def _fill_variants(self) -> None:
        preset = self.preset.currentData()
        for r in range(self.table.rowCount()):
            el = self.table.item(r, 0).text()
            box: QComboBox = self.table.cellWidget(r, 1)
            default = pot.default_symbol(el, preset)
            options = [default]
            if self.library is not None:
                options = self.library.variants(el, self.potcar_set.currentData()) or options
                if default not in options:
                    options = [default, *options]
            box.blockSignals(True)
            box.clear()
            for sym in options:
                box.addItem(sym + ("  (default)" if sym == default else ""), sym)
            box.setCurrentIndex(max(0, box.findData(default)))
            box.blockSignals(False)

    def settings(self) -> VaspSettings:
        choices = {}
        for r in range(self.table.rowCount()):
            box = self.table.cellWidget(r, 1)
            if box is not None and box.currentData():
                choices[self.table.item(r, 0).text()] = box.currentData()
        return VaspSettings(
            task=self.task.currentData(),
            functional=self.functional.currentData(),
            spin=self.spin.currentData(),
            hubbard_u=self.hubbard.currentData(),
            vdw=self.vdw.currentData(),
            dipole=self.dipole.currentData(),
            kspacing=self.kspacing.value(),
            encut=float(self.encut.value()) or None,
            preset=self.preset.currentData(),
            potcars=choices,
            potcar_set=self.potcar_set.currentData(),
            magnetic_order=self.selected_order(),
            charge=self.charge.value(),
        )

    def selected_order(self) -> MagneticOrder | None:
        k = self.order.currentData()
        if k is None or k < 0 or k >= len(self.orders) or self.spin.currentData() == "off":
            return None
        return self.orders[k]

    # ------------------------------------------------------------------ previews
    def regenerate(self, *_args) -> None:
        if self._syncing or self.data is None:
            return
        sender = self.sender()
        if sender in (self.preset, self.potcar_set):
            self._fill_variants()
        s = self.settings()
        self.order.setEnabled(bool(self.orders) and s.spin != "off")
        try:
            self.files = prepare(self.data, s, self.library)
        except Exception as e:
            self.files = []
            self.status.setText(theme.span(str(e), "error"))
            self.write_button.setEnabled(False)
            return
        mesh = kpoint_mesh(self.files[0].structure, s.kspacing)
        self.mesh_label.setText(f"mesh {mesh[0]} × {mesh[1]} × {mesh[2]}")
        self._show_potcar_info()
        current = self.folder.currentText()
        self._syncing = True
        self.folder.clear()
        for f in self.files:
            self.folder.addItem(f.name)
        if self.folder.findText(current) >= 0:
            self.folder.setCurrentIndex(self.folder.findText(current))
        self.folder.setEnabled(len(self.files) > 1)
        self._syncing = False
        self._incar_edited = False
        self._show_folder()
        self.write_button.setEnabled(True)
        lib = "POTCAR" if self.library is not None else "POTCAR.spec"
        where = f" in {len(self.files)} folders" if len(self.files) > 1 else ""
        self.status.setText(f"Writes INCAR, KPOINTS, POSCAR, {lib} and README.txt{where}")

    def _show_potcar_info(self) -> None:
        if not self.files:
            return
        infos = {p.symbol: p for p in self.files[0].potcars}
        for r in range(self.table.rowCount()):
            sym = self.table.cellWidget(r, 1).currentData()
            info = infos.get(sym)
            enmax = f"{info.enmax:g}" if info and info.enmax else "—"
            zval = f"{info.zval:g}" if info and info.zval else "—"
            self.table.setItem(r, 2, QTableWidgetItem(enmax))
            self.table.setItem(r, 3, QTableWidgetItem(zval))
        self.table.resizeColumnsToContents()

    def _show_folder(self, *_args) -> None:
        if self._syncing or not self.files:
            return
        f = self.files[max(0, self.folder.currentIndex())]
        self._syncing = True
        self.incar_view.setPlainText(f.incar)
        self.incar_view.setReadOnly(len(self.files) > 1)
        self.kpoints_view.setPlainText(f.kpoints)
        self.poscar_view.setPlainText(self._poscar_text(f))
        self.notes_view.setPlainText("\n".join(f.notes))
        self._syncing = False

    @staticmethod
    def _poscar_text(f: InputFiles) -> str:
        import tempfile

        from lumacryst.io.writers import write_structure

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "POSCAR"
            write_structure(DataCollection(structure=f.structure), p, format="vasp")
            return p.read_text()

    def _incar_changed(self) -> None:
        if not self._syncing:
            self._incar_edited = True

    # ------------------------------------------------------------------ writing
    def write_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Write VASP inputs into")
        if folder:
            self.write(folder)

    def write(self, folder: str | Path) -> list[Path]:
        if not self.files:
            return []
        override = self.incar_view.toPlainText() if self._incar_edited else None
        files, library, potcar_set = self.files, self.library, self.settings().potcar_set
        try:
            written = run_files(self, "Writing the inputs", lambda: write_inputs(
                files, folder, library, potcar_set, override))  # fmt: skip
        except (OSError, ValueError, pot.PotcarError) as e:
            QMessageBox.warning(self, "Could not write", str(e))
            return []
        self.status.setText("Written to " + ", ".join(str(p) for p in written))
        return written

    def focus(self, what: str) -> None:
        """Bring a part of the window forward: "kpoints" or "magnetism"."""
        if what == "kpoints":
            self.kspacing.setFocus()
            self.previews.setCurrentIndex(1)
        elif what == "magnetism":
            (self.order if self.order.isEnabled() else self.spin).setFocus()
            self.previews.setCurrentIndex(0)
