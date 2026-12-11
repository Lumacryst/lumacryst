"""Searching outside databases, and browsing a local one (P01, P02, P03).

One window with three tabs, because the question is the same in all three — get me
a structure I have not got — and only the place differs.

Nothing reaches the network until Search is pressed. The Materials Project tab asks
for the user's own key and offers to remember it; OPTIMADE needs none; the local
tab touches nothing outside the file.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.io import databases

log = logging.getLogger(__name__)


class DatabaseWindow(QDialog):
    """Find a structure in the Materials Project, OPTIMADE, or a local ASE database."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Find a Structure")
        self.main = parent
        self.report = None
        self.chosen = None

        self.tabs = QTabWidget()
        self.tabs.addTab(self._mp_tab(), "Materials Project")
        self.tabs.addTab(self._optimade_tab(), "OPTIMADE")
        self.tabs.addTab(self._local_tab(), "Local ASE database")
        self.results = QListWidget()
        self.results.setMinimumHeight(200)
        self.results.itemDoubleClicked.connect(lambda _i: self.accept())
        self.status = QLabel("Nothing is sent anywhere until you press Search.")
        self.status.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Close
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(False)

        # The structure that is highlighted, drawn before it is opened (as the
        # builders show what they are about to build).
        from lumacryst.gui.builder_dialogs import PICTURE_SIZE

        self.picture = QLabel()
        self.picture.setFixedSize(*PICTURE_SIZE)
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setFrameShape(QFrame.Shape.StyledPanel)
        self.picture.setText(theme.span("Preview"))
        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.last_image = None
        self.results.currentRowChanged.connect(self._preview)

        left = QVBoxLayout()
        left.addWidget(self.tabs)
        left.addWidget(self.results, 1)
        right = QVBoxLayout()
        right.addWidget(self.picture)
        right.addWidget(self.details)
        right.addStretch(1)
        body = QHBoxLayout()
        body.addLayout(left, 3)
        body.addLayout(right, 2)
        layout = QVBoxLayout(self)
        layout.addLayout(body)
        layout.addWidget(self.status)
        layout.addWidget(self.buttons)

    # ------------------------------------------------------------------ tabs
    def _mp_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.mp_query = QLineEdit()
        self.mp_query.setPlaceholderText("Fe2O3, or Fe-O, or mp-19770")
        self.mp_key = QLineEdit(databases.materials_project_key())
        self.mp_key.setPlaceholderText("your own key from materialsproject.org")
        self.mp_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.mp_remember = QCheckBox("Remember this key on this computer")
        search = QPushButton("Search")
        search.clicked.connect(self._search_mp)
        form.addRow("Look for", self.mp_query)
        form.addRow("API key", self.mp_key)
        form.addRow("", self.mp_remember)
        form.addRow("", search)
        form.addRow(
            "",
            _note(
                "The key is yours and so are its terms; LumaCryst does not ship one. "
                "Results carry their mp-id so they can be cited."
            ),
        )
        return page

    def _optimade_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.op_query = QLineEdit()
        self.op_query.setPlaceholderText("Fe2O3, or Fe-O")
        self.op_providers = QComboBox()
        self.op_providers.addItem("Materials Project, COD and OQMD", ("mp", "cod", "oqmd"))
        self.op_providers.addItem("COD only", ("cod",))
        self.op_providers.addItem("OQMD only", ("oqmd",))
        self.op_providers.addItem("Everything known", databases.OPTIMADE_PROVIDERS)
        search = QPushButton("Search")
        search.clicked.connect(self._search_optimade)
        form.addRow("Look for", self.op_query)
        form.addRow("Where", self.op_providers)
        form.addRow("", search)
        form.addRow(
            "",
            _note(
                "No key needed. A provider that is down looks the same "
                "as one with nothing, so try another if it comes back empty."
            ),
        )
        return page

    def _local_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        self.db_path = QLineEdit()
        self.db_path.setPlaceholderText("an ASE .db or .json database")
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._pick_database)
        self.db_query = QLineEdit()
        self.db_query.setPlaceholderText("ASE selection, e.g. Cu,natoms<10 (blank for all)")
        search = QPushButton("Browse")
        search.clicked.connect(self._browse_local)
        form.addRow("Database", self.db_path)
        form.addRow("", browse)
        form.addRow("Query", self.db_query)
        form.addRow("", search)
        form.addRow("", _note("Nothing leaves this machine."))
        return page

    # --------------------------------------------------------------- searching
    def _pick_database(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "ASE database", "", "ASE database (*.db *.json);;All files (*)"
        )
        if chosen:
            self.db_path.setText(chosen)

    def _search_mp(self) -> None:
        key = self.mp_key.text().strip()
        if key and self.mp_remember.isChecked():
            databases.save_materials_project_key(key)
        self._run(lambda: databases.search_materials_project(self.mp_query.text(), key))

    def _search_optimade(self) -> None:
        self._run(
            lambda: databases.search_optimade(
                self.op_query.text(), providers=self.op_providers.currentData()
            )
        )

    def _browse_local(self) -> None:
        self._run(
            lambda: databases.browse_ase_db(self.db_path.text(), self.db_query.text().strip())
        )

    def _run(self, search) -> None:
        self.results.clear()
        self.report = None
        self.buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(False)
        self.status.setText("Searching…")
        self.repaint()
        try:
            report = search()
        except Exception as e:  # reported in the window, never raised at the user
            self.status.setText(str(e))
            return
        self.report = report
        for entry in report.entries:
            self.results.addItem(f"{entry.label()}   [{entry.source}]")
        self.status.setText(report.text())
        if report.entries:
            self.results.setCurrentRow(0)
            self.buttons.button(QDialogButtonBox.StandardButton.Open).setEnabled(True)

    def _preview(self, row: int) -> None:
        """Draw the highlighted result beside the list, with what it is."""
        from lumacryst.gui.builder_dialogs import draw_structure

        self.last_image = None
        if self.report is None or not 0 <= row < len(self.report.entries):
            self.picture.setText(theme.span("Preview"))
            self.details.setText("")
            return
        entry = self.report.entries[row]
        try:
            structure = databases.to_structure(entry)
        except databases.DatabaseError as e:
            self.picture.setText(theme.span(str(e), "error"))
            self.details.setText("")
            return
        atoms = structure.to_ase()
        self.last_image = draw_structure(self.picture, atoms, self.main)
        lines = [f"{entry.formula or atoms.get_chemical_formula()} · {len(atoms)} atoms"]
        if entry.spacegroup:
            lines.append(f"Space group {entry.spacegroup}")
        if structure.has_cell:
            a, b, c = atoms.cell.lengths()
            al, be, ga = atoms.cell.angles()
            lines.append(f"a, b, c = {a:.3f}, {b:.3f}, {c:.3f} Å")
            lines.append(f"angles = {al:.1f}, {be:.1f}, {ga:.1f}°")
        lines.append(f"{entry.identifier} [{entry.source}]")
        self.details.setText("\n".join(lines))

    def selected(self):
        """The structure the user picked, as ours."""
        if self.report is None:
            return None
        row = self.results.currentRow()
        if not 0 <= row < len(self.report.entries):
            return None
        entry = self.report.entries[row]
        try:
            return databases.to_structure(entry), entry
        except databases.DatabaseError as e:
            self.status.setText(str(e))
            return None


def _note(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label
