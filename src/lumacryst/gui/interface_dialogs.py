"""Lattice-matched interfaces and van der Waals stacks (B17, B24)."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QWidget,
)

from lumacryst.builders.interfaces import (
    MAX_AREA,
    STACKINGS,
    InterfaceError,
    build_interface,
    stack_layers,
    survey,
)
from lumacryst.builders.moire import LAYERS, standard_layer
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin

#: How long to wait after the last change before searching again, in ms. A lattice
#: match takes a second or two, so running one per keystroke would lock the dialog.
SEARCH_DELAY = 350


class InterfaceDialog(_BuilderDialog):
    """Put a film on the open crystal, choosing the match by the strain it costs.

    Every control here changes the answer expensively — a Miller index means a new
    lattice search, a layer count means stacking the slabs again — so changes are
    coalesced and acted on once the user stops typing, rather than per keystroke.
    """

    def __init__(self, substrate, parent=None):
        super().__init__("Interface", parent, picture=True)
        self.substrate = substrate
        self.film = None
        self.film_name = ""
        self.open_button = QPushButton("Choose a film file…")
        self.open_button.clicked.connect(self._pick_film)
        self.film_label = QLabel("No film chosen")
        self.fh, self.fk, self.fl = _ispin(-9, 9, 0), _ispin(-9, 9, 0), _ispin(-9, 9, 1)
        self.sh, self.sk, self.sl = _ispin(-9, 9, 0), _ispin(-9, 9, 0), _ispin(-9, 9, 1)
        self.max_area = _spin(20.0, 2000.0, MAX_AREA, 25.0, " Å²", 0)
        self.found = QListWidget()
        self.found.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.found.setMinimumHeight(100)
        self.terminations = QComboBox()
        self.gap = _spin(0.5, 10.0, 2.0, 0.1, " Å", 2)
        self.vacuum = _spin(0.0, 60.0, 15.0, 1.0, " Å", 1)
        self.film_layers = _ispin(1, 20, 2)
        self.substrate_layers = _ispin(1, 20, 2)
        self.form.addRow("Film", self.open_button)
        self.form.addRow("", self.film_label)
        self.form.addRow("Film (h k l)", _row(self.fh, self.fk, self.fl))
        self.form.addRow("Substrate (h k l)", _row(self.sh, self.sk, self.sl))
        self.form.addRow("Cell at most", self.max_area)
        self.form.addRow("Matches", self.found)
        self.form.addRow("Termination", self.terminations)
        self.form.addRow("Gap", self.gap)
        self.form.addRow("Vacuum in the cell", self.vacuum)
        self.form.addRow("Film layers", self.film_layers)
        self.form.addRow("Substrate layers", self.substrate_layers)
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(SEARCH_DELAY)
        self._search_timer.timeout.connect(self.refill)
        self._build_timer = QTimer(self)
        self._build_timer.setSingleShot(True)
        self._build_timer.setInterval(SEARCH_DELAY)
        self._build_timer.timeout.connect(self._update)
        for widget in (self.fh, self.fk, self.fl, self.sh, self.sk, self.sl, self.max_area):
            widget.valueChanged.connect(self._search_later)
        for widget in (self.gap, self.vacuum, self.film_layers, self.substrate_layers):
            widget.valueChanged.connect(self._build_later)
        self.found.currentRowChanged.connect(self._build_later)
        self.terminations.currentIndexChanged.connect(self._build_later)
        self._show(False, "Choose a film to put on the open crystal.")

    def _search_later(self, *_) -> None:
        """Search once the user stops changing the surfaces."""
        self._build_timer.stop()
        self._search_timer.start()
        self._show(False, "Looking for lattice matches…")

    def _build_later(self, *_) -> None:
        """Rebuild once the user stops changing the stacking."""
        self._build_timer.start()

    # ------------------------------------------------------------------- the film
    def _pick_film(self) -> None:
        from lumacryst.io.readers import FILE_FILTER, ReadError, read_structure

        path, _ = QFileDialog.getOpenFileName(self, "Open the film structure", "", FILE_FILTER)
        if not path:
            return
        try:
            data = read_structure(path)
        except ReadError as error:
            self._show(False, str(error))
            return
        structure = data.structure if hasattr(data, "structure") else data
        self.film = structure
        self.film_name = structure.formula
        self.film_label.setText(f"{structure.formula} from {path.rsplit('/', 1)[-1]}")
        self.refill()

    def miller(self) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        return ((self.fh.value(), self.fk.value(), self.fl.value()),
                (self.sh.value(), self.sk.value(), self.sl.value()))  # fmt: skip

    def refill(self) -> None:
        """List the lattice matches, least strained first."""
        self.found.clear()
        self.terminations.clear()
        if self.film is None:
            self._show(False, "Choose a film to put on the open crystal.")
            return
        film_miller, substrate_miller = self.miller()
        if not any(film_miller) or not any(substrate_miller):
            self._show(False, "Miller indices cannot be (0 0 0).")
            return
        area = float(self.max_area.value())
        try:
            # one search gives both, and is kept for every rebuild that follows
            found, pairs = survey(self.film, self.substrate, film_miller, substrate_miller, area)
        except InterfaceError as error:
            self._show(False, str(error))
            return
        if not found:
            self._show(False, f"No lattice match within {area:.0f} Å². Allow a larger cell.")
            return
        for match in found:
            item = QListWidgetItem(match.describe())
            item.setData(Qt.ItemDataRole.UserRole, match)
            self.found.addItem(item)
        for index, pair in enumerate(pairs):
            self.terminations.addItem(" / ".join(str(part) for part in pair), index)
        self.found.setCurrentRow(0)
        self._update()

    def params(self) -> dict:
        film_miller, substrate_miller = self.miller()
        return {
            "film_miller": film_miller,
            "substrate_miller": substrate_miller,
            "gap": round(self.gap.value(), 4),
            "vacuum": round(self.vacuum.value(), 4),
            "film_layers": self.film_layers.value(),
            "substrate_layers": self.substrate_layers.value(),
            "termination": max(self.terminations.currentIndex(), 0),
            "max_area": round(self.max_area.value(), 2),
            # the match chosen in the list (0, the least strained, when none is)
            "match": max(self.found.currentRow(), 0),
        }

    def _update(self, *_) -> None:
        if self.film is None or not self.found.count():
            return
        try:
            atoms, report = build_interface(self.film, self.substrate, **self.params())
        except InterfaceError as error:
            self._show(False, str(error))
            return
        self._show(True, report.summary())
        self.show_structure(atoms)


class StackDialog(_BuilderDialog):
    """Stack 2D layers in a registry: AA, AB, AC or a shift of your own."""

    def __init__(self, parent=None, base=None):
        super().__init__("van der Waals Stack", parent, picture=True)
        #: The open structure, offered as the bottom layer when there is one.
        self.base = base
        self.first = QComboBox()
        self.second = QComboBox()
        if base is not None:
            self.first.addItem(f"the open layer ({base.get_chemical_formula()})", "__open__")
        for key, label in LAYERS.items():
            self.first.addItem(label, key)
            self.second.addItem(label, key)
        self.second.addItem("the same again", "__same__")
        self.second.setCurrentIndex(self.second.count() - 1)
        self.stacking = QComboBox()
        for name in STACKINGS:
            self.stacking.addItem(name, name)
        self.stacking.setCurrentText("AB")
        self.layers = _ispin(2, 8, 2)
        self.spacing = _spin(1.0, 12.0, 3.35, 0.05, " Å", 2)
        self.vacuum = _spin(0.0, 60.0, 15.0, 1.0, " Å", 1)
        self.form.addRow("Bottom layer", self.first)
        self.form.addRow("Layer above", self.second)
        self.form.addRow("Stacking", self.stacking)
        self.form.addRow("How many layers", self.layers)
        self.form.addRow("Interlayer spacing", self.spacing)
        self.form.addRow("Vacuum", self.vacuum)
        for widget in (self.first, self.second, self.stacking):
            widget.currentIndexChanged.connect(self._update)
        for widget in (self.layers, self.spacing, self.vacuum):
            widget.valueChanged.connect(self._update)
        self._update()

    def sheets(self) -> list:
        first = self.first.currentData()
        bottom = self.base if first == "__open__" else standard_layer(first)
        second = self.second.currentData()
        if second == "__same__":
            return [bottom] * int(self.layers.value())
        other = standard_layer(second)
        sheets = [bottom, other]
        while len(sheets) < int(self.layers.value()):
            sheets.append(sheets[len(sheets) % 2])
        return sheets

    def params(self) -> dict:
        """Parameters for the ``stack`` builder: library layers only.

        The open layer is not a library name, so when it is the bottom layer the
        caller uses :meth:`step_params` and a ``stack_with`` step instead.
        """
        bottom = self.first.currentData()
        if bottom == "__open__":
            bottom = "graphene"
        above = self.second.currentData()
        if above == "__same__":
            above = bottom
        count = int(self.layers.value())
        names = [bottom] + [above if index % 2 else bottom for index in range(1, count)]
        return {
            "layers": tuple(names),
            "stacking": self.stacking.currentData(),
            "spacing": round(self.spacing.value(), 4),
            "vacuum": round(self.vacuum.value(), 4),
        }

    def step_params(self) -> dict:
        """Parameters for the ``stack_with`` step, used when a layer is open."""
        second = self.second.currentData()
        return {
            "layer": "self" if second == "__same__" else second,
            "stacking": self.stacking.currentData(),
            "spacing": round(self.spacing.value(), 4),
            "vacuum": round(self.vacuum.value(), 4),
            "repeat": int(self.layers.value()),
        }

    def uses_open_layer(self) -> bool:
        return self.first.currentData() == "__open__"

    def _update(self, *_) -> None:
        try:
            atoms, report = stack_layers(
                self.sheets(),
                stacking=self.stacking.currentData(),
                spacing=float(self.spacing.value()),
                vacuum=float(self.vacuum.value()),
            )
        except Exception as error:  # InterfaceError or BuildError
            self._show(False, str(error))
            return
        self._show(True, report.summary())
        self.show_structure(atoms)


def _row(*widgets) -> QWidget:
    holder = QWidget()
    row = QHBoxLayout(holder)
    row.setContentsMargins(0, 0, 0, 0)
    for widget in widgets:
        row.addWidget(widget)
    return holder
