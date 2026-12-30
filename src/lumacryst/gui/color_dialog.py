"""Colour dialog (E09, G14): colour atoms by element or by a property, with a colour
bar, and check the element colours for colour-blind readers and greyscale printing."""

from __future__ import annotations

import contextlib

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import properties as props
from lumacryst.gui import theme
from lumacryst.visual.build import BACKGROUND_LABELS, resolve_background
from lumacryst.visual.colormaps import MAPS, colors_for, gradient, limits
from lumacryst.visual.elements import COLOR_SCHEMES, SAFE_SCHEME, element_colors

BAR_HEIGHT = 18


class ColorBar(QLabel):
    """The colour map from its low end to its high end."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(BAR_HEIGHT)
        self.setScaledContents(True)

    def show_map(self, name: str) -> None:
        rgba = (gradient(name) * 255).astype(np.uint8)
        image = QImage(rgba.tobytes(), len(rgba), 1, QImage.Format.Format_RGBA8888)
        self.setPixmap(QPixmap.fromImage(image).scaled(300, BAR_HEIGHT))


class ColorDialog(QDialog):
    """Applies to the view as you change it; Cancel puts the old style back."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Colour")
        self.resize(640, 680)
        self._style = main.style_  # to restore on cancel
        self._syncing = True

        self.scheme = QComboBox()
        for name in (*COLOR_SCHEMES, SAFE_SCHEME):
            label = {"jmol": "Jmol", "cpk": "CPK",
                     SAFE_SCHEME: "Colour-blind safe"}.get(name, name.title())  # fmt: skip
            self.scheme.addItem(label, name)
        self.background = QComboBox()
        for mode, label in BACKGROUND_LABELS.items():
            self.background.addItem(label, mode)
        self.by = QComboBox()
        self.by.addItem("Element", "")
        for p in props.properties(main.data):
            self.by.addItem(p.label, p.name)
        self.map = QComboBox()
        for name, (what, safe) in MAPS.items():
            self.map.addItem(f"{name} — {what}" + ("" if safe else " ⚠"), name)
        self.bar = ColorBar()
        self.auto = QCheckBox("Fit the colours to the values")
        self.auto.setChecked(main.style_.color_range is None)
        self.low, self.high = (QDoubleSpinBox() for _ in range(2))
        for w in (self.low, self.high):
            w.setRange(-1e9, 1e9)
            w.setDecimals(4)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(QLabel("from"))
        h.addWidget(self.low, 1)
        h.addWidget(QLabel("to"))
        h.addWidget(self.high, 1)
        self.range_row = row
        self.info = QLabel()
        self.info.setWordWrap(True)

        self.check = QLabel()
        self.check.setWordWrap(True)
        safe_button = QPushButton("Use colour-blind-safe colours")
        safe_button.clicked.connect(
            lambda: self.scheme.setCurrentIndex(self.scheme.findData(SAFE_SCHEME))
        )
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                              | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Canvas", self.background)
        form.addRow("Colour by", self.by)
        form.addRow("Element colours", self.scheme)
        form.addRow("Colour map", self.map)
        form.addRow("", self.bar)
        form.addRow("", self.auto)
        form.addRow("Range", row)
        form.addRow(self.info)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(QLabel("<b>Colour rules</b> (drawn over the colours above; a later "
                             "rule over an earlier one)"))  # fmt: skip
        self.rules = RulesEditor(main)
        lay.addWidget(self.rules)
        self.fade = FadeEditor(main)
        lay.addWidget(self.fade)
        lay.addWidget(QLabel("<b>Colour-blind and greyscale check</b>"))
        lay.addWidget(self.check)
        lay.addWidget(safe_button)
        lay.addStretch(1)
        lay.addWidget(bb)

        style = main.style_
        self.background.setCurrentIndex(max(0, self.background.findData(style.background_mode)))
        self.scheme.setCurrentIndex(max(0, self.scheme.findData(style.color_scheme)))
        self.by.setCurrentIndex(max(0, self.by.findData(style.color_by or "")))
        self.map.setCurrentIndex(max(0, self.map.findData(style.color_map)))
        self._syncing = False
        for w in (self.scheme, self.by, self.map):
            w.currentIndexChanged.connect(self.apply)
        self.background.currentIndexChanged.connect(self._background_changed)
        self.auto.toggled.connect(self.apply)
        for w in (self.low, self.high):
            w.valueChanged.connect(self.apply)
        self._reset_range()
        self.apply()

    def _background_changed(self, *_):
        """A canvas colour, or one picked by hand."""
        mode = self.background.currentData()
        if mode == "custom":
            from PySide6.QtGui import QColor
            from PySide6.QtWidgets import QColorDialog

            current = QColor.fromRgbF(*self.main.style_.background)
            chosen = QColorDialog.getColor(current, self, "Canvas Colour")
            if not chosen.isValid():
                self.background.setCurrentIndex(
                    max(0, self.background.findData(self.main.style_.background_mode))
                )
                return
            self._custom = tuple(chosen.getRgbF())
        self.apply()

    # -- state
    def values(self):
        name = self.by.currentData()
        if not name or self.main.data is None:
            return None
        return props.values_of(self.main.data, name)

    def _reset_range(self) -> None:
        v = self.values()
        name = self.map.currentData()
        lo, hi = limits(v, name) if v is not None else (0.0, 1.0)
        self._syncing = True
        try:
            span = (hi - lo) or 1.0
            for w in (self.low, self.high):
                w.setSingleStep(span / 50)
            self.low.setValue(lo)
            self.high.setValue(hi)
        finally:
            self._syncing = False

    def chosen_range(self):
        if self.auto.isChecked() or self.high.value() <= self.low.value():
            return None
        return (round(self.low.value(), 6), round(self.high.value(), 6))

    def apply(self, *_):
        if self._syncing:
            return
        by = self.by.currentData() or None
        if by and self.auto.isChecked():
            self._reset_range()
        self.map.setEnabled(bool(by))
        self.bar.setVisible(bool(by))
        self.auto.setEnabled(bool(by))
        self.range_row.setEnabled(bool(by) and not self.auto.isChecked())
        self.scheme.setEnabled(not by)
        self.bar.show_map(self.map.currentData())
        mode = self.background.currentData()
        custom = getattr(self, "_custom", self.main.style_.background)
        canvas = resolve_background(mode, theme.is_dark(), custom)
        self.main.set_style(color_by=by, color_map=self.map.currentData(),
                            color_range=self.chosen_range(), background_mode=mode,
                            color_scheme=self.scheme.currentData(), background=canvas)  # fmt: skip
        self._describe()
        self._check()

    def _describe(self) -> None:
        v = self.values()
        if v is None:
            self.info.setText(theme.span("Atoms are coloured by element."))
            return
        lo, hi = limits(v, self.map.currentData(), self.chosen_range())
        unit = ""
        with contextlib.suppress(KeyError):
            unit = props.get(self.main.data, self.by.currentData()).unit
        out = f"{lo:.4g} … {hi:.4g} {unit}".strip()
        n_out = int(np.sum((v < lo) | (v > hi)))
        if n_out:
            out += f" · {n_out} atom(s) outside the range are drawn in the end colour"
        self.info.setText(out)

    def _check(self) -> None:
        """Which element colours (or map, when colouring by property) are confusable."""
        from lumacryst.visual.colorblind import check

        data = self.main.data
        if data is None or data.structure is None:
            self.check.setText("")
            return
        if self.by.currentData():
            name = self.map.currentData()
            safe = MAPS.get(name, ("", False))[1]
            sample = colors_for(np.linspace(0, 1, 7), name)
            clashes = check([f"{t:.0%}" for t in np.linspace(0, 1, 7)], sample)
            text = (f"<b>{name}</b> is safe for colour-blind readers and in greyscale."
                    if safe else theme.span(f"{name} is hard to read in greyscale or with "
                                            "colour-vision deficiencies.", "warn"))  # fmt: skip
            if clashes and not safe:
                text += "<br>" + theme.span("; ".join(str(c) for c in clashes[:2]))
            self.check.setText(text)
            return
        numbers = sorted({int(z) for z in data.structure.numbers})
        from ase.data import chemical_symbols

        symbols = [chemical_symbols[z] for z in numbers]
        colors = element_colors(np.array(numbers), self.scheme.currentData())
        clashes = check(symbols, colors[:, :3])
        if not clashes:
            self.check.setText(f"The {len(symbols)} elements stay distinct for colour-blind "
                               "readers and in greyscale.")  # fmt: skip
        else:
            self.check.setText(theme.span("; ".join(str(c) for c in clashes[:4]), "warn"))

    # -- buttons
    RESTORED = ("color_by", "color_map", "color_range", "color_scheme", "background",
                "background_mode", "colour_rules", "fade", "fade_opacity")  # fmt: skip

    def reject(self) -> None:
        self.main.set_style(**{f: getattr(self._style, f) for f in self.RESTORED})
        super().reject()


class FadeEditor(QWidget):
    """Which atoms are drawn faded, so that others show through them (E19)."""

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.which = QComboBox()
        self.which.setEditable(True)
        self.which.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.which.addItem("Nothing", "")
        structure = main.data.structure if main.data is not None else None
        if structure is not None:
            for symbol in dict.fromkeys(structure.symbols):
                self.which.addItem(f"Element {symbol}", f"element == '{symbol}'")
        self.which.setToolTip("An element, for example the host of an alloy, or a selection "
                              "expression such as structure == 'bcc' or element in "
                              "('Fe', 'Cr')")  # fmt: skip
        self.left = QDoubleSpinBox()
        self.left.setRange(5.0, 90.0)
        self.left.setDecimals(0)
        self.left.setSingleStep(5.0)
        self.left.setSuffix(" %")
        self.left.setToolTip("How much of a faded atom is left: lower shows more of what is "
                             "behind it")  # fmt: skip
        self.note = QLabel()
        self.note.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(QLabel("<b>Fade</b>"))
        row.addWidget(self.which, 1)
        row.addWidget(QLabel("to"))
        row.addWidget(self.left)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addWidget(self.note)
        style = main.style_
        k = self.which.findData(style.fade)
        if k >= 0:
            self.which.setCurrentIndex(k)
        else:
            self.which.setEditText(style.fade)
        self.left.setValue(100.0 * style.fade_opacity)
        self.which.activated.connect(self.apply)
        self.which.lineEdit().editingFinished.connect(self.apply)
        self.left.valueChanged.connect(self.apply)
        self._describe()

    def expression(self) -> str:
        text = self.which.currentText().strip()
        k = self.which.findText(text)
        return self.which.itemData(k) if k >= 0 else text

    def apply(self, *_args) -> None:
        new = {"fade": self.expression(), "fade_opacity": self.left.value() / 100.0}
        if all(getattr(self.main.style_, name) == value for name, value in new.items()):
            return
        self.main.set_style(**new)
        self._describe()

    def _describe(self) -> None:
        from lumacryst.visual.build import faded_atoms

        self.note.setText("")
        if self.main.data is None or not self.expression():
            return
        mask, wrong = faded_atoms(self.main.data, self.main.style_)
        if wrong:
            self.note.setText(theme.span(wrong, "error"))
        else:
            n = 0 if mask is None else int(mask.sum())
            self.note.setText(f"{n} atoms are faded. Clicks go through them.")


class RulesEditor(QWidget):
    """Colour rules: a selection expression, a colour and a legend label per row,
    applied to the view as they are edited (``Style.colour_rules``)."""

    def __init__(self, main):
        super().__init__()
        from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget

        self.main = main
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Expression", "Colour", "Legend label", "Atoms"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(130)
        self.table.cellChanged.connect(lambda _r, _c: self._edited())
        self.table.cellClicked.connect(self._clicked)
        add = QPushButton("Add Rule")
        add.setToolTip("A new rule; for example structure == 'other' for grain-boundary "
                       "atoms after Analyze → Identify, or element == 'Mn'")  # fmt: skip
        add.clicked.connect(lambda: self.add_rule("element == ''", "#ff7f0e", ""))
        remove = QPushButton("Remove")
        remove.clicked.connect(lambda: self.remove_rows())
        up, down = QPushButton("Up"), QPushButton("Down")
        up.clicked.connect(lambda: self.move(-1))
        down.clicked.connect(lambda: self.move(1))
        self.problems = QLabel()
        self.problems.setWordWrap(True)
        buttons = QHBoxLayout()
        for b in (add, remove, up, down):
            buttons.addWidget(b)
        buttons.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table)
        lay.addLayout(buttons)
        lay.addWidget(self.problems)
        self._fill(main.style_.colour_rules)

    def rules(self) -> tuple[tuple[str, str, str], ...]:
        out = []
        for r in range(self.table.rowCount()):
            expr = (self.table.item(r, 0).text() if self.table.item(r, 0) else "").strip()
            colour = self.table.item(r, 1).data(Qt.ItemDataRole.UserRole)
            label = (self.table.item(r, 2).text() if self.table.item(r, 2) else "").strip()
            if expr:
                out.append((expr, colour, label))
        return tuple(out)

    def _fill(self, rules) -> None:
        from PySide6.QtWidgets import QTableWidgetItem

        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for expr, colour, label in rules:
            r = self.table.rowCount()
            self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(expr))
            swatch = QTableWidgetItem("")
            swatch.setData(Qt.ItemDataRole.UserRole, colour)
            swatch.setBackground(QColor(colour))
            swatch.setToolTip("Click to change the colour")
            swatch.setFlags(swatch.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 1, swatch)
            self.table.setItem(r, 2, QTableWidgetItem(label))
            count = QTableWidgetItem("")
            count.setFlags(count.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(r, 3, count)
        self.table.blockSignals(False)
        self._counts()

    def _edited(self) -> None:
        self.main.set_style(colour_rules=self.rules())
        self._counts()

    def _counts(self) -> None:
        from lumacryst.visual.build import rule_masks

        data = self.main.data
        problems = []
        results = rule_masks(data, self.main.style_) if data is not None else []
        by_rule = {rule: (mask, error) for rule, mask, error in results}
        self.table.blockSignals(True)
        for r in range(self.table.rowCount()):
            rule = self.rules()[r] if r < len(self.rules()) else None
            mask, error = by_rule.get(rule, (None, ""))
            item = self.table.item(r, 3)
            if item is not None:
                item.setText("" if mask is None else str(int(mask.sum())))
            if error:
                problems.append(f"{rule[0]}: {error}")
        self.table.blockSignals(False)
        self.problems.setText(theme.span(" · ".join(problems), "error") if problems else "")

    def _clicked(self, row: int, column: int) -> None:
        if column == 1:
            self.choose_colour(row)

    def choose_colour(self, row: int, colour: str | None = None) -> None:
        item = self.table.item(row, 1)
        if colour is None:
            from PySide6.QtWidgets import QColorDialog

            picked = QColorDialog.getColor(QColor(item.data(Qt.ItemDataRole.UserRole)), self,
                                           "Colour of the rule")  # fmt: skip
            if not picked.isValid():
                return
            colour = picked.name()
        item.setData(Qt.ItemDataRole.UserRole, colour)
        item.setBackground(QColor(colour))
        self._edited()

    def add_rule(self, expression: str, colour: str, label: str) -> None:
        self._fill((*self.rules(), (expression, colour, label)))
        self._edited()
        self.table.editItem(self.table.item(self.table.rowCount() - 1, 0))

    def remove_rows(self, rows=None) -> None:
        rows = set(rows if rows is not None else
                   (i.row() for i in self.table.selectionModel().selectedRows()))  # fmt: skip
        self._fill(tuple(r for k, r in enumerate(self.rules()) if k not in rows))
        self._edited()

    def move(self, step: int) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        k = rows[0].row()
        rules = list(self.rules())
        j = k + step
        if not (0 <= j < len(rules)):
            return
        rules[k], rules[j] = rules[j], rules[k]
        self._fill(tuple(rules))
        self._edited()
        self.table.selectRow(j)
