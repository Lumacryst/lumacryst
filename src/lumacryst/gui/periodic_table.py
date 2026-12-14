"""A clickable periodic table for choosing an element (Replace Element, Add Atom, …).

Elements are drawn in the view's colour scheme, so the button you click has the
colour the atom will have. Elements already in the structure are outlined; the
one being replaced is marked. Typing a symbol and pressing Enter also works.
"""

from __future__ import annotations

from ase.data import atomic_masses, atomic_names, chemical_symbols
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme

N_ELEMENTS = 118
F_BLOCK = {57: (9, 3), 89: (10, 3)}  # La and Ac start the separate f-block rows


def position(z: int) -> tuple[int, int]:
    """(row, column) of element ``z`` in the usual 18-column table, both from 1.
    Rows 9 and 10 hold the lanthanides (La–Lu) and actinides (Ac–Lr)."""
    if not 1 <= z <= N_ELEMENTS:
        raise ValueError(f"no element {z}")
    if z == 1:
        return 1, 1
    if z == 2:
        return 1, 18
    for start, end, row in ((3, 10, 2), (11, 18, 3)):
        if start <= z <= end:
            k = z - start
            return row, k + 1 if k < 2 else k + 11
    for start, row in ((19, 4), (37, 5)):
        if start <= z < start + 18:
            return row, z - start + 1
    for start, row in ((55, 6), (87, 7)):
        if z in (start, start + 1):
            return row, z - start + 1
        f0 = start + 2  # La or Ac
        if f0 <= z <= f0 + 14:
            r, c = F_BLOCK[f0]
            return r, c + (z - f0)
        if f0 + 15 <= z <= start + 31:
            return row, z - (f0 + 15) + 4
    raise ValueError(f"no position for element {z}")


def _text_colour(rgb) -> str:
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    return "#111111" if lum > 0.55 else "#ffffff"


class PeriodicTable(QWidget):
    """The table itself: emits ``picked(symbol)`` when an element is clicked."""

    picked = Signal(str)

    def __init__(self, scheme: str = "jmol", present=(), current: str | None = None,
                 parent=None, allowed=None):  # fmt: skip
        super().__init__(parent)
        #: The elements that may be picked (None: all). The others are greyed out.
        self.allowed = None if allowed is None else set(allowed)
        from lumacryst.visual.elements import COLOR_SCHEMES

        colours = COLOR_SCHEMES.get(scheme, COLOR_SCHEMES["jmol"])
        accent = theme.colours().accent
        grid = QGridLayout(self)
        grid.setSpacing(2)
        grid.setContentsMargins(0, 0, 0, 0)
        self.buttons: dict[str, QToolButton] = {}
        present = set(present)
        for z in range(1, N_ELEMENTS + 1):
            sym = chemical_symbols[z]
            row, col = position(z)
            b = QToolButton(self)
            b.setText(f"{sym}")
            b.setToolTip(f"<b>{atomic_names[z]}</b> ({sym})<br>Z = {z}, "
                         f"{atomic_masses[z]:.3f} u")  # fmt: skip
            b.setFixedSize(40, 34)
            rgb = colours[z] if z < len(colours) else (1.0, 0.0, 1.0)
            bg = "#" + "".join(f"{round(255 * float(c)):02x}" for c in rgb[:3])
            border = "2px solid #000" if sym in present else "1px solid rgba(0,0,0,60)"
            if sym == current:
                border = f"3px solid {accent}"
            weight = "bold" if sym in present or sym == current else "normal"
            b.setStyleSheet(f"QToolButton {{ background: {bg}; color: {_text_colour(rgb)}; "
                            f"border: {border}; border-radius: 4px; font-weight: {weight}; }}"
                            "QToolButton:hover { border: 2px solid "
                            f"{accent}; }}")  # fmt: skip
            if self.allowed is not None and sym not in self.allowed:
                b.setEnabled(False)
                b.setToolTip(b.toolTip() + "<br><i>Cannot be used here</i>")
                b.setStyleSheet("QToolButton { background: transparent; color: "
                                f"{theme.colours().muted}; "
                                "border: 1px dashed rgba(128,128,128,90); "
                                "border-radius: 4px; }")  # fmt: skip
            b.clicked.connect(lambda _c=False, s=sym: self.picked.emit(s))
            grid.addWidget(b, row - 1, col - 1)
            self.buttons[sym] = b
        gap = QWidget(self)
        gap.setFixedHeight(8)
        grid.addWidget(gap, 7, 0)  # space above the f-block rows
        for r, label in ((5, "57–71"), (6, "89–103")):  # group 3 of periods 6 and 7
            lab = QLabel(label, self)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lab.setStyleSheet(theme.style("muted") + " font-size: 9px;")
            grid.addWidget(lab, r, 2)


class PeriodicTableDialog(QDialog):
    def __init__(self, parent=None, title: str = "Choose an Element", current=None,
                 present=(), scheme: str = "jmol", prompt: str = "", allowed=None):  # fmt: skip
        super().__init__(parent)
        self.setWindowTitle(title)
        self.symbol: str | None = None
        self.allowed = None if allowed is None else set(allowed)
        self.table = PeriodicTable(scheme, present, current, self, allowed=allowed)
        self.table.picked.connect(self.choose)
        self.typed = QLineEdit()
        self.typed.setPlaceholderText("Type a symbol, e.g. Fe")
        self.typed.setMinimumWidth(170)
        self.typed.returnPressed.connect(lambda: self.choose(self.typed.text()))
        self.message = QLabel(prompt)
        self.message.setWordWrap(True)
        legend = QLabel(theme.span("Outlined: in the structure" + (
            f" · marked: {current} (now)" if current else "")))  # fmt: skip
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        bb.rejected.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addWidget(self.typed)
        bottom.addWidget(legend, 1)
        bottom.addWidget(bb)
        lay = QVBoxLayout(self)
        lay.addWidget(self.message)
        self.message.setVisible(bool(prompt))
        lay.addWidget(self.table)
        lay.addLayout(bottom)

    def choose(self, symbol: str) -> bool:
        s = symbol.strip()
        s = s[:1].upper() + s[1:].lower()
        if s not in chemical_symbols[1 : N_ELEMENTS + 1]:
            self.message.setText(theme.span(f"{symbol.strip() or '(empty)'} is not an element.",
                                            "error"))  # fmt: skip
            self.message.show()
            return False
        if self.allowed is not None and s not in self.allowed:
            self.message.setText(theme.span(f"{s} cannot be used here.", "error"))
            self.message.show()
            return False
        self.symbol = s
        self.accept()
        return True


def pick_element(parent=None, title: str = "Choose an Element", current: str | None = None,
                 present=(), scheme: str = "jmol", prompt: str = "") -> str | None:  # fmt: skip
    """Show the table; the chosen symbol, or None if cancelled."""
    from lumacryst.gui.dialogs import exec_modal

    dlg = PeriodicTableDialog(parent, title, current, present, scheme, prompt)
    return dlg.symbol if exec_modal(dlg) else None


def element_row(line_edit: QLineEdit, parent=None, present=()) -> QWidget:
    """A symbol field with a button that opens the periodic table."""
    w = QWidget(parent)
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.addWidget(line_edit, 1)
    b = QToolButton(w)
    b.setText("Periodic Table…")
    b.setToolTip("Choose the element from a periodic table")

    def open_table():
        s = pick_element(w, current=line_edit.text().strip() or None, present=present)
        if s:
            line_edit.setText(s)

    b.clicked.connect(open_table)
    h.addWidget(b)
    w.table_button = b  # for tests
    return w
