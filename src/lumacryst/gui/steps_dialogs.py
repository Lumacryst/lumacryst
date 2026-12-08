"""Dialogs for stepped and kinked surfaces (D22, D23) and reconstructions (D24)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui import theme
from lumacryst.gui.builder_dialogs import _BuilderDialog, _ispin, _spin


class SteppedSurfaceDialog(_BuilderDialog):
    """A stepped or kinked fcc surface, named the way surface scientists name it."""

    KINDS = (
        ("family", "Stepped: terrace × step"),
        ("kinked", "Kinked: microfacets"),
        ("miller", "Miller indices"),
    )

    def __init__(self, parent=None, kind: str = "family"):
        from lumacryst.builders.stepped import FAMILIES

        super().__init__("Stepped or Kinked Surface", parent, picture=True)
        self.kind = QComboBox()
        for key, label in self.KINDS:
            self.kind.addItem(label, key)
        self.symbol = QLineEdit("Pt")
        self.a = _spin(0.0, 20.0, 0.0, 0.01, " Å")
        self.a.setSpecialValueText("the element's own")
        self.family = QComboBox()
        for key, (label, _least) in FAMILIES.items():
            self.family.addItem(label, key)
        self.n = _ispin(2, 30, 3)
        self.facets = [_ispin(0, 20, v) for v in (3, 2, 1)]
        self.miller = [_ispin(-20, 20, v) for v in (2, 1, 1)]
        self.mirror = QCheckBox("The mirror image (the other hand of a chiral surface)")
        self.thickness = _spin(3.0, 80.0, 10.0, 1.0, " Å", 1)
        self.vacuum = _spin(0.0, 60.0, 12.0, 1.0, " Å", 1)
        self.repeat = [_ispin(1, 12, 1), _ispin(1, 12, 1)]

        def row(boxes, labels=None):
            holder = QWidget()
            lay = QHBoxLayout(holder)
            lay.setContentsMargins(0, 0, 0, 0)
            for k, box in enumerate(boxes):
                if labels:
                    lay.addWidget(QLabel(labels[k]))
                lay.addWidget(box)
            return holder

        self.pages = QStackedWidget()
        for rows in (
            (("Made of", self.family), ("Rows of terrace, n", self.n)),
            (("Microfacets", row(self.facets, ("(111)", "(100)", "(110)"))),),
            (("h k l", row(self.miller)),),
        ):
            page = QWidget()
            form = QFormLayout(page)
            form.setContentsMargins(0, 0, 0, 0)
            for label, widget in rows:
                form.addRow(label, widget)
            self.pages.addWidget(page)
        self.form.addRow("Describe it by", self.kind)
        self.form.addRow("Element (fcc)", self.symbol)
        self.form.addRow("Lattice constant", self.a)
        self.form.addRow(self.pages)
        self.form.addRow("", self.mirror)
        self.form.addRow("Thickness of metal", self.thickness)
        self.form.addRow("Vacuum", self.vacuum)
        self.form.addRow("Repeat the cell", row(self.repeat, ("a ×", "b ×")))

        for box in (
            self.a,
            self.n,
            self.thickness,
            self.vacuum,
            *self.facets,
            *self.miller,
            *self.repeat,
        ):
            box.valueChanged.connect(self._update)
        for box in (self.kind, self.family):
            box.currentIndexChanged.connect(self._update)
        self.symbol.textChanged.connect(self._update)
        self.mirror.toggled.connect(self._update)
        self.kind.setCurrentIndex(max(0, self.kind.findData(kind)))
        self._update()

    def params(self) -> dict:
        kind = self.kind.currentData()
        out = {
            "kind": kind,
            "symbol": self.symbol.text().strip() or "Pt",
            "thickness": round(self.thickness.value(), 3),
            "vacuum": round(self.vacuum.value(), 3),
            "repeat": tuple(box.value() for box in self.repeat),
            "mirror": self.mirror.isChecked(),
        }
        if self.a.value() > 0:
            out["a"] = round(self.a.value(), 6)
        if kind == "family":
            out.update(family=self.family.currentData(), n=self.n.value())
        elif kind == "kinked":
            terrace, step, kink = (box.value() for box in self.facets)
            out.update(terrace=terrace, step=step, kink=kink)
        else:
            out["hkl"] = tuple(box.value() for box in self.miller)
        return out

    def _update(self, *_):
        from lumacryst.builders import stepped
        from lumacryst.builders.crystals import BuildError

        self.pages.setCurrentIndex(self.kind.currentIndex())
        try:
            atoms = stepped.build_from_params(**self.params())
            report = stepped.describe(atoms)
        except (BuildError, ValueError, RuntimeError) as e:
            self._show(False, str(e))
            return
        text = f"{len(atoms)} atoms. " + report.summary()
        if self.kind.currentData() == "family":
            family = self.family.currentData()
            text += (
                f"\n{stepped.miscut(report.hkl, stepped.TERRACE[family]):.2f}° off the "
                "terrace plane."
            )
        self._show(True, text)
        self.show_structure(atoms)


class ReconstructDialog(QDialog):
    """Reconstruct the top layer of the open slab; the step is made on OK."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Surface Reconstruction")
        self.main = parent
        self.kind = QComboBox()
        self.kind.addItem("Missing row: remove every other row of the top layer", "missing_row")
        self.kind.addItem("Dimer rows: pair the rows of the top layer", "dimer_rows")
        self.across = QComboBox()
        self.across.addItem("Chosen for me", -1)
        self.across.addItem("Rows counted across a", 0)
        self.across.addItem("Rows counted across b", 1)
        self.bond = _spin(0.0, 5.0, 0.0, 0.05, " Å", 2)
        self.bond.setSpecialValueText("the shortest bond in the structure")
        self.both = QCheckBox("Both faces of the slab")
        self.report = QLabel("")
        self.report.setWordWrap(True)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form = QFormLayout()
        form.addRow("Reconstruction", self.kind)
        form.addRow("Direction", self.across)
        form.addRow("Dimer bond", self.bond)
        form.addRow("", self.both)
        note = QLabel(
            theme.span(
                "A starting geometry: the missing row is exact as a cut; dimers are symmetric "
                "and want relaxing. An odd number of rows needs the cell doubled first."
            )
        )
        note.setWordWrap(True)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.report)
        lay.addWidget(note)
        lay.addWidget(self.buttons)
        self.kind.currentIndexChanged.connect(self._update)
        self.across.currentIndexChanged.connect(self._update)
        self.bond.valueChanged.connect(self._update)
        self.both.toggled.connect(self._update)
        self._update()

    def step(self):
        from lumacryst.pipeline.steps import Reconstruct

        return Reconstruct(
            kind=self.kind.currentData(),
            across=int(self.across.currentData()),
            bond=round(self.bond.value(), 4),
            both_faces=self.both.isChecked(),
        )

    def _update(self, *_):
        from lumacryst.builders.reconstruct import ReconstructError, reconstruct

        self.bond.setEnabled(self.kind.currentData() == "dimer_rows")
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        data = getattr(self.main, "data", None)
        if data is None or data.structure is None:
            self.report.setText(theme.span("Open a slab first.", "error"))
            ok.setEnabled(False)
            return
        s = self.step()
        try:
            atoms, count = reconstruct(
                data.structure.to_ase(), s.kind, s.across, s.bond, s.both_faces
            )
        except ReconstructError as e:
            self.report.setText(theme.span(str(e), "error"))
            ok.setEnabled(False)
            return
        what = (
            f"removes {count} atom(s), leaving {len(atoms)}"
            if s.kind == "missing_row"
            else f"makes {count} dimer(s)"
        )
        self.report.setText(f"This {what}.")
        ok.setEnabled(True)
