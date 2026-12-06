"""Identifying the local crystal structure of every atom (N01, N03-N07)."""

from __future__ import annotations

import logging

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.analysis import structure_id as sid
from lumacryst.pipeline import steps

log = logging.getLogger(__name__)


class StructureIdWindow(QDialog):
    """Pick a method, see what it found, and keep it as a per-atom property.

    Keeping it is a pipeline step rather than a one-off column, so the labels
    survive an edit, reappear in a reopened project, and are recomputed for each
    frame when the structure is a trajectory.
    """

    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Identify Structure")
        self.main = window
        self.report = None

        self.method = QComboBox()
        for spec in sid.METHODS.values():
            self.method.addItem(f"{spec.title}  ({spec.feature})", spec.id)
        self.method.currentIndexChanged.connect(self._method_changed)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setMinimumWidth(430)

        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0.0, 20.0)
        self.cutoff.setDecimals(2)
        self.cutoff.setSpecialValueText("chosen for each atom")
        self.cutoff_row = QLabel("Cutoff")

        self.reference = QLineEdit()
        self.reference.setPlaceholderText("the undamaged structure to compare against")
        self.pick_reference = QPushButton("Choose…")
        self.pick_reference.clicked.connect(self._choose_reference)

        run = QPushButton("Identify")
        run.clicked.connect(self._run)
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMinimumHeight(170)

        self.keep = QPushButton("Keep as a property and colour by it")
        self.keep.setEnabled(False)
        self.keep.clicked.connect(self._keep)
        self.citation = QLabel()
        self.citation.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Method", self.method)
        form.addRow("", self.summary)
        form.addRow(self.cutoff_row, self.cutoff)
        form.addRow("Reference", self.reference)
        form.addRow("", self.pick_reference)
        form.addRow("", run)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.output)
        layout.addWidget(self.keep)
        layout.addWidget(self.citation)
        layout.addWidget(buttons)
        self._method_changed()

    # ------------------------------------------------------------------ state
    def _spec(self) -> sid.Method:
        return sid.METHODS[self.method.currentData()]

    def _method_changed(self) -> None:
        spec = self._spec()
        self.summary.setText(spec.summary)
        self.citation.setText(f"Method: {spec.reference}")
        wants_cutoff = bool(spec.cutoff_label)
        self.cutoff.setEnabled(wants_cutoff)
        self.cutoff.setSuffix(spec.cutoff_suffix)
        self.cutoff.setValue(spec.cutoff_default)
        self.cutoff_row.setText(spec.cutoff_label or "Cutoff")
        for widget in (self.reference, self.pick_reference):
            widget.setEnabled(spec.needs_reference)
        self.keep.setEnabled(False)
        self.output.setPlainText("")
        self.report = None

    def _choose_reference(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Reference structure")
        if chosen:
            self.reference.setText(chosen)

    # -------------------------------------------------------------- the work
    def _run(self) -> None:
        if self.main.data is None:
            return
        spec = self._spec()
        reference = None
        if spec.needs_reference:
            path = self.reference.text().strip()
            if not path:
                self.output.setPlainText(
                    f"{spec.title} compares the structure against a perfect lattice, "
                    "so choose the undamaged structure first."
                )
                return
            from lumacryst.io.readers import read_structure

            try:
                reference = read_structure(path).structure.to_ase()
            except Exception as e:  # a moved or unreadable reference; shown, not raised
                self.output.setPlainText(f"Could not read the reference: {e}")
                return

        self.output.setPlainText(f"Running {spec.title}…")
        self.repaint()

        atoms = self.main.data.structure.to_ase()
        cutoff = self.cutoff.value() or None

        def work(report):
            # Template matching costs about 1.4 ms an atom, so a 100,000-atom
            # polycrystal is a couple of minutes. Done on the GUI thread that is
            # a frozen window, which is what a user reported as a hang.
            return sid.identify(
                atoms,
                spec.id,
                reference=reference,
                cutoff=cutoff,
                # Cancel works through this callback: the worker's report
                # raises when the user presses it, so the granularity is one
                # chunk of atoms rather than one atom.
                progress=lambda done, total, what="": report(done, total, what),
            )

        from lumacryst.gui.loader import run_in_background

        result, error = run_in_background(
            self, work, spec.title, f"Identifying {len(atoms)} atoms…"
        )
        if error is not None:
            self.output.setPlainText(str(error))
            self.keep.setEnabled(False)
            return
        if result is None:  # cancelled
            self.output.setPlainText("Stopped.")
            self.keep.setEnabled(False)
            return
        report = result
        self.report = report
        self.output.setPlainText(report.text())
        self.keep.setEnabled(True)
        self.main.note_use(spec.feature)

    def _keep(self) -> None:
        """Add the step, then colour by what it produced."""
        spec = self._spec()
        step = steps.IdentifyStructure(
            method=spec.id,
            cutoff=self.cutoff.value() if self.cutoff.isEnabled() else 0.0,
            reference_file=self.reference.text().strip() if spec.needs_reference else "",
        )
        if not self.main.apply_step(step):
            return
        # A classifier's codes are a handful of integers, so a diverging map
        # would imply an order the labels do not have; a measured value gets
        # the usual sequential map.
        self.main.set_style(
            color_by=step.property_name(),
            color_map="labels" if spec.classifies else "viridis",
            color_range=None,
        )
        self.main.statusBar().showMessage(
            f"{spec.title}: kept as the property “{step.property_name()}” and coloured by it",
            8000,
        )
