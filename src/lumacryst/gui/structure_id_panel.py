"""Structure identification as a side panel (N01-N07).

The panel owns one pipeline step. Identify adds it; after that, changing the cutoff
or which structures to look for replaces that step where it stands, so the view,
the counts and the colours follow, and there is one entry in the undo history per
change rather than a stack of results. Colours belong to the style, not the step:
changing one repaints and recomputes nothing.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst.analysis import structure_id as sid
from lumacryst.gui import theme
from lumacryst.pipeline import steps
from lumacryst.visual.structure_colors import hex_of

#: Atoms past which template matching runs behind a progress dialog.
BACKGROUND_ABOVE = 150_000
COLUMNS = ("", "", "Structure", "Count", "%")
USE, SWATCH, NAME, COUNT, SHARE = range(5)


class StructureIdPanel(QDockWidget):
    def __init__(self, window):
        super().__init__("Identify Structure", window)
        self.setObjectName("StructureIdPanel")
        self.main = window
        self._filling = False

        self.method = QComboBox()
        for spec in sid.METHODS.values():
            self.method.addItem(spec.title, spec.id)
        self.method.currentIndexChanged.connect(self._method_changed)
        self.summary = QLabel()
        self.summary.setWordWrap(True)

        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0.0, 20.0)
        self.cutoff.setDecimals(3)
        self.cutoff.setSingleStep(0.01)
        self.cutoff.setKeyboardTracking(False)
        self.cutoff.setSpecialValueText("chosen for each atom")
        self.cutoff.valueChanged.connect(lambda _v: self._later())
        self.cutoff_label = QLabel("Cutoff")

        self.reference = QLineEdit()
        self.reference.setPlaceholderText("the undamaged structure")
        self.reference.editingFinished.connect(self._later)
        pick = QPushButton("Choose…")
        pick.clicked.connect(self._choose_reference)
        self.reference_row = QWidget()
        row = QHBoxLayout(self.reference_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.reference, 1)
        row.addWidget(pick)
        self.reference_label = QLabel("Reference")

        self.keep_rmsd = QCheckBox("Keep each atom's RMSD (property ptm_rmsd)")
        self.keep_rmsd.toggled.connect(lambda _on: self._later())
        self.colour = QCheckBox("Colour the atoms by structure")
        self.colour.setChecked(True)
        self.colour.toggled.connect(lambda _on: self._paint())
        self.legend = QCheckBox("Legend in the view")
        self.legend.toggled.connect(lambda on: self.main.set_style(show_legend=bool(on)))

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(NAME, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(self._ticked)
        self.table.cellClicked.connect(self._clicked)
        self.table.cellDoubleClicked.connect(lambda r, _c: self.select_rows([r]))

        self.run = QPushButton("Identify")
        self.run.clicked.connect(lambda: self.identify())
        self.select = QPushButton("Select")
        self.select.setToolTip("Select the atoms of the highlighted structures")
        self.select.clicked.connect(lambda: self.select_rows())
        self.remove = QPushButton("Remove")
        self.remove.setToolTip("Take the identification out of the pipeline")
        self.remove.clicked.connect(lambda: self.remove_step())
        buttons = QHBoxLayout()
        for b in (self.run, self.select, self.remove):
            buttons.addWidget(b)

        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.notes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.citation = QLabel()
        self.citation.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Method", self.method)
        form.addRow(self.cutoff_label, self.cutoff)
        form.addRow(self.reference_label, self.reference_row)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.addLayout(form)
        lay.addWidget(self.summary)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.keep_rmsd)
        lay.addWidget(self.colour)
        lay.addWidget(self.legend)
        lay.addLayout(buttons)
        lay.addWidget(self.notes)
        lay.addWidget(self.citation)
        self.setWidget(body)
        self.setMinimumWidth(320)

        # a change of a parameter recomputes shortly after, once, if there is a
        # result to keep up to date
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._update_existing)
        self._method_changed()

    # ------------------------------------------------------------------ state
    def spec(self) -> sid.Method:
        return sid.METHODS[self.method.currentData()]

    def set_method(self, method: str) -> None:
        index = self.method.findData(method)
        if index >= 0:
            self.method.setCurrentIndex(index)

    def _kinds(self) -> tuple[str, ...]:
        """The templates ticked, for template matching; empty for other methods."""
        if self.spec().id != "ptm":
            return ()
        out = []
        for r in range(self.table.rowCount()):
            item = self.table.item(r, USE)
            name = self.table.item(r, NAME).text()
            if name != sid.OTHER and item.checkState() == Qt.CheckState.Checked:
                out.append(name)
        return tuple(out)

    def _method_changed(self) -> None:
        spec = self.spec()
        self.summary.setText(theme.span(spec.summary))
        self.citation.setText(theme.span(f"Method: {spec.reference}"))
        wants_cutoff = bool(spec.cutoff_label)
        self.cutoff.blockSignals(True)
        self.cutoff.setSuffix(spec.cutoff_suffix)
        self.cutoff.setValue(spec.cutoff_default)
        self.cutoff.blockSignals(False)
        for w in (self.cutoff, self.cutoff_label):
            w.setVisible(wants_cutoff)
        self.cutoff_label.setText(spec.cutoff_label or "Cutoff")
        for w in (self.reference_row, self.reference_label):
            w.setVisible(spec.needs_reference)
        self.keep_rmsd.setVisible(spec.id == "ptm")
        self.table.setVisible(spec.classifies)
        for w in (self.colour, self.legend, self.select):
            w.setVisible(spec.classifies)
        self._adopt_step()
        self.sync()

    def _choose_reference(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Reference structure")
        if chosen:
            self.reference.setText(chosen)
            self._later()

    # ------------------------------------------------------------ the step
    def _step_index(self) -> int | None:
        """Where this method's step is in the pipeline, if it is there."""
        document = self.main.document
        if document is None:
            return None
        for k, step in enumerate(document.state.steps):
            if isinstance(step, steps.IdentifyStructure) and step.method == self.spec().id:
                return k
        return None

    def closeEvent(self, event) -> None:
        """Closed by the user (its × button): it stays closed on this tab, also after
        going to another tab and back, until Identify is chosen again."""
        session = getattr(self.main, "_session", None)
        if session is not None:
            session.identify_closed = True
        super().closeEvent(event)

    def follow_document(self) -> None:
        """Another structure, or none, is open now. Stay only for a structure whose
        pipeline has an identification, showing that one; otherwise close."""
        from lumacryst.pipeline.steps import IdentifyStructure

        self._timer.stop()
        document = self.main.document
        found = [s for s in document.state.steps if isinstance(s, IdentifyStructure)] if (
            document is not None) else []  # fmt: skip
        session = getattr(self.main, "_session", None)
        if not found or (session is not None and session.identify_closed):
            self.hide()
            return
        if found[-1].method != self.spec().id:
            self.set_method(found[-1].method)  # which also adopts its settings
        else:
            self._adopt_step()
        self.show()
        self.sync()

    def _adopt_step(self) -> None:
        """Show the settings of the step that is already there (a reopened project,
        another tab), so the panel never disagrees with the pipeline."""
        index = self._step_index()
        if index is None:
            return
        step = self.main.document.state.steps[index]
        self._filling = True
        self.cutoff.blockSignals(True)
        if step.cutoff:
            self.cutoff.setValue(step.cutoff)
        self.cutoff.blockSignals(False)
        self.reference.setText(step.reference_file)
        self.keep_rmsd.blockSignals(True)
        self.keep_rmsd.setChecked(step.keep_rmsd)
        self.keep_rmsd.blockSignals(False)
        self._wanted = tuple(step.kinds)
        self._filling = False

    def _make_step(self) -> steps.IdentifyStructure:
        spec = self.spec()
        return steps.IdentifyStructure(
            method=spec.id,
            cutoff=self.cutoff.value() if spec.cutoff_label else 0.0,
            reference_file=self.reference.text().strip() if spec.needs_reference else "",
            kinds=self._kinds(),
            keep_rmsd=self.keep_rmsd.isChecked() and spec.id == "ptm",
        )

    def identify(self) -> bool:
        """Add this method's step, or bring the one that is there up to date."""
        main = self.main
        if main.document is None or main.data is None:
            return False
        spec = self.spec()
        if spec.needs_reference and not self.reference.text().strip():
            self.notes.setText(theme.span(
                f"{spec.title} compares against a perfect lattice: choose the undamaged "
                "structure first.", "error"))  # fmt: skip
            return False
        if spec.id == "ptm" and self.table.rowCount() and not self._kinds():
            self.notes.setText(theme.span("Tick at least one structure to look for.", "error"))
            return False
        step = self._make_step()
        index = self._step_index()
        if index is not None and main.document.state.steps[index] == step:
            self._paint()
            return True
        # A large structure is matched behind a progress dialog that can be
        # cancelled; the step then finds the matching already done.
        large = spec.id in ("ptm", "fcc_faults") and len(main.data.structure) > BACKGROUND_ABOVE
        if large and not self._match_in_background(step):
            return False
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        main.statusBar().showMessage(f"{spec.title}…")
        QApplication.processEvents()
        try:
            if index is None:
                ok = main.apply_step(step, quiet=True)
                error = main.last_step_error
            else:
                try:
                    main.document.replace_step(index, step)
                    main._after_edit(step.describe())
                    ok, error = True, None
                except Exception as e:  # shown in the panel, the pipeline is unchanged
                    ok, error = False, str(e)
        finally:
            QApplication.restoreOverrideCursor()
        if not ok:
            self.notes.setText(theme.span(error or "That could not be done.", "error"))
            return False
        main.note_use(spec.feature)
        self._paint()
        self.sync()
        return True

    def _match_in_background(self, step) -> bool:
        from lumacryst.analysis import ptm
        from lumacryst.gui.loader import run_in_background

        # Identification moves no atom, so the open structure has the positions the
        # step will be given (unless a later step moved them: then the step simply
        # matches again itself).
        atoms = self.main.data.structure.to_ase()
        kinds = tuple(step.kinds) or None
        if step.method == "fcc_faults":
            from lumacryst.analysis.structure_id import FAULT_TEMPLATES

            kinds = FAULT_TEMPLATES

        def work(report):
            return ptm.classify(atoms, kinds=kinds, orientations=False,
                                progress=lambda done, total, what="": report(
                                    done, total, f"Matching templates ({what})"))  # fmt: skip

        _result, error = run_in_background(self, work, "Polyhedral template matching",
                                           f"Identifying {len(atoms):,} atoms…")  # fmt: skip
        if error is not None:
            self.notes.setText(theme.span(str(error), "error"))
            return False
        if _result is None:
            self.notes.setText(theme.span("Stopped."))
            return False
        return True

    def remove_step(self) -> bool:
        index = self._step_index()
        if index is None:
            return False
        name = self.spec().id
        self.main.document.remove_step(index)
        if self.main.style_.color_by == name:
            self.main.set_style(color_by=None)
        self.main._after_edit("Remove structure identification")
        self.sync()
        return True

    def _later(self) -> None:
        if not self._filling:
            self._timer.start()

    def _update_existing(self) -> None:
        if self._step_index() is not None:
            self.identify()

    # ------------------------------------------------------------- the view
    def _paint(self) -> None:
        """Colour by the result, or go back to the elements."""
        spec = self.spec()
        main = self.main
        if self._step_index() is None:
            return
        if spec.classifies and not self.colour.isChecked():
            if main.style_.color_by == spec.id:
                main.set_style(color_by=None)
            return
        main.set_style(color_by=spec.id, color_range=None,
                       color_map="labels" if spec.classifies else "viridis")  # fmt: skip

    def _result(self):
        """(codes, what the step recorded) for this method on the open structure."""
        from lumacryst.analysis.properties import values_of

        data = self.main.data
        if data is None or data.structure is None:
            return None, {}
        named = (data.metadata or {}).get("structure_id", {}).get(self.spec().id)
        if not named:
            return None, {}
        return values_of(data, self.spec().id), named

    def sync(self) -> None:
        """Bring the table and the notes up to date with the open structure."""
        spec = self.spec()
        codes, named = self._result()
        has = codes is not None
        self.remove.setEnabled(self._step_index() is not None)
        self.select.setEnabled(has and spec.classifies)
        self.run.setText("Update" if self._step_index() is not None else "Identify")
        style = self.main.style_
        self.legend.blockSignals(True)
        self.legend.setChecked(bool(style.show_legend))
        self.legend.blockSignals(False)
        notes = list(named.get("notes", ())) if has else []
        if has and not spec.classifies:
            v = codes[np.isfinite(codes)]
            unit = f" {spec.unit}" if spec.unit else ""
            if len(v):
                notes.insert(0, f"mean {v.mean():.4g}{unit}, from {v.min():.4g} to "
                                f"{v.max():.4g}{unit}; coloured by it")  # fmt: skip
        self.notes.setText(theme.span("<br>".join(notes)) if notes else "")
        if not spec.classifies:
            return
        counts = (np.bincount(np.nan_to_num(codes).astype(int).clip(0),
                              minlength=len(spec.labels)) if has else None)  # fmt: skip
        total = len(codes) if has else 0
        wanted = set(getattr(self, "_wanted", ()) or (sid.PTM_DEFAULTS if spec.id == "ptm" else ()))
        ticked = {self.table.item(r, NAME).text(): self.table.item(r, USE).checkState()
                  for r in range(self.table.rowCount())
                  if self.table.item(r, NAME) is not None}  # fmt: skip
        same_rows = list(ticked) == list(spec.labels)
        self._filling = True
        self.table.blockSignals(True)
        if not same_rows:
            self.table.setRowCount(len(spec.labels))
        for r, name in enumerate(spec.labels):
            if not same_rows:
                use = QTableWidgetItem()
                if spec.id == "ptm" and name != sid.OTHER:
                    use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                    use.setCheckState(Qt.CheckState.Checked if name in wanted
                                      else Qt.CheckState.Unchecked)  # fmt: skip
                    use.setToolTip("Look for this structure")
                else:
                    use.setFlags(Qt.ItemFlag.NoItemFlags)
                self.table.setItem(r, USE, use)
                swatch = QTableWidgetItem()
                swatch.setFlags(Qt.ItemFlag.ItemIsEnabled)
                swatch.setToolTip("Click to change the colour")
                self.table.setItem(r, SWATCH, swatch)
                self.table.setItem(r, NAME, QTableWidgetItem(name))
                for c in (COUNT, SHARE):
                    item = QTableWidgetItem()
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight
                                          | Qt.AlignmentFlag.AlignVCenter)  # fmt: skip
                    self.table.setItem(r, c, item)
            self.table.item(r, SWATCH).setBackground(
                QColor(hex_of(name, style.label_colors, r)))  # fmt: skip
            n = int(counts[r]) if counts is not None else None
            self.table.item(r, COUNT).setText("" if n is None else f"{n:,}")
            self.table.item(r, SHARE).setText("" if n is None or not total
                                              else f"{100 * n / total:.1f}")  # fmt: skip
        self.table.blockSignals(False)
        self._filling = False
        self._wanted = ()

    def _ticked(self, item) -> None:
        if not self._filling and item.column() == USE:
            self._later()

    def _clicked(self, row: int, column: int) -> None:
        if column == SWATCH:
            self.choose_colour(row)

    def choose_colour(self, row: int, colour: str | None = None) -> None:
        """Change the colour of one structure type (asks, unless one is given)."""
        name = self.table.item(row, NAME).text()
        style = self.main.style_
        if colour is None:
            picked = QColorDialog.getColor(QColor(hex_of(name, style.label_colors, row)), self,
                                           f"Colour of {name}")  # fmt: skip
            if not picked.isValid():
                return
            colour = picked.name()
        chosen = (*((k, v) for k, v in style.label_colors if k != name), (name, colour))
        self.main.set_style(label_colors=chosen)
        self.sync()

    def reset_colours(self) -> None:
        self.main.set_style(label_colors=())
        self.sync()

    def select_rows(self, rows=None) -> list[int]:
        """Select the atoms of the highlighted (or given) structure types."""
        codes, _named = self._result()
        if codes is None:
            return []
        if rows is None:
            rows = sorted({i.row() for i in self.table.selectedIndexes()})
        atoms = [int(i) for i in np.flatnonzero(np.isin(np.nan_to_num(codes).astype(int), rows))]
        self.main.set_selection(atoms)
        return atoms
