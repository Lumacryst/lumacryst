"""Segregation: a solute on every distinct site of a grain boundary and of the surface it
breaks into, from inputs to energies, embrittlement and coverage (R61)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
)

from lumacryst.gui.background import run_files
from lumacryst.gui.builder_dialogs import _spin
from lumacryst.gui.dft_post_windows import _FigureWindow
from lumacryst.gui.ml_windows import TrainingDftDialog
from lumacryst.gui.surface_tools_windows import _calculators

COLOURS = ("#0072B2", "#D55E00", "#009E73")


class SegregationDftDialog(TrainingDftDialog):
    """The VASP settings and job script of the scan, remembered apart from the training
    sets'."""

    SETTING = "segregation.dft"
    NOTE = ("In every run the atoms relax and the cell stays, with these settings, so the "
            "energies can be compared. Keep them for the clean boundary's own relaxation "
            "too. POTCARs come from the folder set in Electronic → VASP Inputs. "
            "submit_all.sh submits each folder and skips those whose run has "
            "finished.")  # fmt: skip

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DFT Inputs for the Segregation Scan")

    def vasp_settings(self):
        from dataclasses import replace

        return replace(super().vasp_settings(), task="relax_ions", lreal=None)


class SegregationWindow(_FigureWindow):
    """Segregation energies, Rice–Wang potency and McLean's isotherm (R61)."""

    title = "Segregation"
    button = "Find the Sites"
    PANEL = 460
    note = (
        "E_seg = [E(site) − E(clean)] − [E(bulk site) − E(clean)]: negative means the solute "
        "goes to the boundary. Potency = E_seg(boundary) − E_seg(surface): positive means it "
        "embrittles (Rice and Wang). Coverage is McLean's isotherm over the sites, for a "
        "dilute solute without interactions. Relax the clean boundary first."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.solutes = QLineEdit()
        self.solutes.setPlaceholderText("e.g. Te, or Te Cr for pairs")
        self.kind = QComboBox()
        self.kind.addItem("In place of a host atom", "substitutional")
        self.kind.addItem("Between the atoms (H, B, C, N, O)", "interstitial")
        self.host = QLineEdit()
        self.host.setPlaceholderText("the commonest element")
        self.axis = QComboBox()
        for label, key in (("The longest cell vector", None), ("a", 0), ("b", 1), ("c", 2)):
            self.axis.addItem(label, key)
        self.axis.setToolTip("The cell vector that crosses the boundary")
        self.where = QLineEdit()
        self.where.setPlaceholderText("found from the atoms' surroundings")
        self.where.setToolTip("Height of the boundary along its normal in Å, if the one found "
                              "is not the one you mean")  # fmt: skip
        self.width_ = _spin(0.5, 20.0, 3.5, 0.5, " Å", 1)
        self.width_.setToolTip("Sites up to this far from the boundary")
        self.surface = QCheckBox("Also on the surface it opens into")
        self.surface.setChecked(True)
        self.surface.setToolTip("Needed for the embrittling potency; doubles the runs")
        self.reference = QComboBox()
        self.reference.addItem("A site inside the grain", "inside")
        self.reference.addItem("A bulk crystal from a file…", "file")
        self.reference.setToolTip("Where the solute's energy in the bulk comes from. The same "
                                  "cell cancels most errors, if it is long enough")  # fmt: skip
        self.reference.activated.connect(self._choose_reference)
        self._bulk = None
        write = QPushButton("Write Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        read = QPushButton("Read Runs…")
        read.clicked.connect(lambda: self.read_dialog())
        table = QPushButton("Save Table…")
        table.clicked.connect(lambda: self.table_dialog())
        files = QHBoxLayout()
        for button in (write, read, table):
            files.addWidget(button)
        self.calculator = _calculators()
        now = QPushButton("Compute Now")
        now.setToolTip("Relax every run with this calculator: a first look before DFT")
        now.clicked.connect(lambda: self.compute_now())
        quick = QHBoxLayout()
        quick.addWidget(self.calculator, 1)
        quick.addWidget(now)
        self.share = _spin(0.0001, 50.0, 0.1, 0.1, " at.%", 4)
        self.share.setToolTip("Of each solute, inside the grain")
        self.coldest = _spin(50.0, 5000.0, 300.0, 50.0, " K", 0)
        self.hottest = _spin(50.0, 5000.0, 1500.0, 50.0, " K", 0)
        heat = QHBoxLayout()
        for w in (self.coldest, QLabel("to"), self.hottest):
            heat.addWidget(w)
        self.form.addRow("Solute", self.solutes)
        self.form.addRow("It sits", self.kind)
        self.form.addRow("Replace", self.host)
        self.form.addRow("Boundary across", self.axis)
        self.form.addRow("Boundary at (Å)", self.where)
        self.form.addRow("Sites within", self.width_)
        self.form.addRow("", self.surface)
        self.form.addRow("Bulk reference", self.reference)
        self.form.addRow("DFT runs", files)
        self.form.addRow("Calculator", quick)
        self.form.addRow("Bulk concentration", self.share)
        self.form.addRow("Temperatures", heat)
        for box in (self.share, self.coldest, self.hottest):
            box.valueChanged.connect(self._redraw)
        self._atoms = None
        self.scan = None

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self._atoms = s.to_ase() if s is not None and s.has_cell else None
        self.scan = None

    def _choose_reference(self, *_) -> None:
        if self.reference.currentData() != "file":
            self._bulk = None
            return
        path, _ = QFileDialog.getOpenFileName(self, "A bulk crystal of the host, large enough "
                                              "for one solute")  # fmt: skip
        if not path or not self.set_reference(path):
            self.reference.setCurrentIndex(0)

    def set_reference(self, path) -> bool:
        from lumacryst.io.readers import read_structure

        try:
            self._bulk = read_structure(path).structure.to_ase()
        except Exception as error:  # any reader's own error: say it, keep the window
            self._bulk = None
            self.summary.setPlainText(str(error))
            return False
        self.reference.setCurrentIndex(1)
        return True

    # ------------------------------------------------------------------ the scan
    def plan(self):
        from lumacryst.builders import segregation as sg

        if self._atoms is None:
            raise ValueError("Open a grain-boundary cell first (Build → Grain Boundary).")
        solutes = self.solutes.text().replace(",", " ").split()
        if not solutes:
            raise ValueError("Type the solute, for example Te.")
        text = self.where.text().strip().replace(",", ".")
        try:
            boundary = float(text) if text else None
        except ValueError:
            raise ValueError("Boundary at: a height in Å, or nothing") from None
        return sg.plan(self._atoms, solutes, self.axis.currentData(), boundary,
                       float(self.width_.value()), self.kind.currentData(),
                       self.host.text(), bulk=self._bulk,
                       surface=self.surface.isChecked())  # fmt: skip

    def _compute(self):
        """Find the Sites: say what the scan is and mark the sites in the view."""
        self.scan = self.plan()
        self.summary.setPlainText(self.scan.summary())
        self.figure.clear()
        self.canvas.draw_idle()
        atoms = [s.atom for s in self.scan.sites if s.atom is not None]
        if self.main is not None and atoms:
            self.main.set_selection(atoms)
        # nothing to plot yet: the summary is shown already
        return None

    def write_inputs(self, folder, settings=None, job=None, parallel=None):
        from lumacryst.builders import segregation as sg
        from lumacryst.io import potcar as pot

        try:
            scan = self.scan = self.plan()
            written = run_files(self, "Writing the inputs", lambda: sg.write(
                scan, folder, settings, pot.configured_library(), job, parallel))  # fmt: skip
        except (ValueError, OSError, pot.PotcarError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(
            scan.summary() + f"\n\nWrote {len(written)} folders to {Path(folder).name}. Run "
            "them, then Read Runs with that folder; runs still missing are left out and named."
        )
        return written

    def write_dialog(self):
        from lumacryst.gui.dialogs import exec_modal

        try:
            self.plan()  # a mistake is said before the settings are asked for
        except ValueError as error:
            self.summary.setPlainText(str(error))
            return None
        dialog = SegregationDftDialog(self)
        if not exec_modal(dialog, self):
            return None
        dialog.remember()
        folder = QFileDialog.getExistingDirectory(self, "Folder for the segregation runs")
        if not folder:
            return None
        return self.write_inputs(folder, dialog.vasp_settings(), dialog.job(), dialog.parallel())

    # --------------------------------------------------------------- the results
    def read_runs(self, folder):
        from lumacryst.analysis import segregation as an

        try:
            result = run_files(self, "Reading the runs", lambda: an.read(folder))
        except (ValueError, OSError, KeyError) as error:
            self.summary.setPlainText(str(error))
            return None
        return self._show(result)

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the segregation runs")
        return self.read_runs(folder) if folder else None

    def compute_now(self):
        from lumacryst.analysis import segregation as an
        from lumacryst.analysis.calculators import CalculatorError

        key = self.calculator.currentData()

        def work():
            ends: dict = {}
            energies = an.compute(scan, key, ends=ends)
            result = an.from_energies(scan.manifest(), energies)
            result.notes += an.changed(scan.manifest(), ends)
            return result

        try:
            scan = self.scan = self.plan()
            result = run_files(self, "Relaxing", work)
        except (ValueError, CalculatorError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        result.notes.append(f"Computed with {self.calculator.currentText()}: a first look, "
                            "not a DFT result")  # fmt: skip
        return self._show(result)

    def _show(self, result):
        self.result = result
        self.summary.setPlainText(self._text())
        self._draw()
        self.canvas.draw_idle()
        if self.main is not None:
            self.main.note_use("segregation")
        return result

    def _text(self) -> str:
        return self.result.summary() + "\n\n" + self.result.table()

    def _redraw(self, *_) -> None:
        if self.result is not None:
            self._draw()
            self.canvas.draw_idle()

    def _draw(self) -> None:
        r = self.result
        self.figure.clear()
        left, right = self.figure.subplots(1, 2)
        colours = dict(zip(r.solutes, COLOURS, strict=False))
        for solute in r.solutes:
            own = r.of(solute)
            pair = "+" in solute
            x = [s.distance for s in own]
            left.plot(x, [s.boundary for s in own], "^" if pair else "o", color=colours[solute],
                      label=f"{solute}, boundary")  # fmt: skip
            there = [s for s in own if s.surface is not None]
            if there:
                left.plot([s.distance for s in there], [s.surface for s in there],
                          "^" if pair else "o", color=colours[solute], mfc="none",
                          label=f"{solute}, surface")  # fmt: skip
        left.axhline(0, color="0.5", lw=0.8)
        left.set_xlabel("Distance from the boundary (Å)")
        left.set_ylabel("Segregation energy (eV)")
        # above the plot: with a pair there are six entries, and they hid the points
        left.legend(fontsize=7, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                    frameon=False, columnspacing=1.0)  # fmt: skip
        low, high = sorted((float(self.coldest.value()), float(self.hottest.value())))
        t = np.linspace(low, max(high, low + 1), 200)
        share = float(self.share.value()) / 100
        for solute in r.solutes:
            if "+" not in solute:
                right.plot(t, 100 * r.coverage(solute, share, t), color=colours[solute],
                           label=solute)  # fmt: skip
        right.axhline(100 * share, color="0.5", lw=0.8, ls="--")
        right.set_xlabel("Temperature (K)")
        right.set_ylabel("Share of the boundary's sites (%)")
        right.set_ylim(0, None)
        right.legend(fontsize=8)

    def table_dialog(self):
        if self.result is None:
            self.summary.setPlainText("Read the runs first.")
            return None
        path, _ = QFileDialog.getSaveFileName(self, "Save Table", "segregation.csv",
                                              "CSV (*.csv)")  # fmt: skip
        return self.save_table(path) if path else None

    def save_table(self, path) -> Path:
        Path(path).write_text(self.result.table(), encoding="utf-8")
        return Path(path)
