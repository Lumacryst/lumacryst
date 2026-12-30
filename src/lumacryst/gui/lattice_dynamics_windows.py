"""Superconducting Tc (R09) and the soft-mode tracker (R19)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QListWidget,
    QPushButton,
)

from lumacryst.gui.background import run_files
from lumacryst.gui.builder_dialogs import _ispin, _spin
from lumacryst.gui.dft_post_windows import _FigureWindow


def _unit_box(default: str = "meV") -> QComboBox:
    box = QComboBox()
    for unit in ("K", "meV", "THz", "cm-1"):
        box.addItem("cm⁻¹" if unit == "cm-1" else unit, unit)
    box.setCurrentIndex(box.findData(default))
    return box


# ===================================================================== R09
class TcWindow(_FigureWindow):
    """McMillan and Allen-Dynes estimates of a superconductor's Tc (R09)."""

    title = "Superconducting Tc"
    button = "Calculate"
    note = (
        "Tc from the electron-phonon coupling λ, the Coulomb pseudopotential μ* and the "
        "phonon frequencies: McMillan's formula with the Debye temperature, and Allen "
        "and Dynes' with ω_log (and ω₂ for their strong-coupling corrections). μ* is "
        "not computed: 0.10-0.15 is usual for ordinary metals. Read an α²F(ω) table "  # noqa: RUF001
        "to have λ, ω_log and ω₂ worked out from it."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.lam = _spin(0.01, 20.0, 0.8, 0.05, "", 3)
        self.mu = _spin(0.0, 0.49, 0.10, 0.01, "", 3)
        self.unit = _unit_box()
        self.omega_log = _spin(0.0, 1e5, 20.0, 1.0, "", 3)
        self.use_omega2 = QCheckBox("ω₂")
        self.omega_2 = _spin(0.0, 1e5, 25.0, 1.0, "", 3)
        self.use_theta = QCheckBox("Θ_D (K)")
        self.theta = _spin(1.0, 1e5, 300.0, 10.0, "", 1)
        self.target = _spin(0.0, 1e4, 0.0, 1.0, " K", 2)
        self.target.setSpecialValueText("none")
        self.target.setToolTip("The coupling constant that would give this Tc")
        read = QPushButton("Read α²F…")  # noqa: RUF001
        read.setToolTip("Two columns of text: frequency (in the unit chosen) and α²F")  # noqa: RUF001
        read.clicked.connect(lambda: self.read_dialog())
        frequencies = QHBoxLayout()
        frequencies.addWidget(self.omega_log, 1)
        frequencies.addWidget(self.unit)
        second = QHBoxLayout()
        second.addWidget(self.use_omega2)
        second.addWidget(self.omega_2, 1)
        debye = QHBoxLayout()
        debye.addWidget(self.use_theta)
        debye.addWidget(self.theta, 1)
        self.form.addRow("λ", self.lam)
        self.form.addRow("μ*", self.mu)
        self.form.addRow("ω_log", frequencies)
        self.form.addRow("", second)
        self.form.addRow("", debye)
        self.form.addRow("λ for a Tc of", self.target)
        self.form.addRow("", read)
        self.moments = None

    def read_moments(self, path):
        from lumacryst.analysis import superconductivity as sc

        try:
            table = np.loadtxt(path, comments="#", ndmin=2)
            m = sc.moments(table[:, 0], table[:, 1], self.unit.currentData())
        except (OSError, ValueError, IndexError) as error:
            self.summary.setPlainText(f"Could not read {path}: {error}")
            return None
        k = sc.UNITS[self.unit.currentData()]
        self.lam.setValue(m.lam)
        self.omega_log.setValue(m.omega_log / k)
        self.omega_2.setValue(m.omega_2 / k)
        self.use_omega2.setChecked(True)
        self.moments = m
        return self.compute()

    def read_dialog(self):
        title = "α²F(ω) table"  # noqa: RUF001
        path, _ = QFileDialog.getOpenFileName(self, title, "", "Text (*.dat *.txt *.csv);;All (*)")
        return self.read_moments(path) if path else None

    def _compute(self):
        from lumacryst.analysis import superconductivity as sc

        unit = self.unit.currentData()
        omega_log = sc.to_kelvin(self.omega_log.value(), unit) or None
        omega_2 = sc.to_kelvin(self.omega_2.value(), unit) if self.use_omega2.isChecked() else None
        theta = self.theta.value() if self.use_theta.isChecked() else None
        result = sc.estimate(self.lam.value(), self.mu.value(), omega_log, omega_2, theta)
        if self.moments is not None:
            result.notes = self.moments.notes + result.notes
        if self.target.value() > 0 and omega_log:
            try:
                need = sc.coupling_for(self.target.value(), omega_log, self.mu.value(), omega_2)
                result.notes.append(f"λ = {need:.3f} would give Tc = {self.target.value():.2f} K "
                                    "(Allen-Dynes)")  # fmt: skip
            except sc.TcError as error:
                result.notes.append(str(error))
        return result

    def _draw(self) -> None:
        from lumacryst.analysis import superconductivity as sc

        r = self.result
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        top = max(2.0, 1.5 * r.lam)
        lams = np.linspace(0.05, top, 300)
        if r.omega_log:
            for mu, style in sorted({(0.10, ":"), (0.13, "--"), (r.mu, "-")}):
                ad = [sc.allen_dynes(x, r.omega_log, mu, r.omega_2) for x in lams]
                ax.plot(lams, ad, style, label=f"Allen-Dynes, μ* = {mu:.2f}")
            modified = [sc.allen_dynes(x, r.omega_log, r.mu, corrected=False) for x in lams]
            ax.plot(lams, modified, c="0.5", lw=1, label="without f1, f2")
        if r.mcmillan is not None:
            ax.plot(lams, [sc.mcmillan(x, r.theta_d, r.mu) for x in lams], "-.",
                    label="McMillan (Θ_D)")  # fmt: skip
        best = r.allen_dynes if r.allen_dynes is not None else r.mcmillan
        ax.plot([r.lam], [best], "o", c="k", zorder=5)
        ax.set_xlabel("λ")
        ax.set_ylabel("Tc (K)")
        ax.set_xlim(0, top)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False)


# ===================================================================== R19
class _Work(QThread):
    """A function run off the window's thread."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function

    def run(self) -> None:
        try:
            self.done.emit(self.function())
        except Exception as error:  # shown in the window
            self.failed.emit(str(error))


DIRECTIONS = (("As computed", None), ("Along x", (1, 0, 0)), ("Along y", (0, 1, 0)),
              ("Along z", (0, 0, 1)), ("Along [1 1 0]", (1, 1, 0)),
              ("Along [1 1 1]", (1, 1, 1)))  # fmt: skip


class SoftModeWindow(_FigureWindow):
    """Follow an imaginary phonon into the distorted structure (R19)."""

    title = "Soft Modes"
    button = "Energy Curve"
    note = (
        "The imaginary modes of the phonons computed in Electronic → Phonons, at the "
        "q-points a supercell of up to 4 cells a side can hold. Energy Curve freezes the "
        "chosen mode in at amplitudes Q (the largest move of any atom) and fits "
        "E = aQ² + bQ⁴; Follow puts the structure at the bottom of the well, relaxes it, "
        "and opens it in a new tab with its space group. For a mode with partners at the "
        "same frequency, Direction chooses the combination."
    )

    def __init__(self, main=None):
        super().__init__(main)
        self.modes_list = QListWidget()
        self.modes_list.setMinimumHeight(110)
        self.direction = QComboBox()
        for label, vector in DIRECTIONS:
            self.direction.addItem(label, vector)
        self.largest = _spin(0.05, 2.0, 0.4, 0.05, " Å", 2)
        self.points = _ispin(3, 41, 9)
        self.calculator = QComboBox()
        from lumacryst.analysis.calculators import available

        for calc in available():
            self.calculator.addItem(calc.name, calc.key)
        from lumacryst.gui.model_choice import offer_models

        offer_models(self.calculator)
        self.relax = QCheckBox("Relax after freezing in")
        self.relax.setChecked(True)
        follow = QPushButton("Follow")
        follow.clicked.connect(lambda: self.follow())
        write = QPushButton("Write Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        read = QPushButton("Read Runs…")
        read.clicked.connect(lambda: self.read_dialog())
        refresh = QPushButton("Find Modes")
        refresh.clicked.connect(lambda: self.find_modes())
        actions = QHBoxLayout()  # two rows: four buttons in one cut their labels short
        for w in (refresh, follow):
            actions.addWidget(w)
        files = QHBoxLayout()
        for w in (write, read):
            files.addWidget(w)
        amplitudes = QHBoxLayout()
        amplitudes.addWidget(self.largest, 1)
        amplitudes.addWidget(self.points)
        self.form.addRow("Imaginary modes", self.modes_list)
        self.form.addRow("Direction", self.direction)
        self.form.addRow("Largest Q, points", amplitudes)
        self.form.addRow("Calculator", self.calculator)
        self.form.addRow("", self.relax)
        self.form.addRow("", actions)
        self.form.addRow("", files)
        self.modes = []
        self.followed = None
        self._work = None

    # -- modes
    def _phonons(self):
        window = getattr(self.main, "phonon_window", None)
        return getattr(window, "result", None)

    def set_data(self, data) -> None:
        self.find_modes()

    def find_modes(self):
        from lumacryst.analysis import soft_modes as sm

        self.modes_list.clear()
        self.modes = []
        result = self._phonons()
        if result is None:
            self.summary.setPlainText("Compute the phonons first (Electronic → Phonons); "
                                      "their imaginary modes are listed here.")  # fmt: skip
            return []
        self.modes, notes = sm.find(result)
        for mode in self.modes:
            self.modes_list.addItem(mode.label)
        if self.modes:
            self.modes_list.setCurrentRow(0)
            text = f"{len(self.modes)} imaginary modes at commensurate q-points."
        else:
            text = "No imaginary modes: the structure is dynamically stable here."
        self.summary.setPlainText("\n".join([text, *notes]))
        return self.modes

    def _pattern(self):
        from lumacryst.analysis import soft_modes as sm

        result = self._phonons()
        row = self.modes_list.currentRow()
        if result is None or not 0 <= row < len(self.modes):
            raise sm.SoftModeError("choose an imaginary mode first (Find Modes)")
        return sm.pattern(result, self.modes[row], self.direction.currentData())

    def amplitudes(self) -> np.ndarray:
        return np.linspace(-self.largest.value(), self.largest.value(), int(self.points.value()))

    # -- work off the window's thread
    def _busy(self, on: bool) -> None:
        for w in self.findChildren(QPushButton):
            w.setEnabled(not on)

    def _start(self, function, finished) -> _Work:
        self._busy(True)
        self.summary.setPlainText("Working…")
        work = _Work(function, self)

        def done(value):
            self._busy(False)
            finished(value)

        def failed(why):
            self._busy(False)
            self.summary.setPlainText(why)

        work.done.connect(done)
        work.failed.connect(failed)
        self._work = work
        work.start()
        return work

    def wait(self, ms: int = 120000) -> bool:
        """For tests and scripts: wait for the running job and deliver its result."""
        from PySide6.QtWidgets import QApplication

        if self._work is None:
            return True
        ok = self._work.wait(ms)
        QApplication.processEvents()
        return ok

    def compute(self):
        from lumacryst.analysis import soft_modes as sm

        try:
            shape = self._pattern()
        except sm.SoftModeError as error:
            self.summary.setPlainText(str(error))
            return None
        key, q = self.calculator.currentData(), self.amplitudes()
        return self._start(lambda: sm.energy_curve(shape, key, q), self._show_curve)

    def _show_curve(self, curve):
        self.result = curve
        self.summary.setPlainText(curve.summary())
        self._draw()
        self.canvas.draw_idle()

    def follow(self):
        from lumacryst.analysis import soft_modes as sm

        try:
            shape = self._pattern()
        except sm.SoftModeError as error:
            self.summary.setPlainText(str(error))
            return None
        key, q, relax = self.calculator.currentData(), self.amplitudes(), self.relax.isChecked()
        curve = self.result if isinstance(self.result, sm.Curve) else None

        def run():
            c = curve or sm.energy_curve(shape, key, q)
            return c, sm.follow(shape, key, curve=c, relax=relax)

        return self._start(run, self._show_followed)

    def _show_followed(self, value):
        curve, followed = value
        self.followed = followed
        self._show_curve(curve)
        self.summary.appendPlainText("\n" + followed.summary())
        if self.main is not None:
            from lumacryst.core.data import DataCollection, Structure
            from lumacryst.pipeline.document import Document

            title = f"Distorted ({followed.after})"
            data = DataCollection(structure=Structure.from_ase(followed.structure), source=title)
            self.main.activate(Document.from_data(data, title), title)

    # -- DFT runs
    def write_inputs(self, folder):
        from lumacryst.analysis import soft_modes as sm

        try:
            shape, amplitudes = self._pattern(), self.amplitudes()
            written = run_files(self, "Writing the frozen-phonon cells",
                                lambda: sm.write_inputs(shape, folder, amplitudes))  # fmt: skip
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        self.summary.setPlainText(
            f"Wrote {len(written)} folders (Q-0.400 … Q+0.400 and so on, each with a POSCAR) "
            f"and amplitudes.csv to {folder}. Run a single point in each, then Read Runs."
        )
        return written

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the frozen-phonon runs")
        return self.write_inputs(folder) if folder else None

    def read_runs(self, folder):
        from lumacryst.analysis import soft_modes as sm

        harmonic, cells = np.nan, 1
        try:
            shape = self._pattern()
            harmonic, cells = shape.harmonic, int(np.prod(shape.mode.supercell))
        except sm.SoftModeError:
            pass
        try:
            curve = run_files(self, "Reading the runs",
                              lambda: sm.read_runs(folder, harmonic, cells))  # fmt: skip
        except (ValueError, OSError) as error:
            self.summary.setPlainText(str(error))
            return None
        self._show_curve(curve)
        return curve

    def read_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the frozen-phonon runs")
        return self.read_runs(folder) if folder else None

    def _draw(self) -> None:
        c = self.result
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.plot(c.amplitudes, c.energies * 1000, "o", label="computed")
        top = max(float(np.abs(c.amplitudes).max()), c.q_min or 0) * 1.1
        q = np.linspace(-top, top, 300)
        ax.plot(q, c.fitted(q) * 1000, "-", label="fit")
        if np.isfinite(c.harmonic):
            ax.plot(q, c.harmonic * q**2 * 1000, ":", c="0.5", label="harmonic, from the frequency")
        if c.q_min is not None:
            ax.axvline(c.q_min, ls="--", c="0.6")
            ax.axvline(-c.q_min, ls="--", c="0.6")
        low = min(float(c.fitted(q).min()), float(c.energies.min())) * 1000
        high = float(c.energies.max()) * 1000
        pad = 0.1 * max(high - low, 1e-3)
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlabel("Q, largest atomic displacement (Å)")
        ax.set_ylabel("E − E(0) (meV per supercell)")
        ax.legend(frameon=False)
