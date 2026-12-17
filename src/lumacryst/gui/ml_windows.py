"""Machine-learned potentials: training set (R01), training files (R02) and the
model's errors (R03), as three pages of one window."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui.builder_dialogs import _ispin, _spin

PAGES = ("set", "files", "errors")


def _summary_box() -> QPlainTextEdit:
    box = QPlainTextEdit()
    box.setReadOnly(True)
    box.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
    return box


def _note(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label


class MLPotentialsWindow(QWidget):
    title = "ML Potentials"

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle(self.title)
        self.resize(1100, 680)
        self.crystal = None
        self.training = None  # TrainingSet
        self.collected = None  # list of frames with reference data
        self.parity = None
        self.curve = None
        self.tabs = QTabWidget()
        self.tabs.addTab(self._set_page(), "Training Set")
        self.tabs.addTab(self._files_page(), "Training Files")
        self.tabs.addTab(self._errors_page(), "Model Errors")
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)

    def show_page(self, page: str) -> None:
        self.tabs.setCurrentIndex(PAGES.index(page))

    def set_data(self, data) -> None:
        s = getattr(data, "structure", None)
        self.crystal = s.to_ase() if s is not None and s.has_cell else None
        self.structure_note.setText(
            f"From the open structure: {s.formula}, {len(s)} atoms."
            if self.crystal is not None
            else "Open a bulk crystal first."
        )

    # ======================================================================= R01
    def _set_page(self) -> QWidget:
        from lumacryst.builders import training_set as ts

        page = QWidget()
        form = QFormLayout()
        self.families = QListWidget()
        for family in ts.FAMILIES:
            item = QListWidgetItem("isolated atoms" if family == "isolated" else family)
            item.setData(Qt.ItemDataRole.UserRole, family)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = family in ts.DEFAULT_FAMILIES
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.families.addItem(item)
        self.families.setMaximumHeight(200)
        self.min_length = _spin(4.0, 30.0, 8.0, 1.0, " Å", 1)
        self.max_atoms = _ispin(2, 5000, 200)
        self.seed = _ispin(0, 1 << 30, 0)
        self.substitutions = QLineEdit()
        self.substitutions.setPlaceholderText("e.g. Ni Cr 0.1; Fe Mn 0.05")
        self.alloy = QLineEdit()
        self.alloy.setPlaceholderText("e.g. Nb 5-35 Mo 5-35 Ta 5-35 W 5-35")
        self.alloy.setToolTip(
            "Atomic per cent per element (a single number fixes it). Each random-alloy "
            "cell gets its own composition inside these ranges, on the open lattice"
        )
        self.alloy.textEdited.connect(lambda text: self._tick("random alloy", bool(text.strip())))
        self.alloy_cells = _ispin(1, 1000, 30)
        self.alloy_cells.setToolTip("How many compositions; each gives four structures")
        self.md_temperatures = QLineEdit("600 1200")
        self.md_calculator = QComboBox()
        from lumacryst.analysis.calculators import available

        for calc in available():
            self.md_calculator.addItem(calc.name, calc.key)
        from lumacryst.gui.model_choice import offer_models

        offer_models(self.md_calculator)
        self.structure_note = _note("")
        generate = QPushButton("Generate")
        generate.clicked.connect(lambda: self.generate())
        show = QPushButton("Open as Frames")
        show.clicked.connect(lambda: self.open_frames())
        write = QPushButton("Write DFT Inputs…")
        write.clicked.connect(lambda: self.write_dialog())
        collect = QPushButton("Collect Runs…")
        collect.clicked.connect(lambda: self.collect_dialog())
        actions = QHBoxLayout()
        for w in (generate, show, write, collect):
            actions.addWidget(w)
        form.addRow(self.structure_note)
        form.addRow("Families", self.families)
        form.addRow("Supercell at least", self.min_length)
        form.addRow("Largest structure", self.max_atoms)
        form.addRow("Substitutions", self.substitutions)
        form.addRow("Random alloy", self._pair(self.alloy, self.alloy_cells))
        form.addRow("MD temperatures (K)", self.md_temperatures)
        form.addRow("MD calculator", self.md_calculator)
        form.addRow("Seed", self.seed)
        form.addRow("", actions)
        self.collect_every = _ispin(0, 100000, 0)
        self.collect_every.setSpecialValueText("last frame only")
        self.collect_every.setToolTip(
            "For your own MD runs (ab initio MD of a melt, an interface): take every Nth "
            "frame of each run instead of its last one"
        )
        self.collect_skip = _ispin(0, 1_000_000, 0)
        self.collect_skip.setToolTip("Frames to leave out at the start of each run (equilibration)")
        form.addRow("Collect every", self._pair(self.collect_every, self._labelled(
            "after", self.collect_skip)))  # fmt: skip
        self.set_summary = _summary_box()
        lay = QHBoxLayout(page)
        left = QVBoxLayout()
        left.addWidget(_note(
            "Structures a potential should see, built from the open bulk crystal: strained, "
            "rattled, with vacancies and surfaces, and the isolated atoms for MACE's "
            "reference energies. Write DFT Inputs makes a single-point VASP folder for each "
            "(the same settings for all); Collect Runs reads the finished runs back into "
            "one set with REF_energy, REF_forces and REF_stress, and frames of your own MD "
            "runs too. For a concentrated alloy, type composition ranges under Random "
            "alloy."))  # fmt: skip
        left.addLayout(form)
        lay.addLayout(left, 1)
        lay.addWidget(self.set_summary, 1)
        return page

    def _tick(self, family: str, on: bool) -> None:
        for k in range(self.families.count()):
            item = self.families.item(k)
            if item.data(Qt.ItemDataRole.UserRole) == family:
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    @staticmethod
    def _labelled(text: str, widget) -> QWidget:
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel(text))
        row.addWidget(widget, 1)
        return box

    def recipe(self):
        from lumacryst.builders import training_set as ts

        families = tuple(
            self.families.item(k).data(Qt.ItemDataRole.UserRole)
            for k in range(self.families.count())
            if self.families.item(k).checkState() == Qt.CheckState.Checked
        )
        swaps = []
        for part in self.substitutions.text().replace(",", ";").split(";"):
            words = part.split()
            if len(words) == 3:
                swaps.append((words[0], words[1], float(words[2])))
            elif words:
                raise ts.TrainingSetError(f"a substitution is 'host guest share', not {part!r}")
        temps = tuple(float(x) for x in self.md_temperatures.text().split())
        alloy = ts.parse_alloy(self.alloy.text()) if self.alloy.text().strip() else ()
        return ts.Recipe(families=families, min_length=self.min_length.value(),
                         max_atoms=int(self.max_atoms.value()), substitutions=tuple(swaps),
                         md_temperatures=temps or (600.0,),
                         md_calculator=self.md_calculator.currentData() or "emt",
                         alloy=alloy, alloy_cells=int(self.alloy_cells.value()),
                         seed=int(self.seed.value()))  # fmt: skip

    def generate(self):
        from lumacryst.builders import training_set as ts

        if self.crystal is None:
            self.set_summary.setPlainText("Open a bulk crystal first.")
            return None
        try:
            self.training = ts.generate(self.crystal, self.recipe())
        except (ts.TrainingSetError, ValueError) as error:
            self.set_summary.setPlainText(str(error))
            return None
        self.set_summary.setPlainText(self.training.summary())
        return self.training

    def open_frames(self):
        """The structures as one multi-frame tab, to look through before running."""
        from ase.io import write

        if self.training is None and self.generate() is None:
            return None
        path = Path(tempfile.mkdtemp(prefix="lumacryst-training-")) / "training_set.extxyz"
        write(path, self.training.frames, format="extxyz")
        if self.main is not None:
            self.main.open_file(path)
        return path

    def write_inputs(self, folder):
        from lumacryst.builders import training_set as ts
        from lumacryst.io import potcar as pot

        if self.training is None and self.generate() is None:
            return None
        library = pot.configured_library()
        written = ts.write_dft(self.training, folder, library=library)
        (Path(folder) / "recipe.json").write_text(self.recipe().to_json() + "\n",
                                                  encoding="utf-8")  # fmt: skip
        potcars = "with POTCARs from your library"
        if library is None:
            potcars = "with POTCAR.spec (set your POTCAR folder in Electronic → VASP Inputs)"
        self.set_summary.setPlainText(
            f"Wrote {len(written)} single-point folders to {folder}, {potcars}, "
            "structures.extxyz and recipe.json. Run them all, then Collect Runs."
        )
        return written

    def write_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the DFT runs")
        return self.write_inputs(folder) if folder else None

    def collect_runs(self, folder):
        from ase.io import write

        from lumacryst.builders import training_set as ts

        try:
            result = ts.collect(folder, every=int(self.collect_every.value()),
                                skip=int(self.collect_skip.value()))  # fmt: skip
        except (ts.TrainingSetError, OSError) as error:
            self.set_summary.setPlainText(str(error))
            return None
        self.collected = result.frames
        path = Path(folder) / "collected.extxyz"
        write(path, result.frames, format="extxyz", write_results=False)
        self.collected_label.setText(f"{len(result.frames)} structures from {path}")
        self.set_summary.setPlainText(result.summary() + f"\nSaved as {path}.")
        return result

    def collect_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the finished runs")
        return self.collect_runs(folder) if folder else None

    # ======================================================================= R02
    def _files_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout()
        self.collected_label = _note("No collected set yet: collect runs on the first page, "
                                     "or choose a file.")  # fmt: skip
        choose = QPushButton("Choose a Set…")
        choose.clicked.connect(lambda: self.choose_set_dialog())
        self.test_share = _spin(0.0, 0.5, 0.1, 0.05, "", 2)
        self.code = QComboBox()
        self.code.addItem("MACE", "mace")
        self.code.addItem("NEP (GPUMD)", "nep")
        self.mace_size = QComboBox()
        for size in ("small", "medium", "large"):
            self.mace_size.addItem(size, size)
        self.mace_size.setCurrentIndex(1)
        self.r_max = _spin(3.0, 10.0, 5.0, 0.5, " Å", 2)
        from lumacryst.io.ml_training import FOUNDATIONS

        self.foundation = QComboBox()
        self.foundation.addItem("Train from scratch", "")
        for name, (label, _replay) in FOUNDATIONS.items():
            self.foundation.addItem(f"Fine-tune {label}", name)
        self.foundation.addItem("Fine-tune a model file…", "__file__")
        self.foundation.setToolTip(
            "Start from a foundation model that already knows the periodic table: far "
            "less data and fewer epochs than training from scratch, the usual choice for "
            "many elements"
        )
        self.foundation.activated.connect(lambda _i: self._foundation_chosen())
        self.multihead = QCheckBox("multihead (keeps what the model knew)")
        self.multihead.setChecked(True)
        self.multihead.setToolTip(
            "Your data trains a head of its own while replayed foundation data keeps the "
            "rest from being forgotten; MACE downloads that data the first time"
        )
        self.epochs = _ispin(10, 100000, 500)
        self.device = QComboBox()
        for d in ("cuda", "cpu"):
            self.device.addItem(d, d)
        self.nep_cutoff = _spin(3.0, 12.0, 6.0, 0.5, " Å", 2)
        self.nep_angular = _spin(2.0, 8.0, 4.0, 0.5, " Å", 2)
        self.generations = _ispin(1000, 10_000_000, 100000)
        self.scheduler = QComboBox()
        self.scheduler.addItem("No batch script", "")
        self.scheduler.addItem("SLURM", "slurm")
        self.scheduler.addItem("PBS", "pbs")
        self.partition = QLineEdit()
        self.partition.setPlaceholderText("partition or queue")
        self.gpus = _ispin(0, 16, 1)
        self.walltime = QLineEdit("24:00:00")
        self.modules = QLineEdit()
        self.modules.setPlaceholderText("modules to load, separated by spaces")
        write = QPushButton("Write Training Files…")
        write.clicked.connect(lambda: self.write_training_dialog())
        self.run_kind = QComboBox()
        self.run_kind.addItem("LAMMPS with MACE", "mace")
        self.run_kind.addItem("LAMMPS with NEP", "nep")
        self.run_kind.addItem("GPUMD with NEP", "gpumd")
        self.model_path = QLineEdit("model.model-lammps.pt")
        self.temperature = _spin(1.0, 10000.0, 300.0, 50.0, " K", 1)
        self.steps = _ispin(100, 100_000_000, 10000)
        run = QPushButton("Write Run Files…")
        run.clicked.connect(lambda: self.write_run_dialog())
        mace_row = QHBoxLayout()
        for w in (QLabel("size"), self.mace_size, QLabel("r_max"), self.r_max,
                  QLabel("epochs"), self.epochs, self.device):  # fmt: skip
            mace_row.addWidget(w)
        nep_row = QHBoxLayout()
        for w in (QLabel("cutoffs"), self.nep_cutoff, self.nep_angular,
                  QLabel("generations"), self.generations):  # fmt: skip
            nep_row.addWidget(w)
        job_row = QHBoxLayout()
        for w in (self.scheduler, self.partition, QLabel("GPUs"), self.gpus, self.walltime):
            job_row.addWidget(w)
        form.addRow(self.collected_label)
        form.addRow("", choose)
        form.addRow("Test share", self.test_share)
        form.addRow("Code", self.code)
        form.addRow("MACE", mace_row)
        form.addRow("Start from", self._pair(self.foundation, self.multihead))
        form.addRow("NEP", nep_row)
        form.addRow("Batch job", job_row)
        form.addRow("Modules", self.modules)
        form.addRow("", write)
        form.addRow(_note("Running a trained model on the open structure (NVT):"))
        form.addRow("Run with", self.run_kind)
        form.addRow("Model file", self.model_path)
        form.addRow("Temperature, steps", self._pair(self.temperature, self.steps))
        form.addRow("", run)
        self.files_summary = _summary_box()
        lay = QHBoxLayout(page)
        left = QVBoxLayout()
        left.addWidget(_note(
            "Files to train MACE or a NEP model on a cluster from the collected set, split "
            "into train and test sets by config type, with a batch script if you choose a "
            "scheduler; and the files that then run the trained model in LAMMPS or GPUMD. "
            "Nothing is trained in the app."))  # fmt: skip
        left.addLayout(form)
        lay.addLayout(left, 1)
        lay.addWidget(self.files_summary, 1)
        self._foundation_chosen()
        return page

    def foundation_name(self) -> str:
        data = self.foundation.currentData() or ""
        return "" if data == "__file__" else data

    def _foundation_chosen(self, path: str | None = None) -> None:
        """Fine-tuning takes its size and cutoff from the foundation model, and needs far
        fewer epochs than training from scratch."""
        if self.foundation.currentData() == "__file__":
            if path is None:
                path, _ = QFileDialog.getOpenFileName(self, "Foundation model", "",
                                                      "MACE model (*.model);;All (*)")  # fmt: skip
            if not path:
                self.foundation.setCurrentIndex(0)
            else:
                self.foundation.insertItem(self.foundation.count() - 1,
                                           f"Fine-tune {Path(path).name}", path)  # fmt: skip
                self.foundation.setCurrentIndex(self.foundation.count() - 2)
        tuning = bool(self.foundation_name())
        self.mace_size.setEnabled(not tuning)
        self.r_max.setEnabled(not tuning)
        self.multihead.setEnabled(tuning)
        if tuning and self.epochs.value() == 500:
            self.epochs.setValue(100)
        elif not tuning and self.epochs.value() == 100:
            self.epochs.setValue(500)

    @staticmethod
    def _pair(a, b) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(a)
        row.addWidget(b)
        return row

    def choose_set(self, path):
        from ase.io import read

        try:
            frames = read(path, index=":")
        except Exception as error:  # an unreadable file: say why
            self.files_summary.setPlainText(f"Could not read {path}: {error}")
            return None
        self.collected = frames
        self.collected_label.setText(f"{len(frames)} structures from {path}")
        return frames

    def choose_set_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Collected training set", "",
                                              "Extended XYZ (*.extxyz *.xyz);;All (*)")  # fmt: skip
        return self.choose_set(path) if path else None

    def _job(self):
        from lumacryst.io.jobscripts import JobSpec

        scheduler = self.scheduler.currentData()
        if not scheduler:
            return None
        return JobSpec(scheduler=scheduler, name="training", partition=self.partition.text(),
                       gpus_per_node=int(self.gpus.value()), walltime=self.walltime.text(),
                       cpus_per_task=8, modules=self.modules.text().split())  # fmt: skip

    def write_training(self, folder):
        from lumacryst.builders.training_set import split
        from lumacryst.io import ml_training as mt
        from lumacryst.io.jobscripts import JobScriptError

        if not self.collected:
            self.files_summary.setPlainText("Collect the finished runs first, or choose a set.")
            return None
        train, test = split(self.collected, self.test_share.value(), int(self.seed.value()))
        try:
            if self.code.currentData() == "mace":
                settings = mt.MaceSettings(size=self.mace_size.currentData(),
                                           r_max=self.r_max.value(),
                                           epochs=int(self.epochs.value()),
                                           device=self.device.currentData(),
                                           foundation=self.foundation_name(),
                                           multihead=self.multihead.isChecked())  # fmt: skip
                written = mt.write_mace(train, test, folder, settings, self._job())
            else:
                settings = mt.NepSettings(cutoff=(self.nep_cutoff.value(),
                                                  self.nep_angular.value()),
                                          generation=int(self.generations.value()))  # fmt: skip
                written = mt.write_nep(train, test, folder, settings, self._job())
        except (mt.TrainingFilesError, JobScriptError) as error:
            self.files_summary.setPlainText(str(error))
            return None
        self.files_summary.setPlainText(
            f"{len(train)} structures to train on, {len(test)} to test.\n" + written.summary()
        )
        return written

    def write_training_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the training files")
        return self.write_training(folder) if folder else None

    def write_run(self, folder):
        from lumacryst.io import ml_training as mt
        from lumacryst.io.jobscripts import JobScriptError

        if self.crystal is None:
            self.files_summary.setPlainText("Open the structure to run first.")
            return None
        elements = mt.elements_of(self.collected) if self.collected else None
        try:
            written = mt.write_run(self.crystal, folder, self.run_kind.currentData(),
                                   self.model_path.text().strip(), elements, self._job(),
                                   temperature=self.temperature.value(),
                                   steps=int(self.steps.value()))  # fmt: skip
        except (mt.TrainingFilesError, JobScriptError) as error:
            self.files_summary.setPlainText(str(error))
            return None
        self.files_summary.setPlainText(written.summary())
        return written

    def write_run_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder for the run")
        return self.write_run(folder) if folder else None

    # ======================================================================= R03
    def _errors_page(self) -> QWidget:
        page = QWidget()
        read_xyz = QPushButton("Read Predictions…")
        read_xyz.setToolTip("An extended-XYZ file with reference and predicted values, such "
                            "as mace_eval_configs writes")  # fmt: skip
        read_xyz.clicked.connect(lambda: self.read_predictions_dialog())
        read_nep = QPushButton("Read NEP Output…")
        read_nep.clicked.connect(lambda: self.read_nep_dialog())
        self.evaluator = QComboBox()
        from lumacryst.analysis.calculators import available

        for calc in available():
            self.evaluator.addItem(calc.name, calc.key)
        self.evaluator.addItem("A MACE model file…", "file")
        evaluate = QPushButton("Evaluate on a Test Set…")
        evaluate.clicked.connect(lambda: self.evaluate_dialog())
        curve = QPushButton("Learning Curve…")
        curve.clicked.connect(lambda: self.curve_dialog())
        row = QHBoxLayout()
        for w in (read_xyz, read_nep, curve):
            row.addWidget(w)
        row2 = QHBoxLayout()
        row2.addWidget(self.evaluator, 1)
        row2.addWidget(evaluate)
        self.errors_summary = _summary_box()
        self.figure = Figure(figsize=(9, 3.6), dpi=100, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        lay = QVBoxLayout(page)
        lay.addWidget(_note(
            "How the trained model reproduces the reference: energy per atom, force "
            "components and stresses against DFT, with RMSE, MAE, largest error and R² "
            "overall and for each config type; and the training history."))  # fmt: skip
        lay.addLayout(row)
        lay.addLayout(row2)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 2)
        lay.addWidget(self.errors_summary, 1)
        return page

    def _show_parity(self, parity):
        self.parity = parity
        self.errors_summary.setPlainText(parity.summary())
        self.figure.clear()
        quantities = parity.quantities()
        for k, q in enumerate(quantities):
            ax = self.figure.add_subplot(1, len(quantities), k + 1)
            for kind in dict.fromkeys(q.kinds):
                m = q.kinds == kind
                ax.plot(q.reference[m], q.predicted[m], ".", ms=3, label=kind)
            lo = float(min(q.reference.min(), q.predicted.min()))
            hi = float(max(q.reference.max(), q.predicted.max()))
            ax.plot([lo, hi], [lo, hi], "-", c="0.5", lw=0.8)
            ax.set_xlabel(f"Reference {q.name.lower()} ({q.unit})")
            ax.set_ylabel(f"Predicted ({q.unit})")
            ax.set_title(f"RMSE {q.stats()['rmse']:.3g} {q.unit}", fontsize=9)
            if k == 0 and len(set(q.kinds)) > 1:
                ax.legend(frameon=False, fontsize=7, markerscale=2)
        self.canvas.draw_idle()
        return parity

    def read_predictions(self, path):
        from lumacryst.analysis import ml_errors as me

        try:
            return self._show_parity(me.from_extxyz(path))
        except (me.ErrorsError, OSError, ValueError) as error:
            self.errors_summary.setPlainText(str(error))
            return None

    def read_predictions_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Predictions", "",
                                              "Extended XYZ (*.extxyz *.xyz);;All (*)")  # fmt: skip
        return self.read_predictions(path) if path else None

    def read_nep(self, folder):
        from lumacryst.analysis import ml_errors as me

        try:
            return self._show_parity(me.from_gpumd(folder))
        except (me.ErrorsError, OSError, ValueError) as error:
            self.errors_summary.setPlainText(str(error))
            return None

    def read_nep_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the NEP training")
        return self.read_nep(folder) if folder else None

    def evaluate(self, test_path, model=None):
        from ase.io import read

        from lumacryst.analysis import ml_errors as me
        from lumacryst.analysis.calculators import CalculatorError

        key = model or self.evaluator.currentData()
        try:
            frames = read(test_path, index=":")
            return self._show_parity(me.evaluate(frames, key))
        except (me.ErrorsError, CalculatorError, OSError, ValueError, ImportError) as error:
            self.errors_summary.setPlainText(str(error))
            return None

    def evaluate_dialog(self):
        model = None
        if self.evaluator.currentData() == "file":
            model, _ = QFileDialog.getOpenFileName(self, "MACE model", "",
                                                   "MACE model (*.model);;All (*)")  # fmt: skip
            if not model:
                return None
        path, _ = QFileDialog.getOpenFileName(self, "Test set with reference data", "",
                                              "Extended XYZ (*.extxyz *.xyz);;All (*)")  # fmt: skip
        return self.evaluate(path, model) if path else None

    def show_curve(self, path):
        from lumacryst.analysis import ml_errors as me

        try:
            curve = me.learning_curve(path)
        except (me.ErrorsError, OSError, ValueError) as error:
            self.errors_summary.setPlainText(str(error))
            return None
        self.curve = curve
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        for name, values in curve.series.items():
            if np.isfinite(values).any() and np.nanmax(values) > 0:
                ax.plot(curve.x, values, label=f"{name} {curve.units.get(name, '')}".strip())
        ax.set_yscale("log")
        ax.set_xlabel(curve.label.capitalize())
        ax.set_ylabel("RMSE")
        ax.legend(frameon=False, fontsize=8)
        self.canvas.draw_idle()
        last = {k: v[-1] for k, v in curve.series.items()}
        self.errors_summary.setPlainText(
            f"{len(curve.x)} {curve.label}s; last: "
            + ", ".join(f"{k} {v:.4g}" for k, v in last.items())
        )
        return curve

    def curve_dialog(self):
        logs = "Training logs (loss.out *_train.txt);;All (*)"
        path, _ = QFileDialog.getOpenFileName(self, "loss.out or MACE *_train.txt", "", logs)
        return self.show_curve(path) if path else None
