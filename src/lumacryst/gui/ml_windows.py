"""Machine-learned potentials: training set (R01), training files (R02) and the
model's errors (R03), as three pages of one window."""

from __future__ import annotations

import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui.builder_dialogs import _ispin, _spin
from lumacryst.gui.plot_toolbar import PlotToolbar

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


def _lines(text: str) -> str:
    """A one-line set-up field as script lines: ';' separates them (a shell reads both
    the same way, and the script is easier to read with one command a line)."""
    return "\n".join(part.strip() for part in text.split(";") if part.strip())


class TrainingDftDialog(QDialog):
    """Write DFT Inputs: the VASP settings every structure of the set is computed
    with, and a job script for each folder (owner, 21 Dec: the defaults may not be
    what a user's group uses, and a few hundred folders want a script each). The
    choices are remembered for the next set."""

    SETTING = "training.dft"

    def __init__(self, parent=None):
        from lumacryst.core import settings as stored
        from lumacryst.io import vasp_inputs as vi

        super().__init__(parent)
        self.setWindowTitle("DFT Inputs for the Training Set")
        saved = stored.get(self.SETTING, {}) or {}
        if not isinstance(saved, dict):
            saved = {}

        def combo(items, chosen):
            box = QComboBox()
            for key, text in items:
                box.addItem(text, key)
            index = box.findData(chosen)
            box.setCurrentIndex(max(index, 0))
            return box

        functionals = [(k, v) for k, v in vi.FUNCTIONALS.items() if k != "HSE06"]
        self.functional = combo(functionals, saved.get("functional", "PBE"))
        self.spin = combo([("auto", "Automatic (on with magnetic elements or moments)"),
                           ("on", "On for every structure"), ("off", "Off")],
                          saved.get("spin", "auto"))  # fmt: skip
        self.hubbard = combo([("auto", "Materials Project values"), ("off", "None")],
                             saved.get("hubbard_u", "auto"))  # fmt: skip
        self.vdw = combo(list(vi.VDW.items()), saved.get("vdw", "none"))
        self.encut = _spin(0, 2000, float(saved.get("encut", 0.0)), 10, " eV", 0)
        self.encut.setSpecialValueText("Automatic (1.3 × the largest ENMAX)")
        self.kspacing = _spin(0.08, 0.6, float(saved.get("kspacing", 0.25)), 0.01, " Å⁻¹", 2)
        self.dipole = QCheckBox("Dipole correction on the surface structures")
        self.dipole.setChecked(bool(saved.get("dipole", True)))
        self.dipole.setToolTip(
            "IDIPOL = 3 and LDIPOL along the surface normal, on the surface structures "
            "only. An alloy slab's two faces differ, so the slab has a dipole; without "
            "the correction its field across the vacuum spoils the energy and forces.")  # fmt: skip

        settings_box = QGroupBox("VASP settings (the same for every structure)")
        form = QFormLayout(settings_box)
        form.addRow("Functional", self.functional)
        form.addRow("Spin polarisation", self.spin)
        form.addRow("Hubbard U", self.hubbard)
        form.addRow("Dispersion", self.vdw)
        form.addRow("Cut-off energy", self.encut)
        form.addRow("k-point spacing", self.kspacing)
        form.addRow(self.dipole)

        job = saved.get("job", {}) if isinstance(saved.get("job"), dict) else {}
        self.job_box = QGroupBox("A job script in each folder, and submit_all.sh")
        self.job_box.setCheckable(True)
        self.job_box.setChecked(bool(saved.get("write_job", True)))
        self.scheduler = combo([("slurm", "SLURM (sbatch)"), ("pbs", "PBS / Torque (qsub)")],
                               job.get("scheduler", "slurm"))  # fmt: skip
        self.nodes = _ispin(1, 512, int(job.get("nodes", 1)))
        self.tasks = _ispin(1, 512, int(job.get("tasks_per_node", 32)))
        self.walltime = QLineEdit(str(job.get("walltime", "04:00:00")))
        self.partition = QLineEdit(str(job.get("partition", "")))
        self.account = QLineEdit(str(job.get("account", "")))
        self.modules = QLineEdit(" ".join(job.get("modules", [])))
        self.modules.setPlaceholderText("e.g. vasp/6.4.3 (space-separated)")
        self.setup = QLineEdit(str(job.get("setup", "")))
        self.setup.setPlaceholderText(
            "lines run first, separated by ';', e.g. export OMP_NUM_THREADS=1"
        )
        self.command = QLineEdit(str(job.get("command", "")))
        self.command.setPlaceholderText("empty: vasp_std, or vasp_gam for a single Γ point")
        jf = QFormLayout(self.job_box)
        jf.addRow("Scheduler", self.scheduler)
        jf.addRow("Nodes", self.nodes)
        jf.addRow("Tasks per node", self.tasks)
        jf.addRow("Wall time", self.walltime)
        jf.addRow("Partition / queue", self.partition)
        jf.addRow("Account", self.account)
        jf.addRow("Modules", self.modules)
        jf.addRow("Set-up line", self.setup)
        jf.addRow("VASP program", self.command)

        par = saved.get("parallel", {}) if isinstance(saved.get("parallel"), dict) else {}
        self.cores = combo([("scale", "Grow with the structure (a lone atom gets 4)"),
                            ("same", "The same for every structure (the job's above)")],
                           "scale" if par.get("scale", True) else "same")  # fmt: skip
        self.cores.setToolTip(
            "Grow: about one MPI task per four atoms, a power of two, at least 4 and at most "
            "nodes × tasks per node above, so a 108-atom cell gets 32 and a lone atom 4. "
            "Each job.sh asks for its own size")  # fmt: skip
        ncore = par.get("ncore", "auto")
        self.ncore_mode = combo([("auto", "Automatic, from each job's tasks"),
                                 ("fixed", "Fixed"), ("off", "Leave out (VASP's default)")],
                                ncore if ncore in ("auto", "off") else "fixed")  # fmt: skip
        self.ncore = _ispin(1, 256, int(ncore) if str(ncore).isdigit() else 4)
        self.ncore.setToolTip(
            "Cores sharing each band. Lowered to a divisor of each job's tasks where it "
            "is not one")  # fmt: skip
        self.ncore_mode.currentIndexChanged.connect(
            lambda _i: self.ncore.setEnabled(self.ncore_mode.currentData() == "fixed")
        )
        self.ncore.setEnabled(self.ncore_mode.currentData() == "fixed")
        self.ncore_mode.setToolTip(
            "Automatic: the largest divisor of a job's tasks not above its square root "
            "(32 tasks: 4), and 1 for four tasks or fewer")  # fmt: skip
        self.kpar = _ispin(1, 64, int(par.get("kpar", 1)))
        self.kpar.setToolTip(
            "Groups of k-points worked on at once; faster with many k-points, at the cost "
            "of memory. Used only where a structure has more than one k-point and KPAR "
            "divides its tasks; keep it at most the number of irreducible k-points")  # fmt: skip
        par_box = QGroupBox("Parallelisation (speed only: the results are the same)")
        pf = QFormLayout(par_box)
        pf.addRow("Cores per structure", self.cores)
        ncore_row = QHBoxLayout()
        ncore_row.addWidget(self.ncore_mode, 1)
        ncore_row.addWidget(self.ncore)
        pf.addRow("NCORE", ncore_row)
        pf.addRow("KPAR", self.kpar)

        note = _note(
            "Every structure is a single point with these settings, so their energies "
            "can be compared; a model learns from differences between them. POTCARs "
            "come from the folder set in Electronic → VASP Inputs. submit_all.sh "
            "submits each folder and skips those whose run has finished.")  # fmt: skip
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Choose Folder and Write…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        col = QVBoxLayout(self)
        col.addWidget(settings_box)
        col.addWidget(self.job_box)
        col.addWidget(par_box)
        col.addWidget(note)
        col.addWidget(buttons)

    def vasp_settings(self):
        from lumacryst.builders.training_set import default_settings

        encut = float(self.encut.value()) or None
        return replace(default_settings(), functional=self.functional.currentData(),
                       spin=self.spin.currentData(), hubbard_u=self.hubbard.currentData(),
                       vdw=self.vdw.currentData(), encut=encut,
                       kspacing=float(self.kspacing.value()),
                       dipole="auto" if self.dipole.isChecked() else "off")  # fmt: skip

    def job(self):
        from lumacryst.io.jobscripts import JobSpec

        if not self.job_box.isChecked():
            return None
        return JobSpec(scheduler=self.scheduler.currentData(), name="training",
                       nodes=int(self.nodes.value()), tasks_per_node=int(self.tasks.value()),
                       walltime=self.walltime.text().strip() or "04:00:00",
                       partition=self.partition.text().strip(),
                       account=self.account.text().strip(),
                       modules=self.modules.text().split(), setup=_lines(self.setup.text()),
                       command=self.command.text().strip())  # fmt: skip

    def parallel(self):
        from lumacryst.builders.training_set import Parallel

        mode = self.ncore_mode.currentData()
        return Parallel(scale=self.cores.currentData() == "scale",
                        ncore=int(self.ncore.value()) if mode == "fixed" else mode,
                        kpar=int(self.kpar.value()), nodes=int(self.nodes.value()),
                        tasks_per_node=int(self.tasks.value()))  # fmt: skip

    def remember(self) -> None:
        from dataclasses import asdict

        from lumacryst.core import settings as stored

        s = self.vasp_settings()
        job = self.job()
        par = self.parallel()
        stored.set(self.SETTING, {
            "functional": s.functional, "spin": s.spin, "hubbard_u": s.hubbard_u,
            "vdw": s.vdw, "encut": s.encut or 0.0, "kspacing": s.kspacing,
            "dipole": s.dipole != "off", "write_job": job is not None,
            "parallel": {"scale": par.scale, "ncore": par.ncore, "kpar": par.kpar},
            "job": asdict(job) if job is not None else (stored.get(self.SETTING, {}) or {}
                                                        ).get("job", {}),
        })  # fmt: skip


class _Background(QThread):
    """Runs ``work(report)`` off the window's thread: writing the DFT folders to, or
    reading the runs back from, a network share is a file operation a round trip, and
    on the window's thread that froze it, the folder dialog still painted on top, until
    the last file was written (owner, 26 Dec). ``stop()`` ends the work at its next
    report."""

    progress = Signal(int, int, str)  # done, total, what
    done = Signal(object, object)  # result, error (Cancelled when stopped)

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self._work = work
        self._stop = False
        self._last = 0.0

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        from lumacryst.core.cancel import Cancelled

        def report(done: int, total: int, what: str = "") -> None:
            if self._stop:
                raise Cancelled
            now = time.monotonic()
            if now - self._last < 0.05 and 0 < done < total:
                return  # the bar cannot show more than the screen refreshes
            self._last = now
            self.progress.emit(int(done), int(total), str(what))

        try:
            out = self._work(report)
        except Exception as error:  # Cancelled too: the window says which
            self.done.emit(None, error)
            return
        self.done.emit(out, None)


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
        self.job = None  # the write or collect running in the background
        self._job_label = ""
        self._job_done = 0
        self._job_finish = None
        self.busy = QWidget()
        row = QHBoxLayout(self.busy)
        row.setContentsMargins(0, 0, 0, 0)
        self.busy_label = QLabel()
        self.busy_bar = QProgressBar()
        self.busy_stop = QPushButton("Stop")
        self.busy_stop.setToolTip(
            "Stop after the folder being written or read; what is done stays on disk"
        )
        self.busy_stop.clicked.connect(self.stop_background)
        row.addWidget(self.busy_label, 1)
        row.addWidget(self.busy_bar, 1)
        row.addWidget(self.busy_stop)
        self.busy.hide()
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)
        lay.addWidget(self.busy)

    # ------------------------------------------------------------- background work
    def run_background(self, label: str, work, finish):
        """Run ``work(report)`` in a worker thread with the progress bar under the
        pages, then ``finish(result, error)`` back on the window's thread. The Training
        Set page's buttons wait meanwhile. Returns the worker, or None if one runs."""
        if self.job is not None:
            return None
        for button in self.set_actions:
            button.setEnabled(False)
        self._job_label, self._job_done, self._job_finish = label, 0, finish
        self.busy_label.setText(label)
        self.busy_bar.setRange(0, 0)  # busy until the first report
        self.busy_stop.setEnabled(True)
        self.busy.show()
        job = _Background(work, self)
        # bound methods of the window: queued onto its thread whatever thread emits
        job.progress.connect(self._background_progress, Qt.ConnectionType.QueuedConnection)
        job.done.connect(self._background_done, Qt.ConnectionType.QueuedConnection)
        self.job = job
        job.start()
        return job

    def _background_progress(self, done: int, total: int, what: str) -> None:
        self._job_done = done
        if total > 0:
            self.busy_bar.setRange(0, total)
            self.busy_bar.setValue(done)
            self.busy_bar.setFormat(f"{done} of {total}")
        self.busy_label.setText(f"{self._job_label}: {what}" if what else self._job_label)

    def _background_done(self, out, error) -> None:
        job, finish = self.job, self._job_finish
        self.job, self._job_finish = None, None
        if job is not None:
            job.wait(5000)
            job.deleteLater()
        self.busy.hide()
        for button in self.set_actions:
            button.setEnabled(True)
        if finish is not None:
            finish(out, error)

    def stop_background(self) -> None:
        if self.job is not None:
            self.job.stop()
            self.busy_stop.setEnabled(False)
            self.busy_label.setText(f"{self._job_label}: stopping…")

    def closeEvent(self, event) -> None:
        if self.job is not None:
            self.job.stop()
            self.job.wait(15000)
        super().closeEvent(event)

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
        self.alloy_cells.setToolTip(
            "How many compositions; each gives four structures. 60-100 cover a "
            "four-element range well; more costs DFT time without new environments"
        )
        self.alloy_surfaces = _ispin(0, 100, 6)
        self.alloy_surfaces.setToolTip(
            "With Surface ticked: each low-index face is also made at this many of the "
            "alloy compositions"
        )
        self.unaries = QCheckBox("Each element alone too")
        self.unaries.setChecked(True)
        self.unaries.setToolTip(
            "Every element of the ranges that the open crystal does not hold, on every "
            "site of the lattice: as made, ±2 and ±4 % volume, two rattles and a vacancy "
            "(8 each). Without them only the open element's pure crystal is in the set"
        )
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
        self.set_actions = (generate, write, collect)  # wait while files are written or read
        form.addRow(self.structure_note)
        form.addRow("Families", self.families)
        form.addRow("Supercell at least", self.min_length)
        form.addRow("Largest structure", self.max_atoms)
        form.addRow("Substitutions", self.substitutions)
        form.addRow("Random alloy", self._pair(self.alloy, self.alloy_cells))
        form.addRow("", self._pair(self._labelled("Alloy surfaces per face", self.alloy_surfaces),
                                   self.unaries))  # fmt: skip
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
                         alloy_surface_cells=int(self.alloy_surfaces.value()),
                         unaries=self.unaries.isChecked(),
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

    def _write_work(self, folder, settings, job, parallel):
        """The writing, as ``work(report)`` for any thread: it reads no widget."""
        from lumacryst.builders import training_set as ts
        from lumacryst.io import potcar as pot

        training, recipe = self.training, self.recipe().to_json()

        def work(report):
            library = pot.configured_library()
            written = ts.write_dft(training, folder, settings=settings, library=library,
                                   job=job, parallel=parallel, report=report)  # fmt: skip
            (Path(folder) / "recipe.json").write_text(recipe + "\n", encoding="utf-8")
            return written, library is not None

        return work

    def _written(self, out, error, folder, settings, job, parallel):
        """The summary of a write: what was written, or how far it got."""
        from lumacryst.builders import training_set as ts
        from lumacryst.core.cancel import Cancelled

        folders = len(self.training.frames)
        if isinstance(error, Cancelled):
            self.set_summary.setPlainText(
                f"Stopped after {min(self._job_done, folders)} of {folders} folders in "
                f"{folder}; structures.extxyz, recipe.json and submit_all.sh were not "
                "written. Write again to finish: folders already there are overwritten."
            )
            return None
        if error is not None:
            self.set_summary.setPlainText(f"Could not write the inputs: {error}")
            return None
        written, have_library = out
        potcars = "with POTCARs from your library"
        if not have_library:
            potcars = "with POTCAR.spec (set your POTCAR folder in Electronic → VASP Inputs)"
        jobs = (" Each has a job.sh; submit_all.sh submits them all." if job is not None
                else "")  # fmt: skip
        shares = ""
        if parallel is not None:
            if job is not None:
                parallel = replace(parallel, nodes=job.nodes, tasks_per_node=job.tasks_per_node)
            spacing = (settings or ts.default_settings()).kspacing
            shares = "\n\nCores:\n" + ts.plan(self.training, parallel, spacing)
        self.set_summary.setPlainText(
            f"Wrote {folders} single-point folders to {folder}, {potcars}, "
            f"structures.extxyz and recipe.json.{jobs} Run them all, then Collect Runs." + shares
        )
        return written

    def write_inputs(self, folder, settings=None, job=None, parallel=None):
        """Write the DFT folders here and now (scripts, tests); the window's Write DFT
        Inputs writes in the background with :meth:`write_in_background`."""
        from lumacryst.io.jobscripts import JobScriptError

        if self.training is None and self.generate() is None:
            return None
        work = self._write_work(folder, settings, job, parallel)
        try:
            out = work(None)
        except (JobScriptError, ValueError, OSError) as error:
            return self._written(None, error, folder, settings, job, parallel)
        return self._written(out, None, folder, settings, job, parallel)

    def write_in_background(self, folder, settings=None, job=None, parallel=None):
        """Write the DFT folders in a worker thread, the progress bar under the pages:
        a network share takes a round trip a file, and the window stays usable."""
        if self.training is None and self.generate() is None:
            return None
        work = self._write_work(folder, settings, job, parallel)
        return self.run_background(
            f"Writing the DFT inputs to {folder}",
            work,
            lambda out, error: self._written(out, error, folder, settings, job, parallel),
        )

    def write_dialog(self):
        """Write DFT Inputs: first the settings and the job script, then the folder."""
        from lumacryst.gui.dialogs import exec_modal

        dialog = TrainingDftDialog(self)
        if not exec_modal(dialog, self):
            return None
        dialog.remember()
        folder = QFileDialog.getExistingDirectory(self, "Folder for the DFT runs")
        if not folder:
            return None
        return self.write_in_background(folder, dialog.vasp_settings(), dialog.job(),
                                        dialog.parallel())  # fmt: skip

    def _collect_work(self, folder):
        """Reading the runs back, as ``work(report)`` for any thread."""
        from ase.io import write

        from lumacryst.builders import training_set as ts

        every, skip = int(self.collect_every.value()), int(self.collect_skip.value())

        def work(report):
            result = ts.collect(folder, every=every, skip=skip, report=report)
            write(Path(folder) / "collected.extxyz", result.frames, format="extxyz",
                  write_results=False)  # fmt: skip
            return result

        return work

    def _collected(self, result, error, folder):
        from lumacryst.core.cancel import Cancelled

        if isinstance(error, Cancelled):
            self.set_summary.setPlainText("Stopped reading the runs; nothing was collected.")
            return None
        if error is not None:
            self.set_summary.setPlainText(str(error))
            return None
        self.collected = result.frames
        path = Path(folder) / "collected.extxyz"
        self.collected_label.setText(f"{len(result.frames)} structures from {path}")
        self.set_summary.setPlainText(result.summary() + f"\nSaved as {path}.")
        return result

    def collect_runs(self, folder):
        """Read the finished runs here and now (scripts, tests); Collect Runs… reads them
        in the background with :meth:`collect_in_background`."""
        from lumacryst.builders import training_set as ts

        try:
            result = self._collect_work(folder)(None)
        except (ts.TrainingSetError, OSError) as error:
            return self._collected(None, error, folder)
        return self._collected(result, None, folder)

    def collect_in_background(self, folder):
        return self.run_background(
            f"Reading the runs in {folder}",
            self._collect_work(folder),
            lambda out, error: self._collected(out, error, folder),
        )

    def collect_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Folder of the finished runs")
        return self.collect_in_background(folder) if folder else None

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
        saved = self._saved_training_job()
        self.scheduler = QComboBox()
        self.scheduler.addItem("No batch script", "")
        self.scheduler.addItem("SLURM", "slurm")
        self.scheduler.addItem("PBS", "pbs")
        self.scheduler.setCurrentIndex(max(0, self.scheduler.findData(saved.get("scheduler", ""))))
        self.partition = QLineEdit(str(saved.get("partition", "")))
        self.partition.setPlaceholderText("partition or queue")
        self.gpus = _ispin(0, 16, int(saved.get("gpus", 1)))
        self.walltime = QLineEdit(str(saved.get("walltime", "24:00:00")))
        self.modules = QLineEdit(str(saved.get("modules", "")))
        self.modules.setPlaceholderText("modules to load, separated by spaces")
        self.setup = QLineEdit(str(saved.get("setup", "")))
        self.setup.setPlaceholderText(
            "lines run after the modules, separated by ';', "
            "e.g. source ~/envs/mace/bin/activate")  # fmt: skip
        self.setup.setToolTip(
            "Run in the batch script after the modules are loaded and before training, "
            "e.g. activating a Python environment with source …/bin/activate. "
            "Separate several lines with ';'")  # fmt: skip
        write = QPushButton("Write Training Files…")
        write.clicked.connect(lambda: self.write_training_dialog())
        self.run_kind = QComboBox()
        self.run_kind.addItem("LAMMPS with MACE", "mace")
        self.run_kind.addItem("LAMMPS with NEP", "nep")
        self.run_kind.addItem("GPUMD with NEP", "gpumd")
        # stage two's model: the one train.sh evaluates and exports (mace_model_file)
        self.model_path = QLineEdit("model_stagetwo.model-lammps.pt")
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
        form.addRow("Set-up line", self.setup)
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

    TRAINING_JOB = "ml_training_job"

    @classmethod
    def _saved_training_job(cls) -> dict:
        from lumacryst.core import settings as stored

        saved = stored.get(cls.TRAINING_JOB, {}) or {}
        return saved if isinstance(saved, dict) else {}

    def remember_training_job(self) -> None:
        """Keep the batch-job fields (scheduler, partition, GPUs, wall time, modules and
        set-up line) for the next session: they are the cluster's, not the model's."""
        from lumacryst.core import settings as stored

        stored.set(self.TRAINING_JOB, {
            "scheduler": self.scheduler.currentData() or "", "partition": self.partition.text(),
            "gpus": int(self.gpus.value()), "walltime": self.walltime.text(),
            "modules": self.modules.text(), "setup": self.setup.text(),
        })  # fmt: skip

    def _job(self):
        from lumacryst.io.jobscripts import JobSpec

        scheduler = self.scheduler.currentData()
        if not scheduler:
            return None
        # ';' separates lines: the field is one line, a script's set-up often two
        setup = _lines(self.setup.text())
        return JobSpec(scheduler=scheduler, name="training", partition=self.partition.text(),
                       gpus_per_node=int(self.gpus.value()), walltime=self.walltime.text(),
                       cpus_per_task=8, modules=self.modules.text().split(),
                       setup=setup)  # fmt: skip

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
        if not folder:
            return None
        self.remember_training_job()
        return self.write_training(folder)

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
        if not folder:
            return None
        self.remember_training_job()
        return self.write_run(folder)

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
        lay.addWidget(PlotToolbar(self.canvas, self))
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
