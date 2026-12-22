"""Learn from Data (R45): a table in, models compared, explained and used.

Four pages: **Data** (the table, the column to predict and how each column is read),
**Models** (cross-validated comparison with a parity plot or confusion matrix),
**Explain** (permutation importance and partial dependence) and **Predict** (new
rows, with uncertainty and a flag for rows unlike the training data). The work is
done in :mod:`lumacryst.analysis.learning`; slow fits run on a thread with Stop.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lumacryst.gui.builder_dialogs import _ispin
from lumacryst.gui.plot_toolbar import PlotToolbar

PAGES = ("data", "models", "explain", "predict")
TABLES = "Tables (*.csv *.tsv *.txt *.dat *.xlsx *.xls *.json);;All (*)"
KIND_NAMES = {"number": "Number", "category": "Category", "composition": "Composition",
              "ignore": "Not used"}  # fmt: skip


def example_table() -> Path | None:
    """The example table shipped with the user guide."""
    from importlib import resources

    try:
        path = resources.files("lumacryst.help") / "data" / "fcc_alloys_emt.csv"
        return Path(str(path)) if path.is_file() else None
    except (ModuleNotFoundError, OSError):
        return None


def _mono() -> QPlainTextEdit:
    box = QPlainTextEdit()
    box.setReadOnly(True)
    box.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
    return box


def _note(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label


def _fill(table: QTableWidget, frame, rows: int = 200) -> None:
    table.clear()
    shown = frame.head(rows)
    table.setColumnCount(len(shown.columns))
    table.setRowCount(len(shown))
    table.setHorizontalHeaderLabels([str(c) for c in shown.columns])
    for i, (_, row) in enumerate(shown.iterrows()):
        for j, value in enumerate(row):
            if isinstance(value, bool | np.bool_):
                text = "yes" if value else "no"
            elif isinstance(value, float | np.floating):
                text = "" if np.isnan(value) else f"{value:.6g}"
            else:
                text = "" if value is None else str(value)
            table.setItem(i, j, QTableWidgetItem(text))
    table.resizeColumnsToContents()


class _Job(QThread):
    """Runs ``work(progress, stop)`` on a thread."""

    progressed = Signal(int, int, str)
    finished_with = Signal(object, str)  # result, error

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self.work = work
        self.halt = threading.Event()

    def run(self):
        try:
            result = self.work(lambda done, total, text: self.progressed.emit(done, total, text),
                               self.halt.is_set)  # fmt: skip
            self.finished_with.emit(result, "")
        except Exception as error:  # shown in the window, not raised into Qt
            self.finished_with.emit(None, str(error) or type(error).__name__)


class LearningWindow(QWidget):
    title = "Learn from Data"

    def __init__(self, main=None):
        super().__init__(main, Qt.WindowType.Window)
        self.main = main
        self.setWindowTitle(self.title)
        self.resize(1120, 720)
        self.frame = None
        self.path = None
        self.comparison = None
        self.explanation = None
        self.model = None
        self.predictions = None
        self.job = None
        self.tabs = QTabWidget()
        self.tabs.addTab(self._data_page(), "Data")
        self.tabs.addTab(self._models_page(), "Models")
        self.tabs.addTab(self._explain_page(), "Explain")
        self.tabs.addTab(self._predict_page(), "Predict")
        lay = QVBoxLayout(self)
        lay.addWidget(self.tabs)

    def show_page(self, page: str) -> None:
        self.tabs.setCurrentIndex(PAGES.index(page))

    # ===================================================================== data
    def _data_page(self) -> QWidget:
        page = QWidget()
        open_button = QPushButton("Open Table…")
        open_button.clicked.connect(lambda: self.open_dialog())
        example = QPushButton("Open the Example")
        example.setToolTip("300 random fcc alloys of Al, Ni, Cu, Pd, Ag, Pt and Au with their "
                           "mixing energy and lattice constant, computed with EMT")  # fmt: skip
        example.clicked.connect(lambda: self.open_example())
        self.source = QLabel("No table yet.")
        top = QHBoxLayout()
        top.addWidget(open_button)
        top.addWidget(example)
        top.addWidget(self.source, 1)
        self.target = QComboBox()
        self.target.currentIndexChanged.connect(lambda _i: self._target_changed())
        self.task = QComboBox()
        self.task.addItem("Regression (a number)", "regression")
        self.task.addItem("Classification (a class)", "classification")
        self.log_target = QCheckBox("Learn the logarithm of the target")
        self.log_target.setToolTip("For targets that span orders of magnitude, such as "
                                   "corrosion rates or diffusion coefficients")  # fmt: skip
        self.groups = QComboBox()
        self.groups.setToolTip("Rows with the same value here (the same alloy measured "
                               "several times) are kept in the same fold, so the scores "
                               "say how the model does on a new alloy")  # fmt: skip
        self.columns = QTableWidget(0, 2)
        self.columns.setHorizontalHeaderLabels(["Column", "Read as"])
        self.columns.horizontalHeader().setStretchLastSection(True)
        self.sets = {}
        sets_row = QHBoxLayout()
        for key, label, on in (("fractions", "Element fractions", True),
                               ("alloy", "Alloy descriptors (ΔS, δ, Δχ, VEC)", True),
                               ("statistics", "Element property statistics", False)):  # fmt: skip
            box = QCheckBox(label)
            box.setChecked(on)
            self.sets[key] = box
            sets_row.addWidget(box)
        sets_row.addStretch(1)
        form = QFormLayout()
        form.addRow("Predict", self.target)
        form.addRow("Task", self.task)
        form.addRow("", self.log_target)
        form.addRow("Keep together", self.groups)
        left = QVBoxLayout()
        left.addLayout(form)
        left.addWidget(QLabel("Columns to learn from"))
        left.addWidget(self.columns, 1)
        left.addWidget(QLabel("A composition column becomes"))
        left.addLayout(sets_row)
        self.preview = QTableWidget()
        self.data_summary = _mono()
        right = QVBoxLayout()
        right.addWidget(self.preview, 2)
        right.addWidget(self.data_summary, 1)
        body = QHBoxLayout()
        body.addLayout(left, 2)
        body.addLayout(right, 3)
        lay = QVBoxLayout(page)
        lay.addWidget(_note(
            "One row per sample, one column per quantity: your measurements or computed "
            "results. Choose the column to predict and how the others are read; a "
            "composition such as Nb0.25Mo0.25Ta0.25W0.25 is turned into numbers."))  # fmt: skip
        lay.addLayout(top)
        lay.addLayout(body, 1)
        return page

    def open_table(self, path) -> bool:
        from lumacryst.analysis import learning as ml

        try:
            frame = ml.read_table(path)
        except ml.LearningError as error:
            self.data_summary.setPlainText(str(error))
            return False
        self.frame, self.path = frame, Path(path)
        self.comparison = self.explanation = self.model = None
        self.source.setText(f"{self.path.name}: {len(frame)} rows, {len(frame.columns)} columns")
        _fill(self.preview, frame)
        kinds = ml.column_kinds(frame)
        numeric = [c for c, k in kinds.items() if k == "number"]
        self.target.blockSignals(True)
        self.target.clear()
        for name in frame.columns:
            self.target.addItem(str(name), name)
        self.target.setCurrentIndex(list(frame.columns).index(numeric[-1]) if numeric
                                    else len(frame.columns) - 1)  # fmt: skip
        self.target.blockSignals(False)
        self.groups.clear()
        self.groups.addItem("Nothing", None)
        for name, kind in kinds.items():
            if kind in ("category", "composition", "ignore"):
                self.groups.addItem(str(name), name)
        self._kinds = kinds
        self._target_changed()
        return True

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Table of data", "", TABLES)
        return self.open_table(path) if path else False

    def open_example(self):
        path = example_table()
        if path is None:
            self.data_summary.setPlainText("The example table is not part of this install.")
            return False
        return self.open_table(path)

    def _target_changed(self):
        from lumacryst.analysis import learning as ml

        if self.frame is None or self.target.currentData() is None:
            return
        target = self.target.currentData()
        task = ml.task_for(self.frame, target)
        self.task.setCurrentIndex(0 if task == ml.REGRESSION else 1)
        self.columns.setRowCount(0)
        for name in self.frame.columns:
            if name == target:
                continue
            row = self.columns.rowCount()
            self.columns.insertRow(row)
            item = QTableWidgetItem(str(name))
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.columns.setItem(row, 0, item)
            combo = QComboBox()
            for kind in ml.KINDS:
                combo.addItem(KIND_NAMES[kind], kind)
            guess = self._kinds.get(name, ml.IGNORE)
            # another number-like column is often a second result, not an input: the
            # user decides, but a column that is a target elsewhere is a common mistake
            combo.setCurrentIndex(ml.KINDS.index(guess))
            self.columns.setCellWidget(row, 1, combo)
        self.columns.resizeColumnToContents(0)
        self._describe()

    def design(self):
        from lumacryst.analysis import learning as ml

        if self.frame is None:
            raise ml.LearningError("Open a table first.")
        kinds = {}
        for row in range(self.columns.rowCount()):
            name = self.columns.item(row, 0).data(Qt.ItemDataRole.UserRole)
            kind = self.columns.cellWidget(row, 1).currentData()
            if kind != ml.IGNORE:
                kinds[name] = kind
        sets = tuple(k for k, box in self.sets.items() if box.isChecked())
        return ml.Design(target=self.target.currentData(), kinds=kinds,
                         task=self.task.currentData(), groups=self.groups.currentData(),
                         composition_sets=sets or ("fractions",),
                         log_target=self.log_target.isChecked()
                         and self.task.currentData() == ml.REGRESSION)  # fmt: skip

    def set_kind(self, column, kind) -> None:
        for row in range(self.columns.rowCount()):
            if self.columns.item(row, 0).data(Qt.ItemDataRole.UserRole) == column:
                combo = self.columns.cellWidget(row, 1)
                combo.setCurrentIndex(combo.findData(kind))

    def _describe(self):
        from lumacryst.analysis import learning as ml

        try:
            design = self.design()
            X, y, _ = design.rows(self.frame)
        except ml.LearningError as error:
            self.data_summary.setPlainText(str(error))
            return
        missing = self.frame[design.target].isna().sum()
        lines = [f"{len(y)} rows with a value of {design.target}"
                 + (f" ({missing} without one are left out)" if missing else "") + "; "
                 f"{X.shape[1]} features from {len(design.kinds)} columns."]  # fmt: skip
        if design.task == ml.REGRESSION:
            lines.append(f"{design.target}: from {y.min():.4g} to {y.max():.4g}, "
                         f"mean {y.mean():.4g}.")  # fmt: skip
        else:
            lines.append("Classes: " + ", ".join(f"{k} ({v})" for k, v in
                                                 y.value_counts().items()))  # fmt: skip
        gaps = X.isna().sum()
        gaps = gaps[gaps > 0]
        if len(gaps):
            lines.append("Missing values (filled with the column's median or commonest "
                         "value, inside each fold): " + ", ".join(
                             f"{c} {n}" for c, n in gaps.items()))  # fmt: skip
        if len(y) < 30:
            lines.append("With fewer than 30 rows, prefer the linear model and the Gaussian "
                         "process, and read the scores with their spread.")  # fmt: skip
        self.data_summary.setPlainText("\n".join(lines))

    # =================================================================== models
    def _models_page(self) -> QWidget:
        from lumacryst.analysis import learning as ml

        page = QWidget()
        self.model_list = QListWidget()
        for kind in ml.MODELS.values():
            item = QListWidgetItem(kind.title)
            item.setData(Qt.ItemDataRole.UserRole, kind.key)
            item.setToolTip(kind.note)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = kind.key in ml.DEFAULT_MODELS
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.model_list.addItem(item)
        self.model_list.setMaximumWidth(240)
        self.folds = _ispin(2, 20, 5)
        self.repeats = _ispin(1, 10, 1)
        self.seed = _ispin(0, 1 << 30, 0)
        self.compare_button = QPushButton("Compare")
        self.compare_button.clicked.connect(lambda: self.compare())
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(lambda: self.stop())
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.shown = QComboBox()
        self.shown.currentIndexChanged.connect(lambda _i: self._plot_comparison())
        form = QFormLayout()
        form.addRow("Folds", self.folds)
        form.addRow("Repeats", self.repeats)
        form.addRow("Seed", self.seed)
        left = QVBoxLayout()
        left.addWidget(QLabel("Models"))
        left.addWidget(self.model_list, 1)
        left.addLayout(form)
        left.addWidget(self.compare_button)
        left.addWidget(self.stop_button)
        left.addWidget(self.progress)
        self.models_figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.models_canvas = FigureCanvasQTAgg(self.models_figure)
        self.models_summary = _mono()
        right = QVBoxLayout()
        row = QHBoxLayout()
        row.addWidget(QLabel("Show"))
        row.addWidget(self.shown, 1)
        right.addLayout(row)
        right.addWidget(PlotToolbar(self.models_canvas, self))
        right.addWidget(self.models_canvas, 3)
        right.addWidget(self.models_summary, 2)
        body = QHBoxLayout()
        body.addLayout(left)
        body.addLayout(right, 1)
        lay = QVBoxLayout(page)
        lay.addWidget(_note(
            "Each model is trained on all folds but one and scored on the one it did not "
            "see, in turn. The plot shows those held-out predictions: a model that looks "
            "good here will look as good on new rows like these."))  # fmt: skip
        lay.addLayout(body, 1)
        return page

    def chosen_models(self) -> list[str]:
        return [self.model_list.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(self.model_list.count())
                if self.model_list.item(i).checkState() == Qt.CheckState.Checked]  # fmt: skip

    def choose_models(self, keys) -> None:
        for i in range(self.model_list.count()):
            item = self.model_list.item(i)
            on = item.data(Qt.ItemDataRole.UserRole) in keys
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def _start(self, work, done, button) -> None:
        self.job = _Job(work, self)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.stop_button.setEnabled(True)
        button.setEnabled(False)

        def progressed(n, total, text):
            self.progress.setMaximum(max(total, 1))
            self.progress.setValue(n)
            self.progress.setFormat(text)

        def finished(result, error):
            self.job = None
            self.progress.setVisible(False)
            self.stop_button.setEnabled(False)
            button.setEnabled(True)
            done(result, error)

        self.job.progressed.connect(progressed)
        self.job.finished_with.connect(finished)
        self.job.start()

    def stop(self) -> None:
        if self.job is not None:
            self.job.halt.set()

    def wait(self, ms: int = 600000) -> None:
        """Wait for the running job and deliver its result (for scripts and tests)."""
        from PySide6.QtWidgets import QApplication

        if self.job is not None:
            self.job.wait(ms)
            QApplication.processEvents()
            QApplication.processEvents()

    def compare(self):
        from lumacryst.analysis import learning as ml

        try:
            design = self.design()
            models = self.chosen_models()
            if not models:
                raise ml.LearningError("Tick at least one model.")
            design.rows(self.frame)
        except ml.LearningError as error:
            self.models_summary.setPlainText(str(error))
            return None
        frame, folds, repeats, seed = self.frame, self.folds.value(), self.repeats.value(), \
            self.seed.value()  # fmt: skip
        self.models_summary.setPlainText("Cross-validating…")

        def work(progress, stop):
            return ml.compare(frame, design, models, folds, repeats, seed, progress, stop)

        self._start(work, self._compared, self.compare_button)
        return self.job

    def _compared(self, comparison, error):
        if error:
            self.models_summary.setPlainText(f"Stopped by an error: {error}")
            return
        self.comparison = comparison
        self.explanation = self.model = None
        self.models_summary.setPlainText(comparison.summary())
        self.typed_rows.clear()
        self._typed_header()
        for combo in (self.shown, self.explain_model, self.predict_model):
            combo.blockSignals(True)
            combo.clear()
            for r in comparison.results:
                if not r.error:
                    combo.addItem(r.title, r.key)
            best = comparison.best()
            if best is not None:
                combo.setCurrentIndex(combo.findData(best.key))
            combo.blockSignals(False)
        self._plot_comparison()

    def _plot_comparison(self):
        from lumacryst.analysis import learning as ml

        c = self.comparison
        self.models_figure.clear()
        if c is None or self.shown.currentData() is None:
            self.models_canvas.draw_idle()
            return
        result = next(r for r in c.results if r.key == self.shown.currentData())
        ax = self.models_figure.add_subplot(111)
        y = c.y.to_numpy()
        label = c.design.target + (" (log10)" if c.design.log_target else "")
        if c.task == ml.REGRESSION:
            ax.plot(y, result.predicted, "o", ms=4, alpha=0.7)
            both = np.concatenate([y, result.predicted])
            lo, hi = float(both.min()), float(both.max())
            ax.plot([lo, hi], [lo, hi], "-", c="0.5", lw=0.8)
            ax.set_xlabel(f"Measured {label}")
            ax.set_ylabel("Predicted, on rows not trained on")
            r2, mae = result.scores["R²"][0], result.scores["MAE"][0]
            ax.set_title(f"{result.title}: R² {r2:.3f}, MAE {mae:.3g}", fontsize=10)
        else:
            classes = sorted(set(y))
            index = {k: i for i, k in enumerate(classes)}
            matrix = np.zeros((len(classes), len(classes)), int)
            for t, p in zip(y, result.predicted, strict=True):
                matrix[index[t], index[p]] += 1
            ax.imshow(matrix, cmap="Blues")
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=9)
            ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
            ax.set_yticks(range(len(classes)), classes)
            ax.set_xlabel("Predicted, on rows not trained on")
            ax.set_ylabel(f"Measured {label}")
            ax.set_title(f"{result.title}: balanced accuracy "
                         f"{result.scores['balanced accuracy'][0]:.3f}", fontsize=10)  # fmt: skip
        self.models_canvas.draw_idle()

    # ================================================================== explain
    def _explain_page(self) -> QWidget:
        page = QWidget()
        self.explain_model = QComboBox()
        self.explain_button = QPushButton("Explain")
        self.explain_button.clicked.connect(lambda: self.explain())
        self.dependence_feature = QComboBox()
        dependence = QPushButton("Partial Dependence")
        dependence.setToolTip("How the prediction changes with one feature, the others "
                              "kept as they are in the data")  # fmt: skip
        dependence.clicked.connect(lambda: self.partial_dependence())
        row = QHBoxLayout()
        row.addWidget(QLabel("Model"))
        row.addWidget(self.explain_model, 1)
        row.addWidget(self.explain_button)
        row.addSpacing(20)
        row.addWidget(QLabel("Feature"))
        row.addWidget(self.dependence_feature, 1)
        row.addWidget(dependence)
        self.explain_figure = Figure(figsize=(7, 4), dpi=100, layout="constrained")
        self.explain_canvas = FigureCanvasQTAgg(self.explain_figure)
        self.explain_summary = _mono()
        lay = QVBoxLayout(page)
        lay.addWidget(_note(
            "Which features the model relies on: each is shuffled in turn on rows the "
            "model did not see, and the fall in its score is the feature's importance. "
            "Features that move together share their importance, and the list says "
            "which they are. Importance is about the model, not proof of a cause."))  # fmt: skip
        lay.addLayout(row)
        lay.addWidget(PlotToolbar(self.explain_canvas, self))
        lay.addWidget(self.explain_canvas, 3)
        lay.addWidget(self.explain_summary, 2)
        return page

    def explain(self):
        from lumacryst.analysis import learning as ml

        if self.comparison is None or self.explain_model.currentData() is None:
            self.explain_summary.setPlainText("Compare models first (Models page).")
            return None
        comparison, key = self.comparison, self.explain_model.currentData()
        self.explain_summary.setPlainText("Shuffling each feature on the held-out folds…")

        def work(progress, stop):
            return ml.explain(comparison, key, shuffles=5, progress=progress)

        self._start(work, self._explained, self.explain_button)
        return self.job

    def _explained(self, explanation, error):
        if error:
            self.explain_summary.setPlainText(f"Stopped by an error: {error}")
            return
        self.explanation = explanation
        self.explain_summary.setPlainText(explanation.summary())
        ranked = explanation.ranked(15)
        self.dependence_feature.clear()
        numeric = set(self.comparison.X.select_dtypes("number").columns)
        for name, _, _ in explanation.ranked():
            if name in numeric:
                self.dependence_feature.addItem(name, name)
        self.explain_figure.clear()
        ax = self.explain_figure.add_subplot(111)
        names = [n for n, _, _ in ranked][::-1]
        values = [v for _, v, _ in ranked][::-1]
        spreads = [s for _, _, s in ranked][::-1]
        ax.barh(names, values, xerr=spreads, color="#4C78A8", ecolor="0.4")
        ax.axvline(0, c="0.5", lw=0.8)
        ax.set_xlabel(f"Fall in {explanation.score_name} when shuffled")
        ax.set_title(f"What {ml_title(explanation.model)} relies on", fontsize=10)
        self.explain_canvas.draw_idle()

    def _fitted_model(self, key):
        from lumacryst.analysis import learning as ml

        if self.model is None or self.model.key != key:
            self.model = ml.fit(self.frame, self.comparison.design, key, self.seed.value())
        return self.model

    def partial_dependence(self):
        from lumacryst.analysis import learning as ml

        feature = self.dependence_feature.currentData()
        key = self.explain_model.currentData()
        if self.comparison is None or feature is None or key is None:
            self.explain_summary.setPlainText("Explain a model first.")
            return None
        try:
            model = self._fitted_model(key)
            grid, values = model.partial_dependence(feature)
        except ml.LearningError as error:
            self.explain_summary.setPlainText(str(error))
            return None
        self.explain_figure.clear()
        ax = self.explain_figure.add_subplot(111)
        x = model.training[feature].to_numpy(float)
        if model.design.task == ml.REGRESSION:
            ax.plot(grid, values, "-", lw=2)
            ax.set_ylabel(f"Mean predicted {model.design.target}")
            lo = ax.get_ylim()[0]
            ax.plot(x, np.full(len(x), lo), "|", c="0.4", ms=10, alpha=0.5)
        else:
            for k, name in enumerate(model.classes):
                ax.plot(grid, values[:, k], "-", lw=2, label=name)
            ax.set_ylabel("Mean probability")
            ax.legend(frameon=False, fontsize=8)
        ax.set_xlabel(feature)
        ax.set_title(f"Partial dependence on {feature} ({model.title})", fontsize=10)
        self.explain_canvas.draw_idle()
        self.explain_summary.setPlainText(
            f"The prediction averaged over all {model.trained_on} training rows with "
            f"{feature} set to each value; ticks at the bottom are the values in the data. "
            "Composition features do not change together here, so a curve can pass "
            "through compositions that do not exist: read it as a trend inside the "
            "range of the data.")  # fmt: skip
        return grid, values

    # ================================================================== predict
    def _predict_page(self) -> QWidget:
        page = QWidget()
        self.predict_model = QComboBox()
        open_rows = QPushButton("Rows from a Table…")
        open_rows.clicked.connect(lambda: self.predict_file_dialog())
        typed = QPushButton("Predict the Typed Rows")
        typed.clicked.connect(lambda: self.predict_typed())
        save = QPushButton("Save Predictions…")
        save.clicked.connect(lambda: self.save_predictions_dialog())
        save_model = QPushButton("Save Model…")
        save_model.clicked.connect(lambda: self.save_model_dialog())
        open_model = QPushButton("Open Model…")
        open_model.setToolTip("A model saved from this window. Open only models you made "
                              "or trust: a saved model can carry code")  # fmt: skip
        open_model.clicked.connect(lambda: self.open_model_dialog())
        row = QHBoxLayout()
        row.addWidget(QLabel("Model"))
        row.addWidget(self.predict_model, 1)
        for b in (open_rows, typed, save, save_model, open_model):
            row.addWidget(b)
        self.typed_rows = QPlainTextEdit()
        self.typed_rows.setMaximumHeight(110)
        self.typed_rows.setPlaceholderText("alloy\nNb0.3Mo0.2Ta0.2W0.3\nNbMoTaWTi")
        self.results = QTableWidget()
        self.predict_summary = _mono()
        self.predict_summary.setMaximumHeight(110)
        lay = QVBoxLayout(page)
        lay.addWidget(_note(
            "New rows need the columns the model learnt from. Type them below (first line: "
            "the column names, separated by commas) or read a table. Each prediction comes "
            "with its uncertainty where the model has one, and a flag where the row is "
            "unlike every row the model was trained on."))  # fmt: skip
        lay.addLayout(row)
        lay.addWidget(self.typed_rows)
        lay.addWidget(self.results, 1)
        lay.addWidget(self.predict_summary)
        return page

    def _model_for_prediction(self):
        from lumacryst.analysis import learning as ml

        key = self.predict_model.currentData()
        if key == "loaded" and self.model is not None:
            return self.model
        if self.comparison is None or key is None:
            raise ml.LearningError("Compare models first, or open a saved model.")
        return self._fitted_model(key)

    def _typed_header(self):
        if self.comparison is None:
            return
        cols = [c for c in self.comparison.design.kinds]
        if not self.typed_rows.toPlainText().strip():
            self.typed_rows.setPlainText(", ".join(cols) + "\n")

    def predict(self, frame):
        from lumacryst.analysis import learning as ml

        try:
            model = self._model_for_prediction()
            out = model.predict(frame)
        except (ml.LearningError, KeyError, ValueError) as error:
            self.predict_summary.setPlainText(f"Could not predict: {error}")
            return None
        shown = frame[[c for c in model.design.kinds if c in frame.columns]].join(out)
        self.predictions = shown
        _fill(self.results, shown, rows=5000)
        far = int(out["far from the training data"].sum())
        sure = "±" in out.columns or "± (log10)" in out.columns
        self.predict_summary.setPlainText(
            f"{len(out)} rows predicted with {model.title} (trained on {model.trained_on} "
            "rows). 'distance' is to the nearest training row, in units of the typical "
            "distance between training rows: above 3 the row is unlike the training data "
            "and the prediction is a guess"
            + (f"; {far} {'row is' if far == 1 else 'rows are'}." if far else ".") +
            (" '±' is one standard deviation of the model's own uncertainty, not of the "
             "measurement." if sure else ""))  # fmt: skip
        return shown

    def predict_typed(self):
        import io

        import pandas as pd

        text = self.typed_rows.toPlainText().strip()
        if not text:
            self._typed_header()
            self.predict_summary.setPlainText("Type the rows to predict under the header.")
            return None
        try:
            frame = pd.read_csv(io.StringIO(text), skipinitialspace=True)
        except ValueError as error:
            self.predict_summary.setPlainText(f"Could not read the rows: {error}")
            return None
        frame.columns = [c.strip() for c in frame.columns]
        if frame.empty:
            self.predict_summary.setPlainText("Type the rows to predict under the header.")
            return None
        return self.predict(frame)

    def predict_file(self, path):
        from lumacryst.analysis import learning as ml

        try:
            return self.predict(ml.read_table(path))
        except ml.LearningError as error:
            self.predict_summary.setPlainText(str(error))
            return None

    def predict_file_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Rows to predict", "", TABLES)
        return self.predict_file(path) if path else None

    def save_predictions(self, path):
        if self.predictions is None:
            return None
        self.predictions.to_csv(path, index=False)
        return Path(path)

    def save_predictions_dialog(self):
        if self.predictions is None:
            self.predict_summary.setPlainText("Predict some rows first.")
            return None
        path, _ = QFileDialog.getSaveFileName(self, "Save predictions", "predictions.csv",
                                              "CSV (*.csv)")  # fmt: skip
        return self.save_predictions(path) if path else None

    def save_model(self, path):
        from lumacryst.analysis import learning as ml

        try:
            return self._model_for_prediction().save(path)
        except ml.LearningError as error:
            self.predict_summary.setPlainText(str(error))
            return None

    def save_model_dialog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save model", "model.lcmodel",
                                              "LumaCryst model (*.lcmodel)")  # fmt: skip
        return self.save_model(path) if path else None

    def open_model(self, path):
        from lumacryst.analysis import learning as ml

        try:
            self.model = ml.load(path)
        except (ml.LearningError, OSError, EOFError, AttributeError, ImportError) as error:
            self.predict_summary.setPlainText(f"Could not open the model: {error}")
            return None
        self.predict_model.addItem(f"{self.model.title} from {Path(path).name}", "loaded")
        self.predict_model.setCurrentIndex(self.predict_model.count() - 1)
        self.typed_rows.setPlainText(", ".join(self.model.design.kinds) + "\n")
        self.predict_summary.setPlainText(
            f"{self.model.title} predicting {self.model.design.target}, trained on "
            f"{self.model.trained_on} rows; it reads: {', '.join(self.model.design.kinds)}."
        )
        return self.model

    def open_model_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Saved model", "",
                                              "LumaCryst model (*.lcmodel);;All (*)")  # fmt: skip
        return self.open_model(path) if path else None


def ml_title(key: str) -> str:
    from lumacryst.analysis import learning as ml

    return ml.MODELS[key].title
