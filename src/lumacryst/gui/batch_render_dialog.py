"""Batch Render (G19): many structure files, one style."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.io.readers import file_filter

SIZES = {"800 × 600": (800, 600), "1200 × 900": (1200, 900), "1600 × 1200": (1600, 1200),
         "2400 × 1800": (2400, 1800), "3200 × 2400": (3200, 2400)}  # fmt: skip


class BatchRenderDialog(QDialog):
    """Render a list of files the way the current tab looks (G19)."""

    def __init__(self, main=None):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Batch Render")
        self.resize(600, 500)
        self.results: list[tuple[Path, Path | None, str]] = []

        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        add = QPushButton("Add Files…")
        remove = QPushButton("Remove")
        add.clicked.connect(self.add_dialog)
        remove.clicked.connect(self.remove_selected)
        top = QHBoxLayout()
        top.addWidget(add)
        top.addWidget(remove)
        top.addStretch(1)

        self.directory = QLineEdit()
        self.directory.setPlaceholderText("Next to each input file")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse_directory)
        where = QHBoxLayout()
        where.addWidget(self.directory, 1)
        where.addWidget(browse)
        self.suffix = QLineEdit()
        self.suffix.setPlaceholderText("Added to each name, e.g. _render")
        self.size = QComboBox()
        for name, value in SIZES.items():
            self.size.addItem(name, value)
        self.size.setCurrentIndex(1)
        self.same_camera = QCheckBox("Use this tab's camera for every structure")
        self.transparent = QCheckBox("Transparent background")
        self.repeat = QSpinBox()
        self.repeat.setRange(1, 10)
        self.repeat.setPrefix("Repeat cells ")
        self.repeat.setValue(1)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.status = QLabel()
        self.status.setWordWrap(True)

        self.run = QPushButton("Render")
        self.run.clicked.connect(self.render)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.addButton(self.run, QDialogButtonBox.ButtonRole.ActionRole)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Files</b>"))
        lay.addLayout(top)
        lay.addWidget(self.files, 1)
        lay.addWidget(QLabel("Where to put the images"))
        lay.addLayout(where)
        lay.addWidget(QLabel("Name suffix"))
        lay.addWidget(self.suffix)
        lay.addWidget(self.size)
        lay.addWidget(self.repeat)
        lay.addWidget(self.same_camera)
        lay.addWidget(self.transparent)
        lay.addWidget(QLabel(theme.span(
            "Every file is drawn with the style of the current tab, so a set of figures "
            "matches. Save a recipe first if you want that style back later.")))  # fmt: skip
        lay.addWidget(self.progress)
        lay.addWidget(self.status)
        lay.addWidget(buttons)
        self._update()

    # -- files
    def add(self, paths) -> None:
        current = set(self.paths())
        for path in paths:
            if Path(path) not in current:
                current.add(Path(path))
                self.files.addItem(str(path))
        self._update()

    def add_dialog(self) -> list[str]:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Files", "", file_filter())
        self.add(paths)
        return list(paths)

    def remove_selected(self) -> None:
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))
        self._update()

    def paths(self) -> list[Path]:
        return [Path(self.files.item(i).text()) for i in range(self.files.count())]

    def browse_directory(self) -> str:
        folder = QFileDialog.getExistingDirectory(self, "Where to put the images")
        if folder:
            self.directory.setText(folder)
        return folder

    def _update(self) -> None:
        n = self.files.count()
        self.run.setEnabled(n > 0)
        self.status.setText(theme.span(f"{n} file{'' if n == 1 else 's'} to render"
                                       if n else "Add the files you want to render."))  # fmt: skip

    # -- the work
    def render(self) -> list:
        from dataclasses import replace

        from PIL import Image
        from PySide6.QtWidgets import QApplication

        from lumacryst.io.readers import ReadError, read_structure
        from lumacryst.render.realtime.view import render_image
        from lumacryst.visual.build import build_scene

        paths = self.paths()
        if not paths:
            return []
        style = replace(self.main.style_, repeat=(self.repeat.value(),) * 3)
        camera = self.main.camera_state() if self.same_camera.isChecked() else None
        size = self.size.currentData()
        folder = Path(self.directory.text().strip()) if self.directory.text().strip() else None
        if folder:
            folder.mkdir(parents=True, exist_ok=True)
        self.progress.setVisible(True)
        self.progress.setRange(0, len(paths))
        self.run.setEnabled(False)
        self.results = []
        for k, source in enumerate(paths):
            self.progress.setValue(k)
            self.progress.setFormat(f"{source.name} ({k + 1}/{len(paths)})")
            QApplication.processEvents()
            target = (folder or source.parent) / f"{source.stem}{self.suffix.text().strip()}.png"
            try:
                data = read_structure(source)
                img = render_image(build_scene(data, style), size=size, camera_state=camera,
                                   transparent=self.transparent.isChecked(),
                                   style=style)  # fmt: skip
                Image.fromarray(img).save(target)
            except (ReadError, OSError, ValueError) as e:
                self.results.append((source, None, str(e)))
                continue
            self.results.append((source, target, ""))
        self.progress.setValue(len(paths))
        self.progress.setVisible(False)
        self.run.setEnabled(True)
        failed = [r for r in self.results if r[1] is None]
        text = f"Rendered {len(self.results) - len(failed)} of {len(self.results)} files"
        if failed:
            lines = "<br>".join(f"{p.name}: {e}" for p, _t, e in failed[:6])
            self.status.setText(f"{text}; {len(failed)} failed.<br>{theme.span(lines, 'error')}")
        else:
            self.status.setText(text + ".")
        if self.main is not None:
            self.main.statusBar().showMessage(text, 6000)
        return self.results
