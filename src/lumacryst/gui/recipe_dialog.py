"""Figure presets and render recipes (G07, G16)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from lumacryst.gui import theme
from lumacryst.visual import recipe as recipes
from lumacryst.visual.build import RENDER_MODES


class RecipeDialog(QDialog):
    """Pick a look, or save one to a file and use it again for the next figure."""

    FIELDS = ("render_mode", "background", "background_mode", "mode", "color_scheme",
              "show_axes", "show_labels", "bond_radius", "atom_scale", "label_size")  # fmt: skip

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("Figure Presets and Recipes")
        self.resize(560, 480)
        self._style = main.style_
        self._camera = self._camera_state()

        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        for name in recipes.PRESETS:
            item = QListWidgetItem(name)
            item.setToolTip(self._describe(name))
            self.list.addItem(item)
        self.list.currentTextChanged.connect(self.apply_preset)
        self.detail = QLabel()
        self.detail.setWordWrap(True)

        self.with_camera = QCheckBox("Save and restore the camera as well")
        self.with_camera.setChecked(True)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Name for the recipe (optional)")
        save = QPushButton("Save Recipe…")
        load = QPushButton("Load Recipe…")
        save.clicked.connect(self.save_dialog)
        load.clicked.connect(self.load_dialog)
        row = QHBoxLayout()
        row.addWidget(save)
        row.addWidget(load)
        row.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)  # fmt: skip
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Presets</b>"))
        lay.addWidget(self.list, 1)
        lay.addWidget(self.detail)
        lay.addWidget(QLabel("<b>Recipes</b>"))
        lay.addWidget(theme_label())
        lay.addWidget(self.name)
        lay.addWidget(self.with_camera)
        lay.addLayout(row)
        lay.addWidget(buttons)
        current = next((n for n in recipes.PRESETS if recipes.matches(main.style_, n)), None)
        if current:
            self.list.setCurrentRow(list(recipes.PRESETS).index(current))
        else:
            self.detail.setText(theme.span("The current look is not one of the presets."))

    def _camera_state(self):
        try:
            return self.main.camera_state()
        except Exception:  # a camera that cannot be read is simply not saved
            return None

    def _describe(self, name: str) -> str:
        fields = recipes.PRESETS[name]
        bits = []
        if "render_mode" in fields:
            bits.append(RENDER_MODES.get(fields["render_mode"], fields["render_mode"]))
        if fields.get("background_mode"):
            bits.append(f"{fields['background_mode']} canvas")
        if fields.get("mode"):
            bits.append(str(fields["mode"]))
        if fields.get("color_scheme") == "colorblind":
            bits.append("colour-blind-safe element colours")
        return " · ".join(bits)

    # -- actions
    def apply_preset(self, name: str) -> None:
        if not name:
            return
        self.main.style_ = recipes.apply_preset(self.main.style_, name)
        self.main.refresh()
        self.detail.setText(self._describe(name))

    def save_dialog(self) -> str:
        suggested = (self.name.text().strip() or self.list.currentItem().text()
                     if self.list.currentItem() else "figure")  # fmt: skip
        path, _ = QFileDialog.getSaveFileName(self, "Save Recipe",
                                              f"{suggested}{recipes.SUFFIX}",
                                              f"Render recipe (*{recipes.SUFFIX})")  # fmt: skip
        return str(self.save(path)) if path else ""

    def save(self, path) -> Path:
        item = self.list.currentItem()
        recipe = recipes.from_style(
            self.main.style_, self._camera_state() if self.with_camera.isChecked() else None,
            name=self.name.text().strip(), preset=item.text() if item else "",
        )  # fmt: skip
        written = recipes.save(path, recipe)
        self.main.statusBar().showMessage(f"Saved {written.name}", 4000)
        return written

    def load_dialog(self) -> bool:
        filter_ = f"Render recipe (*{recipes.SUFFIX});;All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, "Load Recipe", "", filter_)
        return self.load(path) if path else False

    def load(self, path) -> bool:
        try:
            recipe = recipes.load(path)
        except recipes.RecipeError as e:
            QMessageBox.warning(self, "Load Recipe", str(e))
            return False
        self.main.style_ = recipes.style_from(recipe, self.main.style_)
        if recipe.camera and self.with_camera.isChecked():
            self.main.restore_camera(recipe.camera)
        self.main.refresh()
        if recipe.name:
            self.name.setText(recipe.name)
        where = f" (from the {recipe.preset} preset)" if recipe.preset else ""
        self.detail.setText(f"Loaded <b>{recipe.name or Path(path).stem}</b>{where}")
        return True

    def reject(self) -> None:
        self.main.style_ = self._style
        if self._camera:
            self.main.restore_camera(self._camera)
        self.main.refresh()
        super().reject()


def theme_label() -> QLabel:
    label = QLabel(
        theme.span(
            "A recipe keeps the whole look, and the camera if you want it, "
            "so every figure in a paper can be made the same way."
        )
    )
    label.setWordWrap(True)
    return label
