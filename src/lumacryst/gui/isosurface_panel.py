"""Isosurfaces panel (F01, F04, F09): channel, level, ± lobes, opacity and colours for
volumetric data, and the same field drawn as a cloud (F07). Emits new
:class:`IsoSettings` and cloud settings; the main window redraws."""

from __future__ import annotations

import math
from dataclasses import replace

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from lumacryst.core.data import VolumetricGrid
from lumacryst.visual.isosurface import IsoSettings, is_signed, level_range, resolve

SLIDER_STEPS = 1000
DEBOUNCE_MS = 120


def _swatch(rgb) -> QIcon:
    pm = QPixmap(16, 16)
    pm.fill(QColor.fromRgbF(*rgb))
    return QIcon(pm)


class IsosurfacePanel(QDockWidget):
    changed = Signal()  # settings() or shown() changed

    def __init__(self, parent=None):
        super().__init__("Isosurfaces", parent)
        self.setObjectName("IsosurfacePanel")
        self.grid: VolumetricGrid | None = None
        self._settings = IsoSettings()
        self._lo, self._hi, self._log = 0.0, 1.0, False
        self._syncing = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self.changed.emit)

        self.show_box = QCheckBox("Show isosurfaces")
        self.show_box.setChecked(True)
        self.channel = QComboBox()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        self.value = QDoubleSpinBox()
        self.value.setDecimals(6)
        self.value.setKeyboardTracking(False)
        self.signed = QCheckBox("Also draw the −level surface")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(5, 100)
        self.pos_button = QPushButton("Positive")
        self.neg_button = QPushButton("Negative")
        #: F06: paint the surface with a second field of the same grid.
        self.paint_with = QComboBox()
        self.paint_map = QComboBox()
        for name in ("viridis", "plasma", "coolwarm", "RdBu_r", "magma", "cividis"):
            self.paint_map.addItem(name, name)
        #: F07: the same field as a cloud (direct volume rendering).
        self.cloud_box = QCheckBox("Show as a cloud")
        self.cloud_box.setToolTip(
            "Direct volume rendering: the whole field at once, denser where it is larger"
        )
        self.cloud_map = QComboBox()
        self.cloud_density = QSlider(Qt.Orientation.Horizontal)
        self.cloud_density.setRange(2, 200)  # tenths: optical depth 0.2 … 20
        self.cloud_density.setValue(40)
        self.cloud_density.setToolTip("How opaque the cloud is")
        self.cloud_gamma = QSlider(Qt.Orientation.Horizontal)
        self.cloud_gamma.setRange(5, 40)  # tenths: 0.5 … 4
        self.cloud_gamma.setValue(15)
        self.cloud_gamma.setToolTip("Higher hides the faint parts and leaves the dense ones")
        self.cloud_info = QLabel("")
        self.cloud_info.setWordWrap(True)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        colours = QHBoxLayout()
        colours.addWidget(self.pos_button)
        colours.addWidget(self.neg_button)
        level_row = QVBoxLayout()
        level_row.addWidget(self.slider)
        level_row.addWidget(self.value)
        form = QFormLayout()
        form.addRow(self.show_box)
        form.addRow("Data", self.channel)
        form.addRow("Level", level_row)
        form.addRow("", self.signed)
        form.addRow("Opacity", self.opacity)
        form.addRow("Colours", colours)
        form.addRow("Paint with", self.paint_with)
        form.addRow("Colour map", self.paint_map)
        form.addRow(self.cloud_box)
        form.addRow("Cloud colours", self.cloud_map)
        form.addRow("Cloud density", self.cloud_density)
        form.addRow("Contrast", self.cloud_gamma)
        body = QWidget()
        col = QVBoxLayout(body)
        col.addLayout(form)
        col.addWidget(self.cloud_info)
        col.addWidget(self.info)
        col.addStretch(1)
        self.setWidget(body)

        self.show_box.toggled.connect(lambda _on: self.changed.emit())
        self.channel.currentIndexChanged.connect(self._on_channel)
        self.slider.valueChanged.connect(self._on_slider)
        self.value.valueChanged.connect(self._on_value)
        self.signed.toggled.connect(self._on_signed)
        self.opacity.valueChanged.connect(self._on_opacity)
        self.paint_with.currentIndexChanged.connect(self._on_paint)
        self.paint_map.currentIndexChanged.connect(self._on_paint)
        self.cloud_box.toggled.connect(self._on_cloud)
        self.cloud_map.currentIndexChanged.connect(self._on_cloud)
        self.cloud_density.valueChanged.connect(self._on_cloud)
        self.cloud_gamma.valueChanged.connect(self._on_cloud)
        self.pos_button.clicked.connect(lambda: self._pick_colour("positive_color"))
        self.neg_button.clicked.connect(lambda: self._pick_colour("negative_color"))
        self.setEnabled(False)

    # ------------------------------------------------------------------ state
    def settings(self) -> IsoSettings:
        return self._settings

    def shown(self) -> bool:
        return self.show_box.isChecked()

    def cloud(self) -> dict:
        """The cloud settings as the style's fields (F07)."""
        return {
            "show_cloud": self.cloud_box.isChecked(),
            "cloud_channel": self._settings.channel,
            "cloud_map": self.cloud_map.currentData() or "",
            "cloud_density": self.cloud_density.value() / 10,
            "cloud_gamma": self.cloud_gamma.value() / 10,
        }

    def set_cloud(self, shown: bool, colormap: str = "", density: float = 4.0,
                  gamma: float = 1.5) -> None:  # fmt: skip
        """Set the cloud controls without announcing a change."""
        self._syncing = True
        try:
            self.cloud_box.setChecked(bool(shown))
            self.cloud_density.setValue(round(density * 10))
            self.cloud_gamma.setValue(round(gamma * 10))
            self._fill_cloud_maps(colormap)
        finally:
            self._syncing = False
        self._update_cloud_info()

    def _fill_cloud_maps(self, wanted: str = "") -> None:
        from lumacryst.visual.volume_cloud import MAPS, SIGNED_MAPS

        signed = self.grid is not None and self._settings.channel in self.grid.names and (
            is_signed(self.grid[self._settings.channel]))  # fmt: skip
        self.cloud_map.blockSignals(True)
        self.cloud_map.clear()
        for name in SIGNED_MAPS if signed else MAPS:
            self.cloud_map.addItem(name, name)
        self.cloud_map.setCurrentIndex(max(0, self.cloud_map.findData(wanted)))
        self.cloud_map.blockSignals(False)

    def _update_cloud_info(self) -> None:
        if self.grid is None or not self.cloud_box.isChecked():
            self.cloud_info.setText("")
            return
        from lumacryst.visual import volume_cloud

        c = self.cloud()
        try:
            self.cloud_info.setText(volume_cloud.describe(self.grid, volume_cloud.CloudSettings(
                channel=c["cloud_channel"], colormap=c["cloud_map"],
                density=c["cloud_density"], gamma=c["cloud_gamma"])))  # fmt: skip
        except volume_cloud.CloudError as e:
            self.cloud_info.setText(str(e))

    def _on_cloud(self, *_args) -> None:
        if self._syncing:
            return
        self._update_cloud_info()
        self._timer.start()

    def set_grid(self, grid: VolumetricGrid | None) -> None:
        """New data: reset to the defaults for its first channel."""
        if grid is self.grid:
            return
        self.grid = grid
        self.setEnabled(grid is not None)
        self._syncing = True
        try:
            self.channel.clear()
            if grid is None:
                self.info.setText("Open a CHGCAR, LOCPOT, ELFCAR, PARCHG or cube file.")
                return
            for name in grid.names:
                unit = grid.units.get(name, "")
                self.channel.addItem(f"{name} ({unit})" if unit else name, name)
        finally:
            self._syncing = False
        self._settings = replace(IsoSettings(), max_points=self._settings.max_points)
        self._load_channel(grid.names[0])

    def _load_channel(self, name: str) -> None:
        grid = self.grid
        channel, level, signed = resolve(grid, replace(self._settings, channel=name,
                                                        level=None, signed=None))  # fmt: skip
        self._settings = replace(self._settings, channel=channel, level=level, signed=signed)
        if grid is not None:
            self._fill_paint_choices(grid)
            self._fill_cloud_maps(self.cloud_map.currentData() or "")
            self._update_cloud_info()
        self._sync_widgets()

    def restore(self, grid: VolumetricGrid | None, settings: IsoSettings, shown: bool) -> None:
        """Show ``grid`` with earlier settings (a document tab coming back) instead of
        the defaults; settings that do not fit the grid fall back to the defaults."""
        if grid is not self.grid:
            self.set_grid(grid)
        if grid is not None and settings.channel in grid.names and settings.level is not None:
            self._settings = settings
            self._sync_widgets()
        self.show_box.blockSignals(True)
        self.show_box.setChecked(shown)
        self.show_box.blockSignals(False)

    def _sync_widgets(self) -> None:
        grid, s = self.grid, self._settings
        channel, level, signed = s.channel, s.level, s.signed
        self._lo, self._hi = level_range(grid, channel)
        self._log = self._lo > 0 and self._hi / self._lo > 50
        self._syncing = True
        try:
            self.channel.setCurrentIndex(max(0, self.channel.findData(channel)))
            span = max(abs(self._hi), abs(self._lo), 1e-12)
            self.value.setRange(-span * 10, span * 10)
            self.value.setSingleStep(span / 200)
            self.value.setValue(level)
            self.slider.setValue(self._to_slider(level))
            self.signed.setChecked(bool(signed))
            self.signed.setEnabled(is_signed(grid[channel]))
            self.opacity.setValue(round(s.opacity * 100))
            self._paint_buttons()
        finally:
            self._syncing = False
        self._update_info()

    def _update_info(self) -> None:
        grid, s = self.grid, self._settings
        values = grid[s.channel]
        unit = grid.units.get(s.channel, "")
        lines = [
            f"Grid {' × '.join(map(str, grid.shape))}, range {values.min():.4g} … "
            f"{values.max():.4g} {unit}".rstrip()
        ]
        if grid.periodic and grid.kind == "charge":
            total = grid.integrate(s.channel)
            what = "Total moment" if s.channel.startswith("magnetization") else "Electrons"
            lines.append(f"{what}: {total:.4f}{' μB' if what == 'Total moment' else ''}")
        self.info.setText("\n".join(lines))

    # ------------------------------------------------------------------ slider mapping
    def _to_slider(self, level: float) -> int:
        lo, hi = self._lo, self._hi
        if hi <= lo:
            return 0
        if self._log:
            t = (math.log(max(level, lo)) - math.log(lo)) / (math.log(hi) - math.log(lo))
        else:
            t = (abs(level) if is_signed(self.grid[self._settings.channel]) else level) - lo
            t /= hi - lo
        return round(min(max(t, 0.0), 1.0) * SLIDER_STEPS)

    def _from_slider(self, pos: int) -> float:
        t = pos / SLIDER_STEPS
        lo, hi = self._lo, self._hi
        if self._log:
            return math.exp(math.log(lo) + t * (math.log(hi) - math.log(lo)))
        return lo + t * (hi - lo)

    # ------------------------------------------------------------------ handlers
    def _set(self, **changes) -> None:
        self._settings = replace(self._settings, **changes)
        self._timer.start()

    def _on_paint(self) -> None:
        """Paint the surface with another field, or go back to the flat colour (F06).

        A surface of one field coloured by another is the usual way to show where a
        potential is high on a density surface; the colours and the level are
        separate choices, so changing one does not reset the other.
        """
        if self._syncing:
            return
        self._set(
            color_by=self.paint_with.currentData() or None,
            color_map=self.paint_map.currentData() or "viridis",
        )
        self.paint_map.setEnabled(bool(self._settings.color_by))

    def _fill_paint_choices(self, grid) -> None:
        """The other channels of this grid, which are what can be painted on."""
        self.paint_with.blockSignals(True)
        self.paint_with.clear()
        self.paint_with.addItem("Nothing — the flat colour", "")
        drawn = self.channel.currentData()
        for name in grid.names:
            if name != drawn:
                self.paint_with.addItem(name, name)
        self.paint_with.setEnabled(self.paint_with.count() > 1)
        current = self.paint_with.findData(self._settings.color_by or "")
        self.paint_with.setCurrentIndex(max(0, current))
        self.paint_with.blockSignals(False)
        self.paint_map.setEnabled(bool(self._settings.color_by))

    def _on_channel(self, _index: int) -> None:
        if self._syncing or self.grid is None:
            return
        self._load_channel(self.channel.currentData())
        self._timer.start()

    def _on_slider(self, pos: int) -> None:
        if self._syncing:
            return
        level = self._from_slider(pos)
        self._syncing = True
        self.value.setValue(level)
        self._syncing = False
        self._set(level=level)

    def _on_value(self, level: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        self.slider.setValue(self._to_slider(level))
        self._syncing = False
        self._set(level=float(level))

    def _on_signed(self, on: bool) -> None:
        if not self._syncing:
            self._set(signed=on)

    def _on_opacity(self, pct: int) -> None:
        if not self._syncing:
            self._set(opacity=pct / 100)

    def _pick_colour(self, field: str) -> None:
        current = QColor.fromRgbF(*getattr(self._settings, field))
        colour = QColorDialog.getColor(current, self, "Isosurface colour")
        if colour.isValid():
            self.set_colour(field, (colour.redF(), colour.greenF(), colour.blueF()))

    def set_colour(self, field: str, rgb) -> None:
        self._settings = replace(self._settings, **{field: tuple(float(x) for x in rgb)})
        self._paint_buttons()
        self.changed.emit()

    def _paint_buttons(self) -> None:
        self.pos_button.setIcon(_swatch(self._settings.positive_color))
        self.neg_button.setIcon(_swatch(self._settings.negative_color))

    def flush(self) -> None:
        """Apply a pending (debounced) change now."""
        if self._timer.isActive():
            self._timer.stop()
            self.changed.emit()
