"""Cleaning up a trajectory before anything is measured from it (M07)."""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QLabel, QSpinBox

from lumacryst.gui.builder_dialogs import _BuilderDialog


class TrajectoryDialog(_BuilderDialog):
    """Unwrap, hold the centre of mass still, smooth, time-average.

    The order the corrections are applied in is fixed and not the order they are
    listed: unwrapping has to come before any averaging, or the boundary jumps are
    averaged in. The dialog says what each one is for, because "unwrap" sounds like
    housekeeping and is the difference between a right and a wrong diffusion
    coefficient.
    """

    def __init__(self, data, parent=None):
        super().__init__("Clean Up a Trajectory", parent)
        self.data = data
        frames = len(data.trajectory) if data.trajectory is not None else 0
        self.unwrap = QCheckBox("Unwrap the periodic jumps")
        self.unwrap.setChecked(True)
        self.centre = QCheckBox("Hold the centre of mass still")
        self.window = QSpinBox()
        self.window.setRange(1, 999)
        self.window.setValue(1)
        self.window.setSpecialValueText("none")
        self.average = QCheckBox("Replace the frame with the time average")
        self.why = QLabel(
            "Unwrapping follows each atom across the cell boundary, so a displacement "
            "is a displacement and not the width of the box — every mean-square "
            "displacement and diffusion coefficient depends on it.\n\n"
            "Holding the centre of mass still removes the drift of an unconstrained "
            "cell, which otherwise adds a spurious linear term to every displacement.\n\n"
            "Smoothing averages each atom over a window of frames: it shows a slow "
            "structural change through the thermal noise, and flattens real fast "
            "motion, so the window is a choice.\n\n"
            "The time average is the mean structure over the run — what a diffraction "
            "experiment sees. For a diffusing atom it is a smear, not a position."
        )
        self.why.setWordWrap(True)
        self.form.addRow("", self.unwrap)
        self.form.addRow("", self.centre)
        self.form.addRow("Smooth over", self.window)
        self.form.addRow("", self.average)
        self.form.addRow("", self.why)
        self.frames = frames
        for box in (self.unwrap, self.centre, self.average):
            box.toggled.connect(self._update)
        self.window.valueChanged.connect(self._update)
        self._update()

    def params(self) -> dict:
        return {
            "unwrap": self.unwrap.isChecked(),
            "centre": self.centre.isChecked(),
            "window": int(self.window.value()),
            "average": self.average.isChecked(),
        }

    def _update(self, *_) -> None:
        from lumacryst.pipeline.steps import ProcessTrajectory

        params = self.params()
        if params["average"] and self.frames > ProcessTrajectory.LIMIT:
            self._show(
                False,
                f"{self.frames} frames is more than the {ProcessTrajectory.LIMIT} this can "
                "average; gather every Nth frame first.",
            )
            return
        if not any((params["unwrap"], params["centre"], params["average"]))\
                and params["window"] <= 1:  # fmt: skip
            self._show(False, "Choose at least one correction.")
            return
        step = ProcessTrajectory(**params)
        reads = (
            self.frames
            if (params["unwrap"] or params["centre"] or params["average"])
            else (params["window"])
        )
        self._show(True, f"{step.describe()} — reads {reads} of {self.frames} frames.")
