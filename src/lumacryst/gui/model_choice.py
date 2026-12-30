"""Your own MACE and DeePMD models, and EAM files, in every calculator list (R03, R58, I08).

A model trained with Dynamics → ML Potentials can relax, vibrate, run MD and the
rest like the built-in potentials. Each calculator list gets the model files used
lately and an entry that asks for another; choosing a file remembers it.
"""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QFileDialog, QMessageBox

from lumacryst.analysis import calculators

CHOOSE = "__choose_model__"
KINDS = "Models (*.model *.pt *.pth *.pb *.eam *.alloy *.fs);;All files (*)"


def offer_models(box: QComboBox) -> QComboBox:
    """Add the remembered model files and "A model file…" to ``box``."""
    for key in calculators.recent_models():
        _add(box, key)
    box.addItem("A model file (MACE, DeePMD, EAM)…", CHOOSE)
    item = box.model().item(box.count() - 1)
    item.setToolTip("A model you trained (Dynamics → ML Potentials): MACE's .model file, or "
                    "DeePMD-kit's frozen .pth or .pb; or an EAM potential as LAMMPS "
                    "reads it (.eam.alloy, .eam.fs, .eam)")  # fmt: skip
    box._model_previous = max(0, box.currentIndex())  # type: ignore[attr-defined]
    box.activated.connect(lambda index: _chosen(box, index))
    return box


def ready(window, path) -> bool:
    """Whether the model file at ``path`` can be used, asking for what is missing: the
    Python of the environment that has DeePMD-kit. Says why not."""
    from lumacryst.analysis import deepmd_calculator as dp
    from lumacryst.analysis.eam_calculator import is_eam

    if is_eam(path):
        try:
            calculators.make(calculators.model_key(path))
        except calculators.CalculatorError as error:
            QMessageBox.warning(window, "EAM Potential", str(error))
            return False
        return True
    if not dp.is_deepmd(path):
        if calculators.installed(calculators.model_key(path)):
            return True
        QMessageBox.information(window, "MACE is needed", calculators.hint("mace"))
        return False
    if dp.python():
        return True
    QMessageBox.information(
        window, "DeePMD-kit's Python",
        "This is a DeePMD model. DeePMD-kit stays in an environment of its own (its PyTorch "
        "differs from the one MACE uses). In the next window choose the Python of that "
        "environment: bin/python, or python.exe on Windows.")  # fmt: skip
    chosen, _ = QFileDialog.getOpenFileName(window, "The Python that has DeePMD-kit")
    if not chosen:
        return False
    try:
        dp.set_python(chosen)
    except calculators.CalculatorError as error:
        QMessageBox.warning(window, "DeePMD-kit's Python", str(error))
        return False
    return True


def _add(box: QComboBox, key: str) -> int:
    for k in range(box.count()):
        if box.itemData(k) == key:
            return k
    at = box.findData(CHOOSE)
    at = box.count() if at < 0 else at
    box.insertItem(at, calculators.model_name(key), key)
    box.setItemData(at, str(calculators.model_path(key)), 3)  # tooltip: the full path
    return at


def _chosen(box: QComboBox, index: int) -> None:
    if box.itemData(index) != CHOOSE:
        box._model_previous = index  # type: ignore[attr-defined]
        return
    path, _ = QFileDialog.getOpenFileName(
        box.window(), "A model file", "",
        KINDS,
    )  # fmt: skip
    if not path or not ready(box.window(), path):
        box.setCurrentIndex(getattr(box, "_model_previous", 0))
        return
    key = calculators.remember_model(path)
    at = _add(box, key)
    box.setCurrentIndex(at)
    box._model_previous = at  # type: ignore[attr-defined]
