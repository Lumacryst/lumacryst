"""Your own MACE models in every calculator list (R03).

A model trained with Dynamics → ML Potentials can relax, vibrate, run MD and the
rest like the built-in potentials. Each calculator list gets the model files used
lately and an entry that asks for another; choosing a file remembers it.
"""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QFileDialog

from lumacryst.analysis import calculators

CHOOSE = "__choose_model__"


def offer_models(box: QComboBox) -> QComboBox:
    """Add the remembered model files and "A MACE model file…" to ``box``."""
    mace = calculators.installed("mace") or _mace_importable()
    for key in calculators.recent_models():
        _add(box, key)
    box.addItem("A MACE model file…" if mace else "A MACE model file… (Help → Add-ons)", CHOOSE)
    item = box.model().item(box.count() - 1)
    if not mace:
        item.setEnabled(False)
        item.setToolTip(calculators.hint("mace"))
    else:
        item.setToolTip("A model you trained (Dynamics → ML Potentials), as a .model file")
    box._model_previous = max(0, box.currentIndex())  # type: ignore[attr-defined]
    box.activated.connect(lambda index: _chosen(box, index))
    return box


def _mace_importable() -> bool:
    import importlib.util

    return importlib.util.find_spec("mace") is not None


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
        box.window(), "A MACE model file", "", "MACE models (*.model *.pt);;All files (*)"
    )
    if not path:
        box.setCurrentIndex(getattr(box, "_model_previous", 0))
        return
    key = calculators.remember_model(path)
    at = _add(box, key)
    box.setCurrentIndex(at)
    box._model_previous = at  # type: ignore[attr-defined]
