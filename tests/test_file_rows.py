"""The file fields of the Bader, WAVECAR and piezoelectric windows can be seen and used."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")


def test_file_rows_have_a_field_and_a_button():
    from ase.build import bulk
    from PySide6.QtWidgets import QApplication, QLineEdit, QPushButton

    from lumacryst.core.data import Structure
    from lumacryst.gui import electronic_extras as ee

    app = QApplication.instance() or QApplication([])
    structure = Structure.from_ase(bulk("Cu", "fcc", a=3.6))
    makers = (
        lambda: ee.WavefunctionWindow(structure),
        lambda: ee.BaderWindow(structure),
        ee.PiezoWindow,
    )
    for make in makers:
        window = make()
        window.show()
        app.processEvents()
        fields = [w for w in window.findChildren(QLineEdit) if w.placeholderText()]
        assert fields, type(window).__name__
        for field in fields:
            assert field.isVisible() and field.height() >= 16 and field.width() >= 120
            buttons = field.parentWidget().findChildren(QPushButton)
            assert len(buttons) == 1 and buttons[0].isVisible() and buttons[0].height() >= 16
        window.close()
        window.deleteLater()  # freed now, not whenever the collector gets to it
        app.processEvents()
