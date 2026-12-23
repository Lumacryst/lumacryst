"""Quick Relax picks LBFGS for large structures (22 Dec)."""

import pytest

pytest.importorskip("PySide6")


def test_the_window_picks_lbfgs_for_a_large_structure():
    from ase.build import bulk
    from PySide6.QtWidgets import QApplication

    from lumacryst.core.data import Structure
    from lumacryst.gui.calculate_dialogs import RelaxDialog

    QApplication.instance() or QApplication([])
    big = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True).repeat((5, 5, 6)))
    small = Structure.from_ase(bulk("Cu", "fcc", a=3.6, cubic=True).repeat(2))
    for structure, expected in ((big, "lbfgs"), (small, "bfgs")):
        dialog = RelaxDialog(structure)
        assert dialog.settings()["optimiser"] == expected
        dialog.deleteLater()
