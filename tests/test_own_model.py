"""Your own MACE model as a calculator, and the ML window's new controls (17 Dec 2026).

The model itself needs mace-torch, which CI does not install: what can be checked
without it is checked here (keys, names, remembering, refusing), and a real model is
run by ``validation/ml_potentials.py`` where MACE is installed.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from lumacryst.analysis import calculators as C

HAS_MACE = importlib.util.find_spec("mace") is not None


@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


@pytest.fixture
def model_file(tmp_path):
    path = tmp_path / "models" / "rhea.model"
    path.parent.mkdir()
    path.write_bytes(b"not really a model")
    return path


def test_model_keys_names_and_caveats(model_file):
    key = C.model_key(model_file)
    assert C.is_model(key) and not C.is_model("mace")
    assert C.model_path(key) == model_file.resolve()
    assert C.display_name(key) == "your model rhea.model"
    assert C.model_name(key) == "Your model rhea.model"
    assert C.display_name("emt") == "EMT" and C.display_name("mace") == "MACE-MP"
    assert "trained by you" in C.caveat(key) and "Model Errors" in C.caveat(key)
    assert C.installed(key) == HAS_MACE
    assert not C.installed(C.model_key(model_file.with_name("gone.model")))


def test_model_files_are_remembered_newest_first(tmp_path):
    paths = []
    for k in range(8):
        p = tmp_path / f"m{k}.model"
        p.write_bytes(b"x")
        paths.append(p)
        C.remember_model(p)
    recent = C.recent_models()
    assert recent == [C.model_key(p) for p in reversed(paths)][:6]
    paths[7].unlink()  # a file that has gone is not offered
    assert C.model_key(paths[7]) not in C.recent_models()
    C.remember_model(paths[2])
    assert C.recent_models()[0] == C.model_key(paths[2])


def test_a_missing_or_unloadable_model_is_refused(model_file):
    with pytest.raises(C.CalculatorError, match="not there"):
        C.make(C.model_key(model_file.with_name("gone.model")))
    with pytest.raises(C.CalculatorError, match="MACE" if HAS_MACE else "Add-ons"):
        C.make(C.model_key(model_file))  # not a model at all, or no MACE to load it


def test_every_calculator_list_offers_your_models(window, model_file, monkeypatch):
    from PySide6.QtWidgets import QComboBox, QFileDialog, QMessageBox

    from lumacryst.gui.calculate_dialogs import _calculator_box
    from lumacryst.gui.model_choice import CHOOSE, offer_models

    C.remember_model(model_file)
    box = _calculator_box()
    keys = [box.itemData(k) for k in range(box.count())]
    assert C.model_key(model_file) in keys and keys[-1] == CHOOSE
    other = model_file.with_name("other.model")
    other.write_bytes(b"x")
    plain = offer_models(QComboBox())
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(other), ""))
    said = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: said.append(a[1]))
    before = plain.currentData()
    monkeypatch.setattr(C, "installed", lambda key: False)  # without MACE: says so, no change
    plain.setCurrentIndex(plain.findData(CHOOSE))
    plain.activated.emit(plain.currentIndex())
    assert said == ["MACE is needed"] and plain.currentData() == before
    assert C.recent_models()[0] == C.model_key(model_file)
    monkeypatch.setattr(C, "installed", lambda key: True)  # and with it
    plain.setCurrentIndex(plain.findData(CHOOSE))
    plain.activated.emit(plain.currentIndex())
    assert len(said) == 1 and plain.currentData() == C.model_key(other)
    assert C.recent_models()[0] == C.model_key(other)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    plain.setCurrentIndex(plain.findData(CHOOSE))
    plain.activated.emit(plain.currentIndex())  # cancelled: back to the model chosen
    assert plain.currentData() == C.model_key(other)


def _open(window, atoms, name):
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import Document

    doc = Document.from_data(DataCollection(structure=Structure.from_ase(atoms), source=name), name)
    window.activate(doc, name)


def _lj_runs(training, folder):
    """A Lennard-Jones 'run' per structure: EMT has no Nb, Mo, Ta or W."""
    from ase.calculators.lj import LennardJones
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write

    for k, atoms in enumerate(training.frames):
        x = atoms.copy()
        x.calc = LennardJones(sigma=2.5, epsilon=0.1, rc=6.0)
        results = {"energy": x.get_potential_energy(), "forces": x.get_forces(),
                   "stress": x.get_stress()}  # fmt: skip
        x.calc = SinglePointCalculator(x, **results)
        name = atoms.info["config_type"].replace(" ", "_").replace("+", "_")
        sub = folder / f"{k:04d}_{name}"
        sub.mkdir(parents=True, exist_ok=True)
        write(sub / "result.extxyz", x)


def test_the_window_builds_alloy_sets_and_fine_tuning_files(window, tmp_path):
    from ase.build import bulk
    from PySide6.QtCore import Qt

    _open(window, bulk("W", "bcc", a=3.17, cubic=True), "W")
    w = window.show_ml_potentials("set")
    for k in range(w.families.count()):  # a small set for the test
        item = w.families.item(k)
        keep = item.data(Qt.ItemDataRole.UserRole) in ("equilibrium", "isolated")
        item.setCheckState(Qt.CheckState.Checked if keep else Qt.CheckState.Unchecked)
    w.alloy.setText("Nb 5-35 Mo 5-35 Ta 5-35 W 5-35")
    w.alloy.textEdited.emit(w.alloy.text())  # typing ticks the family
    w.alloy_cells.setValue(3)
    assert w.generate() is not None
    text = w.set_summary.toPlainText()
    assert "random alloy: 12" in text and "IsolatedAtom: 4" in text
    w.alloy.setText("Nb 50-60 W 50-60 Mo")
    assert w.generate() is None and "a range" in w.set_summary.toPlainText()
    w.alloy.setText("Nb 5-35 Mo 5-35 Ta 5-35 W 5-35")
    w.generate()
    runs = tmp_path / "runs"
    w.write_inputs(runs)
    _lj_runs(w.training, runs)  # Lennard-Jones stands in for DFT
    assert w.collect_runs(runs) is not None
    window.show_ml_potentials("files")
    assert not w.multihead.isEnabled() and w.mace_size.isEnabled()
    w.foundation.setCurrentIndex(w.foundation.findData("medium"))
    w._foundation_chosen()
    assert w.multihead.isEnabled() and not w.mace_size.isEnabled() and w.epochs.value() == 100
    assert w.write_training(tmp_path / "ft") is not None
    script = (tmp_path / "ft" / "train.sh").read_text()
    assert "--foundation_model=medium" in script and "--hidden_irreps" not in script
    w.foundation.setCurrentIndex(w.foundation.findData("__file__"))
    w._foundation_chosen(str(tmp_path / "base.model"))
    assert w.foundation_name() == str(tmp_path / "base.model")
    w.foundation.setCurrentIndex(0)
    w._foundation_chosen()
    assert w.epochs.value() == 500 and w.mace_size.isEnabled()


def test_the_window_collects_md_frames(window, tmp_path):
    from ase.build import bulk

    from test_ml_potentials import _md_run

    _open(window, bulk("Cu", "fcc", a=3.61, cubic=True), "Cu")
    for t in (600, 900):
        _md_run(tmp_path / "md" / f"flinak_{t}K", t, frames=20)
    w = window.show_ml_potentials("set")
    w.collect_every.setValue(4)
    w.collect_skip.setValue(4)
    got = w.collect_runs(tmp_path / "md")
    assert got is not None and len(got.frames) == 2 * 4
    assert sorted({f.info["frame"] for f in got.frames}) == [4, 8, 12, 16]
    assert np.isfinite([f.info["REF_energy"] for f in got.frames]).all()
