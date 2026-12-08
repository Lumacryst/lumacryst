"""The app's text in other languages (O11)."""

import json
import os
import re
import sys
from pathlib import Path

import pytest

from lumacryst.core import i18n

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = [code for code in i18n.LANGUAGES if code != "en"]


def catalogue(language):
    return json.loads(i18n.catalogue_path(language).read_text(encoding="utf-8"))


@pytest.fixture
def in_language(monkeypatch):
    """Switch the catalogue for one test and put English back afterwards."""

    def switch(language):
        monkeypatch.setenv(i18n.ENVIRONMENT, language)
        return i18n.load(language)

    yield switch
    monkeypatch.setenv(i18n.ENVIRONMENT, "en")
    i18n.load("en")


def test_the_languages_on_offer():
    assert list(i18n.LANGUAGES) == ["en", "fr", "es", "de", "ko", "sv", "zh_CN", "ru"]
    assert i18n.available() == tuple(i18n.LANGUAGES)  # a catalogue for each
    assert i18n.match("fr_CA") == "fr" and i18n.match("zh_TW") == "zh_CN"
    assert i18n.match("de-AT") == "de" and i18n.match("ja_JP") == "en" and i18n.match("") == "en"


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_label_is_translated_and_keeps_its_marks(language):
    strings = json.loads((i18n.CATALOGUE_DIR / "strings.json").read_text(encoding="utf-8"))
    have = catalogue(language)
    assert set(have) <= set(strings["labels"]) | set(strings["long"])  # no stale keys
    missing = [text for text in strings["labels"] if text not in have]
    assert not missing, missing[:5]
    # the longer texts (tooltips, notes): a few may lag behind a change of wording
    untranslated = [text for text in strings["long"] if text not in have]
    assert len(untranslated) <= 0.05 * len(strings["long"]), untranslated[:5]
    for source, shown in have.items():
        assert shown.strip() == shown and shown, source
        # what the program fills in or reads must survive: %s, tags, the ellipsis of a
        # command that opens a dialog, and anything in brackets such as [u v w] or (hkl)
        assert source.count("%s") == shown.count("%s"), source
        assert re.findall(r"</?b>", source) == re.findall(r"</?b>", shown), source
        assert source.endswith("…") == shown.endswith("…"), source
        for kept in re.findall(r"\[[a-z ]+\]|\([hkl ]+\)|E_F|\(Å\)|\(eV\)|\|ψ\d\|", source):
            if language == "ru" and kept == "(eV)":
                kept = "(эВ)"
            assert kept in shown, (source, shown)


def test_tr_falls_back_to_english(in_language):
    assert i18n.tr("Bulk Crystal") == "Bulk Crystal" and not i18n.active()
    assert in_language("fr") == "fr" and i18n.active()
    assert i18n.tr("Bulk Crystal") == "Cristal massif"
    assert i18n.tr("  Bulk Crystal ") == "  Cristal massif "  # the caller's spacing is kept
    assert i18n.tr("A text nobody has translated") == "A text nobody has translated"
    assert i18n.tr("") == ""
    assert in_language("ko") == "ko" and i18n.tr("Unit Cell") == "단위 셀"
    assert in_language("xx") == "en" and i18n.tr("Unit Cell") == "Unit Cell"


def test_the_source_list_is_not_far_behind_the_code():
    sys.path.insert(0, str(ROOT / "tools"))
    import i18n as tool

    now = {text for text, kind in tool.collect().items() if kind == "label"}
    listed = set(json.loads((i18n.CATALOGUE_DIR / "strings.json").read_text("utf-8"))["labels"])
    # a few new labels may wait for the next `python tools/i18n.py extract`; a lot may not
    assert len(now - listed) <= 0.05 * len(now), sorted(now - listed)[:10]


@pytest.fixture
def french_app(in_language):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui import translate
    from lumacryst.gui.app import create_window

    in_language("fr")
    app, window = create_window()
    window.confirm_discard = False
    window.show()
    app.processEvents()
    yield window
    window.close()
    os.environ[i18n.ENVIRONMENT] = "en"
    translate.install("en")  # stop translating windows for the tests that follow


def test_the_window_in_french(french_app):
    from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton

    from lumacryst.gui.palette import CommandPalette
    from lumacryst.gui.structure_dialogs import CrackDialog

    window = french_app
    ribbon = window.ribbon
    shown = [ribbon.tabs.tabText(k) for k in range(ribbon.tabs.count())]
    assert shown[:3] == ["Accueil", "Vue", "Construire"]
    ribbon.select_tab("Surface")  # tabs are still looked up by their English name
    assert ribbon.current_tab() == "Surface"
    assert [a.text() for a in window.menuBar().actions()][:2] == ["Fichier", "Édition"]
    assert window.actions["build.bulk"].text() == "Cristal massif"
    assert "<b>Cristal massif</b>" in window.actions["build.bulk"].toolTip()

    assert window.build_new("bulk", name="Cu", cubic=True)
    dialog = CrackDialog(window)
    dialog.show()
    labels = [label.text() for label in dialog.findChildren(QLabel)]
    assert dialog.windowTitle() == "Fissure" and "Coefficient de Poisson" in labels
    assert "Mettre K à la valeur de Griffith" in [
        b.text() for b in dialog.findChildren(QPushButton)
    ]
    assert [c.text() for c in dialog.findChildren(QCheckBox)] == [
        "Contrainte plane (feuille mince)"
    ]
    assert dialog.mode.currentData() == "I" and dialog.step().mode == "I"  # logic is untouched
    dialog.close()

    spectra = window.show_pair_distribution()
    assert spectra.windowTitle() == "Fonction de distribution de paires"
    assert spectra.weighting.itemText(1) == "Neutrons (longueurs de diffusion)"
    assert spectra.weighting.itemData(1) == "neutron"
    assert spectra.compute() is not None  # and it still works
    spectra.close()

    palette = CommandPalette(window)
    assert "build.bulk" in [m.command.id for m in palette.search("cristal massif")]
    assert "build.bulk" in [m.command.id for m in palette.search("bulk crystal")]  # both names


def test_translating_twice_changes_nothing_and_data_is_left_alone(french_app):
    from PySide6.QtWidgets import QComboBox, QDialog, QLabel, QLineEdit, QVBoxLayout

    from lumacryst.gui import translate

    dialog = QDialog(french_app)
    layout = QVBoxLayout(dialog)
    label, data = QLabel("Temperature"), QLabel("POSCAR_final")
    typed = QLineEdit("Temperature")  # what the user typed is theirs
    typed.setPlaceholderText("Type a symbol, e.g. Fe")
    keyed, plain = QComboBox(), QComboBox()
    keyed.addItem("Energy", "energy")
    plain.addItem("Energy")  # no data behind it: the code reads the text back
    for widget in (label, data, typed, keyed, plain):
        layout.addWidget(widget)
    dialog.setWindowTitle("Vacuum")
    translate.translate_tree(dialog)
    translate.translate_tree(dialog)
    assert label.text() == "Température" and data.text() == "POSCAR_final"
    assert typed.text() == "Temperature" and typed.placeholderText().startswith("Saisir")
    assert keyed.itemText(0) == "Énergie" and plain.itemText(0) == "Energy"
    assert dialog.windowTitle() == "Vide"
    label.setText("Pressure")  # the code changes a text later: translated when asked again
    translate.translate_tree(dialog)
    assert label.text() == "Pression"
    dialog.close()


def test_tooltips_and_notes_are_translated(in_language):
    in_language("fr")
    assert i18n.tr("Undo the last change") == "Annuler la dernière modification"
    assert i18n.tr("Open a structure with a cell first.").startswith("Ouvrez d'abord")
    in_language("zh_CN")
    assert i18n.tr("Show the unit cell") == "显示晶胞"
    in_language("en")
    assert i18n.tr("Undo the last change") == "Undo the last change"
