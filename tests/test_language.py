"""Language and locale (O11): the choice is remembered, Qt's translators load, and
numbers are written the way the chosen locale writes them. The app's own text is
tested in test_translations.py."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from lumacryst.gui import language


@pytest.fixture
def app():
    from PySide6.QtWidgets import QApplication

    existing = QApplication.instance()
    app = existing or QApplication([])
    yield app
    language.set_language("system")


def test_the_default_follows_the_system(app) -> None:
    assert language.language() == "system"
    from PySide6.QtCore import QLocale

    assert language.locale_name() == QLocale.system().name()


def test_a_choice_is_remembered(app) -> None:
    language.set_language("de")
    assert language.language() == "de"
    assert language.locale_name() == "de"


def test_an_unknown_language_is_refused(app) -> None:
    with pytest.raises(ValueError, match="unknown language"):
        language.set_language("klingon")


def test_rubbish_in_the_settings_falls_back(app) -> None:
    from lumacryst.core import settings

    settings.set(language.SETTING, "not-a-language")
    assert language.language() == "system"


def test_qts_own_translations_are_loaded(app) -> None:
    """Even with none of our own strings translated, Qt's buttons change language."""
    language.set_language("de")
    names = [path.rsplit("/", 1)[-1] for path in language.loaded()]
    assert any(name.startswith("qtbase_de") for name in names), names


def test_switching_language_replaces_the_translators(app) -> None:
    language.set_language("de")
    german = set(language.loaded())
    language.set_language("fr")
    french = set(language.loaded())
    assert german != french
    assert len(french) <= 2, "one set of translators at a time"


def test_numbers_follow_the_locale(app) -> None:
    language.set_language("en")
    assert language.number(5.43, 2) == "5.43"
    assert language.decimal_point() == "."
    language.set_language("de")
    assert language.number(5.43, 2) == "5,43"
    assert language.decimal_point() == ","


def test_every_language_offered_has_a_name() -> None:
    assert "system" in language.LANGUAGES
    for code, name in language.LANGUAGES.items():
        assert name and isinstance(name, str), code
    assert language.LANGUAGES["de"] == "Deutsch"


def test_the_translations_we_ship_are_named(app) -> None:
    assert language.available_translations() == ("en", "fr", "es", "de", "ko", "sv", "zh_CN", "ru")
    assert "translations: fr, es, de" in language.describe()
    assert "shown in en" in language.describe()  # tests read the window in English


def test_the_choice_works_without_a_window() -> None:
    """Headless: the setting is still remembered, there is just nothing to load onto."""
    assert language.apply_language("fr") == "fr"


def test_the_diagnostics_report_names_the_language(app) -> None:
    from lumacryst.core import diagnostics

    language.set_language("de")
    text = diagnostics.format_markdown(diagnostics.collect(include_gpu=False))
    assert "Language:" in text
    assert "de" in text


def test_the_menu_offers_every_language(app) -> None:
    from lumacryst.gui.app import create_window

    _app, window = create_window()
    try:
        assert "view.language" in window.actions
        assert window.actions["view.language"].isEnabled()
    finally:
        window.close()
