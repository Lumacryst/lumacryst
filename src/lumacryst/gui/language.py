"""Language and locale (O11, part): the groundwork for translating the app.

This module is the plumbing, not the translations. It holds the user's language
choice, loads the Qt translators for it (the app's own ``.qm`` files and Qt's own,
so standard buttons and file dialogs come out translated even before a single
LumaCryst string has been), and gives the rest of the GUI one place to ask how to
write a number in the user's locale.

**What is deliberately not here.** Wrapping every user-visible string in ``tr()``
is a separate, mechanical job across every dialog, and doing it halfway is worse
than not starting: a window with half its labels translated reads as broken rather
than as unfinished. So the strings are still English, this module is ready for them,
and the language menu says plainly that only Qt's own text changes so far.

**Numbers are a translation too**, and a less obvious one: a German reader writes
5,43 Å where an English one writes 5.43 Å. Qt's ``QLocale`` knows this, and
:func:`number` and :func:`decimal_point` are what the dialogs should use when they
format a number for a person to read. Numbers that are *parsed back* — the contents
of a spin box, a coordinate typed into a field — stay in the C locale, because a
structure file is not written in anybody's language.
"""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

#: The languages the app offers. "system" follows the desktop; the rest are the
#: locales a ``.qm`` file may exist for. A language with no translation file still
#: works — Qt's own strings change, ours stay English — which is why they are listed
#: before the translations are written.
LANGUAGES: dict[str, str] = {
    "system": "Same as the system",
    "en": "English",
    "de": "Deutsch",
    "fr": "Français",
    "es": "Español",
    "it": "Italiano",
    "pt": "Português",
    "ja": "日本語",
    "zh_CN": "简体中文",
    "ko": "한국어",
    "ru": "Русский",
}
SETTING = "language"
#: Where the app's own ``.qm`` files live when there are any.
TRANSLATION_DIR = Path(__file__).parent / "translations"

#: The translators in use, kept so Qt does not collect them and so they can be
#: removed when the language changes.
_LOADED: list = []


def language() -> str:
    """The language the user chose, or "system"."""
    from lumacryst.core import settings

    value = str(settings.get(SETTING, "system"))
    return value if value in LANGUAGES else "system"


def set_language(value: str) -> str:
    """Remember a language and load it. Returns the language applied."""
    from lumacryst.core import settings

    if value not in LANGUAGES:
        raise ValueError(f"unknown language {value!r}")
    settings.set(SETTING, value)
    return apply_language(value)


def locale_name(value: str | None = None) -> str:
    """The locale to use: the chosen language, or the desktop's when "system"."""
    from PySide6.QtCore import QLocale

    value = value or language()
    if value == "system":
        return QLocale.system().name()
    return value


def locale(value: str | None = None):
    """A :class:`~PySide6.QtCore.QLocale` for the chosen language."""
    from PySide6.QtCore import QLocale

    return QLocale(locale_name(value))


def available_translations() -> tuple[str, ...]:
    """Languages the app itself has a translation file for (none, so far)."""
    if not TRANSLATION_DIR.is_dir():
        return ()
    found = []
    for path in sorted(TRANSLATION_DIR.glob("lumacryst_*.qm")):
        found.append(path.stem.removeprefix("lumacryst_"))
    return tuple(found)


def apply_language(value: str | None = None) -> str:
    """Load the translators for a language onto the application.

    Qt's own translations come first, then ours, so a string we have translated wins
    over Qt's. Missing files are not an error: an untranslated app is the normal case
    today, and Qt falls back to the source strings.
    """
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    value = value or language()
    if app is None:  # headless: the choice is remembered, nothing to load onto
        return value
    for translator in _LOADED:
        app.removeTranslator(translator)
    _LOADED.clear()

    name = locale_name(value)
    qt_path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    for prefix, directory in (("qtbase", qt_path), ("lumacryst", str(TRANSLATION_DIR))):
        translator = QTranslator()
        if translator.load(QLocale(name), prefix, "_", directory):
            app.installTranslator(translator)
            _LOADED.append(translator)
            log.info("loaded %s translations for %s", prefix, name)
    QLocale.setDefault(QLocale(name))
    return value


def loaded() -> tuple[str, ...]:
    """Which translation files are in use, for the diagnostics report."""
    return tuple(t.filePath() for t in _LOADED if hasattr(t, "filePath"))


def number(value: float, decimals: int = 3) -> str:
    """A number written the way the user's locale writes it (O11).

    Use this where a number is *shown*: a measured distance, a cell length, a report.
    Not where one is read back — a coordinate in a file is in the C locale whatever
    the reader's language.
    """
    return locale().toString(float(value), "f", int(decimals))


def decimal_point() -> str:
    """The character this locale puts between a number's whole and fractional parts."""
    return locale().decimalPoint()


def describe() -> str:
    """One line for the diagnostics report."""
    chosen = language()
    have = available_translations()
    translated = ", ".join(have) if have else "none yet"
    return f"language: {chosen} (locale {locale_name()}); app translations: {translated}"
