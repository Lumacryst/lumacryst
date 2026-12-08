"""The app's own text in other languages (O11).

A catalogue is a JSON file, ``lumacryst/translations/<language>.json``, mapping the
English text as it stands in the source to the same text in that language. English
is the source and needs no file. :func:`tr` looks a text up and gives the English
back when there is no translation, so a text nobody has translated yet is shown as
it always was, never as a blank or a key.

Nothing here imports Qt: the command line and the tests can ask what a text is in
French. The GUI's side, which puts the translations onto widgets, is
``lumacryst.gui.translate``.

Why not Qt's own ``.ts``/``.qm`` files: those need every text wrapped in ``tr()`` in
the source and a build step with tools a ``pip install`` does not bring. A catalogue
keyed by the English text needs neither, can be corrected by a native speaker in any
text editor, and covers a text wherever it appears.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

CATALOGUE_DIR = Path(__file__).resolve().parent.parent / "translations"
#: Languages the app is offered in, with their own names. English is the source.
LANGUAGES: dict[str, str] = {
    "en": "English",
    "fr": "Français",
    "es": "Español",
    "de": "Deutsch",
    "ko": "한국어",
    "sv": "Svenska",
    "zh_CN": "简体中文",
    "ru": "Русский",
}
#: Set to a language code to force it whatever the settings say (tests use "en").
ENVIRONMENT = "LUMACRYST_LANGUAGE"

_catalogue: dict[str, str] = {}
_language = "en"


def match(locale_name: str) -> str:
    """The offered language for a locale name: "fr_CA" is "fr", "zh_TW" is "zh_CN",
    and anything not offered is "en"."""
    name = str(locale_name or "").replace("-", "_")
    if name in LANGUAGES:
        return name
    short = name.split("_")[0].lower()
    if short == "zh":
        return "zh_CN"
    return short if short in LANGUAGES else "en"


def catalogue_path(language: str) -> Path:
    return CATALOGUE_DIR / f"{language}.json"


def available() -> tuple[str, ...]:
    """Languages there is a catalogue for, English first."""
    found = [code for code in LANGUAGES if code != "en" and catalogue_path(code).is_file()]
    return ("en", *found)


def read(language: str) -> dict[str, str]:
    """A language's catalogue (empty for English or when there is none)."""
    path = catalogue_path(language)
    if language == "en" or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning("the %s catalogue could not be read: %s", language, e)
        return {}
    return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v}


def load(language: str) -> str:
    """Make ``language`` (a code or a locale name) the one :func:`tr` answers in.
    Returns the language in use."""
    global _catalogue, _language
    forced = os.environ.get(ENVIRONMENT)
    _language = match(forced or language)
    _catalogue = read(_language)
    return _language


def current() -> str:
    return _language


def active() -> bool:
    """Is anything being translated? (False in English: nothing to do.)"""
    return bool(_catalogue)


def tr(text: str) -> str:
    """``text`` in the current language, or as it is when there is no translation."""
    if not _catalogue or not text:
        return text
    found = _catalogue.get(text)
    if found is None:
        stripped = text.strip()
        found = _catalogue.get(stripped)
        if found is None:
            return text
        # keep the spaces the caller put round it
        lead = text[: len(text) - len(text.lstrip())]
        trail = text[len(text.rstrip()) :]
        return f"{lead}{found}{trail}"
    return found
