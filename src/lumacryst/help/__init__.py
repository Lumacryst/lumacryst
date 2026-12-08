"""The user guide: Markdown pages shipped with the program.

The same pages are shown inside the app (Home → User Guide, F1) and built into a
website with MkDocs (``mkdocs.yml`` at the top of the repository). They are plain
Markdown on purpose, with nothing only one of the two can draw.

``reference/tools.md``, ``reference/shortcuts.md`` and ``reference/cli.md`` are
written by ``tools/docs.py`` from the program itself; a test fails when they fall
behind.

Nothing here imports Qt.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

#: The table of contents: (section, ((title, page), ...)). ``mkdocs.yml`` repeats
#: it, and a test keeps the two the same.
NAV: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Start", (("Welcome", "index.md"), ("Installing", "install.md"),
               ("Your first ten minutes", "getting-started.md"))),
    ("Guide", (("The window", "guide/window.md"),
               ("Files and projects", "guide/files.md"),
               ("Viewing and pictures", "guide/viewing.md"),
               ("Building and editing", "guide/building.md"),
               ("Surfaces and catalysis", "guide/surfaces.md"),
               ("Analysis", "guide/analysis.md"),
               ("Electronic structure", "guide/electronic.md"),
               ("Trajectories and dynamics", "guide/dynamics.md"),
               ("Publication rendering", "guide/rendering.md"),
               ("Scripting", "guide/scripting.md"))),
    ("Reference", (("Every tool", "reference/tools.md"),
                   ("Keyboard and mouse", "reference/shortcuts.md"),
                   ("Command line", "reference/cli.md"),
                   ("File formats", "reference/formats.md"))),
    ("Help", (("Troubleshooting and privacy", "troubleshooting.md"),
              ("Citing", "citing.md"))),
)  # fmt: skip

HOME = "index.md"
_COMMENT = re.compile(r"<!--.*?-->\s*", re.S)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
_LINK = re.compile(r"(!?)\[([^\]]*)\]\(([^)\s]+)\)")


class HelpError(ValueError):
    """A page that is not part of the guide was asked for."""


def pages() -> list[tuple[str, str]]:
    """(title, page) of every page, in reading order."""
    return [entry for _section, entries in NAV for entry in entries]


def title_of(page: str) -> str:
    return next((title for title, name in pages() if name == page), page)


def path_of(page: str) -> Path:
    path = (ROOT / page).resolve()
    if ROOT not in path.parents or path.suffix != ".md" or not path.is_file():
        raise HelpError(f"there is no page {page!r} in the guide")
    return path


def read(page: str) -> str:
    """The Markdown of a page, without the generator's comment."""
    return _COMMENT.sub("", path_of(page).read_text(encoding="utf-8"), count=1)


def slug(heading: str) -> str:
    """The anchor a heading gets on the website (and that links in the guide use)."""
    text = re.sub(r"[`*_]", "", heading).strip().lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"[\s]+", "-", text).strip("-")


def headings(page: str) -> list[tuple[int, str]]:
    """(level, text) of the headings of a page, code blocks left out."""
    text = re.sub(r"```.*?```", "", read(page), flags=re.S)
    return [(len(marks), title) for marks, title in _HEADING.findall(text)]


def links(page: str) -> list[tuple[bool, str]]:
    """(is an image, target) for every link of a page, code left out."""
    text = re.sub(r"```.*?```", "", read(page), flags=re.S)
    text = re.sub(r"`[^`\n]*`", "", text)
    return [(bool(bang), target) for bang, _label, target in _LINK.findall(text)]


def resolve(page: str, target: str) -> tuple[str, str]:
    """A link in ``page`` as (page, anchor), both relative to the guide's root.
    External links come back unchanged as (target, "")."""
    if re.match(r"^[a-z]+:", target):
        return target, ""
    name, _, anchor = target.partition("#")
    if not name:
        return page, anchor
    path = (path_of(page).parent / name).resolve()
    try:
        return path.relative_to(ROOT).as_posix(), anchor
    except ValueError as error:
        raise HelpError(f"{page}: the link {target!r} leaves the guide") from error


def search(words: str, limit: int = 40) -> list[tuple[str, str, str]]:
    """Pages holding every word of ``words``: (page, title, the first line that has
    the first word). Case is ignored."""
    wanted = [w.lower() for w in words.split() if w]
    if not wanted:
        return []
    found = []
    for title, page in pages():
        text = read(page)
        low = text.lower()
        if not all(w in low for w in wanted):
            continue
        line = next((x.strip() for x in text.splitlines() if wanted[0] in x.lower()), "")
        line = re.sub(r"[|*`#]", "", line).strip()
        found.append((page, title, line[:160]))
    return found[:limit]
