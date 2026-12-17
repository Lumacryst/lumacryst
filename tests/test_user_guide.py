"""The user guide: pages shipped with the program, shown in the app and built into
a website."""

import os
import re
import sys
from pathlib import Path

import pytest

from lumacryst import help as guide

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def test_every_page_is_in_the_contents_and_exists():
    listed = [page for _title, page in guide.pages()]
    assert len(listed) == len(set(listed)) and guide.HOME in listed
    on_disk = sorted(p.relative_to(guide.ROOT).as_posix() for p in guide.ROOT.rglob("*.md"))
    assert sorted(listed) == on_disk
    for title, page in guide.pages():
        text = guide.read(page)
        assert text.lstrip().startswith("# "), page  # one title at the top
        assert len(text) > 400 and title, page
        assert "!!!" not in text and "<!--" not in text, page  # nothing only MkDocs draws
    assert guide.title_of("guide/files.md") == "Files and projects"
    with pytest.raises(guide.HelpError):
        guide.read("../pyproject.toml")
    with pytest.raises(guide.HelpError):
        guide.read("nothing.md")


def test_generated_reference_pages_are_current():
    import docs

    for name, make in docs.PAGES.items():
        on_disk = (guide.ROOT / name).read_text(encoding="utf-8")
        assert on_disk == make(), f"{name} is out of date: run python tools/docs.py"
    assert docs.main(["--check"]) == 0


def test_every_link_and_picture_resolves():
    anchors = {page: {guide.slug(h) for _level, h in guide.headings(page)}
               for _title, page in guide.pages()}  # fmt: skip
    for _title, page in guide.pages():
        for is_image, target in guide.links(page):
            where, anchor = guide.resolve(page, target)
            if re.match(r"^[a-z]+:", where):
                assert where.startswith("https://"), (page, target)
                continue
            assert (guide.ROOT / where).is_file(), (page, target)
            if is_image:
                assert where.startswith("images/") and where.endswith((".png", ".jpg")), (
                    page, target)  # fmt: skip
            else:
                assert where in anchors, (page, target)
                if anchor:
                    assert anchor in anchors[where], (page, target)
    assert guide.slug("The two GPL plugins") == "the-two-gpl-plugins"
    assert guide.resolve("guide/files.md", "../reference/formats.md#structures") == (
        "reference/formats.md", "structures")  # fmt: skip
    with pytest.raises(guide.HelpError):
        guide.resolve("index.md", "../../core/paths.py")


def test_every_tool_the_guide_names_exists():
    """A tool is written **Tab → Name**. Each one must be a real tool on that tab, so
    the guide cannot send a reader to something that is not there."""
    from lumacryst.commands.catalog import build_registry
    from lumacryst.commands.registry import TABS

    real = {(c.tab, c.title.replace("&&", "&")) for c in build_registry()}
    pattern = re.compile(r"\*\*(" + "|".join(TABS) + r") → ([^*]+)\*\*")
    named = set()
    for _title, page in guide.pages():
        if page == "reference/tools.md":
            continue
        for tab, name in pattern.findall(guide.read(page)):
            assert (tab, name) in real, f"{page}: there is no {tab} → {name}"
            named.add((tab, name))
    assert len(named) > 180  # the guide walks through most of the program
    tools = guide.read("reference/tools.md")
    for tab, name in real:  # and the reference lists every one
        assert f"**{name}**" in tools, (tab, name)


def test_the_website_has_the_same_contents():
    import yaml

    site = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert site["docs_dir"] == "src/lumacryst/help"
    nav = tuple((section, tuple((t, p) for entry in entries for t, p in entry.items()))
                for block in site["nav"] for section, entries in block.items())  # fmt: skip
    assert nav == guide.NAV


def test_search():
    found = guide.search("supercell")
    assert any(page == "guide/building.md" for page, _title, _line in found)
    assert guide.search("safe mode shift")[0][0] in ("install.md", "troubleshooting.md")
    assert guide.search("") == [] and guide.search("zzzqqq") == []
    assert all("|" not in line for _p, _t, line in found)


@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.resize(900, 650)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_guide_window_shows_every_page_and_follows_links(window, monkeypatch):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    assert window.actions["help.guide"].shortcut().toString() == "F1"
    w = window.show_guide()
    assert window.show_guide() is w and w.page == "index.md"
    assert "LumaCryst: free crystal structure software" in w.browser.toPlainText()
    for _title, page in guide.pages():
        assert w.show_page(page), page
        assert len(w.browser.toPlainText()) > 200, page
        assert "Generated by tools/docs.py" not in w.browser.toPlainText()
    assert w.tree.currentItem().text(0) == "Citing" and w.back.isEnabled()
    w.show_page("install.md")
    w.follow(QUrl("guide/scripting.md#plugins"))
    assert w.page == "guide/scripting.md" and w.windowTitle() == "User Guide: Scripting"
    assert w.browser.textCursor().selectedText() == "Plugins"
    w.go_back()
    assert w.page == "install.md"
    w.follow(QUrl.fromLocalFile(str(guide.ROOT / "guide" / "files.md")))
    assert w.page == "guide/files.md"
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()))
    w.follow(QUrl("https://github.com/Lumacryst/lumacryst"))
    assert opened == ["https://github.com/Lumacryst/lumacryst"] and w.page == "guide/files.md"
    assert not w.show_page("missing.md") and "no page" in w.browser.toPlainText()
    assert w.search("wulff") >= 2 and "Search: wulff" in w.browser.toPlainText()
    assert w.search("zzzqqq") == 0 and "Ctrl+K" in w.browser.toPlainText()
    assert window.show_guide("guide/window.md", "the-ribbon").page == "guide/window.md"
    w.close()


def test_ribbon_groups_are_never_narrower_than_their_tools(window):
    """A ribbon narrower than its tab must scroll: groups used to be squeezed until
    their tiles overlapped (seen with a dock open beside the Build tab)."""
    ribbon = window.ribbon
    ribbon.select_tab("Build")
    window.resize(700, 600)
    from PySide6.QtWidgets import QApplication

    QApplication.processEvents()
    from lumacryst.gui.ribbon import RibbonGroup

    for group in ribbon.findChildren(RibbonGroup):
        if not group.buttons or not group.isVisible():
            continue
        boxes = [b.geometry() for b in group.buttons]
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                assert not a.intersects(b), group.title
        assert group.width() >= group._grid.minimumSize().width()


def test_search_engine_codes_are_codes_not_tags():
    """The verification settings hold the code only; the site template writes the tag.

    A whole <meta ...> pasted there gave the page a tag inside a tag, which Google could
    not read (17 Dec 2026).
    """
    text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for key in ("google_site_verification", "bing_site_verification"):
        value = re.search(rf"^\s*{key}:\s*(.*)$", text, re.MULTILINE).group(1)
        assert "<" not in value and "content=" not in value, (key, value)
