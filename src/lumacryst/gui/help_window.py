"""Home → User Guide: the guide's pages, shown inside the app.

The pages are Markdown files shipped in ``lumacryst.help``; nothing is fetched from
the network. A link to a web address opens in the browser, which is the user's
click.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lumacryst import help as guide

PAGE = Qt.ItemDataRole.UserRole


class HelpWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("User Guide")
        self.resize(1080, 720)
        self.page = ""
        self.history: list[str] = []
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self._items: dict[str, QTreeWidgetItem] = {}
        for section, entries in guide.NAV:
            top = QTreeWidgetItem([section])
            top.setFlags(top.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self.tree.addTopLevelItem(top)
            for title, page in entries:
                item = QTreeWidgetItem([title])
                item.setData(0, PAGE, page)
                top.addChild(item)
                self._items[page] = item
        self.tree.expandAll()
        self.tree.currentItemChanged.connect(self._chosen)
        self.find = QLineEdit()
        self.find.setPlaceholderText("Search the guide")
        self.find.setClearButtonEnabled(True)
        self.find.returnPressed.connect(lambda: self.search(self.find.text()))
        self.back = QPushButton("Back")
        self.back.setEnabled(False)
        self.back.clicked.connect(self.go_back)
        top_row = QHBoxLayout()
        top_row.addWidget(self.back)
        top_row.addWidget(self.find, 1)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self.follow)
        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(top_row)
        column.addWidget(self.tree, 1)
        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.browser)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([270, 810])
        lay = QVBoxLayout(self)
        lay.addWidget(splitter)
        self.show_page(guide.HOME)

    # ------------------------------------------------------------------ pages
    def show_page(self, page: str, anchor: str = "", remember: bool = True) -> bool:
        try:
            text = guide.read(page)
            folder = guide.path_of(page).parent
        except guide.HelpError as error:
            self.browser.setPlainText(str(error))
            return False
        if remember and self.page and self.page != page:
            self.history.append(self.page)
            self.back.setEnabled(True)
        self.page = page
        self.browser.document().setBaseUrl(QUrl.fromLocalFile(str(folder) + "/"))
        self.browser.setMarkdown(text)
        self.setWindowTitle(f"User Guide: {guide.title_of(page)}")
        item = self._items.get(page)
        if item is not None and self.tree.currentItem() is not item:
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(item)
            self.tree.blockSignals(False)
        if anchor:
            self.scroll_to(anchor)
        return True

    def scroll_to(self, anchor: str) -> bool:
        """Scroll to the heading whose anchor this is."""
        for _level, heading in guide.headings(self.page):
            if guide.slug(heading) == anchor:
                self.browser.moveCursor(QTextCursor.MoveOperation.Start)
                plain = heading.replace("`", "").replace("*", "")
                return bool(self.browser.find(plain))
        return False

    def follow(self, url: QUrl) -> None:
        target = url.toString()
        if url.scheme() in ("http", "https", "mailto"):
            QDesktopServices.openUrl(url)
            return
        if url.isLocalFile():  # Qt resolved it against the page's folder already
            path = url.toLocalFile()
            try:
                page = str(guide.Path(path).resolve().relative_to(guide.ROOT).as_posix())
            except ValueError:
                return
            self.show_page(page, url.fragment())
            return
        try:
            page, anchor = guide.resolve(self.page, target)
        except guide.HelpError:
            return
        self.show_page(page, anchor)

    def go_back(self) -> None:
        if self.history:
            self.show_page(self.history.pop(), remember=False)
        self.back.setEnabled(bool(self.history))

    def _chosen(self, item, _previous=None) -> None:
        page = item.data(0, PAGE) if item is not None else None
        if page:
            self.show_page(page)

    # ------------------------------------------------------------------ search
    def search(self, words: str) -> int:
        found = guide.search(words)
        if not words.strip():
            return 0
        lines = [f"# Search: {words.strip()}", ""]
        if not found:
            lines.append(
                "Nothing in the guide has all of those words. Try one word, or press Ctrl+K "
                "in the main window to search the tools by name."
            )
        for page, title, line in found:
            lines += [f"- [{title}]({page})  ", f"  {line}"]
        if self.page:
            self.history.append(self.page)
            self.back.setEnabled(True)
        self.page = ""
        self.browser.document().setBaseUrl(QUrl.fromLocalFile(str(guide.ROOT) + "/"))
        self.browser.setMarkdown("\n".join(lines))
        self.setWindowTitle("User Guide: search")
        return len(found)
