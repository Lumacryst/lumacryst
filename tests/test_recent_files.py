"""Recent files and a second window (A08)."""

from __future__ import annotations

from pathlib import Path

import pytest

from lumacryst.core import recent


@pytest.fixture(autouse=True)
def own_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Never touch the real settings file."""
    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path / "config"))
    recent.clear()
    yield


def test_newest_first_and_no_duplicates(tmp_path: Path) -> None:
    first, second = tmp_path / "a.cif", tmp_path / "b.xyz"
    first.write_text("")
    second.write_text("")
    recent.remember(first)
    recent.remember(second)
    recent.remember(first)  # opened again: it moves to the top, it does not appear twice
    found = recent.entries()
    assert [r.path for r in found] == [first, second]
    assert all(r.exists for r in found)


def test_the_list_is_capped() -> None:
    for k in range(recent.LIMIT + 5):
        recent.remember(f"/tmp/file{k}.cif")
    assert len(recent.entries()) == recent.LIMIT
    assert recent.entries()[0].path.name == f"file{recent.LIMIT + 4}.cif"


def test_a_missing_file_is_kept_but_marked(tmp_path: Path) -> None:
    """entries() marks a missing file; prune() is what drops it."""
    gone = tmp_path / "unmounted.cif"
    recent.remember(gone)
    (entry,) = recent.entries()
    assert entry.path == gone
    assert not entry.exists


def test_prune_forgets_files_that_are_gone(tmp_path: Path) -> None:
    here = tmp_path / "here.cif"
    here.write_text("")
    recent.remember(tmp_path / "moved.cif")
    recent.remember(here)
    assert recent.prune() == [tmp_path / "moved.cif"]
    assert [r.path for r in recent.entries()] == [here]


def test_forget_and_clear(tmp_path: Path) -> None:
    recent.remember(tmp_path / "a.cif")
    recent.remember(tmp_path / "b.cif")
    recent.forget(tmp_path / "a.cif")
    assert [r.path.name for r in recent.entries()] == ["b.cif"]
    recent.clear()
    assert recent.entries() == []


def test_the_label_names_the_folder(tmp_path: Path) -> None:
    recent.remember(tmp_path / "run" / "POSCAR")
    (entry,) = recent.entries()
    assert entry.label.startswith("POSCAR")
    assert "run" in entry.label


def test_rubbish_in_the_settings_file_is_ignored() -> None:
    from lumacryst.core import settings

    settings.set(recent.KEY, ["/tmp/ok.cif", 17, None, {"not": "a path"}])
    assert [r.path.name for r in recent.entries()] == ["ok.cif"]


# ----------------------------------------------------------------- the GUI side
pytest.importorskip("PySide6")


@pytest.fixture
def qt_window():
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_opening_a_file_fills_the_recent_menu(tmp_path: Path, qt_window) -> None:
    from ase.build import bulk
    from ase.io import write

    path = tmp_path / "nacl.cif"
    write(path, bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert qt_window.open_file(path)
    labels = [a.text() for a in qt_window.recent_menu.actions() if a.text()]
    assert any("nacl.cif" in text for text in labels)
    assert "Clear List" in labels


def test_a_recent_file_that_has_gone_is_dropped(tmp_path: Path, qt_window) -> None:
    missing = tmp_path / "vanished.cif"
    recent.remember(missing)
    qt_window._fill_recent_menu()  # deleted or moved: it leaves the list (21 Dec)
    assert not any("vanished" in a.text() for a in qt_window.recent_menu.actions())
    assert recent.entries() == []


def test_clearing_the_list_empties_the_menu(tmp_path: Path, qt_window) -> None:
    recent.remember(tmp_path / "a.cif")
    qt_window._fill_recent_menu()
    qt_window._clear_recent()
    assert [a.text() for a in qt_window.recent_menu.actions()] == ["No recent files"]


def test_a_second_window_is_independent(qt_window) -> None:
    from lumacryst.gui.main_window import MainWindow

    before = len(MainWindow._windows)
    second = qt_window.new_window()
    try:
        assert second is not qt_window
        assert len(MainWindow._windows) == before + 1
        assert second.document is None  # its own tabs, not a view of the first window's
        assert second.canvas is not qt_window.canvas
    finally:
        second.close()
    assert len(MainWindow._windows) == before
