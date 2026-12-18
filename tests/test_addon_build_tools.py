"""An add-on built from source says what is missing before it starts (owner's test, 17 Dec 2026).

BoltzTraP2 failed after minutes of compiling with "Python.h: No such file or
directory": Ubuntu had g++ but not python3-dev.
"""

from __future__ import annotations

import sys

import pytest

from lumacryst.core import addons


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
def linux(monkeypatch, tmp_path):
    """A Linux machine whose compiler, headers and distribution the test chooses."""
    monkeypatch.setattr(sys, "platform", "linux")
    include = tmp_path / "include"
    include.mkdir()
    monkeypatch.setattr(addons.sysconfig, "get_path", lambda name: str(include))

    def setup(*, compiler=True, headers=True, distro="ubuntu", like="debian"):
        if headers:
            (include / "Python.h").write_text("")
        monkeypatch.setattr(
            addons.shutil, "which", lambda name: "/usr/bin/g++" if compiler else None
        )
        monkeypatch.setattr(addons, "_os_release", lambda: {"ID": distro, "ID_LIKE": like})

    return setup


def test_nothing_missing_says_nothing(linux):
    linux()
    assert addons.build_tools_missing("plugin-boltztrap") == ""


def test_only_compiled_addons_are_checked(linux):
    linux(compiler=False, headers=False)
    assert addons.build_tools_missing("plugin-abtem") == ""
    assert addons.by_key("plugin-boltztrap").compiles


def test_ubuntu_without_headers_is_told_python3_dev(linux):
    linux(headers=False)
    text = addons.build_tools_missing("plugin-boltztrap")
    assert "Python.h" in text
    assert "sudo apt install python3-dev\n" in text
    assert "compiler" not in text


def test_ubuntu_without_either(linux):
    text = (linux(compiler=False, headers=False), addons.build_tools_missing("plugin-boltztrap"))[1]
    assert "sudo apt install python3-dev g++" in text
    assert "a C++ compiler and Python's header files" in text


def test_fedora_names_its_own_packages(linux):
    linux(headers=False, compiler=False, distro="fedora", like="")
    assert "sudo dnf install python3-devel gcc-c++" in addons.build_tools_missing(
        "plugin-boltztrap"
    )


def test_unknown_distribution_still_says_what(linux):
    linux(headers=False, distro="gentoo", like="")
    text = addons.build_tools_missing("plugin-boltztrap")
    assert "Python.h" in text and "package manager" in text


def test_macos_points_to_the_command_line_tools(linux, monkeypatch):
    linux(compiler=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert "xcode-select --install" in addons.build_tools_missing("plugin-boltztrap")


def test_windows_is_not_asked_for_a_compiler_on_the_path(linux, monkeypatch):
    linux(compiler=False)
    monkeypatch.setattr(sys, "platform", "win32")
    assert addons.build_tools_missing("plugin-boltztrap") == ""


def test_the_window_stops_before_asking(window, linux, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from lumacryst.gui.addons_dialog import AddonsDialog

    linux(headers=False)
    shown, started = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    dialog = AddonsDialog(window)
    monkeypatch.setattr(dialog, "start", started.append)
    rows = [a.key for a in addons.listed()]
    dialog.table.selectRow(rows.index("plugin-boltztrap"))
    dialog.install_selected()
    assert started == []
    assert shown and "python3-dev" in shown[0]


def test_an_installed_app_without_headers_says_so_in_the_list(window, monkeypatch, tmp_path):
    """The Windows installer has no Python.h: the Transport plugin was offered, and
    said it could not be built only after Install was pressed (owner, 17 Dec 2026)."""
    from lumacryst.gui.addons_dialog import AddonsDialog

    monkeypatch.setattr(addons, "into_app", lambda: True)
    monkeypatch.setattr(addons.sysconfig, "get_path", lambda name: str(tmp_path))
    assert addons.not_for_this_install("plugin-boltztrap")
    assert not addons.not_for_this_install("plugin-abtem")
    dialog = AddonsDialog(window)
    row = [a.key for a in dialog.addons].index("plugin-boltztrap")
    assert dialog.table.item(row, 1).text() == "Needs a pip install"
    dialog.table.selectRow(row)
    assert not dialog.install_button.isEnabled() and "pip" in dialog.status.text()
    (tmp_path / "Python.h").write_text("")  # a pip install with headers: offered as before
    assert not addons.not_for_this_install("plugin-boltztrap")
    dialog.close()


def test_constraints_leave_out_what_an_addon_brought(monkeypatch, tmp_path):
    """ILMlip put PyTorch 2.16 into the add-ons folder; pinned as a constraint it made
    MACE (which needs an older one) impossible to resolve."""
    target = tmp_path / "addons" / "py313"
    dist = target / "fakecompiled-1.0.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: fakecompiled\nVersion: 1.0\n")
    (dist / "RECORD").write_text("fakecompiled/_core.pyd,,\n")
    (target / "fakecompiled").mkdir()
    (target / "fakecompiled" / "_core.pyd").write_bytes(b"")
    monkeypatch.syspath_prepend(str(target))
    monkeypatch.setattr(addons, "folder", lambda: tmp_path / "elsewhere")
    assert "fakecompiled==1.0" in addons.constraints()  # an ordinary compiled package
    monkeypatch.setattr(addons, "folder", lambda: target)
    assert "fakecompiled" not in addons.constraints()
    assert "fakecompiled" not in addons.constraints(everything=True)
    assert "numpy==" in addons.constraints()  # the app's own compiled packages still are
