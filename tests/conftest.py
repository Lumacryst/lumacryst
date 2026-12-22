"""Shared pytest configuration."""

import os
import sys

import pytest

_status = {"code": 0}


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path_factory, monkeypatch):
    """Tests never read or write the user's real settings (POTCAR folder, ...)."""
    monkeypatch.setenv("LUMACRYST_CONFIG_DIR", str(tmp_path_factory.mktemp("config")))
    monkeypatch.setenv("LUMACRYST_CACHE_DIR", str(tmp_path_factory.mktemp("cache")))
    monkeypatch.setenv("LUMACRYST_DATA_DIR", str(tmp_path_factory.mktemp("data")))
    # and they read the window in English whatever language the machine speaks
    monkeypatch.setenv("LUMACRYST_LANGUAGE", "en")
    # and the structure never starts turning by itself in the middle of a test
    monkeypatch.setenv("LUMACRYST_SHOWCASE", "0")
    # nor do libraries load in a background thread while a test measures imports
    monkeypatch.setenv("LUMACRYST_WARMUP", "0")
    # and a view command lands at once instead of gliding there (tests/test_glide.py
    # turns gliding back on)
    monkeypatch.setenv("LUMACRYST_GLIDE", "0")
    monkeypatch.setenv("LUMACRYST_STALL_WATCH", "0")  # slow steps are expected here


@pytest.fixture(autouse=True)
def no_modal_message_boxes(monkeypatch):
    """No test may open a modal message box.

    On the offscreen platform a modal box waits forever for a click that never comes,
    so the test does not fail — it hangs, and takes the whole run with it. This has
    cost two ten-minute runs to diagnose, so the guard lives here rather than in one
    test file: every test gets it, and a test that wants to assert a box appeared can
    still patch ``QMessageBox`` itself and read its own list.

    Returns the list of boxes that would have been shown, as ``(name, args)``.
    """
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QMessageBox

    shown: list[tuple] = []
    for name in ("warning", "information", "critical", "question", "about"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, _n=name, **k: shown.append((_n, a)))
    return shown


def pytest_sessionfinish(session, exitstatus):
    _status["code"] = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Dr.Jit 1.5 (Mitsuba 3.9) crashes the interpreter on exit on Windows once imported.
    After pytest has reported everything, leave without teardown so CI sees pytest's real
    exit status instead of the access violation."""
    if os.name == "nt" and "drjit" in sys.modules:
        from lumacryst.core.exit import hard_exit

        hard_exit(_status["code"])
