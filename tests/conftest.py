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
