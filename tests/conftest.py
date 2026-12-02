"""Shared pytest configuration."""

import os
import sys

import pytest

_status = {"code": 0}


def pytest_sessionfinish(session, exitstatus):
    _status["code"] = int(exitstatus)


@pytest.hookimpl(trylast=True)
def pytest_unconfigure(config):
    """Dr.Jit 1.5 (Mitsuba 3.9) crashes the interpreter on exit on Windows once imported.
    After pytest has reported everything, leave without teardown so CI sees pytest's real
    exit status instead of the access violation."""
    if os.name == "nt" and "drjit" in sys.modules:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_status["code"])
