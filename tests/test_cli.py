import json
import logging

import pytest

import lumacryst
from lumacryst.cli.main import main
from lumacryst.core import logging as lc_logging


@pytest.fixture(autouse=True)
def _isolated_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(lc_logging, "log_dir", lambda: tmp_path)
    yield
    logger = logging.getLogger("lumacryst")
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert lumacryst.__version__ in capsys.readouterr().out


def test_no_args_prints_help(capsys):
    assert main([]) == 0
    assert "usage: lumacryst" in capsys.readouterr().out


def test_info_json(capsys):
    assert main(["info", "--json", "--no-gpu"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["lumacryst_version"] == lumacryst.__version__


def test_report_bug_prints_link(capsys):
    assert main(["report-bug", "--no-gpu", "--no-open", "--title", "Test"]) == 0
    out = capsys.readouterr().out
    assert "https://github.com/Lumacryst/lumacryst/issues/new?" in out


def test_logs_are_written(tmp_path):
    path = lc_logging.setup_logging()
    logging.getLogger("lumacryst.test").info("hello log")
    for h in logging.getLogger("lumacryst").handlers:
        h.flush()
    assert path.parent == tmp_path
    assert any("hello log" in line for line in lc_logging.recent_log_lines())
