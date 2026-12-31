"""Add-ons whose requirements exist only as source (the owner's MACE install on Windows,
31 Dec 2026: python-hostlist could not be prepared, and pip did not say why)."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from lumacryst.core import addon_install, child


def test_pip_takes_the_empty_stand_in(tmp_path):
    """With real pip and no index: the stand-in satisfies the requirement."""
    stand_ins = addon_install.placeholders(tmp_path)
    report = tmp_path / "report.json"
    command = addon_install.resolve_command(
        ["python-hostlist"], str(stand_ins), str(report), None, stand_ins
    )
    run = subprocess.run([*command, "--no-index", "--ignore-installed"], capture_output=True,
                         text=True, timeout=120)  # fmt: skip
    if "No module named pip" in run.stderr:
        pytest.skip("no pip here")
    assert run.returncode == 0, run.stderr
    plan = json.loads(report.read_text(encoding="utf-8"))
    assert [i["metadata"]["version"] for i in plan["install"]] == ["0+lumacryst"]
    assert addon_install.needed(plan) == []  # and it is never installed


def test_a_real_copy_is_still_taken():
    plan = {"install": [{"metadata": {"name": "python-hostlist", "version": "2.3.0"}}]}
    assert addon_install.needed(plan) == ["python-hostlist==2.3.0"]


@pytest.mark.parametrize("body, said", [("import no_such_thing", "no_such_thing"),
                                        ("raise SystemExit(3)", "SystemExit: 3")])  # fmt: skip
def test_a_failed_build_step_reaches_the_log(tmp_path, monkeypatch, body, said):
    script, log = tmp_path / "step.py", tmp_path / "log.txt"
    script.write_text(body, encoding="utf-8")
    monkeypatch.setenv(child.LOG_ENV, str(log))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "executable", sys.executable)
    try:
        assert child._as_python(["LumaCryst.exe", str(script)]) == 3
    except ImportError:
        assert said == "no_such_thing"
    text = log.read_text(encoding="utf-8")
    assert said in text and "a step of the build failed" in text


def _source_only(tmp_path, version="1.0"):
    """A source archive whose setup.py asks for a compiled part, as CHGNet's does."""
    import io
    import tarfile

    path = tmp_path / f"chgnet-{version}.tar.gz"
    files = {
        "setup.py": "raise SystemExit('Microsoft Visual C++ 14.0 or greater is required')",
        "pyproject.toml": f"[project]\nname = 'chgnet'\nversion = '{version}'\n",
        "chgnet/__init__.py": "",
    }
    with tarfile.open(path, "w:gz") as archive:
        for name, text in files.items():
            info = tarfile.TarInfo(f"chgnet-{version}/{name}")
            info.size = len(text)
            archive.addfile(info, io.BytesIO(text.encode()))
    return path


READY = "chgnet-1.0-cp312-cp312-win_amd64.whl"


@pytest.mark.parametrize("ending, plain", [("chgnet-1.0.tar.gz", True), (READY, False)])
def test_chgnet_is_installed_without_its_compiled_part(tmp_path, ending, plain):
    """The owner's CHGNet install on Windows, 31 Dec 2026: no C++ compiler."""
    import shutil
    from pathlib import Path

    archive = _source_only(tmp_path)
    limits = tmp_path / "limits.txt"
    limits.write_text("", encoding="utf-8")
    asked = []

    def run(command):
        if "--report" in command:
            item = {"metadata": {"name": "chgnet", "version": "1.0"},
                    "download_info": {"url": f"https://files/{ending}"}}  # fmt: skip
            report = {"install": [item]}
            Path(command[command.index("--report") + 1]).write_text(json.dumps(report))
        elif "download" in command:
            shutil.copy(archive, command[command.index("--dest") + 1])
        else:
            asked.append(command[-1])
            if plain:
                setup = Path(command[-1], "setup.py").read_text(encoding="utf-8")
                assert "Visual" not in setup and "setup()" in setup
        return 0

    code = addon_install.main(["--target", str(tmp_path / "addons"), "--constraint", str(limits),
                               "chgnet"], run=run)  # fmt: skip
    assert code == 0 and len(asked) == 1
    assert (asked[0] == "chgnet==1.0") is not plain


def test_a_source_that_cannot_be_fetched_is_left_to_pip(tmp_path):
    item = "chgnet==1.0"
    got = addon_install.without_compiled_part(item, tmp_path / "a", None, lambda command: 1)
    assert got == item
