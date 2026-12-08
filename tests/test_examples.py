"""The examples folder: every script runs, and the structure files are current.

An example that has stopped working is worse than none: it is the first thing a new
user tries. So each script is run here, in a process of its own, as a user would."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
SCRIPTS = sorted(EXAMPLES.glob("[0-9]*.py"))


def test_there_are_examples_and_the_readme_lists_them():
    assert len(SCRIPTS) >= 6
    readme = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    for script in [*SCRIPTS, *EXAMPLES.glob("[0-9]*.sh")]:
        assert f"`{script.name}`" in readme, f"{script.name} is not in examples/README.md"


def test_the_structure_files_are_what_the_gallery_builds():
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "examples.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_an_example_runs_and_writes_something(script, tmp_path):
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=script.parent,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert any(tmp_path.iterdir()), "the example wrote nothing"


def test_batch_conversion_makes_its_output_folder(tmp_path):
    """Found by the command-line example: a folder that did not exist yet made
    every file fail."""
    from lumacryst.io.writers import convert_files

    rows = convert_files(
        [EXAMPLES / "structures" / "NaCl.cif"], "extxyz", directory=tmp_path / "new" / "folder"
    )
    assert rows[0].error == "" and rows[0].output.is_file()
