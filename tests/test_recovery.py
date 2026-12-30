"""Recovery of unsaved tabs after a crash (R31)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from ase.build import bulk

from lumacryst.core.data import DataCollection, Structure
from lumacryst.io import recovery
from lumacryst.pipeline.document import Document


def _document():
    doc = Document.from_data(DataCollection(structure=Structure.from_ase(bulk("Cu")),
                                            source="Cu"), "Cu")  # fmt: skip
    return doc


def test_autosave_writes_skips_and_forgets(tmp_path):
    save = recovery.Autosave(tmp_path)
    doc = _document()
    assert save.save("1", doc.state, {"frame": 0}, "Cu", token="a")
    assert not save.save("1", doc.state, {"frame": 0}, "Cu", token="a")  # unchanged
    assert save.save("1", doc.state, {"frame": 0}, "Cu", token="b")
    folder = save.folder
    manifest = json.loads((folder / recovery.MANIFEST).read_text())
    assert [t["title"] for t in manifest["tabs"]] == ["Cu"]
    assert (folder / "tab-1.lumacryst").is_file()
    assert recovery.orphans(tmp_path) == []  # this run is alive: nothing to offer
    save.forget("1")
    assert not (folder / "tab-1.lumacryst").is_file()
    save.save("2", doc.state, {}, "Cu again")
    save.close()
    assert not folder.exists()


def test_a_crashed_run_is_offered_back(tmp_path):
    script = (
        "import os, sys\n"
        "from ase.build import bulk\n"
        "from lumacryst.core.data import DataCollection, Structure\n"
        "from lumacryst.io import recovery\n"
        "from lumacryst.pipeline.document import Document\n"
        "doc = Document.from_data(DataCollection(structure=Structure.from_ase(bulk('Ni')),"
        " source='Ni'), 'Ni')\n"
        "save = recovery.Autosave(__import__('pathlib').Path(sys.argv[1]))\n"
        "save.save('7', doc.state, {}, 'Nickel', project_path='/x/ni.lumacryst')\n"
        "os._exit(3)\n"  # a crash: no close, no clean-up
    )
    run = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True,
                         text=True, timeout=120, env=dict(os.environ))  # fmt: skip
    assert run.returncode == 3, run.stderr
    found = recovery.orphans(tmp_path)
    assert len(found) == 1 and [e.title for e in found[0].entries] == ["Nickel"]
    assert found[0].entries[0].project_path == "/x/ni.lumacryst"
    from lumacryst.io import project

    assert project.load(found[0].path(found[0].entries[0])).state is not None
    recovery.discard(found[0])
    assert recovery.orphans(tmp_path) == []


def test_empty_leftovers_are_cleared(tmp_path):
    (tmp_path / "20260101-000000-1-0001").mkdir()
    assert recovery.orphans(tmp_path) == []
    assert not any(tmp_path.iterdir())


def _crashed(tmp_path):
    save = recovery.Autosave(tmp_path)
    save.save("4", _document().state, {}, "Cu")
    recovery._unlock(save._handle)
    save._handle.close()
    return save.folder


def test_a_damaged_list_of_tabs_does_not_cost_the_tabs(tmp_path):
    from lumacryst.io import project

    folder = _crashed(tmp_path)
    (folder / "tab-4.part.lumacryst").write_bytes(b"half")
    for damage in ("", "[]", '{"tabs": [{"new": 1}]}', None):
        if damage is None:
            (folder / recovery.MANIFEST).unlink()
        else:
            (folder / recovery.MANIFEST).write_text(damage)
        found = recovery.orphans(tmp_path)
        assert len(found) == 1 and [e.file for e in found[0].entries] == ["tab-4.lumacryst"]
        assert project.load(found[0].path(found[0].entries[0])).state is not None


def test_a_list_that_cannot_be_read_now_is_left_for_later(tmp_path, monkeypatch):
    from pathlib import Path

    folder = _crashed(tmp_path)
    read = Path.read_text

    def held(self, *args, **kwargs):
        if self.name == recovery.MANIFEST:
            raise PermissionError("in use by another program")
        return read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", held)
    assert recovery.orphans(tmp_path) == []
    monkeypatch.undo()
    assert folder.is_dir()
    assert [e.title for e in recovery.orphans(tmp_path)[0].entries] == ["Cu"]
