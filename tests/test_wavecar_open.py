"""A WAVECAR opened like any other file (F10)."""

import os

import pytest
from ase.build import bulk
from ase.io import write

from lumacryst.io.readers import is_wavecar, structure_beside


def test_wavecars_are_known_by_name():
    for name in ("WAVECAR", "WAVECAR.run2", "run2.WAVECAR", "path/to/wavecar"):
        assert is_wavecar(name)
    for name in ("CONTCAR", "waves.xyz", "CHGCAR"):
        assert not is_wavecar(name)


def test_the_structure_of_the_same_run_is_found(tmp_path):
    wavecar = tmp_path / "WAVECAR"
    wavecar.write_bytes(b"\0" * 16)
    assert structure_beside(wavecar) is None
    write(tmp_path / "POSCAR", bulk("Si"), format="vasp")
    assert structure_beside(wavecar) == tmp_path / "POSCAR"
    write(tmp_path / "CONTCAR", bulk("Si"), format="vasp")
    assert structure_beside(wavecar) == tmp_path / "CONTCAR"  # the relaxed one first
    (tmp_path / "CONTCAR").write_text("")  # an empty CONTCAR is a run that never finished
    assert structure_beside(wavecar) == tmp_path / "POSCAR"
    decorated = tmp_path / "WAVECAR.hse"
    decorated.write_bytes(b"\0" * 16)
    write(tmp_path / "POSCAR.hse", bulk("Ge"), format="vasp")
    assert structure_beside(decorated) == tmp_path / "POSCAR.hse"


@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pygfx")
    wgpu = pytest.importorskip("wgpu")
    try:
        if wgpu.gpu.request_adapter_sync() is None:
            pytest.skip("no GPU adapter")
    except Exception:
        pytest.skip("no GPU adapter")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_opening_a_wavecar_opens_its_structure_and_the_dialog(window, tmp_path, monkeypatch):
    from lumacryst.gui.electronic_extras import WavefunctionWindow

    shown = []
    monkeypatch.setattr(WavefunctionWindow, "exec",
                        lambda self: shown.append(self.wavecar.text()) or 0)  # fmt: skip
    lonely = tmp_path / "alone" / "WAVECAR"
    lonely.parent.mkdir()
    lonely.write_bytes(b"\0" * 16)
    tabs = window.tabs.count() if hasattr(window, "tabs") else None
    assert window.open_file(lonely) is False and not shown  # was: "Could not guess file type"

    run = tmp_path / "run"
    run.mkdir()
    write(run / "CONTCAR", bulk("Si"), format="vasp")
    wavecar = run / "WAVECAR"
    wavecar.write_bytes(b"\0" * 16)  # not a real one: the dialog says so, nothing raises
    assert window.open_file(wavecar) is True
    assert shown == [str(wavecar)]
    assert window.data.structure.formula.startswith("Si")
    if tabs is not None:
        assert window.tabs.count() == tabs + 1
    # with that run already open, the same file does not open a second tab
    assert window.open_file(wavecar) is True and len(shown) == 2
    if tabs is not None:
        assert window.tabs.count() == tabs + 1
    assert window.open_file(tmp_path / "missing" / "WAVECAR") is False
