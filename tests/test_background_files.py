"""R62: the windows that write or read many folders do it off the window's thread."""

import time
from itertools import pairwise

import pytest
from ase.build import bulk

from lumacryst.core.cancel import Cancelled, reporting, tracked
from lumacryst.core.data import DataCollection, Structure


def nickel():
    return Structure.from_ase(bulk("Ni", "fcc", a=3.52, cubic=True))


# ------------------------------------------------------------------------ the loop
def test_a_tracked_loop_reports_each_item_and_only_the_outer_one_counts():
    seen = []
    assert list(tracked([1, 2])) == [1, 2]  # nobody listens: a plain loop
    with reporting(lambda *at: seen.append(at)):
        for _folder in tracked("ab", lambda f: f"run {f}"):
            list(tracked(range(3)))
    # the inner loop repeats where the outer one is, so it can be stopped too
    assert sorted(set(seen)) == [(0, 2, "run a"), (1, 2, "run b"), (2, 2, "")]
    assert len(seen) == 3 + 2 * 3
    seen.clear()
    list(tracked([1]))
    assert seen == []  # closed again


def test_a_stop_as_a_folder_is_finished_counts_that_folder():
    done, last, stop = [], [], []

    def report(at, *_):
        last.append(at)
        if stop:
            raise Cancelled

    with reporting(report), pytest.raises(Cancelled):
        for folder in tracked(range(7)):
            for _file in tracked([0]):
                done.append(folder)
                if folder == 2:
                    stop.append(True)  # pressed while the third is being written
    assert len(done) == 3 and last[-1] == 3


def test_a_stop_inside_an_inner_loop_ends_both():
    done, calls = [], []

    def report(*at):
        calls.append(at)
        if len(calls) == 4:
            raise Cancelled

    with reporting(report), pytest.raises(Cancelled):
        for a in tracked([1, 2]):
            for b in tracked([1, 2, 3]):
                done.append((a, b))
    assert done == [(1, 1), (1, 2)]


# --------------------------------------------------------------------- the writers
def test_the_writers_read_each_potcar_once_and_report_every_folder(tmp_path, monkeypatch):
    from fake_potcars import make_library
    from lumacryst.io import constant_potential, elastic, eos
    from lumacryst.io import potcar as pot
    from lumacryst.io.vasp_inputs import VaspSettings

    library = pot.PotcarLibrary(make_library(tmp_path / "potcars"))
    reads, real = [], pot.potcar_text
    monkeypatch.setattr(pot, "potcar_text", lambda *a: (reads.append(a), real(*a))[1])
    settings = VaspSettings(task="static")
    crystal = nickel()
    jobs = {
        "eos": (lambda out: eos.write_strained_inputs(crystal, out, settings, library), 7),
        "elastic": (lambda out: elastic.write_deformed_inputs(crystal, out, settings, library), 25),
        "series": (lambda out: constant_potential.write_vasp(
            crystal, [-0.1, 0.0, 0.1], out, library=library).folders, 3),
    }  # fmt: skip
    for name, (write, n) in jobs.items():
        reads.clear()
        seen = []
        with reporting(lambda *at, seen=seen: seen.append(at)):
            written = write(tmp_path / name)
        assert len(reads) == 1, (name, len(reads))  # not once a folder
        assert max(seen)[:2] == (n, n), (name, max(seen))
        assert all((folder / "POTCAR").is_file() for folder in written)


# --------------------------------------------------------------------- the window
@pytest.fixture
def slow(monkeypatch):
    """A share where every folder takes a while."""
    from lumacryst.io import vasp_inputs

    real = vasp_inputs.write_inputs

    def write_inputs(*args, **kwargs):
        time.sleep(0.25)
        return real(*args, **kwargs)

    monkeypatch.setattr(vasp_inputs, "write_inputs", write_inputs)


@pytest.fixture
def eos_window():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from lumacryst.gui.eos_window import EosWindow

    app = QApplication.instance() or QApplication([])
    win = EosWindow()
    win.set_data(DataCollection(structure=nickel()))
    win.show()
    yield win
    win.close()
    app.processEvents()


def _every(ms, call):
    from PySide6.QtCore import QTimer

    timer = QTimer()
    timer.timeout.connect(call)
    timer.start(ms)
    return timer


def test_the_window_keeps_drawing_while_the_inputs_are_written(eos_window, slow, tmp_path):
    ticks = []
    timer = _every(10, lambda: ticks.append((time.monotonic(), eos_window.isEnabled())))
    written = eos_window.write_inputs(tmp_path)
    timer.stop()
    assert len(written) == 7 and "Wrote 7 folders" in eos_window.summary.text()
    gaps = [b[0] - a[0] for a, b in pairwise(ticks)]
    assert len(ticks) > 40 and max(gaps) < 1.0  # it took 1.75 s
    assert not any(enabled for _, enabled in ticks[1:-1])  # nothing starts twice
    assert eos_window.isEnabled()


def test_stop_ends_after_the_folder_being_written_and_says_so(eos_window, slow, tmp_path):
    from PySide6.QtWidgets import QProgressDialog, QPushButton

    texts = []

    def press():
        for box in eos_window.findChildren(QProgressDialog):
            if box.isVisible() and box.value() >= 2:
                texts.append(box.labelText())
                box.findChild(QPushButton).click()

    timer = _every(10, press)
    assert eos_window.write_inputs(tmp_path) == []
    timer.stop()
    done = len(list(tmp_path.glob("V_*/README.txt")))
    assert 2 <= done < 7
    assert f"stopped after {done} of 7" in eos_window.summary.text()
    assert texts and texts[0].startswith("Writing the inputs: V_")


def test_an_error_in_the_work_reaches_the_window(eos_window, monkeypatch, tmp_path):
    from lumacryst.io import vasp_inputs

    def broken(*_args, **_kwargs):
        raise OSError("the share went away")

    monkeypatch.setattr(vasp_inputs, "write_inputs", broken)
    assert eos_window.write_inputs(tmp_path) == []
    assert "the share went away" in eos_window.summary.text()


def test_closing_the_window_stops_the_work_first(eos_window, slow, tmp_path):
    timer = _every(300, eos_window.close)
    assert eos_window.write_inputs(tmp_path) == []
    timer.stop()
    assert "stopped after" in eos_window.summary.text()
