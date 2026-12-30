"""The buttons inside the windows on a polycrystal of 19,000 atoms (30 Dec): each was pressed
and timed. Some ran out of memory, some held the window for half a minute."""

from __future__ import annotations

import time

import numpy as np
import pytest
from ase.build import bulk

from lumacryst.core.cancel import Cancelled, reporting


def _alloy(n: int, a: float = 3.6, seed: int = 0):
    atoms = bulk("Cu", cubic=True, a=a) * (n, n, n)
    atoms.rattle(0.08, seed=seed)
    atoms.numbers[::3] = 28
    return atoms


def test_pairs_are_counted_as_they_were_listed(monkeypatch):
    from lumacryst.analysis import md

    straight = _alloy(3)
    skewed = straight.copy()
    skew = np.array([[0, 0, 0], [2.0, 0, 0], [1.0, -2.0, 0]])
    skewed.set_cell(skewed.cell.array + skew, scale_atoms=True)
    for atoms in (straight, skewed):
        monkeypatch.setattr(md, "COUNT_FROM", 10**9)
        listed = md.rdf([atoms, atoms], 9.0, 300)
        monkeypatch.setattr(md, "COUNT_FROM", 0)
        counted = md.rdf([atoms, atoms], 9.0, 300)
        assert set(listed.g) == set(counted.g)
        for key in listed.g:
            assert np.allclose(listed.g[key], counted.g[key], rtol=1e-12)
            assert np.allclose(listed.coordination[key], counted.coordination[key], rtol=1e-12)


def test_the_shortest_distances_of_a_large_crystal():
    from lumacryst.builders.path import _closest
    from lumacryst.builders.polycrystal import _nearest_neighbour

    big = _alloy(7)
    every = big.get_all_distances(mic=True)
    np.fill_diagonal(every, np.inf)
    assert _closest(big) == pytest.approx(every.min())
    assert _nearest_neighbour(big) == pytest.approx(every.min())


@pytest.mark.parametrize("what", ["rings", "pores", "rdf", "structure factor"])
def test_an_analysis_can_be_stopped(what):
    from lumacryst.analysis import md, pores, rings, structure_factor

    atoms = _alloy(3)
    work = {
        "rings": lambda: rings.ring_statistics(atoms, 5, cutoff=2.9),
        "pores": lambda: pores.scan(atoms, spacing=0.5),
        "rdf": lambda: md.rdf([atoms] * 5, 6.0, 50),
        "structure factor": lambda: structure_factor.structure_factor([atoms], 6.0),
    }[what]
    heard = []

    def report(done, total, text=""):
        heard.append((done, total, text))
        if len(heard) > 2:
            raise Cancelled

    with pytest.raises(Cancelled), reporting(report):
        work()
    assert all(total >= done for done, total, _t in heard) and heard[0][2]
    work()  # and without anyone listening it just runs


def test_what_makes_no_sense_at_this_size_says_so():
    from lumacryst.analysis.phonons import PhononError, setup
    from lumacryst.builders.deform import DeformError, roll
    from lumacryst.builders.hydrogen_diffusion import HydrogenError, plan
    from lumacryst.builders.training_set import TrainingSetError, generate

    big = bulk("Cu", cubic=True) * (12, 12, 12)
    start = time.perf_counter()
    with pytest.raises(PhononError, match="unit cell"):
        setup(big)
    with pytest.raises(TrainingSetError, match="unit cell"):
        generate(big)
    with pytest.raises(HydrogenError, match="unit cell"):
        plan(big, [700, 800, 900])
    with pytest.raises(DeformError, match="too thick"):
        roll(big)
    assert time.perf_counter() - start < 5


@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.show()
    app.processEvents()
    yield win
    win.close()
    app.processEvents()


def test_a_heavy_analysis_leaves_the_window_alive(window):
    from PySide6.QtCore import QThread, QTimer

    from lumacryst.gui.background import HEAVY, heavy

    beats, where, waiting = [], [], [True]

    def work():
        where.append(QThread.currentThread())
        until = time.perf_counter() + 30
        while waiting and len(beats) < 4 and time.perf_counter() < until:
            time.sleep(0.02)
        return "done"

    timer = QTimer()
    timer.timeout.connect(lambda: beats.append(1))
    timer.start(10)
    assert heavy(window, "Work", work, HEAVY + 1) == "done"
    assert len(beats) > 3  # the window went on answering while it was computed
    waiting.clear()
    assert heavy(window, "Work", work, 10) == "done"
    timer.stop()
    assert where[0] is not window.thread() and where[1] is window.thread()


def test_a_stopped_analysis_says_so(window, monkeypatch):
    from lumacryst.gui import background

    window.show_atoms(_alloy(3), "alloy")
    sf = window.show_structure_factor()
    monkeypatch.setattr(background, "HEAVY", 10)
    asked = []

    def stopped(owner, label, work):
        asked.append(label)
        raise background.Stopped("stopped after 1 of 3")

    monkeypatch.setattr(background, "run_files", stopped)
    assert not sf.compute()
    assert asked == ["Structure factor"] and "stopped" in sf.summary.toPlainText()
