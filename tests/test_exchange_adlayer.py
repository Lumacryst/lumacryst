"""Exchange constants (L04) and the adlayer search (D12)."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, fcc100

from lumacryst.analysis import adlayer_search as search
from lumacryst.analysis import exchange as ex
from lumacryst.analysis.genetic import GeneticSettings
from lumacryst.core.data import Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "validation"))
DATA = Path(__file__).parent / "data" / "vasp"


def nio_configurations():
    import exchange_adlayer as checks

    return checks.configurations(Structure.from_ase(bulk("NiO", "rocksalt", a=4.17)), "Ni")


# ------------------------------------------------------------------ L04
def test_neighbour_counts_and_fit():
    configs = nio_configurations()
    assert [c.label for c in configs] == ["ferromagnet", "Type I (fcc)", "Type II (fcc)"]
    distances = ex.shell_distances(configs[0], 2)
    assert distances == pytest.approx([4.17 / np.sqrt(2), 4.17])
    sums, counts = ex.correlations(configs[1], distances)
    assert sums.tolist() == [-2.0, 3.0] and counts.tolist() == [6.0, 3.0]
    for c in configs:
        c.energy = ex.model_energy(c, distances, [-0.002, -0.019], -5.0)
    result = ex.fit(configs, 2, spin=1.0)
    assert result.constants == pytest.approx([-0.002, -0.019])
    assert result.e0 == pytest.approx(-5.0) and result.rms < 1e-10
    assert result.neighbours == [12.0, 6.0] and result.spread is None
    text = result.summary()
    assert "antiferromagnetic" in text and "J/S²" in text and "as many arrangements" in text
    assert result.mean_field_temperature() < 0
    one = ex.fit(configs, 1)  # one shell cannot describe two: said in the notes
    assert one.spread is not None and "not well described" in one.summary()


def test_fit_refuses_what_it_cannot_do():
    configs = nio_configurations()
    with pytest.raises(ex.ExchangeError, match="at least 3"):
        ex.fit(configs[:2], 2)
    with pytest.raises(ex.ExchangeError, match="cannot tell"):
        ex.fit([configs[0]] * 3, 2)
    with pytest.raises(ex.ExchangeError, match="at least one shell"):
        ex.fit(configs, 0)
    plain = bulk("NiO", "rocksalt", a=4.17)
    with pytest.raises(ex.ExchangeError, match="no magnetic atoms"):
        ex.fit([ex.Configuration(plain, np.zeros(2), 0.0, "x"), *configs[:2]], 1)
    other = bulk("NiO", "rocksalt", a=4.6)
    odd = ex.Configuration(other, np.array([2.0, 0.0]), 0.0, "stretched")
    with pytest.raises(ex.ExchangeError, match="same crystal"):
        ex.fit([configs[0], configs[1], odd], 1)
    weak = ex.Configuration(configs[1].atoms, np.asarray(configs[1].moments) * 0.6, -1.0, "w")
    noted = ex.fit([configs[0], weak, configs[2]], 1)
    assert "moments differ" in noted.summary()


def test_read_run_from_vasp_output(tmp_path):
    run = ex.read_run(DATA / "fe_monomer" / "OUTCAR.gz")
    assert run.label == "fe_monomer" and len(run.moments) == len(run.atoms)
    assert np.isfinite(run.energy)
    with pytest.raises(ex.ExchangeError, match="no OUTCAR"):
        ex.read_run(tmp_path)
    with pytest.raises(ex.ExchangeError, match="non-collinear"):
        ex.read_run(DATA / "nio_soc" / "OUTCAR.gz")
    with pytest.raises(ex.ExchangeError):
        ex.read_runs([DATA / "si_bands" / "vasprun.xml.gz"])


# ------------------------------------------------------------------ D12
@pytest.fixture(scope="module")
def surface():
    slab = fcc100("Cu", (3, 3, 3), vacuum=8.0)
    return slab, search.candidate_sites(Structure.from_ase(slab), ("4fold", "bridge"))


def test_search_finds_a_low_arrangement(surface):
    slab, sites = surface
    assert len(sites) == 27
    settings = GeneticSettings(population=10, generations=12, seed=1)
    seen = []
    result = search.search(slab, sites, "O", 3, settings, minimum=1.5,
                           progress=lambda *a: seen.append(a))  # fmt: skip
    assert len(result.best) == 3 and len(seen) == 12 and result.evaluated > 10
    assert result.energy <= result.first <= result.worst
    assert result.kinds() == {"4-fold hollow": 3} and "3 × 4-fold hollow" in result.summary()
    assert search.search(slab, sites, "O", 3, settings, minimum=1.5).best == result.best
    index = np.array(result.best)
    apart = search._distances(sites, slab)[np.ix_(index, index)][np.triu_indices(3, 1)]
    assert apart.min() >= 1.5
    assert len(result.placements()) == 3 and result.start_energy == result.first
    with pytest.raises(search.GeneticCancelled) as stopped:
        search.search(slab, sites, "O", 3, settings, minimum=1.5, cancelled=lambda: True)
    assert stopped.value.result.evaluated > 0


def test_search_refuses_what_cannot_be_arranged(surface):
    slab, sites = surface
    small = GeneticSettings(population=6, generations=2)
    for count, minimum in ((0, 0.0), (27, 0.0), (20, 3.0)):
        with pytest.raises(search.GeneticError):
            search.search(slab, sites, "O", count, small, minimum=minimum)
    with pytest.raises(search.GeneticError, match="not an adsorbate"):
        search.search(slab, sites, "Xx", 2, small)
    with pytest.raises(search.GeneticError, match="population"):
        search.search(slab, sites, "O", 2, GeneticSettings(population=2))
    with pytest.raises(search.GeneticError, match="no adsorption sites"):
        search.candidate_sites(Structure.from_ase(slab), ("fcc",))


# ------------------------------------------------------------------ the window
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
    win.resize(900, 650)
    win.show()
    app.processEvents()
    yield win
    win.close()


def test_adlayer_window_searches_and_places(window, monkeypatch):
    from lumacryst.gui import loader

    monkeypatch.setattr(loader, "run_in_background",
                        lambda _parent, work, *_a, **_k: (work(lambda *a: None), None))  # fmt: skip
    assert window.build_new("surface", surface="fcc100", symbol="Cu", size=(3, 3, 3), vacuum=16.0)
    assert window.actions["surface.adlayer_search"].isEnabled()
    w = window.show_adlayer_search()
    assert w.species.currentData() == "O" and not w.apply.isEnabled()
    w.population.setValue(6)
    w.generations.setValue(3)
    w.kinds.setCurrentIndex(1)
    n = len(window.data.structure)
    result = w.compute()
    assert result is not None and len(result.best) == 2 and w.apply.isEnabled()
    assert "Best arrangement of 2 O" in w.summary.toPlainText()
    assert w.apply_best() and len(window.data.structure) == n + 2
    w.count.setValue(400)
    assert w.compute() is None and "leaves nothing" in w.summary.toPlainText()
    w.close()


def test_exchange_window(window, tmp_path):
    from lumacryst.gui.exchange_window import ExchangeWindow

    assert window.actions["elec.exchange"].isEnabled()
    w = window.show_exchange()
    assert isinstance(w, ExchangeWindow) and window.show_exchange() is w
    assert w.refresh() is None and "at least two" in w.summary.toPlainText()
    w.add(DATA)  # every run folder inside
    assert w.folders.count() >= 3
    assert w.refresh() is None and w.summary.toPlainText()  # they are not one crystal
    w.folders.setCurrentRow(0)
    w.remove_selected()
    (tmp_path / "empty").mkdir()
    before = w.folders.count()
    w.add(tmp_path)
    assert w.folders.count() == before
    w.close()
