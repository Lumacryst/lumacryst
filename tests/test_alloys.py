"""Special quasirandom structures and ordering enumeration (B09, B10).

These wrap icet, so what is tested is the wrapper: that it asks for the right thing,
reports truthfully, is reproducible, and says plainly when icet is not installed.
The physics is checked in ``validation/alloys.py``.
"""

from __future__ import annotations

import pytest
from ase.build import bulk

from lumacryst.builders.alloys import AlloyError, orderings, sqs
from lumacryst.core.data import Structure

icet = pytest.importorskip("icet")


@pytest.fixture
def fcc():
    return Structure.from_ase(bulk("Au", "fcc", a=4.08))


def test_an_sqs_has_the_composition_asked_for(fcc):
    atoms, report = sqs(fcc, ("Au", "Pd"), {"Au": 0.5, "Pd": 0.5}, max_size=8, steps=500)
    symbols = atoms.get_chemical_symbols()
    assert symbols.count("Au") == symbols.count("Pd")
    assert report.achieved["Au"] == pytest.approx(0.5)
    assert report.atoms == len(atoms)


def test_the_same_seed_gives_the_same_sqs(fcc):
    """icet anneals with its own random stream, so the seed has to reach it."""
    one, _ = sqs(fcc, ("Au", "Pd"), max_size=8, steps=400, seed=5)
    two, _ = sqs(fcc, ("Au", "Pd"), max_size=8, steps=400, seed=5)
    assert one.get_chemical_symbols() == two.get_chemical_symbols()


def test_the_report_counts_the_orbits_that_came_out_random(fcc):
    _atoms, report = sqs(fcc, ("Au", "Pd"), max_size=16, steps=2000, seed=0)
    assert 0 <= report.matched <= len(report.deviations)
    assert report.mean <= report.worst
    assert f"{report.matched} of {len(report.deviations)} orbits" in report.text()


def test_a_concentration_the_cell_cannot_hold_is_said_so(fcc):
    _atoms, report = sqs(fcc, ("Au", "Pd"), {"Au": 0.5, "Pd": 0.5}, max_size=3, steps=200)
    if report.achieved["Au"] != pytest.approx(0.5):
        assert any("whole number of atoms" in n for n in report.notes)


def test_an_alloy_needs_two_different_elements(fcc):
    with pytest.raises(AlloyError, match="at least two elements"):
        sqs(fcc, ("Au",))
    with pytest.raises(AlloyError, match="must differ"):
        sqs(fcc, ("Au", "Au"))
    with pytest.raises(AlloyError, match="no concentration given"):
        sqs(fcc, ("Au", "Pd"), {"Au": 1.0})


def test_a_cell_too_large_to_anneal_is_refused_up_front(fcc):
    with pytest.raises(AlloyError, match="reasonable time"):
        sqs(fcc, ("Au", "Pd"), max_size=10_000)


def test_orderings_are_enumerated_by_cell_size(fcc):
    found, report = orderings(fcc, ("Au", "Pd"), sizes=(1, 2))
    assert found and report.found == len(found)
    assert {len(a) for a in found} <= {1, 2}
    assert report.complete


def test_an_enumeration_stops_at_its_limit_and_says_so(fcc):
    _found, report = orderings(fcc, ("Au", "Pd"), sizes=(1, 2, 3, 4), limit=3)
    assert not report.complete
    assert "there are more" in report.text()


def test_a_concentration_restriction_is_passed_through(fcc):
    found, _ = orderings(
        fcc, ("Au", "Pd"), sizes=(4,), concentration_restrictions={"Au": (0.4, 0.6)}
    )
    for atoms in found:
        fraction = atoms.get_chemical_symbols().count("Au") / len(atoms)
        assert 0.4 - 1e-9 <= fraction <= 0.6 + 1e-9


def test_a_missing_icet_is_explained_rather_than_a_traceback(fcc, monkeypatch):
    import builtins

    real = builtins.__import__

    def no_icet(name, *args, **kwargs):
        if name == "icet" or name.startswith("icet."):
            raise ImportError("no icet here")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_icet)
    with pytest.raises(AlloyError, match="pip install icet"):
        sqs(fcc, ("Au", "Pd"))
    with pytest.raises(AlloyError, match="pip install icet"):
        orderings(fcc, ("Au", "Pd"))
