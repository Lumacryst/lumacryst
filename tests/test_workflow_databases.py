"""The command chain, snapshots, database search and crash reporting (batch F)."""

from __future__ import annotations

import pytest
from ase.build import bulk

from lumacryst.cli import chain
from lumacryst.io import databases
from lumacryst.pipeline import steps
from lumacryst.pipeline.document import FileSource, PipelineState
from lumacryst.pipeline.snapshots import SnapshotError, Snapshots, compare
from lumacryst.support import telemetry
from lumacryst.support.telemetry import Consent


# ------------------------------------------------------------------- O05 chain
def test_the_chain_keeps_the_order_you_typed():
    """``--duplicate`` then ``--vacuum`` is not the same as the other way round.

    argparse hands back a namespace, which has no order, which is why this is
    parsed by hand. This is the test that would catch a return to argparse.
    """
    _, first, _, _ = chain.parse(["cu.cif", "--duplicate", "2", "1", "1", "--vacuum", "c", "15"])
    _, second, _, _ = chain.parse(["cu.cif", "--vacuum", "c", "15", "--duplicate", "2", "1", "1"])
    assert [type(step).__name__ for step in first] == ["Supercell", "SetVacuum"]
    assert [type(step).__name__ for step in second] == ["SetVacuum", "Supercell"]


def test_the_chain_applies_its_steps_in_turn(tmp_path):
    """End to end, because the order only matters if it survives to the output."""
    source = tmp_path / "cu.cif"
    bulk("Cu", "fcc", a=3.6, cubic=True).write(source)
    out = tmp_path / "slab.vasp"
    from ase.io import read

    # Doubled along c and *then* given vacuum: the gap sits above the taller slab.
    assert (
        chain.run(
            [str(source), "--duplicate", "1", "1", "2", "--vacuum", "c", "15", "-o", str(out)]
        )
        == 0
    )
    first = read(out)
    assert len(first) == 8
    assert first.cell[2][2] == pytest.approx(5.4 + 15.0, abs=0.01)

    # The other way round the vacuum is doubled with everything else, which is
    # exactly the mistake an order-blind parser would make silently.
    assert (
        chain.run(
            [str(source), "--vacuum", "c", "15", "--duplicate", "1", "1", "2", "-o", str(out)]
        )
        == 0
    )
    second = read(out)
    assert second.cell[2][2] == pytest.approx(2 * 16.8, abs=0.01)


def test_the_chain_is_recognised_only_when_it_is_one():
    assert chain.looks_like_a_chain(["structure.cif", "--duplicate", "2", "2", "2"])
    assert chain.looks_like_a_chain(["structure.cif", "-o", "out.vasp"])
    assert not chain.looks_like_a_chain(["--gui"])
    assert not chain.looks_like_a_chain(["info"])
    # A file on its own still opens the window, as it always has.
    assert not chain.looks_like_a_chain(["structure.cif"])


def test_an_unknown_operation_names_the_closest_one():
    with pytest.raises(chain.ChainError, match="duplicate"):
        chain.parse(["cu.cif", "--duplcate", "2", "2", "2"])


def test_an_operation_given_the_wrong_number_of_values_says_so():
    with pytest.raises(chain.ChainError, match="--duplicate"):
        chain.parse(["cu.cif", "--duplicate", "2"])


def test_every_operation_is_described():
    """``--list-operations`` is the only documentation of the chain, so it has to
    cover all of it."""
    described = chain.describe()
    for name, operation in chain.table().items():
        if operation.help.startswith("the same as"):
            continue  # an alias; the name it stands for is the one documented
        assert f"--{name}" in described


# --------------------------------------------------------------- O09 snapshots
def _state(*step_list) -> PipelineState:
    return PipelineState(FileSource("cu.cif"), tuple(step_list))


def test_a_snapshot_remembers_the_state_not_the_atoms():
    """A snapshot that stored atoms would double the memory of every large
    structure it was taken of. It stores the pipeline state, which is small."""
    store = Snapshots()
    state = _state(steps.Supercell((2, 1, 1)))
    store.take("doubled", state)
    assert store.get("doubled").state is state
    assert not hasattr(store.get("doubled"), "atoms")


def test_a_snapshot_needs_a_name():
    with pytest.raises(SnapshotError, match="needs a name"):
        Snapshots().take("   ", _state())


def test_taking_a_snapshot_again_replaces_the_one_of_that_name():
    """Deliberate: the same name means "this is what I mean by that now"."""
    store = Snapshots()
    store.take("before", _state())
    store.take("before", _state(steps.Supercell((2, 1, 1))))
    assert store.names == ("before",)
    assert len(store.get("before").state.steps) == 1


def test_comparing_a_state_with_itself_finds_nothing():
    state = _state(steps.Supercell((2, 1, 1)))
    difference = compare(state, state)
    assert difference.same
    assert "same" in difference.text()


def test_comparing_reports_the_steps_that_appeared():
    difference = compare(_state(), _state(steps.Supercell((2, 1, 1))))
    assert not difference.same
    assert "Supercell" in difference.text() or "2" in difference.text()
    assert difference.added_steps


def test_forgetting_a_snapshot_that_is_not_there_says_so():
    with pytest.raises(SnapshotError, match="no snapshot called"):
        Snapshots().remove("ghost")


def test_a_missing_snapshot_lists_the_ones_there_are():
    store = Snapshots()
    store.take("flat", _state())
    with pytest.raises(SnapshotError, match="flat"):
        store.get("stepped")


# -------------------------------------------------------------- P01-P03 search
def test_the_materials_project_asks_for_your_own_key():
    """We ship no key, so the refusal has to say where to get one rather than
    reading like a bug."""
    with pytest.raises(databases.DatabaseError, match="API key"):
        databases.search_materials_project("Fe2O3", key="")


def test_a_local_database_that_is_not_there_says_which_file():
    with pytest.raises(databases.DatabaseError, match=r"nowhere\.db"):
        databases.browse_ase_db("nowhere.db")


def test_a_local_database_can_be_browsed_and_filtered(tmp_path):
    from ase.db import connect

    path = tmp_path / "small.db"
    with connect(path) as db:
        db.write(bulk("Cu", "fcc", a=3.6))
        db.write(bulk("Au", "fcc", a=4.1))
    assert len(databases.browse_ase_db(path).entries) == 2
    only = databases.browse_ase_db(path, "Cu")
    assert len(only.entries) == 1
    assert "Cu" in only.entries[0].formula


def test_a_database_entry_becomes_one_of_our_structures(tmp_path):
    from ase.db import connect

    path = tmp_path / "one.db"
    with connect(path) as db:
        db.write(bulk("Cu", "fcc", a=3.6, cubic=True))
    entry = databases.browse_ase_db(path).entries[0]
    assert len(databases.to_structure(entry).to_ase()) == 4


def test_a_search_report_says_where_it_looked():
    """An empty result from a provider that is down must not read like "there is
    no such structure"."""
    report = databases.SearchReport(query="Fe2O3", entries=(), notes=["mp: no answer"])
    assert "Fe2O3" in report.text()
    assert "mp" in report.text()


# ------------------------------------------------------------- Q06 telemetry
def test_crash_reporting_is_off_until_it_is_turned_on():
    assert telemetry.enabled() is False


def test_nothing_is_sent_while_reporting_is_off():
    assert telemetry.send({"exception": "ValueError"}) is False


def test_turning_it_on_is_remembered_and_can_be_turned_off_again():
    telemetry.set_enabled(True)
    assert telemetry.enabled() is True
    telemetry.set_enabled(False)
    assert telemetry.enabled() is False


def test_the_report_carries_only_what_is_on_the_allow_list():
    """An allow-list, not a deny-list: a field added to the crash report upstream
    is dropped until someone decides it is safe, rather than sent by default."""
    report = telemetry.prepare(
        {
            "exception": "ValueError",
            "traceback": 'File "/home/ama/secret/run.py", line 3',
            "password": "hunter2",
            "structure": "Fe2O3",
            "open_file": "/home/ama/MoS2.cif",
        }
    )
    assert set(report) <= set(telemetry.ALLOWED)
    for leaked in ("password", "structure", "open_file"):
        assert leaked not in report


def test_a_home_rooted_path_goes_in_one_piece():
    """The directories on the way to a file name the project as surely as the file
    does: "Grex/MoS2_vacancy_paper" is an unpublished compound and a machine."""
    scrubbed = telemetry.scrub('File "/home/ama/Grex/MoS2_paper/run_final.py", line 3')
    for private in ("ama", "Grex", "MoS2_paper", "run_final"):
        assert private not in scrubbed
    assert "line 3" in scrubbed  # what the traceback is actually read for


def test_library_frames_are_left_alone():
    """They carry nothing of the user's and they are the useful ones."""
    frame = 'File "/usr/lib/python3.13/json/decoder.py", line 355, in raw_decode'
    assert telemetry.scrub(frame) == frame


def test_the_consent_text_promises_what_the_scrubbing_delivers():
    text = Consent(enabled=True, configured=True).text().lower()
    assert "traceback" in text
    for promise in ("structure", "path"):
        assert promise in text


def test_the_off_text_says_the_library_is_not_even_loaded():
    """Off means off, not "collected but not sent"."""
    assert "not even loaded" in Consent(enabled=False).text()
