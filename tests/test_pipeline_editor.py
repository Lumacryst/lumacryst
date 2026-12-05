"""The pipeline editor and the history (O02, H05).

The pipeline has been the core of the app since P0; what is new here is that a user
can reach into it. The operations belong to the document, so they are tested there
first, headless, and then through the dock that drives them.
"""

from __future__ import annotations

import pytest
from ase.build import bulk
from ase.io import write

from lumacryst.pipeline.document import Document, PipelineState
from lumacryst.pipeline.steps import DeleteAtoms, StepError, Supercell, Wrap


@pytest.fixture
def document(tmp_path):
    path = tmp_path / "cu.cif"
    write(path, bulk("Cu", "fcc", a=3.6, cubic=True))
    document = Document.open(path)
    document.apply(Supercell((2, 1, 1)))
    document.apply(DeleteAtoms((0,)))
    return document


# ----------------------------------------------------------------- the state itself
def test_steps_are_all_on_to_begin_with(document) -> None:
    assert document.state.enabled == (True, True)
    assert document.state.active == document.state.steps


def test_a_state_built_without_flags_is_all_on() -> None:
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.document import MemorySource

    source = MemorySource("x", DataCollection(structure=Structure.from_ase(bulk("Si"))))
    state = PipelineState(source, (Wrap(), Wrap()))
    assert state.enabled == (True, True)


def test_switching_a_step_off_rebuilds_without_it(document) -> None:
    whole = len(document.data.structure)
    document.enable_step(0, False)  # the supercell
    assert len(document.data.structure) < whole
    assert len(document.state.steps) == 2, "the step is kept, with its parameters"
    assert document.state.enabled == (False, True)
    assert len(document.state.active) == 1
    document.enable_step(0, True)
    assert len(document.data.structure) == whole


def test_switching_off_is_itself_undoable(document) -> None:
    document.enable_step(0, False)
    assert document.undo_label == "Disable Supercell 2×1×1"
    document.undo()
    assert document.state.enabled == (True, True)


def test_order_matters_and_can_be_changed(document) -> None:
    """A delete before a supercell is a hole in every copy; after it, one hole."""
    after = len(document.data.structure)  # supercell, then delete
    document.move_step(1, 0)  # delete, then supercell
    before = len(document.data.structure)
    assert [s.type_name for s in document.state.steps] == ["delete_atoms", "supercell"]
    assert before != after
    assert before == 6 and after == 7


def test_moving_carries_the_on_off_flag(document) -> None:
    document.enable_step(0, False)
    document.move_step(0, 1)
    assert document.state.enabled == (True, False)
    assert [s.type_name for s in document.state.steps] == ["delete_atoms", "supercell"]


def test_a_step_can_be_edited_in_place(document) -> None:
    document.replace_step(0, Supercell((3, 1, 1)))
    assert document.state.steps[0].repeat == (3, 1, 1)
    assert len(document.data.structure) == 11  # 4 × 3 − 1
    assert document.undo_label == "Edit Supercell 2×1×1"


def test_a_step_can_be_removed(document) -> None:
    document.remove_step(1)
    assert [s.type_name for s in document.state.steps] == ["supercell"]
    assert len(document.data.structure) == 8


def test_an_edit_the_pipeline_refuses_changes_nothing(document) -> None:
    before = document.state
    history = len(document.history)
    with pytest.raises(StepError):
        document.replace_step(0, Supercell((0, 1, 1)))  # a repeat of zero is nonsense
    assert document.state is before
    assert len(document.history) == history, "a refused edit is not in the history"


def test_a_bad_index_is_refused(document) -> None:
    for call in (
        lambda: document.remove_step(5),
        lambda: document.replace_step(-1, Wrap()),
        lambda: document.enable_step(9, False),
    ):
        with pytest.raises(IndexError):
            call()


def test_the_history_names_the_states_and_marks_the_current_one(document) -> None:
    history = document.history
    assert [label for label, _ in history] == ["Supercell 2×1×1", "Delete 1 atom", "Now"]
    assert [current for _, current in history] == [False, False, True]
    document.undo()
    labels = [label for label, _ in document.history]
    assert labels == ["Supercell 2×1×1", "Now", "Delete 1 atom"], "redo is ahead of now"


def test_disabled_steps_survive_a_round_trip(document) -> None:
    document.enable_step(1, False)
    text = document.state.to_json()
    assert '"enabled": false' in text
    back = PipelineState.from_json(text)
    assert back.enabled == (True, False)
    assert len(back.steps) == 2


def test_an_all_on_pipeline_writes_no_flags(document) -> None:
    """Old projects must read unchanged, so the flag only appears when it is false."""
    assert '"enabled"' not in document.state.to_json()


def test_switching_off_reuses_the_cached_result(document) -> None:
    """Turning a step off should land on a result the evaluator already has."""
    counted = {"n": 0}
    real = Supercell.apply

    def counting(self, data):
        counted["n"] += 1
        return real(self, data)

    document.enable_step(0, False)
    Supercell.apply = counting
    try:
        document.enable_step(0, True)
    finally:
        Supercell.apply = real
    assert counted["n"] == 0, "the result with the supercell on was still cached"


# ----------------------------------------------------------------- the generated form
def test_a_form_is_built_from_the_step_and_can_change_it(tmp_path) -> None:
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window
    from lumacryst.gui.pipeline_panel import StepParameters

    app, window = create_window()
    try:
        dialog = StepParameters(Supercell((2, 1, 1)), window)
        assert "repeat" in dialog._editors
        dialog._editors["repeat"].setText("3 1 1")
        assert dialog.edited().repeat == (3, 1, 1)
    finally:
        window.close()
        app.processEvents()


def test_per_atom_data_is_shown_but_not_offered_for_editing() -> None:
    pytest.importorskip("PySide6")
    from lumacryst.gui.pipeline_panel import MANY_VALUES, _is_data, editable_fields
    from lumacryst.pipeline.steps import SetStructure

    step = SetStructure.of(bulk("Cu", "fcc", a=3.6, cubic=True) * (3, 3, 3))
    names = dict(editable_fields(step))
    assert "positions" in names and "label" in names
    assert _is_data(names["positions"]), "a hundred positions are data, not a setting"
    assert not _is_data(tuple(range(MANY_VALUES - 1)))
    assert not _is_data("glossy")


# ----------------------------------------------------------------- through the dock
@pytest.fixture
def window(tmp_path):
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    path = tmp_path / "cu.cif"
    write(path, bulk("Cu", "fcc", a=3.6, cubic=True))
    win.open_file(path)
    win.apply_step(Supercell((2, 1, 1)))
    win.apply_step(DeleteAtoms((0,)))
    win.toggle_pipeline(True)
    yield win
    win.close()
    app.processEvents()


def _texts(widget) -> list[str]:
    return [widget.item(i).text() for i in range(widget.count())]


def test_the_dock_lists_the_steps_and_the_history(window) -> None:
    panel = window.pipeline_panel
    assert _texts(panel.steps) == ["1. Supercell 2×1×1", "2. Delete 1 atom"]
    assert [t.strip() for t in _texts(panel.history)][-1] == "▸ Now".strip()


def test_unchecking_a_step_switches_it_off(window) -> None:
    from PySide6.QtCore import Qt

    panel = window.pipeline_panel
    whole = len(window.data.structure)
    panel.steps.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert window.document.state.enabled == (False, True)
    assert len(window.data.structure) < whole
    assert panel.steps.item(0).checkState() == Qt.CheckState.Unchecked


def test_the_buttons_move_and_remove(window) -> None:
    panel = window.pipeline_panel
    panel.steps.setCurrentRow(1)
    panel.move_selected(-1)
    assert [s.type_name for s in window.document.state.steps] == ["delete_atoms", "supercell"]
    panel.steps.setCurrentRow(0)
    panel.remove_selected()
    assert [s.type_name for s in window.document.state.steps] == ["supercell"]


def test_moving_past_the_ends_does_nothing(window) -> None:
    panel = window.pipeline_panel
    before = window.document.state.steps
    panel.steps.setCurrentRow(0)
    panel.move_selected(-1)
    assert window.document.state.steps == before


def test_clicking_the_history_walks_there(window) -> None:
    panel = window.pipeline_panel
    panel._history_chosen(panel.history.item(0))
    assert not window.document.state.steps, "walked back before the first step"
    panel._history_chosen(panel.history.item(panel.history.count() - 1))
    assert len(window.document.state.steps) == 2


def test_the_dock_follows_edits_made_elsewhere(window) -> None:
    window.apply_step(Wrap())
    assert _texts(window.pipeline_panel.steps)[-1].startswith("3. Wrap")
    window.undo()
    assert len(_texts(window.pipeline_panel.steps)) == 2


def test_an_empty_document_says_so(window) -> None:
    window.data = None
    window.pipeline_panel.refresh()
    assert _texts(window.pipeline_panel.steps) == ["Nothing open"]
    assert not window.pipeline_panel.up.isEnabled()


def test_the_toggle_shows_and_hides(window) -> None:
    assert not window.pipeline_panel.isHidden()
    window.toggle_pipeline(False)
    assert window.pipeline_panel.isHidden()
    window.toggle_pipeline()
    assert not window.pipeline_panel.isHidden()
