"""Examples, tutorials, the update check and gather/split (O10, O12, A10)."""

from __future__ import annotations

import pytest

from lumacryst.support import gallery, updates


# --------------------------------------------------------------------- examples
def test_every_example_builds() -> None:
    """They are built, not shipped, so a broken builder shows up here."""
    for example in gallery.EXAMPLES:
        data = example.build()
        assert data.structure is not None and len(data.structure), example.key
        assert example.description and example.teaches, example.key


def test_the_examples_cover_the_kinds_of_work_the_app_is_for() -> None:
    groups = gallery.groups()
    for wanted in ("Crystals", "Surfaces", "Nanostructures", "Trajectories"):
        assert wanted in groups


def test_keys_are_unique_and_findable() -> None:
    keys = [e.key for e in gallery.EXAMPLES]
    assert len(keys) == len(set(keys))
    assert gallery.by_key("nacl").name.startswith("Rock salt")
    with pytest.raises(KeyError):
        gallery.by_key("no-such-example")


def test_a_crystal_example_arrives_with_bonds_and_a_cell() -> None:
    data = gallery.by_key("perovskite").build()
    assert data.structure.has_cell
    assert data.bonds is not None and len(data.bonds)


def test_the_trajectory_example_really_has_frames() -> None:
    data = gallery.by_key("run").build()
    assert data.trajectory is not None
    assert len(data.trajectory) == 24
    first, last = data.trajectory[0], data.trajectory[23]
    assert (first.get_positions() != last.get_positions()).any(), "nothing moved"


def test_the_slab_looks_like_a_slab_to_the_app() -> None:
    """The example is only useful if the surface tools light up for it."""
    from lumacryst.analysis.dimensionality import classify

    data = gallery.by_key("pt111").build()
    assert classify(data.structure)[0] == "slab"


def test_the_cluster_looks_like_a_cluster() -> None:
    from lumacryst.analysis.dimensionality import classify

    data = gallery.by_key("cluster").build()
    assert classify(data.structure)[0] in ("cluster", "molecule")


# --------------------------------------------------------------------- tutorials
def test_every_tool_a_tutorial_names_exists() -> None:
    """A tutorial that points at a renamed button is worse than no tutorial."""
    from lumacryst.commands.catalog import standard_commands

    known = {command.id for command in standard_commands()}
    assert gallery.commands_used() <= known, sorted(gallery.commands_used() - known)


def test_every_tutorial_starts_from_a_real_example() -> None:
    keys = {e.key for e in gallery.EXAMPLES}
    for walk in gallery.TUTORIALS:
        assert walk.example in keys, walk.key
        assert walk.steps and walk.about
        assert gallery.tutorial(walk.key) is walk


def test_tutorial_steps_read_as_instructions() -> None:
    for walk in gallery.TUTORIALS:
        for step in walk.steps:
            assert step.text and step.text[0].isupper(), (walk.key, step.text)
            assert step.text.endswith("."), (walk.key, step.text)


# --------------------------------------------------------------------- updates
def test_versions_are_compared_by_their_numbers() -> None:
    assert updates.parse("v0.4.1-beta") == (0, 4, 1)
    assert updates.parse("1.2") == (1, 2)
    assert updates.parse("nonsense") == ()
    assert updates.newer("0.5", "0.4.9")
    assert updates.newer("0.4.1", "0.4")
    assert not updates.newer("0.4", "0.4.1")
    assert not updates.newer("0.4.1", "0.4.1")
    assert not updates.newer("nonsense", "0.4"), "an unreadable tag is not an update"


def test_a_newer_release_is_reported(monkeypatch) -> None:
    found = updates.check(get=lambda: {"tag_name": "v99.0", "html_url": "https://x.invalid"})
    assert found.ok and found.version == "v99.0"
    assert "99" in updates.describe(found)
    assert updates.newer(found.version, updates.current_version())


def test_being_up_to_date_is_reported_plainly() -> None:
    now = updates.current_version()
    found = updates.check(get=lambda: {"tag_name": now})
    assert "latest" in updates.describe(found)


def test_every_way_the_check_can_fail_is_caught() -> None:
    from urllib.error import HTTPError, URLError

    def raising(error):
        def get():
            raise error

        return get

    for error, expect in (
        (HTTPError("u", 503, "busy", None, None), "503"),
        (URLError("no dns"), "could not reach"),
        (OSError("no route"), "could not reach"),
        (TimeoutError("too slow"), "could not reach"),
        (ValueError("not json"), "could not read"),
    ):
        found = updates.check(get=raising(error))
        assert not found.ok
        assert expect in found.problem, (error, found.problem)
        assert updates.current_version() in updates.describe(found)


def test_an_answer_with_no_release_says_so() -> None:
    assert "no release" in updates.check(get=lambda: {}).problem
    assert "unexpected" in updates.check(get=lambda: ["a list"]).problem


def test_nothing_checks_without_being_asked() -> None:
    """The rule is that LumaCryst makes no network call the user did not ask for."""
    import inspect

    from lumacryst.gui import app as gui_app

    source = inspect.getsource(gui_app)
    assert "updates" not in source, "the app must not check for updates at startup"
    assert "check(" not in inspect.getsource(updates.describe)


# --------------------------------------------------------------------- gather, split
@pytest.fixture
def snapshots(tmp_path):
    from ase.build import bulk
    from ase.io import write

    folder = tmp_path / "run"
    folder.mkdir()
    for k in range(4):
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
        atoms.positions += 0.05 * k
        write(folder / f"snap{k}.cif", atoms)
    return folder


def test_snapshots_are_gathered_into_one_file(snapshots) -> None:
    from lumacryst.io.multiframe import gather
    from lumacryst.io.trajectory import TrajectoryReader

    out = gather(sorted(snapshots.glob("snap*.cif")), snapshots / "all.extxyz")
    assert out.frames == 4
    assert not out.skipped
    reader = TrajectoryReader(out.path)
    try:
        assert len(reader) == 4
        assert (reader[0].get_positions() != reader[3].get_positions()).any()
    finally:
        reader.close()


def test_one_unreadable_snapshot_does_not_lose_the_rest(snapshots) -> None:
    from lumacryst.io.multiframe import gather

    (snapshots / "snap_bad.cif").write_text("this is not a CIF")
    out = gather(sorted(snapshots.glob("snap*.cif")), snapshots / "all.extxyz")
    assert out.frames == 4
    assert len(out.skipped) == 1
    assert out.skipped[0][0].name == "snap_bad.cif"
    assert "skipped" in out.summary()


def test_a_trajectory_can_be_gathered_with_single_frames(snapshots) -> None:
    from lumacryst.io.multiframe import gather

    first = gather(sorted(snapshots.glob("snap*.cif")), snapshots / "a.extxyz")
    both = gather([first.path, snapshots / "snap0.cif"], snapshots / "b.extxyz")
    assert both.frames == 5, "a multi-frame file contributes all of its frames"


def test_gathering_refuses_what_it_cannot_do(snapshots) -> None:
    from lumacryst.io.multiframe import MultiFrameError, gather

    paths = sorted(snapshots.glob("snap*.cif"))
    with pytest.raises(MultiFrameError, match="no files"):
        gather([], snapshots / "x.extxyz")
    with pytest.raises(MultiFrameError, match="several frames"):
        gather(paths, snapshots / "x.cif")
    with pytest.raises(MultiFrameError, match="one of the files"):
        gather(paths, paths[0])
    with pytest.raises(MultiFrameError, match="none of those"):
        bad = snapshots / "only_bad.cif"
        bad.write_text("rubbish")
        gather([bad], snapshots / "y.extxyz")


def test_a_run_is_split_one_file_per_frame(snapshots) -> None:
    from lumacryst.io.multiframe import gather, split

    run = gather(sorted(snapshots.glob("snap*.cif")), snapshots / "all.extxyz")
    out = split(run.path, snapshots / "frames")
    assert len(out.paths) == 4
    assert [p.name for p in out.paths] == [f"all_{k:03d}.vasp" for k in range(1, 5)]
    assert all(p.is_file() for p in out.paths)


def test_every_nth_frame_can_be_taken(snapshots) -> None:
    from lumacryst.io.multiframe import gather, split

    run = gather(sorted(snapshots.glob("snap*.cif")), snapshots / "all.extxyz")
    out = split(run.path, snapshots / "thin", every=2)
    assert [p.name for p in out.paths] == ["all_001.vasp", "all_003.vasp"]


def test_the_frames_keep_their_contents(snapshots) -> None:
    from lumacryst.io.multiframe import gather, split
    from lumacryst.io.readers import read_structure
    from lumacryst.io.trajectory import TrajectoryReader

    run = gather(sorted(snapshots.glob("snap*.cif")), snapshots / "all.extxyz")
    out = split(run.path, snapshots / "frames")
    reader = TrajectoryReader(run.path)
    try:
        wanted = reader[2].get_positions()
    finally:
        reader.close()
    back = read_structure(out.paths[2]).structure.positions
    assert (abs(back - wanted) < 1e-4).all()


def test_splitting_a_single_structure_gives_one_file(snapshots) -> None:
    from lumacryst.io.multiframe import split

    out = split(snapshots / "snap0.cif", snapshots / "one")
    assert len(out.paths) == 1
    assert "1 file" in out.summary()


# --------------------------------------------------------------------- the window
@pytest.fixture
def window():
    """A window that will not ask about unsaved work when it closes.

    Without this, a test that changes the style leaves the document modified, and
    closing opens a modal prompt that waits for a click that never comes — the test
    then hangs rather than failing.
    """
    pytest.importorskip("PySide6")
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    yield win
    win.close()
    app.processEvents()


def test_an_example_opens_in_a_tab(window) -> None:
    assert window.open_example("nacl")
    assert window.data.structure.formula in ("Cl4Na4", "Na4Cl4")
    assert window.document is not None
    assert "Rock salt" in window.statusBar().currentMessage()


def test_a_bad_example_key_is_refused_not_raised(window, monkeypatch) -> None:
    from PySide6.QtWidgets import QMessageBox

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a))
    assert not window.open_example("no-such-thing")
    assert shown


def test_the_dialog_lists_examples_and_tutorials(window) -> None:
    from lumacryst.gui.gallery_dialog import GalleryDialog

    dialog = GalleryDialog(window)
    rows = [dialog.examples.item(i).text().strip() for i in range(dialog.examples.count())]
    assert "Crystals" in rows
    assert "Rock salt (NaCl)" in rows
    assert dialog.tutorials.count() == len(gallery.TUTORIALS)
    dialog.tutorials.setCurrentRow(0)  # choosing one lists its steps
    assert dialog.steps.count() == len(gallery.TUTORIALS[0].steps)


def test_a_tutorial_step_runs_its_tool(window) -> None:
    from PySide6.QtCore import Qt

    from lumacryst.gui.gallery_dialog import GalleryDialog

    dialog = GalleryDialog(window)
    dialog.tutorials.setCurrentRow(0)  # "A first look at a crystal"
    dialog._start_tutorial()
    assert window.data is not None, "the tutorial should have opened its example"
    step = next(
        dialog.steps.item(i)
        for i in range(dialog.steps.count())
        if dialog.steps.item(i).data(Qt.ItemDataRole.UserRole) == "view.style.space-filling"
    )
    dialog._run_step(step)
    assert window.style_.mode == "space-filling"


def test_the_update_dialog_asks_nothing_until_told(window) -> None:
    from lumacryst.gui.update_dialog import UpdateDialog

    dialog = UpdateDialog(window)
    assert "Nothing has been sent yet" in dialog.message.text()
    assert dialog.check.isEnabled()
    # the result is shown without any request being made
    dialog.show_result(updates.Release(version="v99.0", url="https://x.invalid"))
    assert "99" in dialog.message.text()
    assert "Update the way you installed it" in dialog.message.text()


def test_cesii_is_the_published_structure() -> None:
    """Okuma et al. (2021): P-3m1, Ce bilayers 4.08 Å apart round a flat Si honeycomb."""
    import numpy as np
    import spglib

    from lumacryst.builders.spacegroup import build_from_spacegroup, example
    from lumacryst.core.neighbors import neighbor_list

    atoms = gallery.by_key("cesii").build().structure.to_ase()
    assert atoms.get_chemical_formula() == "Ce2I2Si2"
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    assert spglib.get_symmetry_dataset(cell, symprec=1e-3).number == 164

    i, j, d = neighbor_list("ijd", atoms, 4.3)
    symbols = np.array(atoms.get_chemical_symbols())

    def shortest(a: str, b: str) -> float:
        return float(d[(symbols[i] == a) & (symbols[j] == b)].min())

    assert abs(shortest("Si", "Si") - 2.414) < 0.005  # the honeycomb
    assert abs(shortest("Ce", "Ce") - 4.083) < 0.005  # across the Si layer

    # the From Space Group example is the same crystal
    made = build_from_spacegroup(**example("CeSiI (van der Waals)"))
    made = made.to_ase() if hasattr(made, "to_ase") else made
    assert sorted(made.get_chemical_symbols()) == sorted(atoms.get_chemical_symbols())
    assert np.allclose(made.cell.cellpar(), atoms.cell.cellpar())
