"""The welcome page, smooth camera moves, Copy Picture, notes when a job ends and the
atom under the mouse in the status bar."""

from __future__ import annotations

import time

import numpy as np
import pytest

pytest.importorskip("PySide6")  # the core jobs install no GUI

from lumacryst.gui import camera_glide as cg


@pytest.fixture
def window():
    from lumacryst.gui.app import create_window

    app, win = create_window()
    win.confirm_discard = False
    win.resize(900, 640)
    win.show()
    app.processEvents()
    yield win
    win.toasts.clear()
    win.close()
    app.processEvents()


def _pump(seconds: float = 0.1) -> None:
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def _copper(window):
    window.build_new("bulk", name="Cu", crystalstructure="fcc", a=3.61, cubic=True)
    _pump(0.05)


# ------------------------------------------------------------------ camera maths
def _state(position, rotation, width=10.0, height=8.0, fov=30.0):
    return {"position": np.asarray(position, float), "rotation": np.asarray(rotation, float),
            "width": width, "height": height, "fov": fov, "zoom": 1.0}  # fmt: skip


def test_slerp_takes_the_short_way_and_stays_a_unit_quaternion() -> None:
    a = np.array([0.0, 0.0, 0.0, 1.0])
    b = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])  # 90° about z
    half = cg.slerp(a, b, 0.5)
    assert np.isclose(np.linalg.norm(half), 1.0)
    assert np.allclose(cg.rotate(half, (1, 0, 0)), [np.cos(np.pi / 4), np.sin(np.pi / 4), 0])
    assert np.allclose(cg.slerp(a, -b, 0.5), half)  # -b is the same turn
    assert np.allclose(cg.slerp(a, b, 0.0), a) and np.allclose(cg.slerp(a, b, 1.0), b)


def test_between_turns_about_the_point_looked_at() -> None:
    """Halfway between two views of the same point, the camera still looks at that
    point from the same distance: it goes round the structure, not through it."""
    centre = np.array([1.0, 2.0, 3.0])
    d = cg.distance_factor(30.0) * 9.0
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    q1 = np.array([0.0, 1.0, 0.0, 0.0])  # turned half round
    start = _state(centre + cg.rotate(q0, (0, 0, d)), q0)
    end = _state(centre + cg.rotate(q1, (0, 0, d)), q1)
    assert np.allclose(cg.pivot(start), centre) and np.allclose(cg.pivot(end), centre)
    for t in (0.25, 0.5, 0.75):
        mid = cg.between(start, end, t)
        assert np.allclose(cg.pivot(mid), centre)
        assert np.isclose(np.linalg.norm(mid["position"] - centre), d)
    assert np.allclose(cg.between(start, end, 1.0)["position"], end["position"])


def test_orthographic_pivot_is_the_position_and_ease_is_monotonic() -> None:
    state = _state((4, 5, 6), (0, 0, 0, 1), fov=0.0)
    assert np.allclose(cg.pivot(state), (4, 5, 6))
    values = [cg.ease(t) for t in np.linspace(0, 1, 11)]
    assert values[0] == 0 and values[-1] == 1 and np.all(np.diff(values) > 0)
    assert cg.same_view(state, dict(state))


# ------------------------------------------------------------------ gliding
def test_view_along_glides_and_lands_exactly_where_the_jump_goes(window, monkeypatch) -> None:
    _copper(window)
    camera = window.camera
    before = dict(camera.get_state())
    window.view_along(2)  # gliding is off in the tests: this is the jump
    jump = {k: np.array(v, copy=True) if isinstance(v, np.ndarray) else v
            for k, v in camera.get_state().items()}  # fmt: skip
    camera.set_state(before)
    monkeypatch.setenv("LUMACRYST_GLIDE", "1")
    clock = [100.0]
    window.glide.clock = lambda: clock[0]
    window.view_along(2)
    assert window.glide.running
    assert np.allclose(camera.get_state()["position"], before["position"])  # not yet moved
    clock[0] += cg.SECONDS / 2
    window.glide._frame()
    halfway = dict(camera.get_state())
    assert not np.allclose(halfway["position"], jump["position"])
    assert np.allclose(cg.pivot(halfway), cg.pivot(jump), atol=1e-6)
    clock[0] += cg.SECONDS
    window.glide._frame()
    assert not window.glide.running
    after = camera.get_state()
    assert np.allclose(after["position"], jump["position"])
    assert np.allclose(np.abs(after["rotation"]), np.abs(jump["rotation"]))


def test_a_press_stops_a_glide_and_a_save_finishes_it(window, monkeypatch) -> None:
    _copper(window)
    monkeypatch.setenv("LUMACRYST_GLIDE", "1")
    clock = [0.0]
    window.glide.clock = lambda: clock[0]
    window.view_along(0)
    clock[0] = cg.SECONDS / 3
    window.glide._frame()
    where = np.array(window.camera.get_state()["position"])
    window.glide.stop()  # what a mouse press does
    assert not window.glide.running
    assert np.allclose(window.camera.get_state()["position"], where)

    window.view_along(1)
    end = window.glide._end
    state = window.camera_state()  # saving: the view it was going to
    assert not window.glide.running
    assert np.allclose(state["position"], end["position"])


def test_turning_gliding_off_is_remembered(window, monkeypatch) -> None:
    monkeypatch.delenv("LUMACRYST_GLIDE")
    assert cg.enabled()
    window.update_commands()  # the window was made with gliding off
    assert window.actions["view.smooth_camera"].isChecked()
    window.actions["view.smooth_camera"].trigger()
    assert not cg.enabled()
    window.update_commands()
    assert not window.actions["view.smooth_camera"].isChecked()
    _copper(window)
    window.view_along(2)
    assert not window.glide.running


def test_centre_on_an_atom_keeps_direction_and_zoom(window) -> None:
    _copper(window)
    window.view_along(0)
    camera = window.camera
    before = dict(camera.get_state())
    atom = window.data.structure.positions[3]
    assert window.centre_on(atom)
    after = camera.get_state()
    assert np.allclose(cg.pivot(after), atom)
    assert np.allclose(after["rotation"], before["rotation"])
    assert np.isclose(after["width"], before["width"])
    window.set_selection([0, 3])
    assert window.centre_on_selection()
    s = window.data.structure
    assert np.allclose(cg.pivot(camera.get_state()), (s.positions[0] + s.positions[3]) / 2)


# ------------------------------------------------------------------ Copy Picture
def test_copy_picture_puts_the_view_on_the_clipboard(window) -> None:
    from PySide6.QtWidgets import QApplication

    assert not window.copy_picture()  # nothing open
    _copper(window)
    assert window.copy_picture(scale=1)
    image = QApplication.clipboard().image()
    w, h = window.canvas.get_logical_size()
    assert (image.width(), image.height()) == (int(w), int(h))
    assert "clipboard" in window.statusBar().currentMessage()
    assert window.actions["file.copy_image"].shortcut().toString() == "Ctrl+Shift+C"


# ------------------------------------------------------------------ hover
def test_hover_names_the_atom_after_the_mouse_rests(window) -> None:
    _copper(window)
    _pump(0.2)
    w, h = window.canvas.get_logical_size()
    found = None
    for x in range(10, int(w), 25):
        for y in range(10, int(h), 25):
            atom = window.pick_atom(x, y)
            if atom is not None:
                found = (x, y, atom)
                break
        if found:
            break
    assert found is not None

    class Move:
        x, y, buttons = found[0], found[1], ()

    window._on_move(Move())
    assert window._hover_timer.isActive()
    window._hover()  # what the timer runs
    text = window.statusBar().currentMessage()
    assert text.startswith(f"Cu #{found[2]} ")
    assert "12 bonds" in text

    class Drag(Move):
        buttons = (1,)

    window._on_move(Drag())  # turning the view: nothing is picked
    assert not window._hover_timer.isActive()
    assert window.statusBar().currentMessage() == ""


def test_atom_summary_reads_identification_and_properties() -> None:
    from ase.build import bulk

    from lumacryst.analysis.atom_summary import coordination, describe, properties
    from lumacryst.core.data import Bonds, DataCollection, Structure

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_charges([0.25, -0.25])
    atoms.set_array("forces", np.array([[0.0, 0.3, 0.4], [0.0, 0.0, 0.0]]))
    atoms.set_array("ptm", np.array([2.0, 0.0]))
    labels = {"ptm": {"labels": ["other", "fcc", "bcc"]}}
    data = DataCollection(structure=Structure.from_ase(atoms), metadata={"structure_id": labels})
    text = describe(data, 0)
    assert text.startswith("Fe #0 · (0.000, 0.000, 0.000) Å")
    assert "bcc" in text and "charge 0.25" in text and "|forces| 0.5" in text
    assert "ptm" not in text  # the identification is named, not shown as a number
    assert describe(data, 5) == ""
    bonds = Bonds(np.array([[0, 1], [0, 0]]), np.array([[0, 0, 0], [1, 0, 0]]))
    assert coordination(bonds, 0) == 3 and coordination(bonds, 1) == 1
    assert coordination(None, 0) is None
    assert len(properties(data, 0, limit=1)) == 1


# ------------------------------------------------------------------ notes
def test_a_note_comes_up_and_its_button_runs_the_action(window) -> None:
    ran = []
    toast = window.notify("Phonons ready", "40 displaced cells", lambda: ran.append(1))
    assert toast is not None and toast in window.toasts.shown
    _pump(0.05)
    assert toast.isVisible()
    toast.button.click()
    assert ran == [1]
    assert not window.toasts.shown


def test_quick_jobs_get_no_note_while_the_user_is_looking(window, monkeypatch) -> None:
    monkeypatch.setattr(window.toasts, "active", lambda: True)
    assert window.notify("Done", started=time.monotonic()) is None
    assert window.notify("Done", started=time.monotonic() - 60) is not None
    monkeypatch.setattr(window.toasts, "active", lambda: False)
    monkeypatch.setattr(window.toasts, "_from_behind", lambda *a: None)
    assert window.notify("Done", started=time.monotonic()) is not None  # not looking


def test_notes_count_down_only_while_seen_and_are_capped(window, monkeypatch) -> None:
    from lumacryst.gui import toasts

    shown = [window.notify(f"Job {i}") for i in range(toasts.MOST + 2)]
    assert len(window.toasts.shown) == toasts.MOST
    assert window.toasts.shown[-1] is shown[-1]
    monkeypatch.setattr(window.toasts, "active", lambda: False)
    for _ in range(100):
        window.toasts._tick()
    assert len(window.toasts.shown) == toasts.MOST  # away: they wait
    monkeypatch.setattr(window.toasts, "active", lambda: True)
    for toast in window.toasts.shown:
        monkeypatch.setattr(toast, "underMouse", lambda: False)
    for _ in range(int(toasts.SECONDS * 1000 / toasts.TICK_MS) + 2):
        window.toasts._tick()
    assert not window.toasts.shown


def test_show_session_brings_the_tab_back(window) -> None:
    _copper(window)
    first = window._session
    window.open_example("silicon")
    assert window._session is not first
    assert window.show_session(first)
    assert window._session is first
    window.close_tab()
    assert not window.show_session(first)


# ------------------------------------------------------------------ welcome page
def test_welcome_page_when_nothing_is_open(window, tmp_path) -> None:
    from ase.build import bulk
    from ase.io import write

    from lumacryst.core import recent

    assert not window.welcome.isHidden() and window.canvas.isHidden()
    assert len(window.welcome.example_cards) == 4
    path = tmp_path / "Cu.cif"
    write(path, bulk("Cu", cubic=True))
    assert window.open_file(path)
    assert window.welcome.isHidden() and not window.canvas.isHidden()
    _pump(0.2)
    assert window.close_tab()  # leaves a picture of how it looked
    assert recent.thumbnail(path) is not None
    assert not window.welcome.isHidden()
    assert window.welcome.recent_cards[0].toolTip() == str(path.resolve())
    window.welcome.recent_cards[0].click()
    assert window.document is not None and window.welcome.isHidden()


def test_welcome_page_on_request_and_off(window) -> None:
    from lumacryst.gui import welcome

    window.welcome.example_cards[0].click()
    assert window.document is not None and window.welcome.isHidden()
    window.actions["help.welcome"].trigger()
    assert not window.welcome.isHidden() and window.welcome.back.isVisibleTo(window.welcome)
    window.welcome.back.click()
    assert window.welcome.isHidden() and not window.canvas.isHidden()
    window.close_tab()
    assert not window.welcome.isHidden()
    window.welcome.show_box.setChecked(False)
    assert not welcome.enabled()
    assert window.welcome.isHidden() and not window.canvas.isHidden()
    window.show_welcome()
    assert welcome.enabled() and not window.welcome.isHidden()


def test_whats_new_links_name_real_commands(window) -> None:
    from lumacryst.gui.welcome import EXAMPLES, WHATS_NEW, example_picture
    from lumacryst.support import gallery

    for news in WHATS_NEW:
        assert not news.command or news.command in window.actions, news.command
    for key in EXAMPLES:
        gallery.by_key(key)
        assert example_picture(key) is not None, key
    shown = []
    window.statusBar().messageChanged.connect(shown.append)
    window.welcome._link("cmd:file.copy_image")  # needs a structure: says so
    assert any("open a structure first" in m for m in shown)


def test_thumbnails_are_three_by_two_and_go_with_the_list(tmp_path) -> None:
    from PIL import Image

    from lumacryst.core import recent

    path = tmp_path / "x.cif"
    path.write_text("")
    recent.remember(path)
    frame = np.zeros((300, 1000, 4), np.uint8)
    frame[:, 450:550] = 255  # a white bar in the middle survives the crop
    saved = recent.save_thumbnail(path, frame)
    picture = Image.open(saved)
    assert picture.size == recent.THUMBNAIL
    assert np.asarray(picture)[80, 120].min() > 200
    assert recent.save_thumbnail(path, np.zeros((2, 2, 3), np.uint8)) is None
    recent.forget(path)
    assert recent.thumbnail(path) is None


# ------------------------------------------------------------------ 21 Dec, evening
def test_view_along_keeps_the_zoom_and_the_point_looked_at(window) -> None:
    _copper(window)
    camera = window.camera
    state = dict(camera.get_state())
    state["width"] *= 0.4  # zoomed in
    state["height"] *= 0.4
    camera.set_state(state)
    before = dict(camera.get_state())
    window.view_along(0)
    after = camera.get_state()
    assert np.isclose(after["width"], before["width"])
    assert np.allclose(cg.pivot(after), cg.pivot(before))
    assert not np.allclose(after["rotation"], before["rotation"])
    window.reset_view()  # frames the whole structure again
    assert camera.get_state()["width"] > before["width"] * 1.5


def test_view_along_does_not_build_the_scene_again(window, monkeypatch) -> None:
    from lumacryst.gui import main_window as mw

    _copper(window)
    window.refresh()
    monkeypatch.setattr(mw, "build_scene", lambda *a, **k: pytest.fail("scene rebuilt"))
    window.view_along(1)  # would fail the test if it built the scene


def test_no_note_for_a_job_of_the_tab_in_view(window, monkeypatch) -> None:
    _copper(window)
    monkeypatch.setattr(window.toasts, "active", lambda: True)
    here = window._session
    assert window.notify("Relaxation finished", session=here) is None
    window.open_example("silicon")
    assert window.notify("Relaxation finished", session=here) is not None
    monkeypatch.setattr(window.toasts, "active", lambda: False)
    monkeypatch.setattr(window.toasts, "_from_behind", lambda *a: None)
    assert window.notify("Relaxation finished", session=window._session) is not None


def test_a_closed_identify_panel_stays_closed_on_its_tab(window) -> None:
    from lumacryst.pipeline.steps import IdentifyStructure

    _copper(window)
    window.apply_step(IdentifyStructure(method="cna"))
    panel = window.structure_id_window()
    first = window._session
    panel.close()  # the user's ×
    window.open_example("silicon")
    window.show_session(first)
    assert panel.isHidden()
    window.structure_id_window()  # chosen again: it comes back
    assert not panel.isHidden()


def test_relaxation_pictures_wait_while_the_view_is_held(window, monkeypatch) -> None:
    _copper(window)
    record = type("Record", (), {"session": window._session, "positions": None,
                                 "cell": None})()  # fmt: skip
    monkeypatch.setattr(window, "_record_of", lambda job: record)
    drawn = []
    monkeypatch.setattr(window, "refresh", lambda *a, **k: drawn.append(1))
    window._held = True
    window._relax_moved(None, np.zeros((4, 3)), np.eye(3))
    assert not drawn and window._picture_waiting
    window._held = False
    window._show_waiting_picture()  # what letting go of the mouse does
    assert drawn == [1] and not window._picture_waiting


def test_the_window_opens_larger_but_inside_the_screen() -> None:
    from PySide6.QtGui import QGuiApplication

    from lumacryst.gui.main_window import opening_size

    width, height = opening_size()
    free = QGuiApplication.primaryScreen().availableGeometry()
    assert width <= max(free.width(), 800) and height <= max(free.height(), 560)
    assert (width, height) != (1200, 820) or free.width() < 1300


def test_a_stall_is_logged_with_what_the_window_was_doing(caplog) -> None:
    from lumacryst.gui.stall_watch import StallWatch

    watch = StallWatch(threshold=0.15)
    try:
        _pump(0.2)

        def busy_on_the_window_thread():
            time.sleep(0.5)

        with caplog.at_level("WARNING", logger="lumacryst.gui.stall_watch"):
            busy_on_the_window_thread()
            _pump(0.2)
        assert watch.stalls and "busy_on_the_window_thread" in watch.stalls[0][1]
        assert any("answered again" in r.message for r in caplog.records)
    finally:
        watch.stop()


def test_export_type_follows_the_filter_even_by_name() -> None:
    from lumacryst.gui.main_window import EXPORT_DEFAULT, EXPORT_FILTERS
    from lumacryst.io.images import suffix_for_filter

    assert EXPORT_FILTERS.startswith(EXPORT_DEFAULT)
    assert suffix_for_filter("structure.png", "PDF image", EXPORT_FILTERS).suffix == ".pdf"
    assert suffix_for_filter("structure.png", "", EXPORT_FILTERS).suffix == ".png"
    assert suffix_for_filter("fig.pdf", "SVG vector drawing (*.svg)").suffix == ".svg"


def test_large_exports_are_not_supersampled(monkeypatch) -> None:
    import pygfx

    from lumacryst.render.realtime import view

    seen = []
    real = pygfx.renderers.WgpuRenderer

    class Spy(real):
        def __init__(self, *a, **k):
            seen.append(k.get("pixel_ratio"))
            super().__init__(*a, **k)

    monkeypatch.setattr(pygfx.renderers, "WgpuRenderer", Spy)
    from ase.build import bulk

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.visual.build import build_scene

    rs = build_scene(DataCollection(structure=Structure.from_ase(bulk("Cu", cubic=True))))
    view.render_image(rs, size=(200, 150))
    view.render_image(rs, size=(2400, 1800))
    assert seen == [2, 1]
