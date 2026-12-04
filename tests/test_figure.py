"""Figure composer and batch rendering (G15, G19)."""

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write as ase_write

from lumacryst.render.export.figure import (
    JOURNAL_WIDTHS,
    LABEL_STYLES,
    FigureError,
    FigureLayout,
    FigureSpec,
    Panel,
    compose,
    read_spec,
    render_figure,
    render_panels,
    save,
    write_spec,
)


@pytest.fixture
def structures(tmp_path):
    files = {}
    for name, atoms in (("nacl", bulk("NaCl", "rocksalt", a=5.64, cubic=True)),
                        ("mgo", bulk("MgO", "rocksalt", a=4.21, cubic=True)),
                        ("si", bulk("Si", "diamond", a=5.43, cubic=True))):  # fmt: skip
        path = tmp_path / f"{name}.cif"
        ase_write(path, atoms)
        files[name] = path
    return files


def fake_image(size, shade=128):
    w, h = size
    img = np.full((h, w, 4), shade, np.uint8)
    img[..., 3] = 255
    return img


def test_layout_geometry_follows_the_page():
    layout = FigureLayout(columns=2, width_mm=180.0, dpi=300, gap_mm=2.0, panel_aspect=4 / 3)
    assert layout.rows(1) == 1 and layout.rows(4) == 2 and layout.rows(5) == 3
    w_mm, h_mm = layout.panel_mm(4)
    assert w_mm == pytest.approx((180 - 2) / 2)
    assert h_mm == pytest.approx(w_mm / (4 / 3))
    px = layout.panel_pixels(4)
    assert px[0] == round(w_mm / 25.4 * 300) and px[1] == round(h_mm / 25.4 * 300)
    assert layout.figure_mm(4)[0] == 180.0
    assert layout.figure_mm(4)[1] == pytest.approx(2 * h_mm + 2.0)
    # a single panel fills the width
    assert layout.panel_mm(1)[0] == pytest.approx(180.0)
    # captions make room for themselves
    assert layout.figure_mm(2, captions=True)[1] > layout.figure_mm(2)[1]

    assert FigureLayout(dpi=600).panel_pixels(2)[0] > FigureLayout(dpi=300).panel_pixels(2)[0]
    assert set(JOURNAL_WIDTHS.values()) == {85.0, 114.0, 180.0, 190.0}
    for bad in ({"columns": 0}, {"width_mm": 0}, {"dpi": 0}, {"label_style": "??"},
                {"label_position": "middle"}):  # fmt: skip
        with pytest.raises(FigureError):
            FigureLayout(**bad)
    with pytest.raises(FigureError):
        FigureLayout(width_mm=10.0, margin_mm=20.0).panel_mm(2)


def test_panel_labels():
    layout = FigureLayout()
    assert [layout.label_for(i) for i in range(3)] == ["(a)", "(b)", "(c)"]
    assert FigureLayout(label_style="A").label_for(1) == "B"
    assert FigureLayout(label_style="a.").label_for(2) == "c."
    assert FigureLayout(label_style="none").label_for(0) == ""
    assert layout.label_for(0, Panel(label="S1")) == "S1"
    assert layout.label_for(26) == "(aa)"
    assert set(LABEL_STYLES) >= {"(a)", "a", "A", "none"}


def test_compose_lays_panels_out(tmp_path):
    layout = FigureLayout(columns=2, width_mm=180, dpi=100)
    images = [fake_image((40, 30), shade=s) for s in (60, 120, 200)]
    panels = [Panel(caption="first"), Panel(), Panel()]
    figure = compose(images, layout, panels)
    assert len(figure.axes) == 3
    left, bottom, width, _height = figure.axes[0].get_position().bounds
    assert width == pytest.approx(figure.axes[1].get_position().bounds[2])
    assert bottom > figure.axes[2].get_position().bounds[1]  # row 1 above row 2
    assert left < figure.axes[1].get_position().bounds[0]  # column 1 left of column 2
    labels = [t.get_text() for t in figure.axes[0].texts]
    assert "(a)" in labels
    assert any(t.get_text() == "first" for t in figure.texts)  # the caption

    out = save(tmp_path / "figure.png", images, layout, panels)
    assert out.exists() and out.stat().st_size > 0
    assert save(tmp_path / "figure.pdf", images, layout, panels).exists()
    assert save(tmp_path / "figure.svg", images, layout, panels).exists()
    with pytest.raises(FigureError, match="cannot write"):
        save(tmp_path / "figure.docx", images, layout, panels)
    with pytest.raises(FigureError, match="at least one panel"):
        compose([], layout)


def test_render_panels_shares_camera_and_scale(structures):
    """The renderer is injected, so this runs without the GUI extras."""
    layout = FigureLayout(columns=2, width_mm=180, dpi=72)
    panels = [Panel(source=str(structures[n])) for n in ("nacl", "mgo")]
    seen = []

    def render(scene, size, camera_state):
        seen.append((scene.camera.radius, size, camera_state))
        return fake_image(size)

    images = render_panels(panels, layout, render=render)
    assert len(images) == 2
    assert images[0].shape[1::-1] == layout.panel_pixels(2)
    assert seen[0][0] == seen[1][0]  # one radius, so one scale
    assert seen[0][1] == seen[1][1]

    seen.clear()
    free = FigureLayout(columns=2, width_mm=180, dpi=72, share_scale=False)
    render_panels(panels, free, render=render)
    assert seen[0][0] != seen[1][0]  # each panel frames its own structure

    with pytest.raises(FigureError, match="at least one panel"):
        render_panels([], layout, render=render)
    with pytest.raises(FigureError, match="no file"):
        render_panels([Panel()], layout, render=render)


def test_render_figure_end_to_end(structures, tmp_path):
    pytest.importorskip("pygfx")  # drawing needs the GUI extras
    pytest.importorskip("PIL")
    layout = FigureLayout(columns=3, width_mm=85, dpi=100)
    panels = [Panel(source=str(p), caption=name.upper()) for name, p in structures.items()]
    out = render_figure(panels, layout, tmp_path / "figure.png")
    from PIL import Image

    with Image.open(out) as img:
        assert img.size[0] == pytest.approx(round(85 / 25.4 * 100), abs=2)
        assert img.size[1] < img.size[0]  # one row of three panels


def test_figure_plan_round_trips(tmp_path, structures):
    layout = FigureLayout(columns=3, width_mm=114.0, dpi=600, label_style="A",
                          share_camera=False)  # fmt: skip
    panels = tuple(Panel(source=str(p), caption=n) for n, p in structures.items())
    path = write_spec(tmp_path / "plan", FigureSpec(panels, layout, name="Figure 2"))
    assert path.name == "plan.lcfigure"
    back = read_spec(path)
    assert back.name == "Figure 2" and len(back.panels) == 3
    assert back.layout.dpi == 600 and back.layout.label_style == "A"
    assert back.layout.share_camera is False
    assert back.panels[0].caption == "nacl"
    assert isinstance(back.layout.background, tuple)

    (tmp_path / "bad.lcfigure").write_text("not json")
    with pytest.raises(FigureError, match="Could not read"):
        read_spec(tmp_path / "bad.lcfigure")
    (tmp_path / "other.lcfigure").write_text('{"hello": 1}')
    with pytest.raises(FigureError, match="not a figure plan"):
        read_spec(tmp_path / "other.lcfigure")
    (tmp_path / "new.lcfigure").write_text('{"format": 99, "panels": []}')
    with pytest.raises(FigureError, match="newer version"):
        read_spec(tmp_path / "new.lcfigure")
