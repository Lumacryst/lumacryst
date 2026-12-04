"""Figure composer (G15): multi-panel figures ready for a journal.

A figure is a grid of rendered panels with (a), (b) … labels, laid out at a real
journal column width and saved at 300 or 600 dpi. Panels can share one camera and
one scale, so a comparison figure is honest: the same orientation, the same
ångströms per pixel, the same style in every panel.

The layout itself is plain data (JSON-serialisable), so a figure can be rebuilt from
a file; composition is done with Matplotlib, which also gives PDF, SVG and TIFF.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

MM_PER_INCH = 25.4

#: Column widths journals ask for, in millimetres.
JOURNAL_WIDTHS: dict[str, float] = {
    "Single column (85 mm)": 85.0,
    "1.5 column (114 mm)": 114.0,
    "Double column (180 mm)": 180.0,
    "Full page (190 mm)": 190.0,
}

#: How panel labels are written.
LABEL_STYLES: dict[str, str] = {
    "(a)": "({letter})",
    "a": "{letter}",
    "a.": "{letter}.",
    "(A)": "({LETTER})",
    "A": "{LETTER}",
    "none": "",
}

LABEL_POSITIONS = ("top left", "top right", "bottom left", "bottom right")
SUFFIX_FORMATS = {".png": "png", ".pdf": "pdf", ".svg": "svg", ".tif": "tiff",
                  ".tiff": "tiff", ".eps": "eps", ".jpg": "jpeg"}  # fmt: skip
FORMAT_VERSION = 1


class FigureError(ValueError):
    pass


@dataclass(frozen=True)
class Panel:
    """One panel: what to draw in it and what to call it."""

    source: str = ""  # structure or project file; empty when an image is supplied
    label: str = ""  # overrides the automatic letter
    caption: str = ""
    recipe: str = ""  # a .lcrecipe applied to this panel only
    camera: dict[str, Any] | None = None
    frame: int = 0

    @property
    def name(self) -> str:
        return Path(self.source).name if self.source else (self.label or "panel")


@dataclass(frozen=True)
class FigureLayout:
    """Everything about the sheet the panels are placed on."""

    columns: int = 2
    width_mm: float = 180.0
    dpi: int = 300
    panel_aspect: float = 4 / 3  # width / height of one panel
    gap_mm: float = 2.0
    margin_mm: float = 0.0
    background: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    transparent: bool = False
    label_style: str = "(a)"
    label_position: str = "top left"
    label_size_pt: float = 9.0
    label_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    caption_size_pt: float = 8.0
    share_camera: bool = True  # every panel uses the first panel's camera
    share_scale: bool = True  # every panel is drawn at the same ångströms per pixel

    def __post_init__(self):
        if self.columns < 1:
            raise FigureError("a figure needs at least one column")
        if self.width_mm <= 0 or self.dpi <= 0 or self.panel_aspect <= 0:
            raise FigureError("width, dpi and panel aspect must be positive")
        if self.label_style not in LABEL_STYLES:
            raise FigureError(f"unknown label style {self.label_style!r}")
        if self.label_position not in LABEL_POSITIONS:
            raise FigureError(f"unknown label position {self.label_position!r}")

    def rows(self, n_panels: int) -> int:
        return max(1, -(-int(n_panels) // self.columns))

    def panel_mm(self, n_panels: int = 1) -> tuple[float, float]:
        """Size of one panel on paper, in millimetres."""
        columns = min(self.columns, max(1, n_panels))
        usable = self.width_mm - 2 * self.margin_mm - self.gap_mm * (columns - 1)
        if usable <= 0:
            raise FigureError("the margins and gaps leave no room for the panels")
        width = usable / columns
        return width, width / self.panel_aspect

    def panel_pixels(self, n_panels: int = 1) -> tuple[int, int]:
        """Size to render one panel at, so nothing is up-scaled."""
        w_mm, h_mm = self.panel_mm(n_panels)
        return (max(16, round(w_mm / MM_PER_INCH * self.dpi)),
                max(16, round(h_mm / MM_PER_INCH * self.dpi)))  # fmt: skip

    def caption_mm(self, captions: bool = False) -> float:
        """Room under each panel for its caption, in millimetres."""
        return (self.caption_size_pt * 1.8 / 72.0) * MM_PER_INCH if captions else 0.0

    def figure_mm(self, n_panels: int, captions: bool = False) -> tuple[float, float]:
        rows = self.rows(n_panels)
        _w, h_mm = self.panel_mm(n_panels)
        cell = h_mm + self.caption_mm(captions)
        height = rows * cell + self.gap_mm * (rows - 1) + 2 * self.margin_mm
        return self.width_mm, height

    def label_for(self, index: int, panel: Panel | None = None) -> str:
        if panel is not None and panel.label:
            return panel.label
        template = LABEL_STYLES[self.label_style]
        if not template:
            return ""
        letter = _letters(index)
        return template.format(letter=letter, LETTER=letter.upper())


def _letters(index: int) -> str:
    """0 → a, 25 → z, 26 → aa."""
    out = ""
    index = int(index)
    while True:
        out = chr(ord("a") + index % 26) + out
        index = index // 26 - 1
        if index < 0:
            return out


# ------------------------------------------------------------------ rendering panels
def scene_for(panel: Panel, style=None, base_recipe: str = ""):
    """(RenderScene, camera state) for a panel, opened headlessly from its file."""
    from lumacryst.pipeline.document import Document
    from lumacryst.visual import recipe as recipes
    from lumacryst.visual.build import Style, build_scene

    if not panel.source:
        raise FigureError("this panel has no file to draw")
    document = Document.open(panel.source)
    if panel.frame:
        document.set_frame(panel.frame)
    panel_style = style if style is not None else Style()
    for path in (base_recipe, panel.recipe):
        if path:
            panel_style = recipes.style_from(recipes.load(path), panel_style)
    return build_scene(document.data, panel_style), panel.camera


def render_panels(panels, layout: FigureLayout, style=None, recipe: str = "",
                  safe_mode: bool = False, render=None) -> list[np.ndarray]:  # fmt: skip
    """Render every panel at the layout's panel size, sharing camera and scale as the
    layout asks. ``render`` can replace the renderer (used by the tests)."""
    from dataclasses import replace as _replace

    if render is None:
        from lumacryst.render.realtime.view import render_image

        def render(scene, size, camera_state):
            return render_image(scene, size=size, camera_state=camera_state,
                                transparent=layout.transparent, safe_mode=safe_mode)  # fmt: skip

    panels = list(panels)
    if not panels:
        raise FigureError("a figure needs at least one panel")
    size = layout.panel_pixels(len(panels))
    scenes = [scene_for(p, style, recipe) for p in panels]
    if layout.share_scale:
        # the camera frames a sphere of this radius, so one radius for all panels
        # means the same ångströms per pixel everywhere
        radius = max(float(scene.camera.radius) for scene, _c in scenes)
        scenes = [(_replace(scene, camera=_replace(scene.camera, radius=radius)), cam)
                  for scene, cam in scenes]  # fmt: skip
    shared = scenes[0][1] if layout.share_camera else None
    images = []
    for scene, camera in scenes:
        images.append(np.asarray(render(scene, size, shared or camera)))
    return images


# ------------------------------------------------------------------ composing
def compose(images, layout: FigureLayout, panels=None, labels=None):
    """A Matplotlib figure with the images laid out as the layout says."""
    from matplotlib.figure import Figure

    images = [np.asarray(img) for img in images]
    if not images:
        raise FigureError("a figure needs at least one panel")
    panels = list(panels) if panels else [Panel() for _ in images]
    n = len(images)
    rows, columns = layout.rows(n), min(layout.columns, n)
    captions = any(p.caption for p in panels)
    w_mm, h_mm = layout.figure_mm(n, captions)
    figure = Figure(figsize=(w_mm / MM_PER_INCH, h_mm / MM_PER_INCH), dpi=layout.dpi)
    if not layout.transparent:
        figure.patch.set_facecolor(layout.background[:3])
        figure.patch.set_alpha(layout.background[3] if len(layout.background) > 3 else 1.0)
    else:
        figure.patch.set_alpha(0.0)
    gap_w = layout.gap_mm / w_mm if w_mm else 0.0
    gap_h = layout.gap_mm / h_mm if h_mm else 0.0
    margin_w = layout.margin_mm / w_mm if w_mm else 0.0
    margin_h = layout.margin_mm / h_mm if h_mm else 0.0
    caption_h = layout.caption_mm(captions) / h_mm if h_mm else 0.0
    panel_w = (1 - 2 * margin_w - gap_w * (columns - 1)) / columns
    cell_h = (1 - 2 * margin_h - gap_h * (rows - 1)) / rows
    panel_h = cell_h - caption_h
    for k, image in enumerate(images):
        row, column = divmod(k, columns)
        left = margin_w + column * (panel_w + gap_w)
        bottom = 1 - margin_h - (row + 1) * cell_h - row * gap_h + caption_h
        axes = figure.add_axes((left, bottom, panel_w, panel_h))
        axes.imshow(image, interpolation="none", aspect="auto")
        axes.set_axis_off()
        label = labels[k] if labels else layout.label_for(k, panels[k])
        if label:
            _draw_label(axes, label, layout)
        caption = panels[k].caption if k < len(panels) else ""
        if caption:
            figure.text(left + panel_w / 2, bottom - caption_h * 0.35, caption,
                        ha="center", va="center", fontsize=layout.caption_size_pt,
                        color=layout.label_color)  # fmt: skip
    return figure


def _draw_label(axes, text: str, layout: FigureLayout) -> None:
    vertical, horizontal = layout.label_position.split()
    x = 0.02 if horizontal == "left" else 0.98
    y = 0.98 if vertical == "top" else 0.02
    axes.text(x, y, text, transform=axes.transAxes,
              ha="left" if horizontal == "left" else "right",
              va="top" if vertical == "top" else "bottom",
              fontsize=layout.label_size_pt, fontweight="bold",
              color=layout.label_color)  # fmt: skip


def save(path: str | Path, images, layout: FigureLayout, panels=None) -> Path:
    """Compose and write the figure. The format follows the file name."""
    path = Path(path)
    fmt = SUFFIX_FORMATS.get(path.suffix.lower())
    if fmt is None:
        kinds = ", ".join(sorted(SUFFIX_FORMATS))
        raise FigureError(f"cannot write {path.suffix or 'a file without a suffix'}; use {kinds}")
    figure = compose(images, layout, panels)
    figure.savefig(path, dpi=layout.dpi, format=fmt,
                   transparent=layout.transparent)  # fmt: skip
    return path


def render_figure(panels, layout: FigureLayout, path: str | Path, style=None,
                  recipe: str = "", safe_mode: bool = False) -> Path:  # fmt: skip
    """Open every panel's file, render it and write the finished figure (G15)."""
    images = render_panels(panels, layout, style=style, recipe=recipe, safe_mode=safe_mode)
    return save(path, images, layout, panels)


# ------------------------------------------------------------------ saving the plan
@dataclass(frozen=True)
class FigureSpec:
    """A figure's plan: the panels and the layout, as a file."""

    panels: tuple[Panel, ...] = ()
    layout: FigureLayout = field(default_factory=FigureLayout)
    name: str = ""
    format: int = FORMAT_VERSION

    def to_json(self) -> str:
        return json.dumps({"format": FORMAT_VERSION, "name": self.name,
                           "layout": asdict(self.layout),
                           "panels": [asdict(p) for p in self.panels]}, indent=1)  # fmt: skip


def write_spec(path: str | Path, spec: FigureSpec) -> Path:
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".lcfigure")
    path.write_text(spec.to_json(), encoding="utf-8")
    return path


def read_spec(path: str | Path) -> FigureSpec:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise FigureError(f"Could not read this figure: {e}") from None
    if not isinstance(raw, dict) or "panels" not in raw:
        raise FigureError("This file is not a figure plan.")
    if int(raw.get("format", 1)) > FORMAT_VERSION:
        raise FigureError("This figure was written by a newer version of LumaCryst.")
    layout = FigureLayout()
    known = {f: getattr(layout, f) for f in asdict(layout)}
    given = {k: v for k, v in (raw.get("layout") or {}).items() if k in known}
    for key, value in list(given.items()):
        if isinstance(known[key], tuple) and isinstance(value, list):
            given[key] = tuple(value)
    layout = replace(layout, **given)
    panels = []
    for entry in raw.get("panels") or []:
        if not isinstance(entry, dict):
            continue
        fields = {k: v for k, v in entry.items() if k in asdict(Panel())}
        panels.append(Panel(**fields))
    return FigureSpec(tuple(panels), layout, str(raw.get("name", "")))
