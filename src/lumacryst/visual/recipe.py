"""Figure presets and render recipes (G07, G16).

A *preset* is a named set of style changes — a look for a journal figure, a poster
or a greyscale print. A *recipe* is everything needed to reproduce one figure: the
whole style, the camera, and which preset it started from. Recipes are small JSON
files, so they can live next to a manuscript and be reused for every figure in it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

#: File name suffix for a saved recipe.
SUFFIX = ".lcrecipe"
FORMAT_VERSION = 1

#: Named looks (G07). Each is a set of style fields; everything else is left alone.
PRESETS: dict[str, dict[str, Any]] = {
    "Screen": {
        "render_mode": "shaded", "background_mode": "white",
        "background": (1.0, 1.0, 1.0, 1.0), "show_axes": True, "mode": "ball-and-stick",
    },
    "Journal figure": {
        "render_mode": "shaded", "background_mode": "white",
        "background": (1.0, 1.0, 1.0, 1.0), "show_axes": False, "show_labels": False,
        "mode": "ball-and-stick", "bond_radius": 0.16, "atom_scale": 0.45,
    },
    "Greyscale print": {
        "render_mode": "line-art", "background_mode": "white",
        "background": (1.0, 1.0, 1.0, 1.0), "color_scheme": "colorblind",
        "show_axes": False, "mode": "ball-and-stick", "bond_radius": 0.18,
    },
    "Dark slide": {
        "render_mode": "shaded", "background_mode": "dark",
        "background": (0.14, 0.15, 0.17, 1.0), "show_axes": True,
        "mode": "ball-and-stick", "atom_scale": 0.55,
    },
    "Poster": {
        "render_mode": "shaded", "background_mode": "white",
        "background": (1.0, 1.0, 1.0, 1.0), "mode": "space-filling",
        "label_size": 1.2, "show_axes": False,
    },
    # touching matte atoms with dark gaps: grain boundaries, alloys, segregation
    "Matte solid": {
        "render_mode": "shaded", "background_mode": "white",
        "background": (1.0, 1.0, 1.0, 1.0), "mode": "space-filling",
        "show_axes": False, "show_cell": False, "materials": (),
        "ambient_occlusion": 0.6, "ao_radius": 2.0,
    },
}  # fmt: skip


def apply_preset(style, name: str):
    """``style`` with the preset's fields changed."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}")
    fields = {k: v for k, v in PRESETS[name].items() if hasattr(style, k)}
    return replace(style, **fields)


def matches(style, name: str) -> bool:
    """True when the style already has everything the preset asks for."""
    return all(getattr(style, k, None) == v for k, v in PRESETS.get(name, {}).items())


@dataclass(frozen=True)
class Recipe:
    """A saved look: style, camera and a name."""

    style: dict[str, Any] = field(default_factory=dict)
    camera: dict[str, Any] | None = None
    name: str = ""
    description: str = ""
    preset: str = ""
    app_version: str = ""
    format: int = FORMAT_VERSION

    def to_json(self) -> str:
        return json.dumps({
            "format": FORMAT_VERSION, "name": self.name, "description": self.description,
            "preset": self.preset, "app_version": self.app_version,
            "style": self.style, "camera": self.camera,
        }, indent=1)  # fmt: skip


class RecipeError(ValueError):
    pass


def from_style(style, camera=None, name: str = "", description: str = "",
               preset: str = "") -> Recipe:  # fmt: skip
    """A recipe for this look. Settings that belong to the structure rather than the
    look (how many cells are drawn, the isosurface level, which planes are shown) are
    left out, so a recipe can be used on any structure."""
    from lumacryst import __version__
    from lumacryst.visual.build import STRUCTURE_FIELDS, json_ready, style_to_dict

    look = {k: v for k, v in style_to_dict(style).items() if k not in STRUCTURE_FIELDS}
    return Recipe(style=look,
                  camera=json_ready(dict(camera)) if camera else None,
                  name=name, description=description, preset=preset,
                  app_version=__version__)  # fmt: skip


def save(path: str | Path, recipe: Recipe) -> Path:
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(SUFFIX)
    path.write_text(recipe.to_json(), encoding="utf-8")
    return path


def load(path: str | Path) -> Recipe:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise RecipeError(f"Could not read this recipe: {e}") from None
    if not isinstance(raw, dict) or "style" not in raw:
        raise RecipeError("This file is not a render recipe.")
    if int(raw.get("format", 1)) > FORMAT_VERSION:
        raise RecipeError("This recipe was written by a newer version of LumaCryst.")
    style = raw.get("style") or {}
    if not isinstance(style, dict):
        raise RecipeError("This recipe's style is damaged.")
    return Recipe(style=style, camera=raw.get("camera"), name=str(raw.get("name", "")),
                  description=str(raw.get("description", "")),
                  preset=str(raw.get("preset", "")),
                  app_version=str(raw.get("app_version", "")))  # fmt: skip


def style_from(recipe: Recipe, current=None):
    """The style a recipe describes, keeping anything it does not mention."""
    from lumacryst.visual.build import Style, style_from_dict

    base = current if current is not None else Style()
    return style_from_dict(recipe.style, base)
