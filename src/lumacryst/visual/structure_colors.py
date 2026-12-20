"""Colours for named structure types (fcc, hcp, bcc, ...), by name.

A structure-identification result is a kind per atom, and the kinds have colours
people already read without a legend: fcc green, hcp red, bcc blue. Those are the
defaults; a style can replace any of them (``Style.label_colors``), and a label
without an entry takes the next colour-blind-safe one.
"""

from __future__ import annotations

import numpy as np

#: The usual convention of atomistic visualisation. "other" is a light grey rather
#: than white so that it shows on a white canvas.
DEFAULTS: dict[str, str] = {
    "other": "#d2d2d2",
    "fcc": "#66cc66",
    "hcp": "#ff6666",
    "bcc": "#6666ff",
    "ico": "#f2cc33",
    "sc": "#a020f0",
    "cubic diamond": "#1e9ef0",
    "cubic diamond 1NN": "#6fd8e8",
    "cubic diamond 2NN": "#a5efe0",
    "hex diamond": "#ff9a1f",
    "hex diamond 1NN": "#f5c873",
    "hex diamond 2NN": "#f5e0a8",
    "graphene": "#a070ff",
    "hexagonal ice": "#ff9a1f",
    "cubic ice": "#1e9ef0",
    "interfacial ice": "#8fd0f0",
    "clathrate hydrate": "#e6447a",
    "interfacial clathrate": "#f0a8c0",
    # fcc planar faults: the fault colours of OVITO's convention where it has one
    "intrinsic stacking fault": "#e63a3a",
    "extrinsic stacking fault": "#f08c1e",
    "twin boundary": "#f2d21b",
    "multi-layer fault": "#9b4de0",
}


def _rgb(text: str) -> tuple[float, float, float]:
    text = text.lstrip("#")
    return tuple(int(text[k : k + 2], 16) / 255.0 for k in (0, 2, 4))


def colour_of(label: str, chosen=(), position: int = 0) -> tuple[float, float, float, float]:
    """The colour of one label: the style's choice, else the default for its name,
    else a safe colour by its position in the list."""
    for name, value in chosen or ():
        if name == label:
            return (*_rgb(value), 1.0)
    if label in DEFAULTS:
        return (*_rgb(DEFAULTS[label]), 1.0)
    from lumacryst.visual.colorblind import SAFE_COLORS

    return (*_rgb(SAFE_COLORS[position % len(SAFE_COLORS)]), 1.0)


def hex_of(label: str, chosen=(), position: int = 0) -> str:
    r, g, b, _ = colour_of(label, chosen, position)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def colours_for(codes: np.ndarray, labels, chosen=()) -> np.ndarray:
    """(N, 4) colours for per-atom codes into ``labels``."""
    table = np.array([colour_of(name, chosen, k) for k, name in enumerate(labels)], np.float32)
    values = np.asarray(codes, float)
    safe = np.clip(np.nan_to_num(values, nan=0.0).astype(int), 0, len(table) - 1)
    return table[safe]
