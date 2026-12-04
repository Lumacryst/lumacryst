"""Colour maps for colouring atoms by a property (E09).

Only maps that are perceptually uniform (equal steps in the data look like equal
steps in colour) or diverging around a middle are offered, and each says whether
it survives colour-blind vision and greyscale printing (G14).
"""

from __future__ import annotations

import numpy as np

#: name → (what it is for, safe for colour-blind readers and in greyscale)
MAPS: dict[str, tuple[str, bool]] = {
    "viridis": ("values that run from low to high", True),
    "cividis": ("low to high, made for colour-blind readers", True),
    "plasma": ("low to high, warmer", True),
    "Greys": ("low to high, greyscale only", True),
    "coolwarm": ("values around a middle (charges, moments)", False),
    "RdBu_r": ("values around a middle, stronger", False),
    "turbo": ("fine detail; hard to read in greyscale", False),
}
DEFAULT_MAP = "viridis"
#: Maps centred on zero rather than on the middle of the range.
DIVERGING = ("coolwarm", "RdBu_r")


def colormap(name: str = DEFAULT_MAP):
    from matplotlib import colormaps

    try:
        return colormaps[name]
    except KeyError:
        return colormaps[DEFAULT_MAP]


def limits(values: np.ndarray, name: str = DEFAULT_MAP,
           given: tuple[float, float] | None = None) -> tuple[float, float]:  # fmt: skip
    """The range to map onto the colours: the given one, else the values' own range
    (symmetric around zero for a diverging map, so white sits at zero)."""
    if given is not None and given[1] > given[0]:
        return float(given[0]), float(given[1])
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return 0.0, 1.0
    lo, hi = float(v.min()), float(v.max())
    if name in DIVERGING:
        span = max(abs(lo), abs(hi)) or 1.0
        return -span, span
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def colors_for(values: np.ndarray, name: str = DEFAULT_MAP,
               given: tuple[float, float] | None = None) -> np.ndarray:  # fmt: skip
    """(N, 4) sRGBA colours for per-atom values; values outside the range are clipped
    and missing values (NaN) come out grey."""
    v = np.asarray(values, float)
    lo, hi = limits(v, name, given)
    t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    rgba = np.asarray(colormap(name)(np.nan_to_num(t, nan=0.0)), dtype=np.float32)
    rgba[~np.isfinite(v)] = (0.6, 0.6, 0.6, 1.0)
    return rgba


def gradient(name: str = DEFAULT_MAP, steps: int = 256) -> np.ndarray:
    """(steps, 4) colours from the low end to the high end, for a colour bar."""
    return np.asarray(colormap(name)(np.linspace(0, 1, steps)), dtype=np.float32)
