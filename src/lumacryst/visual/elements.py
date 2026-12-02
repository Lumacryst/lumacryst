"""Element colour schemes and radii (E09)."""

from __future__ import annotations

import numpy as np
from ase.data import covalent_radii, vdw_radii
from ase.data.colors import cpk_colors, jmol_colors

COLOR_SCHEMES: dict[str, np.ndarray] = {
    "jmol": np.asarray(jmol_colors, dtype=np.float32),
    "cpk": np.asarray(cpk_colors, dtype=np.float32),
}
DEFAULT_SCHEME = "jmol"

_FALLBACK_COLOR = np.array([1.0, 0.0, 1.0], dtype=np.float32)  # magenta = "unknown"


def element_colors(numbers: np.ndarray, scheme: str = DEFAULT_SCHEME) -> np.ndarray:
    """(N, 4) sRGBA colours for atomic numbers."""
    table = COLOR_SCHEMES[scheme]
    numbers = np.asarray(numbers)
    rgb = np.where(
        (numbers >= 0)[:, None] & (numbers < len(table))[:, None],
        table[np.clip(numbers, 0, len(table) - 1)],
        _FALLBACK_COLOR,
    )
    return np.concatenate([rgb, np.ones((len(numbers), 1), np.float32)], axis=1)


def covalent_radius(numbers: np.ndarray) -> np.ndarray:
    return np.asarray(covalent_radii, dtype=np.float32)[np.asarray(numbers)]


def vdw_radius(numbers: np.ndarray) -> np.ndarray:
    """Van der Waals radii; elements without one use 1.6 × covalent radius."""
    numbers = np.asarray(numbers)
    vdw = np.asarray(vdw_radii, dtype=np.float32)
    r = np.full(len(numbers), np.nan, dtype=np.float32)
    ok = numbers < len(vdw)
    r[ok] = vdw[numbers[ok]]
    missing = np.isnan(r)
    r[missing] = 1.6 * covalent_radius(numbers[missing])
    return r
