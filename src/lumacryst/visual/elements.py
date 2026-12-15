"""Element colour schemes and radii (E09)."""

from __future__ import annotations

import logging

import numpy as np
from ase.data import covalent_radii, vdw_radii
from ase.data.colors import cpk_colors, jmol_colors

log = logging.getLogger(__name__)


def _vesta_table() -> np.ndarray:
    """VESTA's element colours, as pymatgen tabulates them (E09).

    These are the colours a crystallographer coming from VESTA expects — pale yellow
    sodium, scarlet oxygen — and they are not ours to retype: pymatgen ships the table
    (MIT) in ``pymatgen.vis.structure_vtk.EL_COLORS``, so we read it from there, which
    is also the rule everywhere else in this project. Elements the table does not name
    fall back to Jmol's colour rather than to magenta, since a missing entry in a
    hand-kept table is not the same as an element nobody has a colour for.
    """
    table = np.asarray(jmol_colors, dtype=np.float32).copy()
    try:
        from ase.data import atomic_numbers
        from pymatgen.vis.structure_vtk import EL_COLORS

        for symbol, rgb in EL_COLORS["VESTA"].items():
            z = atomic_numbers.get(symbol)
            if z is not None and z < len(table):
                table[z] = np.asarray(rgb, dtype=np.float32) / 255.0
    except Exception as error:  # pragma: no cover - a pymatgen without the table
        log.warning("VESTA colours are not available (%s); using Jmol's", error)
    return table


class _Schemes(dict):
    """The colour tables by name. VESTA's is read from pymatgen the first time it is
    asked for: importing pymatgen for it when the program starts cost a noticeable
    part of the start-up for a table most sessions never use (R43)."""

    def __getitem__(self, name):
        table = super().__getitem__(name)
        if table is None:
            table = _vesta_table()
            super().__setitem__(name, table)
        return table

    def get(self, name, default=None):
        return self[name] if name in self else default  # noqa: SIM401 (self[name] fills it)

    def values(self):
        return [self[name] for name in self]

    def items(self):
        return [(name, self[name]) for name in self]


COLOR_SCHEMES: dict[str, np.ndarray] = _Schemes(
    jmol=np.asarray(jmol_colors, dtype=np.float32),
    cpk=np.asarray(cpk_colors, dtype=np.float32),
    vesta=None,  # filled on first use
)
DEFAULT_SCHEME = "jmol"
#: Colours chosen per structure so that its elements stay distinct for colour-blind
#: readers and in greyscale (G14); not a fixed table, so it has no entry above.
SAFE_SCHEME = "colorblind"
SCHEMES = (*COLOR_SCHEMES, SAFE_SCHEME)

_FALLBACK_COLOR = np.array([1.0, 0.0, 1.0], dtype=np.float32)  # magenta = "unknown"


def safe_colors(numbers: np.ndarray) -> dict[int, np.ndarray]:
    """A colour-blind-safe colour for each element present, by atomic number (G14)."""
    from lumacryst.visual.colorblind import safe_palette

    present = sorted({int(z) for z in np.asarray(numbers).ravel()})
    palette = safe_palette(len(present))
    return dict(zip(present, palette.astype(np.float32), strict=True))


def element_colors(numbers: np.ndarray, scheme: str = DEFAULT_SCHEME) -> np.ndarray:
    """(N, 4) sRGBA colours for atomic numbers."""
    numbers = np.asarray(numbers)
    if scheme == SAFE_SCHEME:
        lookup = safe_colors(numbers)
        rgb = np.array([lookup[int(z)] for z in numbers], dtype=np.float32).reshape(-1, 3)
        return np.concatenate([rgb, np.ones((len(numbers), 1), np.float32)], axis=1)
    table = COLOR_SCHEMES[scheme]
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
