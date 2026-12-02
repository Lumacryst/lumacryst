"""Small symmetry helpers (C01 groundwork), via spglib."""

from __future__ import annotations

import warnings

from lumacryst.core.data import Structure


def spacegroup_label(s: Structure, symprec: float = 1e-3) -> str:
    """e.g. "Fd-3m (227)", or "" when spglib finds nothing (no cell, bad geometry)."""
    try:
        import spglib

        cell = (s.cell, s.to_ase().get_scaled_positions(), s.numbers)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sg = spglib.get_spacegroup(cell, symprec=symprec)
        return sg or ""
    except Exception:
        return ""
