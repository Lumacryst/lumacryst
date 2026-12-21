"""One line about one atom, for the status bar when the mouse rests on it.

Everything here is read from what the data already holds: the bonds that are drawn,
the latest structure identification and the per-atom arrays. Nothing is computed
over the whole structure, so it costs the same for ten atoms as for a million.
"""

from __future__ import annotations

import numpy as np

from lumacryst.analysis.properties import INTERNAL, RENAMED, _unit

#: Per-atom arrays not worth a place in one line: bookkeeping, or shown otherwise.
SKIP = INTERNAL | {"occupancy", "spacegroup_kinds", "masses", "initial_magmoms"}
#: At most this many properties, so the line fits a status bar.
LIMIT = 4


def coordination(bonds, index: int) -> int | None:
    """Bonds of ``index`` among those drawn (hydrogen bonds left out), or None when
    the structure has no bonds worked out (too many atoms, or bonds turned off)."""
    if bonds is None:
        return None
    pairs = np.asarray(bonds.pairs)
    if not len(pairs):
        return 0
    covalent = np.asarray(bonds.kind) == 0
    p = pairs[covalent]
    # a bond to the atom's own periodic image is stored once and is two neighbours
    return int(np.count_nonzero(p[:, 0] == index) + np.count_nonzero(p[:, 1] == index))


def kind(data, index: int) -> str:
    """What the latest structure identification (PTM, CNA, ...) called this atom."""
    named = (getattr(data, "metadata", None) or {}).get("structure_id", {})
    if not named:
        return ""
    prop, info = list(named.items())[-1]
    labels = [str(label) for label in info.get("labels", ())]
    codes = data.structure.get_property(prop)
    if codes is None or not labels or index >= len(codes):
        return ""
    value = codes[index]
    if not np.isfinite(value):
        return ""
    k = int(value)
    return labels[k] if 0 <= k < len(labels) else ""


def _value(values: np.ndarray) -> float | None:
    values = np.asarray(values, float).ravel()
    if values.size == 1:
        return float(values[0])
    if values.size == 3:
        return float(np.linalg.norm(values))
    return None


def properties(data, index: int, limit: int = LIMIT) -> list[tuple[str, float, str]]:
    """(name, value, unit) of the atom's stored properties, the magnetic moment
    first: charges, moments, forces (their size), tags, ... up to ``limit``."""
    s = data.structure
    out: list[tuple[str, float, str]] = []
    magnetism = getattr(data, "magnetism", None)
    moments = getattr(magnetism, "moments", None) if magnetism is not None else None
    if moments is not None and index < len(moments):
        m = np.asarray(moments[index], float).ravel()
        value = float(m[-1]) if m.size == 3 and not m[:2].any() else _value(m)
        if value is not None:
            out.append(("moment", value, "μB"))
    for array in s.property_names:
        if len(out) >= limit:
            break
        if array in SKIP or array.endswith("_rmsd"):
            continue
        values = s.get_property(array)
        if values is None or values.dtype.kind not in "fiub" or index >= len(values):
            continue
        if array == "magmoms" and out and out[0][0] == "moment":
            continue
        name = RENAMED.get(array, array)
        if _is_identification(data, array):
            continue
        value = _value(values[index])
        if value is None or not np.isfinite(value):
            continue
        shown = f"|{name}|" if np.asarray(values[index]).size == 3 else name
        out.append((shown, value, _unit(name)))
    return out[:limit]


def _is_identification(data, array: str) -> bool:
    named = (getattr(data, "metadata", None) or {}).get("structure_id", {})
    return array in named


def describe(data, index: int) -> str:
    """``Fe #12 · (1.234, 0.000, 2.870) Å · 8 bonds · bcc · moment 2.20 μB``."""
    s = data.structure
    if s is None or not 0 <= index < len(s):
        return ""
    x, y, z = np.asarray(s.positions[index], float)
    parts = [f"{s.symbols[index]} #{index}", f"({x:.3f}, {y:.3f}, {z:.3f}) Å"]
    cn = coordination(getattr(data, "bonds", None), index)
    if cn is not None:
        parts.append("1 bond" if cn == 1 else f"{cn} bonds")
    label = kind(data, index)
    if label:
        parts.append(label)
    if bool(s.fixed[index]):
        parts.append("fixed")
    for name, value, unit in properties(data, index):
        number = f"{value:.0f}" if float(value).is_integer() and abs(value) < 1e6 else (
            f"{value:.3g}")  # fmt: skip
        parts.append(f"{name} {number}" + (f" {unit}" if unit else ""))
    return " · ".join(parts)
