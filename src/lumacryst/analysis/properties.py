"""Per-atom properties (A12) and the values the viewport can colour by (E09).

Two kinds of property are offered together:

* **computed**: coordination number, height, fractional coordinates, distance from
  the centre, atomic number, charge or force magnitude from a run, moment;
* **stored**: any per-atom array the file brought (charges, forces, velocities,
  tags) and any array imported or set by the user.

They are listed the same way, so "colour by" and the property table work on both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import DataCollection

#: Arrays ASE keeps for its own bookkeeping; not offered as properties.
INTERNAL = {"positions", "numbers", "momenta"}
#: ASE's names for arrays, as the user knows them.
RENAMED = {"initial_charges": "charge", "initial_magmoms": "initial moment",
           "tags": "tag"}  # fmt: skip


@dataclass(frozen=True)
class Property:
    name: str
    values: np.ndarray
    unit: str = ""
    stored: bool = False  # an array of the structure rather than something computed
    array: str = ""  # the array it lives in, when the structure stores it

    @property
    def label(self) -> str:
        return f"{self.name} ({self.unit})" if self.unit else self.name

    @property
    def finite(self) -> np.ndarray:
        v = np.asarray(self.values, float)
        return v[np.isfinite(v)]

    def range(self) -> tuple[float, float]:
        v = self.finite
        if not len(v):
            return 0.0, 1.0
        lo, hi = float(v.min()), float(v.max())
        return (lo, hi) if hi > lo else (lo, lo + 1.0)

    def summary(self) -> str:
        v = self.finite
        if not len(v):
            return "no values"
        return f"{v.min():.4g} … {v.max():.4g} (mean {v.mean():.4g})"


def names(data: DataCollection) -> list[str]:
    """Every property that can be shown or coloured by, computed ones first."""
    return [p.name for p in properties(data)]


def properties(data: DataCollection) -> list[Property]:
    s = data.structure if data is not None else None
    if s is None or len(s) == 0:
        return []
    out = [
        Property("coordination", _coordination(data)),
        Property("x", np.asarray(s.positions)[:, 0], "Å"),
        Property("y", np.asarray(s.positions)[:, 1], "Å"),
        Property("z", np.asarray(s.positions)[:, 2], "Å"),
        Property("atomic number", np.asarray(s.numbers, float)),
    ]
    if s.has_cell:
        frac = np.asarray(s.to_ase().get_scaled_positions(wrap=False))
        out += [Property(f"fractional {axis}", frac[:, k]) for k, axis in enumerate("abc")]
    out.append(Property("distance from centre", _from_centre(s), "Å"))
    occupancies = _occupancies(data)
    if occupancies is not None:
        out.append(Property("occupancy", occupancies))
    if data.magnetism is not None:
        moments = np.asarray(getattr(data.magnetism, "moments", np.zeros((len(s), 3))))
        out.append(Property("magnetic moment", _collinear(moments), "μB"))
    velocity = _velocities(s)
    if velocity is not None:
        out.append(Property("|velocity|", np.linalg.norm(velocity, axis=1), "Å/fs", stored=True))
    for stored_name in s.property_names:
        if stored_name in INTERNAL:
            continue
        name = RENAMED.get(stored_name, stored_name)
        values = s.get_property(stored_name)
        if values is None or values.dtype.kind not in "fiub":
            continue
        if values.ndim == 1:
            out.append(Property(name, values.astype(float), _unit(name), True, stored_name))
        elif values.ndim == 2 and values.shape[1] == 3:
            out.append(Property(f"|{name}|", np.linalg.norm(values, axis=1), _unit(name),
                                True))  # fmt: skip
            out += [Property(f"{name} {axis}", values[:, k].astype(float), _unit(name), True)
                    for k, axis in enumerate("xyz")]  # fmt: skip
    return out


def get(data: DataCollection, name: str) -> Property:
    for p in properties(data):
        if p.name == name:
            return p
    raise KeyError(name)


def array_name(data: DataCollection, name: str) -> str | None:
    """The array a property lives in, or None when it is computed (or a component of a
    vector, which is not edited on its own)."""
    try:
        return get(data, name).array or None
    except KeyError:
        return None


def values_of(data: DataCollection, name: str) -> np.ndarray | None:
    """Values of a property, or None when the data does not have it."""
    try:
        return np.asarray(get(data, name).values, float)
    except KeyError:
        return None


def _velocities(s) -> np.ndarray | None:
    """Velocities in Å/fs from ASE's momenta, when the file carried them."""
    if s.get_property("momenta") is None:
        return None
    v = np.asarray(s.to_ase().get_velocities(), float)
    from ase.units import fs

    return v * fs


def _unit(name: str) -> str:
    lowered = name.lower()
    if "force" in lowered:
        return "eV/Å"
    if "charge" in lowered:
        return "e"
    if "velocit" in lowered:
        return "Å/fs"
    if "magmom" in lowered or "moment" in lowered:
        return "μB"
    return ""


def _coordination(data: DataCollection) -> np.ndarray:
    from lumacryst.analysis.coordination import coordination

    try:
        return coordination(data).numbers.astype(float)
    except ValueError:
        return np.zeros(len(data.structure))


def _occupancies(data: DataCollection) -> np.ndarray | None:
    """How full each site is (A02); None when the file said nothing about it."""
    from lumacryst.io.occupancy import sites_from

    sites = sites_from(data.metadata)
    if not sites:
        return None
    values = np.ones(len(data.structure))
    for i, site in sites.items():
        if 0 <= i < len(values):
            values[i] = site.total
    return values


def _from_centre(s) -> np.ndarray:
    pos = np.asarray(s.positions, float)
    centre = np.asarray(s.cell, float).sum(axis=0) / 2 if s.has_cell else pos.mean(axis=0)
    return np.linalg.norm(pos - centre, axis=1)


def _collinear(moments: np.ndarray) -> np.ndarray:
    m = np.atleast_2d(np.asarray(moments, float))
    return m[:, 2] if m.ndim == 2 and m.shape[1] == 3 else m.ravel()
