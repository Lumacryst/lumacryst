"""Near-surface alloys (R23): a solute in chosen layers below the surface of a slab.

A near-surface alloy keeps the host's own surface layer (the "skin") and puts the
solute one or more layers down, where it changes the electronic structure of the
skin without being exposed itself: Cu or Ni in the second layer of Pt(111), for
example. Layers are counted from the surface, 1 being the surface layer itself, and
are found from the heights of the substrate atoms along the slab normal; adsorbates
are left out of the count.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class NearSurfaceError(ValueError):
    """The alloy cannot be made as asked."""


SIDES = ("top", "bottom", "both")


@dataclass
class NearSurfaceReport:
    element: str
    host: str
    replaced: dict[str, int]  # "top 2" -> how many atoms
    layers_found: int
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        parts = ", ".join(f"{n} in layer {k}" for k, n in self.replaced.items())
        text = f"{sum(self.replaced.values())} {self.host} → {self.element}: {parts}"
        return "\n".join([text, *self.notes])


def substrate_layers(atoms, tol: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """(layer from the top, layer from the bottom) of every atom; 0 for adsorbates.
    Both count from 1 at the outermost layer of the substrate."""
    from lumacryst.builders.adsorption import substrate_mask
    from lumacryst.builders.crystals import layer_index
    from lumacryst.core.data import Structure

    if atoms.cell.rank < 3:
        raise NearSurfaceError("a near-surface alloy needs a slab with a unit cell")
    sub = np.flatnonzero(substrate_mask(Structure.from_ase(atoms)))
    top = np.zeros(len(atoms), int)
    bottom = np.zeros(len(atoms), int)
    if len(sub):
        up = layer_index(atoms[sub.tolist()], tol)
        top[sub] = up.max() - up + 1
        bottom[sub] = up + 1
    return top, bottom


def near_surface_alloy(atoms, element: str, layers=(2,), fraction: float = 1.0,
                       side: str = "top", host: str | None = None, seed: int = 0,
                       tol: float = 0.5):  # fmt: skip
    """Replace ``fraction`` of the host atoms in each of ``layers`` (1 = surface) by
    ``element``, on the top face, the bottom face or both. Returns (atoms, report)."""
    from ase.data import atomic_numbers

    element = str(element).strip()
    if element not in atomic_numbers or element == "X":
        raise NearSurfaceError(f"{element or 'nothing'} is not an element")
    if side not in SIDES:
        raise NearSurfaceError("the side is top, bottom or both")
    if not 0.0 < float(fraction) <= 1.0:
        raise NearSurfaceError("the fraction is more than 0 and at most 1")
    chosen = sorted({int(k) for k in layers})
    if not chosen or chosen[0] < 1:
        raise NearSurfaceError("give layer numbers from 1 (the surface layer) down")
    top, bottom = substrate_layers(atoms, tol)
    count = int(top.max())
    if count == 0:
        raise NearSurfaceError("no substrate atoms were found")
    if chosen[-1] > count:
        raise NearSurfaceError(f"the slab has {count} layers; layer {chosen[-1]} is not there")
    symbols = np.array(atoms.get_chemical_symbols(), dtype=object)
    if host is None:
        pool = symbols[(top > 0) & np.isin(top, chosen)]
        values, counts = np.unique(pool.astype(str), return_counts=True)
        host = str(values[np.argmax(counts)])
    if host == element:
        raise NearSurfaceError(f"the layers are {host} already")
    faces = {"top": [("top", top)], "bottom": [("bottom", bottom)],
             "both": [("top", top), ("bottom", bottom)]}[side]  # fmt: skip
    rng = np.random.default_rng(int(seed))
    out = atoms.copy()
    new = symbols.copy()
    replaced: dict[str, int] = {}
    used = np.zeros(len(atoms), bool)
    for name, numbers in faces:
        for k in chosen:
            candidates = np.flatnonzero((numbers == k) & (symbols == host) & ~used)
            n = round(float(fraction) * len(candidates))
            if len(candidates) and n == 0:
                n = 1
            picked = rng.choice(candidates, size=n, replace=False) if n else []
            new[picked] = element
            used[picked] = True
            replaced[f"{name} {k}" if side == "both" else str(k)] = len(picked)
    out.set_chemical_symbols(list(new))
    notes = []
    if 1 in chosen:
        notes.append("layer 1 is the surface layer itself: that makes a surface alloy, not "
                     "a near-surface one")  # fmt: skip
    if side == "both" and 2 * chosen[-1] > count:
        notes.append("the layers asked for from the two faces overlap in a slab this thin")
    if side == "top" and chosen[-1] >= count - 1:
        notes.append("the alloyed layers reach the bottom of the slab: add layers, or fix "
                     "the bottom layers as bulk")  # fmt: skip
    if not sum(replaced.values()):
        notes.append(f"no {host} atoms were found in those layers")
    report = NearSurfaceReport(element, host, replaced, count, notes)
    return out, report
