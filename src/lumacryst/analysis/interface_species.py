"""What forms at a metal-water interface during a run (R44).

Surendralal et al. (Phys. Rev. Lett. 120, 246801, 2018, Fig. 2) follow the ions in an
ab initio run of Mg in water, by their height above the metal surface: OH on the
surface, H inside the metal, H2 leaving, H+ (as H3O+) crossing to the counter
electrode. This module makes that picture for any run, frame by frame, from the
atoms alone:

* each O is classified by how many H are within ``oh`` (1.25 Å): 2 → H2O, 1 → OH,
  0 → O, 3 → H3O+ (the excess proton, H+(aq));
* an H with no O within ``oh`` is H2 if another such H is within ``hh`` (0.9 Å),
  and H otherwise (adsorbed on or absorbed into the metal);
* a metal atom more than ``dissolved`` (3.5 Å) above the top metal layer of the first
  frame has left the surface (dissolved).

Heights are along the a × b normal from the top metal layer of the first frame.
Bonds are counted across the periodic boundaries. The cut-offs are geometric, so a
species caught mid-reaction can flicker between two classes for a frame or two.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SPECIES = ("H2O", "OH", "O", "H3O+", "H2", "H", "dissolved metal")


@dataclass
class SpeciesTimeline:
    times: np.ndarray  # ps
    counts: dict[str, np.ndarray]  # species -> count per frame
    heights: dict[str, list[tuple[float, float]]]  # species -> (time, height) points
    surface: float  # Å along the normal, of the top metal layer in the first frame
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{len(self.times)} frames, {self.times[0]:.2f}-{self.times[-1]:.2f} ps"]
        for name in SPECIES:
            c = self.counts[name]
            if c.any():
                first = self.times[int(np.argmax(c > 0))]
                lines.append(f"  {name}: {int(c[0])} at the start, {int(c[-1])} at the end, "
                             f"most {int(c.max())}; first seen at {first:.2f} ps")  # fmt: skip
        return "\n".join(lines + self.notes)


def classify(atoms, metal: set[str] | None = None, oh: float = 1.25, hh: float = 0.9):
    """Species of one frame: a dict species -> list of atom indices (the O for water
    species, both H for H2), with the counter electrode (Ne) and the electrolyte's
    other atoms left out."""
    from lumacryst.core.neighbors import neighbor_list

    symbols = np.array(atoms.get_chemical_symbols())
    i, j, d = neighbor_list("ijd", atoms, max(oh, hh))
    is_o, is_h = symbols == "O", symbols == "H"
    oh_pairs = (is_o[i] & is_h[j] & (d <= oh)) if len(i) else np.array([], bool)
    n_h = np.bincount(i[oh_pairs], minlength=len(atoms)) if len(i) else np.zeros(len(atoms), int)
    bonded_h = np.zeros(len(atoms), bool)
    if len(i):
        bonded_h[j[oh_pairs]] = True
    out: dict[str, list] = {name: [] for name in SPECIES}
    for k in np.flatnonzero(is_o):
        name = {2: "H2O", 1: "OH", 0: "O"}.get(int(n_h[k]), "H3O+")
        out[name].append(int(k))
    free = is_h & ~bonded_h
    paired = set()
    if len(i):
        hh_pairs = free[i] & free[j] & (d <= hh) & (i < j)
        for a, b in zip(i[hh_pairs], j[hh_pairs], strict=True):
            if a not in paired and b not in paired:
                out["H2"].append((int(a), int(b)))
                paired.update((int(a), int(b)))
    out["H"] = [int(k) for k in np.flatnonzero(free) if int(k) not in paired]
    return out


def timeline(frames, times=None, metal: set[str] | None = None, dissolved: float = 3.5,
             oh: float = 1.25, hh: float = 0.9) -> SpeciesTimeline:  # fmt: skip
    """Counts and heights of each species over the frames of a run."""
    if not frames:
        raise ValueError("there are no frames")
    times = np.arange(len(frames), dtype=float) if times is None else np.asarray(times, float)
    first = frames[0]
    symbols = np.array(first.get_chemical_symbols())
    if metal is None:
        metal = set(symbols) - {"H", "O", "Ne", "F", "Cl", "Li", "Na", "K", "Be", "C", "N"}
    is_metal = np.isin(symbols, list(metal))
    if not is_metal.any():
        raise ValueError("no metal atoms: say which elements are the metal")
    normal = np.cross(first.cell.array[0], first.cell.array[1])
    normal /= np.linalg.norm(normal)
    h0 = first.positions[is_metal] @ normal
    top = np.sort(h0)
    layer = top[top > top[-1] - 0.8]
    surface = float(layer.mean())
    metal_idx = np.flatnonzero(is_metal)
    counts = {name: np.zeros(len(frames), int) for name in SPECIES}
    heights: dict[str, list] = {name: [] for name in SPECIES}
    for f, (atoms, t) in enumerate(zip(frames, times, strict=True)):
        found = classify(atoms, metal, oh, hh)
        h = atoms.positions @ normal - surface
        # heights as close to the surface as the periodic cell allows
        length = abs(atoms.cell.array[2] @ normal)
        h = (h + length / 2) % length - length / 2
        for name, members in found.items():
            if name == "dissolved metal":
                continue
            counts[name][f] = len(members)
            for m in members:
                z = float(np.mean([h[x] for x in m])) if isinstance(m, tuple) else float(h[m])
                heights[name].append((float(t), z))
        left = metal_idx[h[metal_idx] > dissolved]
        counts["dissolved metal"][f] = len(left)
        heights["dissolved metal"] += [(float(t), float(h[k])) for k in left]
    notes = []
    if counts["H3O+"].any():
        notes.append("H3O+ marks an excess proton in the water (H+(aq)); a Zundel ion "
                     "H5O2+ shows as one H3O+ and one H2O")  # fmt: skip
    return SpeciesTimeline(times, counts, heights, surface, notes)
