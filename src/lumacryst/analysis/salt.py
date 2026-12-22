"""Molten-salt interfaces: charges, composition profiles, dissolution, coordination.

The questions a salt-corrosion model is built to answer (M13, M14, B38):

* what charge does each ion carry, so the cell can be handed to an MD code;
* how each species is distributed across the alloy–salt interface;
* which alloy atoms have left the alloy for the salt, and when;
* how many fluorines sit round a cation, and how that changes over a run.

Everything works on plain ASE ``Atoms`` frames and nothing here draws anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Formal charges of the ions of a fluoride melt and its usual impurities. They
#: are oxidation states, the starting point of every rigid-ion model of these
#: salts; a polarisable or machine-learned potential needs none of them. Chromium
#: is given as Cr(II), the state it dissolves in under reducing conditions; set it
#: to 3 for an oxidising melt.
FORMAL_CHARGES: dict[str, float] = {
    "Li": 1.0, "Na": 1.0, "K": 1.0, "Rb": 1.0, "Cs": 1.0,
    "Be": 2.0, "Mg": 2.0, "Ca": 2.0,
    "Zr": 4.0, "Th": 4.0, "U": 4.0,
    "Cr": 2.0, "Fe": 2.0, "Ni": 2.0, "Mn": 2.0, "Co": 2.0, "Mo": 3.0,
    "F": -1.0, "Cl": -1.0, "O": -2.0, "H": 1.0, "Te": 0.0,
}  # fmt: skip


class SaltError(ValueError):
    """The analysis cannot be done on what it was given."""


@dataclass
class ChargeReport:
    charges: np.ndarray  # one per atom; 0 for atoms that were not charged
    total: float
    per_element: dict[str, tuple[int, float]]  # element -> (atoms charged, charge each)
    unknown: list[str] = field(default_factory=list)

    @property
    def neutral(self) -> bool:
        return abs(self.total) < 1e-6

    def summary(self) -> str:
        parts = ", ".join(f"{n} {el} at {q:+g}" for el, (n, q) in self.per_element.items())
        text = f"{parts}. Total charge {self.total:+g} e"
        if not self.neutral:
            text += (": not neutral. Change a charge (Cr is +2 here; CrF3 needs +3), or "
                     "the MD code will refuse the cell or add a background charge")  # fmt: skip
        if self.unknown:
            text += f". No charge is known for {', '.join(self.unknown)}; left at 0"
        return text + "."


def formal_charges(atoms, indices=None, overrides: dict[str, float] | None = None) -> ChargeReport:
    """Formal charges for ``indices`` (default: every atom). Atoms outside
    ``indices``, such as the metal of an alloy slab, keep a charge of 0."""
    table = {**FORMAL_CHARGES, **(overrides or {})}
    symbols = atoms.get_chemical_symbols()
    chosen = range(len(atoms)) if indices is None else sorted({int(i) for i in indices})
    charges = np.zeros(len(atoms))
    per: dict[str, tuple[int, float]] = {}
    unknown: list[str] = []
    for i in chosen:
        if not 0 <= i < len(atoms):
            raise SaltError("the selection does not belong to this structure")
        element = symbols[i]
        if element not in table:
            if element not in unknown:
                unknown.append(element)
            continue
        charges[i] = table[element]
        per[element] = (per.get(element, (0, 0.0))[0] + 1, table[element])
    return ChargeReport(charges, float(charges.sum()), dict(sorted(per.items())), unknown)


def _heights(atoms, axis: int) -> tuple[np.ndarray, float]:
    """Each atom's height along the normal of the plane of the other two cell
    vectors, wrapped into the cell, and the cell's height along that normal."""
    cell = np.asarray(atoms.cell.array, float)
    others = [k for k in range(3) if k != axis]
    normal = np.cross(cell[others[0]], cell[others[1]])
    area = float(np.linalg.norm(normal))
    if area < 1e-9:
        raise SaltError("a profile needs a unit cell")
    normal /= area
    span = float(abs(cell[axis] @ normal))
    return (atoms.positions @ normal) % span, span


@dataclass
class Profile:
    """Number density of each element along one cell axis, averaged over frames."""

    centres: np.ndarray  # Å
    density: dict[str, np.ndarray]  # element -> atoms per Å³
    span: float
    frames: int

    def interface(self, element: str) -> float | None:
        """Where ``element``'s density falls to half its plateau, going up: the top
        of a slab made of it."""
        rho = self.density.get(element)
        if rho is None or rho.max() <= 0:
            return None
        half = 0.5 * float(np.percentile(rho[rho > 0], 75))
        above = np.flatnonzero(rho >= half)
        return float(self.centres[above[-1]]) if len(above) else None


def species_profile(frames, axis: int = 2, bin_width: float = 0.5) -> Profile:
    """Where each element is along ``axis`` (0, 1, 2 for a, b, c)."""
    frames = list(frames)
    if not frames:
        raise SaltError("there are no frames to average over")
    if not 0.05 <= bin_width <= 10:
        raise SaltError("the bin width must be between 0.05 and 10 Å")
    _h, span = _heights(frames[0], axis)
    nbins = max(2, round(span / bin_width))
    edges = np.linspace(0.0, span, nbins + 1)
    volume = abs(float(np.linalg.det(frames[0].cell.array))) / nbins
    counts: dict[str, np.ndarray] = {}
    for atoms in frames:
        heights, this_span = _heights(atoms, axis)
        symbols = np.array(atoms.get_chemical_symbols())
        scaled = heights * (span / this_span)  # a cell that breathes is mapped onto the first
        for element in sorted(set(symbols.tolist())):
            hist = np.histogram(scaled[symbols == element], bins=edges)[0]
            counts[element] = counts.get(element, np.zeros(nbins)) + hist
    density = {el: c / (len(frames) * volume) for el, c in sorted(counts.items())}
    return Profile(0.5 * (edges[:-1] + edges[1:]), density, span, len(frames))


@dataclass
class Dissolution:
    """Alloy atoms that have left the alloy."""

    surface: float  # height of the alloy's top surface in the first frame, Å
    margin: float
    counts: np.ndarray  # per frame: how many alloy atoms are beyond the margin
    atoms: list[int]  # those that are out in the last frame
    first_frame: dict[int, int]  # atom -> the frame it first left in
    by_element: dict[str, int]  # of ``atoms``

    def summary(self) -> str:
        if not self.atoms:
            return (f"No alloy atom is more than {self.margin:g} Å above the surface "
                    f"({self.surface:.2f} Å) in the last frame.")  # fmt: skip
        parts = ", ".join(f"{n} {el}" for el, n in self.by_element.items())
        n = len(self.atoms)
        verb = "s are" if n != 1 else " is"
        where = f"above the surface ({self.surface:.2f} Å) in the last frame"
        return f"{n} alloy atom{verb} more than {self.margin:g} Å {where}: {parts}."


def dissolved(frames, alloy_indices, axis: int = 2, margin: float = 2.5) -> Dissolution:
    """Which of the alloy's atoms have moved out into the salt.

    The surface is the height of the alloy's topmost atoms in the first frame (the
    98th percentile, so one adatom does not define it), and an atom counts as
    dissolved in a frame when it is more than ``margin`` Å above that. Heights are
    unwrapped from frame to frame, so an atom that crosses the top of the cell is
    still above the surface rather than back at the bottom.
    """
    frames = list(frames)
    alloy = np.array(sorted({int(i) for i in alloy_indices}), int)
    if not frames or not len(alloy):
        raise SaltError("give the frames and the atoms of the alloy")
    if alloy[-1] >= len(frames[0]):
        raise SaltError("the alloy atoms do not belong to this structure")
    first, span = _heights(frames[0], axis)
    surface = float(np.percentile(first[alloy], 98))
    height = first[alloy].copy()
    previous = height.copy()
    counts = np.zeros(len(frames), int)
    first_frame: dict[int, int] = {}
    out = np.zeros(len(alloy), bool)
    for k, atoms in enumerate(frames):
        if len(atoms) != len(frames[0]):
            raise SaltError("the frames must hold the same atoms throughout")
        now = _heights(atoms, axis)[0][alloy]
        step = now - previous
        step -= span * np.round(step / span)  # the short way round the boundary
        height = height + step if k else height
        previous = now
        out = height > surface + margin
        counts[k] = int(out.sum())
        for i in alloy[out]:
            first_frame.setdefault(int(i), k)
    symbols = frames[-1].get_chemical_symbols()
    gone = [int(i) for i in alloy[out]]
    by: dict[str, int] = {}
    for i in gone:
        by[symbols[i]] = by.get(symbols[i], 0) + 1
    return Dissolution(surface, float(margin), counts, gone, first_frame, dict(sorted(by.items())))


@dataclass
class CoordinationSeries:
    centre: str
    ligand: str
    cutoff: float
    mean: np.ndarray  # per frame
    histogram: dict[int, float]  # coordination number -> fraction of centre atoms, all frames

    def summary(self) -> str:
        common = max(self.histogram, key=self.histogram.get) if self.histogram else 0
        return (f"{self.centre} has {self.mean.mean():.2f} {self.ligand} within "
                f"{self.cutoff:g} Å on average ({self.mean[0]:.2f} in the first frame, "
                f"{self.mean[-1]:.2f} in the last); most often {common}.")  # fmt: skip


def coordination_series(frames, centre: str, ligand: str = "F", cutoff: float = 2.4,
                        centres=None) -> CoordinationSeries:  # fmt: skip
    """How many ``ligand`` atoms lie within ``cutoff`` Å of each ``centre`` atom,
    frame by frame (periodic). ``centres`` restricts it to some atoms, for example
    the chromium atoms that have dissolved."""
    from lumacryst.core.neighbors import neighbor_list

    frames = list(frames)
    if not frames:
        raise SaltError("there are no frames")
    if not 0.5 <= cutoff <= 8:
        raise SaltError("the cutoff must be between 0.5 and 8 Å")
    mean = np.zeros(len(frames))
    tally: dict[int, int] = {}
    total = 0
    for k, atoms in enumerate(frames):
        symbols = np.array(atoms.get_chemical_symbols())
        is_centre = symbols == centre
        if centres is not None:
            keep = np.zeros(len(atoms), bool)
            keep[[int(i) for i in centres if int(i) < len(atoms)]] = True
            is_centre &= keep
        if not is_centre.any():
            raise SaltError(f"there is no {centre} to look at in frame {k + 1}")
        if not (symbols == ligand).any():
            raise SaltError(f"there is no {ligand} in frame {k + 1}")
        i, j = neighbor_list("ij", atoms, float(cutoff))
        pair = is_centre[i] & (symbols[j] == ligand)
        cn = np.bincount(i[pair], minlength=len(atoms))[is_centre]
        mean[k] = cn.mean()
        for value, n in zip(*np.unique(cn, return_counts=True), strict=True):
            tally[int(value)] = tally.get(int(value), 0) + int(n)
        total += len(cn)
    histogram = {v: n / total for v, n in sorted(tally.items())}
    return CoordinationSeries(centre, ligand, float(cutoff), mean, histogram)
