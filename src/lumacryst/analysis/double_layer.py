"""The electric double layer at an electrode-water interface, from a trajectory (R27).

Profiles along the surface normal, averaged over the frames of a run:

* **water density** (g/cm³, from the oxygens) and **orientation**: the angle theta
  between each water's dipole (from O to the midpoint of its two H) and the normal,
  as <cos theta>(z) and the distribution of cos theta in the first layer;
* **charge density** from charges per element (or the run's own per-atom charges)
  and the **electrostatic potential** by integrating Poisson's equation twice,
  phi''(z) = -rho(z) / eps0, from the middle of the electrode, where the field is
  taken as zero (done exactly for the point charges, as charged sheets, so the bin
  width does not shift a dipole's step); the **potential drop** is phi in the bulk
  water against phi at the electrode.

Water molecules are found as oxygens with exactly two hydrogens within 1.25 Å
(minimum image); others (hydroxide, hydronium) are counted apart.

For the **differential capacitance** a table of surface charge against electrode
potential (from runs at several charges, or from R26) gives C = d sigma / dU.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS0 = 0.0055263494  # e^2 / (eV Å): vacuum permittivity in these units
WATER_MASS = 18.01528  # g/mol
AMU_A3_TO_G_CM3 = 1.66053906660


class DoubleLayerError(ValueError):
    """The run cannot be analysed as an interface."""


def _normal(atoms, axis: int) -> tuple[np.ndarray, float]:
    """Unit normal to the cell faces spanned by the other two axes, and the period."""
    cell = atoms.cell.array
    a, b = (cell[i] for i in range(3) if i != axis)
    n = np.cross(a, b)
    n /= np.linalg.norm(n)
    if n @ cell[axis] < 0:
        n = -n
    return n, float(cell[axis] @ n)


def waters(atoms, cutoff: float = 1.25) -> tuple[list[tuple[int, int, int]], int]:
    """(O, H, H) of each water, and how many other O-H groups there are."""
    from lumacryst.core.neighbors import neighbor_list

    symbols = np.array(atoms.get_chemical_symbols())
    i, j = neighbor_list("ij", atoms, cutoff)
    keep = (symbols[i] == "O") & (symbols[j] == "H")
    found, others = [], 0
    for o in np.flatnonzero(symbols == "O"):
        hs = j[keep & (i == o)]
        if len(hs) == 2:
            found.append((int(o), int(hs[0]), int(hs[1])))
        elif len(hs):
            others += 1
    return found, others


@dataclass
class Profiles:
    z: np.ndarray  # Å, bin centres along the normal, from the cell origin
    water_density: np.ndarray  # g/cm^3
    cos_theta: np.ndarray  # <cos theta> per bin (nan where empty)
    charge: np.ndarray  # e/Å^3
    potential: np.ndarray  # V
    electrode: tuple[float, float]  # Å, span of the electrode atoms along the normal
    first_layer: np.ndarray  # cos theta of every water in the first layer
    frames: int
    notes: list[str] = field(default_factory=list)
    drop: float | None = None  # V, bulk water against the electrode

    def summary(self) -> str:
        lines = [f"{self.frames} frames; electrode from {self.electrode[0]:.2f} to "
                 f"{self.electrode[1]:.2f} Å along the normal"]  # fmt: skip
        bulk = self.water_density[self.water_density > 0]
        if bulk.size:
            mid = np.nanmedian(bulk)
            lines.append(f"water density: bulk {mid:.3f} g/cm³, highest "
                         f"{self.water_density.max():.3f} g/cm³ (first layer)")  # fmt: skip
        if self.first_layer.size:
            lines.append(f"first layer: {self.first_layer.size} water positions, "
                         f"<cos θ> = {self.first_layer.mean():+.3f} "
                         "(+1: H pointing away from the electrode)")  # fmt: skip
        if self.drop is not None:
            lines.append(f"potential drop, bulk water against the electrode: {self.drop:+.3f} V")
        return "\n".join(lines + self.notes)


def _charges(atoms, charges: dict[str, float] | None) -> np.ndarray:
    if charges:
        return np.array([charges.get(s, 0.0) for s in atoms.get_chemical_symbols()], float)
    if atoms.has("initial_charges") and np.any(atoms.get_initial_charges()):
        return atoms.get_initial_charges()
    if "charge" in atoms.arrays:
        return np.asarray(atoms.arrays["charge"], float)
    return np.zeros(len(atoms))


def electrode_atoms(atoms, electrode: tuple[str, ...] | None = None) -> np.ndarray:
    """Mask of the electrode: the elements named, or else the commonest element that
    is not H or O (so ions in the water are not taken for it)."""
    symbols = np.array(atoms.get_chemical_symbols())
    if not electrode:
        others = [s for s in symbols if s not in ("H", "O")]
        if not others:
            return np.zeros(len(symbols), bool)
        values, counts = np.unique(others, return_counts=True)
        electrode = (values[int(np.argmax(counts))],)
    return np.isin(symbols, electrode)


def profiles(frames, axis: int = 2, bin_width: float = 0.2, charges=None,
             electrode: tuple[str, ...] | None = None, layer: float = 3.5) -> Profiles:  # fmt: skip
    """Density, orientation, charge and potential profiles over ``frames``.

    The electrode must be one slab; water on both of its sides (across the periodic
    boundary) is folded onto one coordinate: the height above the electrode's nearest
    face, so the two interfaces add up. ``layer`` (Å from the electrode's surface
    atoms) is how deep the first water layer is taken to reach."""
    frames = list(frames)
    if not frames:
        raise DoubleLayerError("no frames")
    first = frames[0]
    n, period = _normal(first, axis)
    if period <= 0:
        raise DoubleLayerError("the cell has no extent along that axis")
    nbins = max(8, round(period / bin_width))
    edges = np.linspace(0, period, nbins + 1)
    dz = edges[1] - edges[0]
    area = float(np.linalg.norm(np.cross(*(first.cell.array[i] for i in range(3) if i != axis))))
    count = np.zeros(nbins)
    cos_sum = np.zeros(nbins)
    rho = np.zeros(nbins)
    first_layer, notes = [], []
    lo_hi, sheets = [], []
    other_total = 0
    for atoms in frames:
        h = (atoms.positions @ n) % period
        metal = electrode_atoms(atoms, electrode)
        if not metal.any():
            raise DoubleLayerError("no electrode atoms: name the electrode's elements")
        hm = np.sort(h[metal])
        # the electrode as one slab: start it after the widest gap between its atoms
        gaps = np.diff(np.append(hm, hm[0] + period))
        k = int(np.argmax(gaps))
        start = hm[(k + 1) % len(hm)]
        span = (float(start), float(start + period - gaps[k]))
        lo_hi.append(span)
        q = _charges(atoms, charges)
        rho += np.histogram(h, edges, weights=q)[0]
        sheets.append((h, q))
        found, others = waters(atoms)
        other_total += others
        if not found:
            continue
        o = np.array([w[0] for w in found])
        hydrogen_mid = np.array([(atoms.positions[w[1]] + atoms.positions[w[2]]) / 2
                                 for w in found])  # fmt: skip
        from ase.geometry import find_mic

        dip, _ = find_mic(hydrogen_mid - atoms.positions[o], atoms.cell, atoms.pbc)
        dip /= np.linalg.norm(dip, axis=1)[:, None]
        z = h[o]
        # which face of the electrode each water faces, and cos theta against the
        # normal pointing away from that face into the water
        above = (z - span[1]) % period
        below = (span[0] - z) % period
        outward = np.where(above <= below, 1.0, -1.0)
        cos = (dip @ n) * outward
        index = np.clip(np.searchsorted(edges, z, side="right") - 1, 0, nbins - 1)
        np.add.at(count, index, 1)
        np.add.at(cos_sum, index, cos)
        surface_distance = np.minimum(above, below)
        first_layer.extend(cos[surface_distance <= layer])
    nf = len(frames)
    volume = area * dz
    density = count / nf * WATER_MASS / volume / (6.02214076e23 * 1e-24)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos_mean = np.where(count > 0, cos_sum / np.maximum(count, 1), np.nan)
    rho /= nf * volume
    centres = (edges[:-1] + edges[1:]) / 2
    span = (float(np.mean([s[0] for s in lo_hi])), float(np.mean([s[1] for s in lo_hi])))
    if abs(rho.sum() * volume) > 1e-3 * max(1.0, np.abs(rho).sum() * volume):
        notes.append(f"the cell is not neutral ({rho.sum() * volume:+.3f} e): the potential "
                     "keeps a slope")  # fmt: skip
    if not np.any(rho):
        notes.append("no charges: give charges per element (e.g. O -0.8476 H 0.4238 for "
                     "SPC/E) for the potential")  # fmt: skip
    if other_total:
        notes.append(f"{other_total / nf:.1f} O-H groups per frame are not water "
                     "(hydroxide, hydronium or broken)")  # fmt: skip
    origin = (span[0] + span[1]) / 2 % period
    potential = np.mean([sheet_potential(centres, h, q, origin, period, area)
                         for h, q in sheets], axis=0)  # fmt: skip
    result = Profiles(centres, density, cos_mean, rho, potential, span,
                      np.array(first_layer), nf, notes)  # fmt: skip
    result.drop = potential_drop(result)
    return result


def sheet_potential(z, heights, charges, origin: float, period: float,
                    area: float) -> np.ndarray:  # fmt: skip
    """phi(z) in V of point charges spread into sheets over the cell's face, exactly:
    zero field and potential at ``origin``, phi(z) = -(1/eps0 A) sum q_i (z - z_i)
    over the charges between the origin and z (going up, around the period)."""
    d = (np.asarray(heights, float) - origin) % period
    q = np.asarray(charges, float)
    order = np.argsort(d)
    d, q = d[order], q[order]
    total = np.concatenate([[0.0], np.cumsum(q)])
    moment = np.concatenate([[0.0], np.cumsum(q * d)])
    at = (np.asarray(z, float) - origin) % period
    k = np.searchsorted(d, at, side="right")
    return -(total[k] * at - moment[k]) / (EPS0 * area)


def poisson(z, rho, origin: float, period: float) -> np.ndarray:
    """phi(z) in V from rho(z) in e/Å^3, by integrating phi'' = -rho/eps0 twice from
    ``origin`` (zero field and zero potential there), around the period."""
    z = np.asarray(z, float)
    rho = np.asarray(rho, float)
    dz = z[1] - z[0]
    shift = int(np.argmin(np.abs(((z - origin) + period / 2) % period - period / 2)))
    r = np.roll(rho, -shift)
    field = np.cumsum(r) * dz / EPS0  # E(z) = (1/eps0) int rho
    phi = -np.cumsum(field) * dz
    phi -= phi[0]
    return np.roll(phi, shift)


def potential_drop(p: Profiles, width: float = 3.0) -> float | None:
    """phi in the bulk water (the window of ``width`` Å farthest from the electrode)
    minus phi in the middle of the electrode."""
    period = p.z[-1] + (p.z[1] - p.z[0]) / 2
    middle = ((p.electrode[0] + p.electrode[1]) / 2) % period
    far = (middle + period / 2) % period
    dist = np.abs(((p.z - far) + period / 2) % period - period / 2)
    near = np.abs(((p.z - middle) + period / 2) % period - period / 2)
    bulk = dist <= width / 2
    inside = near <= width / 2
    if not bulk.any() or not inside.any():
        return None
    return float(p.potential[bulk].mean() - p.potential[inside].mean())


@dataclass
class CapacitanceTable:
    potential: np.ndarray  # V
    charge: np.ndarray  # µC/cm^2
    notes: list[str] = field(default_factory=list)

    def integral(self) -> float:
        """The slope of a straight line through the points, µF/cm²."""
        return float(np.polyfit(self.potential, self.charge, 1)[0])

    def differential(self) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(self.potential)
        u, s = self.potential[order], self.charge[order]
        return (u[1:] + u[:-1]) / 2, np.diff(s) / np.diff(u)

    def summary(self) -> str:
        u, c = self.differential()
        lines = [f"{len(self.potential)} points; capacitance from a straight line "
                 f"{self.integral():.2f} µF/cm²"]  # fmt: skip
        lines += [f"  at {a:+.3f} V: {b:.2f} µF/cm²" for a, b in zip(u, c, strict=True)]
        return "\n".join(lines + self.notes)


def parse_capacitance(text: str) -> CapacitanceTable:
    """Rows of ``potential (V)  charge (µC/cm²)``."""
    rows = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            parts = line.replace(",", " ").split()
            rows.append((float(parts[0]), float(parts[1])))
    if len(rows) < 2:
        raise DoubleLayerError("give two rows of potential and charge at least")
    u, s = np.array(rows).T
    if len(np.unique(u)) < len(u):
        raise DoubleLayerError("two rows have the same potential")
    return CapacitanceTable(u, s)
