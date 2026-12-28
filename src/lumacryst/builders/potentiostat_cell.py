"""The electrochemical cell of the computational potentiostat (R44).

Surendralal, Todorova, Finnis and Neugebauer, Phys. Rev. Lett. 120, 246801 (2018):
a periodic DFT cell cannot hold two metal electrodes at different Fermi levels, so
the counter electrode is an insulator whose charge is set by hand. Neon is used: its
PBE band gap (11.5 eV) straddles water's band edges, its atoms bond only by van der
Waals forces (so a Ne layer can be strained to any metal's cell), and it does not
react. The Ne atoms are pseudo-atoms with a fractional proton number, Z = 10 - q/n
for n atoms, and the cell's electron count changes by -q with them, so the whole cell
stays neutral and needs no compensating background. Ne's shell is full, so the
electrons taken (or added) are the metal's: the metal holds q and the Ne layer -q.

This module builds that cell from an open metal slab::

    vacuum/2 | metal slab | electrolyte | Ne layer | vacuum/2

along the slab normal, with the dipole-correction sheet in the middle of the vacuum
(across the cell boundary). Defaults follow the paper's Supplemental Material: 16.65 Å
between the metal surface and the Ne plane, 12 Å of vacuum, water at 1 g/cm³. The
electrolyte is water or a molten salt (any mixture of the fill tool's units), placed by
random sequential insertion: a starting point to equilibrate, not a liquid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: Nearest-neighbour distance in solid Ne (fcc, a = 4.46 Å): the spacing aimed at in
#: the counter-electrode layer.
NE_SPACING = 3.16
#: e/ε0 in V·Å: the potential step of a dipole sheet is p/(ε0 A), p in e·Å, A in Å².
E_OVER_EPS0 = 180.9512

ROLE_METAL, ROLE_ELECTROLYTE, ROLE_COUNTER = 1, 2, 3


class CellError(ValueError):
    """The cell cannot be built as asked."""


@dataclass
class CellSettings:
    gap: float = 16.65  # Å from the topmost metal atom to the Ne plane
    vacuum: float = 12.0  # Å from the Ne plane round to the back of the slab
    electrolyte: str = "water"  # "water", "none", a salt mixture name, or "LiF 2 BeF2 1"
    density: float = 1.0  # g/cm³ between the metal surface and the Ne plane
    count: int | None = None  # molecules (water) or formula units (salt); overrides density
    solutes: str = ""  # e.g. "HF: 1, CrF2: 1"
    fixed_layers: int = 2  # metal layers held fixed at the back of the slab
    ne_spacing: float = NE_SPACING
    min_distance: float = 2.0
    seed: int = 0


@dataclass
class PotentiostatCell:
    atoms: object  # ase.Atoms: metal, then electrolyte, then Ne
    roles: np.ndarray  # ROLE_* per atom
    area: float  # Å², of the a-b face
    metal_top: float  # Å along c
    counter_plane: float  # Å along c
    n_counter: int
    counter_grid: tuple[int, int]
    counter_spacing: tuple[float, float]  # nearest-neighbour distance, area per atom
    notes: list[str] = field(default_factory=list)
    #: Fractional height of the middle of the vacuum, where the dipole sheet goes.
    sheet_frac: float = 0.0

    @property
    def empty(self) -> bool:
        return not bool((self.roles == ROLE_ELECTROLYTE).any())

    @property
    def gap(self) -> float:
        return self.counter_plane - self.metal_top

    @property
    def capacitance_estimate(self) -> float:
        """e/V of the empty cell (a parallel-plate capacitor): ε0 A / d. Water screens
        the field, so the cell with electrolyte holds more charge per volt; the
        controller starts from this and learns the real value."""
        return self.area / (E_OVER_EPS0 * self.gap)

    @property
    def dipol(self) -> tuple[float, float, float]:
        """VASP's DIPOL: the centre of the cell's contents, so that the dipole sheet
        (DIPOL + ½ along c) lies in the middle of the vacuum."""
        return (0.5, 0.5, round((self.sheet_frac + 0.5) % 1.0, 6))

    def summary(self) -> str:
        counts = {ROLE_METAL: 0, ROLE_ELECTROLYTE: 0, ROLE_COUNTER: 0}
        for r in self.roles:
            counts[int(r)] += 1
        electrolyte = self.atoms[self.roles == ROLE_ELECTROLYTE].get_chemical_formula()
        sx, sy = self.counter_spacing
        lines = [
            f"{len(self.atoms)} atoms: {counts[ROLE_METAL]} metal, "
            f"{counts[ROLE_ELECTROLYTE]} in the electrolyte ({electrolyte or 'none'}), "
            f"{counts[ROLE_COUNTER]} Ne",
            f"metal surface to Ne plane {self.gap:.2f} Å; face {self.area:.1f} Å²; "
            f"cell height {self.atoms.cell.lengths()[2]:.2f} Å",
            f"Ne layer of {self.n_counter} atoms: nearest neighbours {sx:.2f} Å apart "
            f"(solid Ne: {NE_SPACING} Å), {sy:.1f} Å² each",
            f"empty-cell capacitance {self.capacitance_estimate:.4f} e/V "
            f"({self.capacitance_estimate * 1.602177e-19 / (self.area * 1e-20) * 100:.1f} µF/cm²)",
        ]
        return "\n".join(lines + self.notes)


def _normal_frame(atoms):
    a, b = atoms.cell.array[0], atoms.cell.array[1]
    normal = np.cross(a, b)
    norm = np.linalg.norm(normal)
    if norm < 1e-9:
        raise CellError("the cell's a and b are parallel")
    return normal / norm, float(norm)


def build_cell(slab, settings: CellSettings | None = None) -> PotentiostatCell:
    """The potentiostat cell from a metal slab (ase.Atoms with vacuum along c).

    The slab's top face (largest height along the a × b normal) faces the
    electrolyte. Adsorbates on the slab stay where they are and count as metal for
    the fixing of layers only if they are in the back layers (they are not)."""
    from ase import Atoms
    from ase.constraints import FixAtoms

    s = settings or CellSettings()
    if len(slab) == 0:
        raise CellError("there is no slab")
    if not 6.0 <= s.gap <= 60.0:
        raise CellError("the gap between metal and Ne is between 6 and 60 Å")
    if not 4.0 <= s.vacuum <= 60.0:
        raise CellError("the vacuum is between 4 and 60 Å")
    if "Ne" in slab.get_chemical_symbols():
        raise CellError("the slab already holds Ne, which is the counter electrode here")
    normal, area = _normal_frame(slab)
    # put the slab together across the cell boundary: start it after the largest gap
    slab = slab.copy()
    scaled = slab.get_scaled_positions(wrap=True)
    z = np.sort(scaled[:, 2])
    gaps = np.diff(np.concatenate([z, [z[0] + 1.0]]))
    start = z[(int(np.argmax(gaps)) + 1) % len(z)]
    scaled[:, 2] = (scaled[:, 2] - start + 1e-9) % 1.0
    slab.set_scaled_positions(scaled)
    heights = slab.positions @ normal
    if gaps.max() * abs(slab.cell.array[2] @ normal) < 4.0:
        raise CellError("this is not a slab: there is no vacuum along c")
    bottom, top = float(heights.min()), float(heights.max())
    thickness = top - bottom
    height = s.vacuum / 2 + thickness + s.gap + s.vacuum / 2
    in_plane = slab.positions - np.outer(heights, normal)
    metal_pos = in_plane + np.outer(heights - bottom + s.vacuum / 2, normal)
    cell = np.array([slab.cell.array[0], slab.cell.array[1], normal * height])
    metal = Atoms(slab.get_chemical_symbols(), positions=metal_pos, cell=cell, pbc=True)
    metal_top = s.vacuum / 2 + thickness
    plane = metal_top + s.gap

    # the counter electrode: the layout of Ne in the face closest to solid Ne
    frac, (n1, n2), nn = _ne_layout(cell, s.ne_spacing)
    ne_pos = frac[:, :1] * cell[0] + frac[:, 1:] * cell[1] + normal * plane
    ne = Atoms(["Ne"] * len(ne_pos), positions=ne_pos, cell=cell, pbc=True)
    spacing = (nn, area / len(ne_pos))
    notes = []
    strain = nn / NE_SPACING - 1
    if abs(strain) > 0.08:
        notes.append(f"the Ne layer's nearest-neighbour distance is {nn:.2f} Å, "
                     f"{100 * strain:+.0f} % from solid Ne; Ne holds only by van der Waals "
                     "forces, so this is harmless unless water gets through: check that "
                     "none does")  # fmt: skip
    if nn < 2.6:
        raise CellError("the face is too small for a Ne layer")

    # the electrolyte
    combined = metal + ne
    roles = np.array([ROLE_METAL] * len(metal) + [ROLE_COUNTER] * len(ne))
    combined, added, fill_notes = _fill(combined, s, metal_top, plane, area, height)
    notes += fill_notes
    roles = np.concatenate([roles, np.full(added, ROLE_ELECTROLYTE)])
    # metal first, then the electrolyte, then Ne (last in POSCAR and POTCAR)
    order = np.concatenate([np.flatnonzero(roles == ROLE_METAL),
                            np.flatnonzero(roles == ROLE_ELECTROLYTE),
                            np.flatnonzero(roles == ROLE_COUNTER)])  # fmt: skip
    combined = combined[order]
    roles = roles[order]
    # VASP wants each element's atoms together; first appearance keeps metal, then the
    # electrolyte, then Ne last
    symbols = combined.get_chemical_symbols()
    rank = {e: k for k, e in enumerate(dict.fromkeys(symbols))}
    if rank["Ne"] != len(rank) - 1:
        raise CellError("Ne may only be the counter electrode")
    grouped = np.argsort([rank[e] for e in symbols], kind="stable")
    combined = combined[grouped]
    roles = roles[grouped]
    fixed = list(np.flatnonzero(roles == ROLE_COUNTER))
    if s.fixed_layers > 0:
        metal_heights = combined.positions[roles == ROLE_METAL] @ normal
        layers = _layers(metal_heights)
        back = set(layers[: s.fixed_layers])
        metal_idx = np.flatnonzero(roles == ROLE_METAL)
        fixed += [int(i) for i, h in zip(metal_idx, metal_heights, strict=True)
                  if _layer_of(h, layers) in back]  # fmt: skip
        if s.fixed_layers >= len(layers):
            notes.append(f"all {len(layers)} metal layers are held fixed")
    combined.set_constraint(FixAtoms(indices=sorted(fixed)))
    return PotentiostatCell(combined, roles, area, metal_top, plane, len(ne), (n1, n2),
                            spacing, notes)  # fmt: skip


def _ne_layout(cell, spacing: float):
    """Fractional (u, v) positions of the Ne layer: an n1 × n2 grid along a and b,
    every other row shifted by half (close-packed) or not, whichever has its nearest
    neighbours closest to ``spacing`` at a density closest to a close-packed layer."""
    a, b = cell[0], cell[1]
    area = float(np.linalg.norm(np.cross(a, b)))
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    target_area = np.sqrt(3) / 2 * spacing**2
    best = None
    for n1 in range(1, int(la / 2.4) + 2):
        for n2 in range(1, int(lb / 2.4) + 2):
            for shifted in (False, True):
                if shifted and n2 % 2:
                    continue
                uv = np.array([((i + (0.5 if shifted and j % 2 else 0.0)) / n1, j / n2)
                               for j in range(n2) for i in range(n1)])  # fmt: skip
                nn = _nearest_2d(uv, a, b)
                score = abs(nn / spacing - 1) + abs(area / len(uv) / target_area - 1)
                if nn >= 2.6 and (best is None or score < best[0]):
                    best = (score, uv, (n1, n2), nn)
    if best is None:
        raise CellError("the face is too small for a Ne layer")
    return best[1], best[2], best[3]


def _nearest_2d(uv, a, b) -> float:
    d = uv[:, None, :] - uv[None, :, :]
    d -= np.round(d)
    vec = d[..., :1] * a + d[..., 1:] * b
    dist = np.linalg.norm(vec, axis=-1)
    np.fill_diagonal(dist, np.inf)
    # also the images of an atom in a cell only one atom wide
    own = min(np.linalg.norm(a), np.linalg.norm(b), np.linalg.norm(a - b), np.linalg.norm(a + b))
    return float(min(dist.min(), own))


def _layers(heights, tol: float = 0.6) -> list[float]:
    out: list[float] = []
    for h in np.sort(heights):
        if not out or h - out[-1] > tol:
            out.append(float(h))
    return out


def _layer_of(h: float, layers: list[float]) -> float:
    return min(layers, key=lambda x: abs(x - h))


def _fill(atoms, s: CellSettings, metal_top: float, plane: float, area: float, height: float):
    """Add the electrolyte between the metal and the Ne layer; (atoms, how many added,
    notes).

    Random insertion jams well below the density of a liquid, so the units are put on
    a lattice filling the gap (one site per unit, sites spread evenly), each turned at
    random and turned again until no atom is closer than ``min_distance`` (1.6 Å for
    H) to an atom already there. It is the usual start for a liquid: equilibrate it
    before the potential is switched on."""
    from lumacryst.builders import fill

    name = s.electrolyte.strip()
    if name.lower() == "none":
        return atoms, 0, ["no electrolyte: the empty cell, for checking the potential"]
    volume = (plane - metal_top) * area  # between the metal surface and the Ne plane
    notes = []
    if name.lower() in ("water", "h2o"):
        n = s.count if s.count else round(s.density * volume * fill._PER_A3 / 18.01528)
        units = [("H2O", int(n))]
    else:
        parts = _salt_parts(name)
        if s.count:
            total = sum(parts.values())
            counts = {k: max(1, round(s.count * v / total)) for k, v in parts.items()}
        else:
            box = np.eye(3) * np.cbrt(volume)  # mixture_counts wants a cell of that volume
            counts = fill.mixture_counts(parts, box, (0, 0, 0), (1, 1, 1), s.density)
        units = list(counts.items())
    if s.solutes.strip():
        units += fill.parse_components(s.solutes)
    out, placed, crowded = _lattice_fill(atoms, units, metal_top + 1.4, plane - 1.9,
                                         s.min_distance, s.seed)  # fmt: skip
    added = len(out) - len(atoms)
    if crowded:
        notes.append(f"{crowded} unit(s) could not be turned clear of their neighbours "
                     f"(an atom closer than {s.min_distance:g} Å, or 1.6 Å for H): "
                     "relax or equilibrate before anything else")  # fmt: skip
    mass = float(out[len(atoms) :].get_masses().sum()) if added else 0.0
    if added:
        notes.append(f"electrolyte {mass / (volume * fill._PER_A3):.2f} g/cm³ between the "
                     f"metal surface and the Ne plane ({placed} units on a lattice, turned "
                     "at random): equilibrate it before the potential is switched on")  # fmt: skip
    return out, added, notes


def _lattice_fill(atoms, units, lo_h: float, hi_h: float, min_distance: float, seed: int):
    """(atoms with the units added, how many, how many still crowded)."""
    from ase.geometry import get_distances

    from lumacryst.builders import fill

    rng = np.random.default_rng(int(seed))
    pool = []
    for name, n in units:
        pool += [name] * int(n)
    if not pool:
        return atoms, 0, 0
    rng.shuffle(pool)
    cell = atoms.cell.array
    normal = cell[2] / np.linalg.norm(cell[2])
    thickness = hi_h - lo_h
    if thickness <= 1.0:
        raise CellError("the gap is too narrow for an electrolyte")
    la, lb = np.linalg.norm(cell[0]), np.linalg.norm(cell[1])
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    step = (area * thickness / len(pool)) ** (1 / 3)
    na, nb = max(1, round(la / step)), max(1, round(lb / step))
    nc = max(1, int(np.ceil(len(pool) / (na * nb))))
    sites = []
    for k in range(nc):
        shift = 0.5 * (k % 2)  # stagger the layers
        for j in range(nb):
            for i in range(na):
                sites.append((((i + 0.5 + shift) / na) % 1.0, ((j + 0.5 + shift) / nb) % 1.0,
                              lo_h + (k + 0.5) / nc * thickness))  # fmt: skip
    sites = np.array(sites)
    pick = np.sort(rng.choice(len(sites), len(pool), replace=False)) if len(sites) > len(
        pool) else np.arange(len(pool))  # fmt: skip
    out = atoms.copy()
    crowded = 0
    for name, site in zip(pool, sites[pick], strict=True):
        unit = fill.species_atoms(name)
        centre = site[0] * cell[0] + site[1] * cell[1] + site[2] * normal
        best, best_gap = None, -1.0
        for _ in range(60):
            rot = fill._random_rotations(rng, 1)[0]
            pos = unit.positions @ rot.T + centre
            d = get_distances(pos, out.positions, cell=cell, pbc=True)[1] if len(out) else None
            if d is None:
                best, best_gap = pos, np.inf
                break
            hydrogen = (np.array(unit.get_chemical_symbols()) == "H")[:, None] | (
                np.array(out.get_chemical_symbols()) == "H")[None, :]  # fmt: skip
            need = np.where(hydrogen, 1.6, min_distance)
            gap = float((d - need).min())
            if gap > best_gap:
                best, best_gap = pos, gap
            if gap >= 0:
                break
        if best_gap < 0:
            crowded += 1
        new = unit.copy()
        new.positions = best
        new.cell, new.pbc = out.cell, out.pbc
        out += new
    return out, len(pool), crowded


def _salt_parts(name: str) -> dict[str, float]:
    from lumacryst.builders import fill

    for label, (parts, _density) in fill.SALT_MIXTURES.items():
        if name == label or name.lower() == label.split(" ")[0].lower():
            return dict(parts)
    words = name.replace(",", " ").replace(":", " ").split()
    if len(words) % 2:
        raise CellError(f"{name!r}: name a melt (FLiNaK, FLiBe ...), water, none, or "
                        "units with proportions such as 'LiF 2 BeF2 1'")  # fmt: skip
    parts = {}
    for unit, share in zip(words[::2], words[1::2], strict=True):
        fill.species_atoms(unit)  # refuses an unknown unit
        parts[unit] = float(share)
    return parts


def salt_density(name: str) -> float | None:
    """The density the fill tool gives a named melt at 700 °C, or None."""
    from lumacryst.builders import fill

    for label, (_parts, density) in fill.SALT_MIXTURES.items():
        if name == label or name.lower() == label.split(" ")[0].lower():
            return density
    return None


#: Elements taken as electrolyte, not metal, when a cell is read from atoms.
ELECTROLYTE_ELEMENTS = {"H", "O", "F", "Cl", "Li", "Na", "K", "Rb", "Cs", "Be", "C", "N", "S"}


def cell_from_atoms(atoms, metal: set[str] | None = None) -> PotentiostatCell:
    """A potentiostat cell from atoms that already hold one (built here, then
    equilibrated in the app or elsewhere): a Ne layer, a metal slab and the
    electrolyte between. ``metal``: the metal's elements (by default every element
    that is neither Ne nor a usual electrolyte element). Atoms are put back in the
    order VASP needs; held atoms stay held and Ne is held."""
    from ase.constraints import FixAtoms

    symbols = np.array(atoms.get_chemical_symbols())
    if "Ne" not in symbols:
        raise CellError("there is no Ne counter electrode in this structure")
    if metal is None:
        metal = set(symbols) - ELECTROLYTE_ELEMENTS - {"Ne"}
    if not metal:
        raise CellError("no metal: say which elements are the metal")
    normal, area = _normal_frame(atoms)
    length = abs(atoms.cell.array[2] @ normal)
    heights = (atoms.get_scaled_positions(wrap=True)[:, 2]) * length
    ne = symbols == "Ne"
    plane = float(np.median(heights[ne]))
    if np.ptp(heights[ne]) > 1.0:
        raise CellError("the Ne atoms are not one flat layer")
    is_metal = np.isin(symbols, list(metal))
    # the slab: metal layers stacked without a gap of more than 3.5 Å, below the Ne
    below = np.sort((heights[is_metal] - plane) % length - length)  # all below the plane
    stack = [below[0]]
    for h in below[1:]:
        if h - stack[-1] > 3.5:
            break
        stack.append(h)
    top = plane + stack[-1]
    bottom = plane + below[0]
    roles = np.where(ne, ROLE_COUNTER, np.where(is_metal, ROLE_METAL, ROLE_ELECTROLYTE))
    held = set()
    for c in atoms.constraints:
        if isinstance(c, FixAtoms):
            held.update(int(i) for i in c.index)
    held.update(int(i) for i in np.flatnonzero(ne))
    order = np.concatenate([np.flatnonzero(roles == r) for r in
                            (ROLE_METAL, ROLE_ELECTROLYTE, ROLE_COUNTER)])  # fmt: skip
    rank = {e: k for k, e in enumerate(dict.fromkeys(symbols[order]))}
    order = order[np.argsort([rank[e] for e in symbols[order]], kind="stable")]
    out = atoms[order]
    out.set_constraint(FixAtoms(indices=[k for k, i in enumerate(order) if int(i) in held]))
    gap = plane - top
    middle = ((plane + (bottom + length)) / 2) % length
    uv = out.get_scaled_positions()[symbols[order] == "Ne"][:, :2]
    nn = _nearest_2d(uv, out.cell.array[0], out.cell.array[1])
    notes = [] if gap > 0 else ["the Ne layer is not above the metal"]
    return PotentiostatCell(out, roles[order], area, (top % length), (top % length) + gap,
                            int(ne.sum()), (0, 0), (nn, area / int(ne.sum())), notes,
                            sheet_frac=float(middle / length))  # fmt: skip
