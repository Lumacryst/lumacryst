"""The lowest-energy structure of a grain boundary (R49a).

Two crystals joined at a plane do not make *the* boundary, only one of many: one grain can
sit anywhere sideways against the other, and atoms can be missing from or extra in the
boundary plane. The structure of lowest energy is found by trying: Frolov, Olmsted, Asta
and Mishin (Nat. Commun. 4, 1899 (2013)) showed that for common boundaries the winner needs
an atomic density that joining perfect crystals never gives.

**What is tried.** A grid of sideways shifts of the second grain over the boundary's cell,
and for each the atoms that come too close merged at several
distances, which leaves different numbers of atoms in the boundary. Atomic density is given
as Frolov's [n]: the atoms of the bicrystal modulo the atoms of one lattice plane parallel
to the boundary, as a fraction of that plane.

Structures that repeat only over several boundary cells (Frolov's split kites) are out of
reach: every try has the cell that is open.

**The cell.** Every atom of a crystal with one atom per lattice point (fcc, bcc, simple
cubic) is a centre of inversion. Inverting the boundary A|B through a centre in B gives
B|A, the *same* boundary; two such centres, one in each grain, make a periodic cell that
holds two copies of one boundary and no surface. So the energy is absolute,
gamma = (E − N e_bulk) / 2A, for any calculator, with no surface to subtract. While relaxing,
the cell can move along the normal and shear along the boundary, so the grains take the
distance and the shift they want; the sides in the boundary plane keep the crystal's length.

**Two rounds.** Every candidate gets a few steps; the best, and the best of each atomic
density, are relaxed to the end. Everything runs at the calculator's own lattice constant;
a result is scaled back to the size of the crystal that was open.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lumacryst.builders.boundaries import BoundaryError

EV_A2 = 16.021766208  # eV/Å² in J/m²
#: Atoms closer than this share of the neighbour distance are merged, one try each.
MERGE = (0.45, 0.6, 0.7, 0.8, 0.88)
#: Where the second grain's plane starts, in lattice planes above the first's.
HEIGHT = 0.5
#: Two results of the same density this close in energy (J/m²) are one structure.
SAME = 0.002


@dataclass
class Plan:
    """The two grains read off an open grain-boundary cell."""

    symbol: str
    lattices: tuple[np.ndarray, np.ndarray]  # primitive vectors of each grain, in rows
    sides: np.ndarray  # the two cell vectors in the boundary plane
    normal: np.ndarray
    nearest: float  # neighbour distance
    spacing: float  # between lattice planes parallel to the boundary
    per_plane: int  # atoms of one such plane in the cell
    thickness: float  # of each grain between boundaries, at least
    counts: tuple[int, int]
    notes: list[str] = field(default_factory=list)

    @property
    def area(self) -> float:
        return float(np.linalg.norm(np.cross(*self.sides)))

    @property
    def shifts(self) -> int:
        return self.counts[0] * self.counts[1]

    def summary(self) -> str:
        a, b = np.linalg.norm(self.sides, axis=1)
        return "\n".join([
            f"{self.symbol}: boundary cell {a:.2f} × {b:.2f} Å ({self.area:.1f} Å²), "
            f"{self.per_plane} atom(s) in a lattice plane, planes {self.spacing:.2f} Å apart.",
            f"{self.shifts} sideways shifts ({self.counts[0]} × {self.counts[1]}), "
            f"up to {len(MERGE)} atomic densities each.", *self.notes])  # fmt: skip


@dataclass
class Found:
    """One structure: two copies of the boundary in a periodic cell."""

    atoms: object
    energy: float  # J/m²
    density: float  # [n]
    shift: tuple[float, float]  # Å, where it started
    relaxed: bool = False
    seen: int = 1  # candidates that ended here


@dataclass
class SearchResult:
    plan: Plan
    found: list[Found]  # lowest first
    tried: int
    calculator: str
    bulk_energy: float
    scale: float  # the calculator's lattice constant over the open crystal's
    first: float | None = None  # energy of the unshifted, unmerged-as-possible boundary
    stopped: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def best(self) -> Found:
        return self.found[0]

    def structure(self, k: int = 0):
        """The k-th structure at the size of the crystal that was open."""
        atoms = self.found[k].atoms.copy()
        atoms.set_cell(atoms.cell.array / self.scale, scale_atoms=True)
        return atoms

    def table(self) -> str:
        lines = ["rank,energy_J_m2,atomic_density_n,atoms,shift_1_A,shift_2_A,candidates,relaxed"]
        for k, f in enumerate(self.found):
            lines.append(f"{k + 1},{f.energy:.5f},{f.density:.4f},{len(f.atoms)},{f.shift[0]:.3f},"
                         f"{f.shift[1]:.3f},{f.seen},{'yes' if f.relaxed else 'no'}")  # fmt: skip
        return "\n".join(lines) + "\n"

    def summary(self) -> str:
        done = [f for f in self.found if f.relaxed]
        best = self.best
        lines = [f"Lowest: {best.energy:.4f} J/m² ({best.energy / EV_A2:.5f} eV/Å²) at atomic "
                 f"density [n] = {best.density:.3f}, from {self.tried} candidates."]  # fmt: skip
        if self.first is not None:
            lines.append(f"Joined without a shift and relaxed: {self.first:.4f} J/m², "
                         f"{self.first - best.energy:.4f} higher.")  # fmt: skip
        by: dict[float, float] = {}
        for f in done:
            by.setdefault(round(f.density, 3), f.energy)
        if len(by) > 1:
            lines.append("Best at each density: " + ", ".join(
                f"[n] {n:.3f}: {e:.4f}" for n, e in sorted(by.items())))  # fmt: skip
        if abs(self.scale - 1) > 1e-4:
            lines.append(f"Computed at the calculator's own lattice constant, {self.scale:.4f} "
                         "of the open crystal's; structures are opened at that crystal's "
                         "size.")  # fmt: skip
        if self.stopped:
            lines.append("Stopped early: only what was finished is listed.")
        return "\n".join([*lines, *self.notes])


# ------------------------------------------------------------------ reading the open cell
def _lattice(atoms, centre: int, nearest: float, reach: float) -> np.ndarray:
    """Primitive vectors of the crystal round an atom deep in a grain, by least squares
    over its surroundings; :class:`BoundaryError` if they are not one-atom lattices."""
    from lumacryst.core.neighbors import neighbor_list

    i, vector = neighbor_list("iD", atoms, min(2.3 * nearest, reach))
    around = vector[i == centre]
    around = around[np.argsort(np.linalg.norm(around, axis=1), kind="stable")]
    best = None
    near = around[: min(26, len(around))]
    for a in range(len(near)):
        for b in range(a + 1, len(near)):
            for c in range(b + 1, len(near)):
                volume = abs(np.linalg.det(near[[a, b, c]]))
                if volume > 0.3 * nearest**3 and (best is None or volume < best[0] - 1e-3):
                    best = (volume, near[[a, b, c]])
        if best is not None and a > 3:
            break
    if best is None:
        raise BoundaryError("the crystal inside a grain could not be read: is the cell long "
                            "enough between its boundaries?")  # fmt: skip
    basis = best[1]
    whole = around @ np.linalg.inv(basis)
    index = np.round(whole)
    off = np.linalg.norm((whole - index) @ basis, axis=1)
    if off.max() > 0.12 * nearest:
        raise BoundaryError(
            "the search needs a crystal with one atom per lattice point (fcc, bcc or simple "
            "cubic) whose grains are at least 10 Å thick between boundaries"
        )
    basis = np.linalg.lstsq(index, around, rcond=None)[0]
    return basis if np.linalg.det(basis) > 0 else -basis


def _either_side(atoms, h, height: float, nearest: float, where: float, every) -> list:
    """The crystal in the middle of the grain on each side of the boundary at ``where``: a
    grain runs to the next boundary, or to a surface."""
    from lumacryst.builders import segregation as sg

    away = h - where
    away -= height * np.round(away / height)
    ends = [b - where for b in every]
    for start, width in sg._gaps(h, height):
        ends += [start - where, start + width - where]
    out = []
    for side in (-1, 1):
        reach = min([e for e in (float(side * x) % height for x in ends) if e > 1.0] or [height])
        deep = int(np.argmin(np.abs(away - side * reach / 2)))
        if reach < 9.0 or abs(away[deep] - side * reach / 2) > 2.0:
            raise BoundaryError("a grain is too thin to read its crystal (at least 10 Å between "
                                "boundaries): use a longer cell")  # fmt: skip
        out.append(_lattice(atoms, deep, nearest, reach / 2 - 1.0))
    return out


def _two_crystals(atoms, h, height: float, nearest: float) -> list:
    """Two crystals of different orientation somewhere in the cell, lower one first."""
    found: list[tuple[float, np.ndarray]] = []
    for level in np.arange(0.05, 1.0, 0.1) * height:
        try:
            basis = _lattice(atoms, int(np.argmin(np.abs(h - level))), nearest, 1.6 * nearest)
        except BoundaryError:
            continue
        whole = found[0][1] @ np.linalg.inv(basis) if found else np.zeros((3, 3))
        if (
            found
            and np.linalg.norm((whole - np.round(whole)) @ basis, axis=1).max() > 0.15 * nearest
        ):
            return [found[0][1], basis]
        found.append((level, basis))
    raise BoundaryError("no grain boundary was found: the crystal has one orientation "
                        "throughout. Check which axis it is normal to")  # fmt: skip


def read_grains(atoms, axis: int | None = None, thickness: float = 10.0,
                spacing: float = 1.0) -> Plan:  # fmt: skip
    """The two grains of an open grain-boundary cell and what will be tried.

    ``thickness`` of each grain and ``spacing`` of the shifts are in Å."""
    from lumacryst.builders import segregation as sg
    from lumacryst.builders.cleave import heights, normal

    if len(set(atoms.get_chemical_symbols())) != 1:
        raise BoundaryError("the search is for a boundary of one element. Search it in the pure "
                            "host, then put the solutes in (Surface → Segregation)")  # fmt: skip
    if atoms.cell.rank < 3:
        raise BoundaryError("open a grain-boundary cell first (Build → Grain Boundary)")
    if axis is None:
        axis = int(np.argmax(atoms.cell.lengths()))
    turned = sg._along(atoms, axis)
    turned.pbc = True
    n = normal(turned.cell.array)
    h = heights(turned)
    height = float(turned.cell.array[2] @ n)
    from lumacryst.core.neighbors import neighbor_list

    d = neighbor_list("d", turned, 6.0)
    nearest = float(np.median(np.sort(d)[: 6 * len(turned)]))
    try:
        where, every = sg.find_boundary(atoms, axis)
    except sg.SegregationError:  # a twin: the same distances on both sides of it
        lattices = _two_crystals(turned, h, height, nearest)
    else:
        lattices = _either_side(turned, h, height, nearest, where, every)
    sides = turned.cell.array[:2].copy()
    for basis in lattices:
        whole = sides @ np.linalg.inv(basis)
        off = np.linalg.norm((whole - np.round(whole)) @ basis, axis=1)
        if off.max() > 0.15 * nearest:
            raise BoundaryError("the grains do not repeat with the cell along the boundary, so "
                                "there is no boundary cell to search. Use Build → Grain "
                                "Boundary, or fit the bicrystal to a coincidence")  # fmt: skip
    # both lattices strained (a little) so the cell's sides are exactly theirs
    fitted = []
    for basis in lattices:
        index = np.round(sides @ np.linalg.inv(basis))
        for _ in range(3):
            basis = basis - np.linalg.pinv(index) @ (index @ basis - sides)
        fitted.append(basis)
    area = float(np.linalg.norm(np.cross(*sides)))
    volume = abs(np.linalg.det(fitted[0]))
    levels = np.abs(_combinations(3) @ fitted[0] @ n)
    gap = float(levels[levels > 1e-3 * nearest].min())
    per_plane = round(area * gap / volume)
    counts = tuple(max(1, int(np.ceil(np.linalg.norm(s) / spacing))) for s in sides)
    return Plan(turned.get_chemical_symbols()[0], tuple(fitted), sides, n, nearest, gap,
                per_plane, float(thickness), counts)  # fmt: skip


def _combinations(reach: int) -> np.ndarray:
    v = np.arange(-reach, reach + 1)
    return np.stack(np.meshgrid(v, v, v, indexing="ij"), -1).reshape(-1, 3).astype(float)


# ------------------------------------------------------------------- building candidates
def _points(basis, sides, n, low: float, high: float, offset) -> np.ndarray:
    """Lattice points + ``offset`` whose height along n is in [low, high], one per cell."""
    inverse = np.linalg.inv(basis)
    corners = np.array([x * sides[0] + y * sides[1] + z * n
                        for x in (0, 1) for y in (0, 1) for z in (low, high)])  # fmt: skip
    index = (corners - offset) @ inverse
    axes = [np.arange(np.floor(a) - 1, np.ceil(b) + 2)
            for a, b in zip(index.min(0), index.max(0), strict=True)]  # fmt: skip
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3) @ basis + offset
    frame = np.linalg.inv(np.array([*sides, n]))
    f = points @ frame
    eps = 1e-6
    keep = (f[:, 0] > -eps) & (f[:, 0] < 1 - eps) & (f[:, 1] > -eps) & (f[:, 1] < 1 - eps)
    keep &= (f[:, 2] > low - 1e-5) & (f[:, 2] < high + 1e-5)
    return points[keep]


def _merge(points, sides, n, cutoff: float) -> np.ndarray:
    """Points closer than ``cutoff`` put together at their middle, closest first."""
    from scipy.spatial import cKDTree

    points = points.copy()
    shifts = np.array([[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)]) @ sides
    while True:
        images = (points[None] + shifts[:, None]).reshape(-1, 3)
        tree = cKDTree(images)
        d, at = tree.query(points, k=2)
        k = int(np.argmin(d[:, 1]))
        if d[k, 1] >= cutoff:
            return points
        other = int(at[k, 1]) % len(points)
        if other == k:  # its own image: the cell is that small
            return points
        points[k] = 0.5 * (points[k] + images[at[k, 1]])
        points = np.delete(points, other, axis=0)


def candidate(plan: Plan, shift, height: float = 0.0, cutoff: float | None = None):
    """Two copies of the boundary with the second grain moved by ``shift`` (fractions of the
    boundary cell) and ``height`` (Å): (atoms, [n])."""
    from ase import Atoms

    n, sides = plan.normal, plan.sides
    offset = shift[0] * sides[0] + shift[1] * sides[1] + height * n
    centres = []
    for basis, side, start in ((plan.lattices[0], -1, np.zeros(3)),
                               (plan.lattices[1], 1, offset)):  # fmt: skip
        reach = plan.thickness / 2 + 2 * plan.spacing
        points = _points(basis, sides, n, *sorted((side * plan.thickness / 2, side * reach)),
                         start)  # fmt: skip
        if not len(points):
            raise BoundaryError("the grains are too thin")
        level = points @ n
        points = points[np.abs(level - (level.max() if side < 0 else level.min())) < 1e-4]
        centres.append(points[np.argmin(np.linalg.norm(points - start, axis=1))])
    low, high = centres[0] @ n, centres[1] @ n
    one = _points(plan.lattices[0], sides, n, low, 0.0, np.zeros(3))
    two = _points(plan.lattices[1], sides, n, max(0.0, height), high, offset)
    half = _merge(np.concatenate([one, two]), sides, n, cutoff or MERGE[2] * plan.nearest)
    both = np.concatenate([half, 2 * centres[1] - half])
    third = 2 * (centres[1] - centres[0])
    inside = np.round(third @ np.linalg.inv(np.array([*sides, n])))[:2]
    third = third - inside @ sides  # the same lattice, the shortest third vector
    atoms = Atoms(f"{plan.symbol}{len(both)}", positions=both, cell=[*sides, third], pbc=True)
    atoms.wrap(eps=1e-7)
    # the atoms on the two planes through the centres came twice
    from lumacryst.core.neighbors import neighbor_list

    i, j = neighbor_list("ij", atoms, 0.05 * plan.nearest)
    drop = np.unique(j[i < j])
    del atoms[drop]
    return atoms, (len(atoms) / 2 / plan.per_plane) % 1.0


# --------------------------------------------------------------------------- the search
def _bulk(plan: Plan, calculator) -> tuple[float, float]:
    """Energy per atom of the perfect crystal and the calculator's lattice constant over the
    open one's, from the pressure-free cell."""
    from ase import Atoms
    from scipy.optimize import minimize_scalar

    cell = plan.lattices[0]
    atoms = Atoms(plan.symbol, positions=[[0, 0, 0]], cell=cell, pbc=True) * (3, 3, 3)
    whole = atoms.cell.array.copy()
    atoms.calc = calculator

    def energy(s: float) -> float:
        atoms.set_cell(whole * s, scale_atoms=True)
        return float(atoms.get_potential_energy()) / len(atoms)

    found = minimize_scalar(energy, bounds=(0.92, 1.08), method="bounded",
                            options={"xatol": 1e-6})  # fmt: skip
    if not 0.925 < found.x < 1.075:
        raise BoundaryError("this calculator's lattice constant is more than 7 % from the open "
                            "crystal's: it does not describe this crystal")  # fmt: skip
    return float(found.fun), float(found.x)


def _relax(atoms, calculator, normal, fmax: float, steps: int, check) -> bool:
    from ase.filters import UnitCellFilter
    from ase.optimize import FIRE

    # the third vector may move; along the boundary the cell keeps the crystal's length
    atoms.calc = calculator
    turn = _onto_z(normal)
    atoms.set_cell(atoms.cell.array @ turn.T, scale_atoms=False)
    atoms.positions = atoms.positions @ turn.T
    run = FIRE(UnitCellFilter(atoms, mask=[[0, 0, 1]] * 3), logfile=None, maxstep=0.15)
    if check is not None:
        run.attach(check, interval=1)
    try:
        return bool(run.run(fmax=fmax, steps=steps))
    finally:
        atoms.positions = atoms.positions @ turn
        atoms.set_cell(atoms.cell.array @ turn, scale_atoms=False)


def _onto_z(n) -> np.ndarray:
    n = np.asarray(n, float) / np.linalg.norm(n)
    x = np.cross([0.0, 1.0, 0.0] if abs(n[1]) < 0.9 else [1.0, 0.0, 0.0], n)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(n, x), n])


def search(plan: Plan, calculator: str = "emt", keep: int = 12, rough_steps: int = 30,
           fmax: float = 0.01, steps: int = 400, progress=None) -> SearchResult:  # fmt: skip
    """Try the plan's candidates with a built-in calculator, a trained model or an EAM file.

    ``progress(done, total, text)`` may raise :class:`~lumacryst.core.cancel.Cancelled` to
    stop; what was relaxed to the end by then is kept (or the rough results, if nothing was).
    """
    from lumacryst.analysis.calculators import CalculatorError, caveat, make
    from lumacryst.core.cancel import Cancelled
    from lumacryst.core.data import Structure

    probe, _n = candidate(plan, (0.0, 0.0))
    try:
        calc = make(calculator, Structure.from_ase(probe))
    except CalculatorError as error:
        raise BoundaryError(str(error)) from error
    bulk, scale = _bulk(plan, calc)
    area = plan.area * scale**2
    jobs = []
    for a in range(plan.counts[0]):
        for b in range(plan.counts[1]):
            shift = (a / plan.counts[0], b / plan.counts[1])
            sizes = set()
            for merge in MERGE:
                atoms, density = candidate(plan, shift, HEIGHT * plan.spacing,
                                           merge * plan.nearest)  # fmt: skip
                if len(atoms) not in sizes:
                    sizes.add(len(atoms))
                    jobs.append((atoms, density, shift))
    total = len(jobs) + keep
    result = SearchResult(plan, [], 0, calculator, bulk, scale)

    def gamma(atoms) -> float:
        return (float(atoms.get_potential_energy()) - len(atoms) * bulk) / (2 * area) * EV_A2

    def start(atoms):
        atoms = atoms.copy()
        atoms.set_cell(atoms.cell.array * scale, scale_atoms=True)
        return atoms

    def say(done: int, text: str) -> None:
        if progress is not None:
            progress(done, total, text)

    rough: list[Found] = []
    finished: list[Found] = []
    lengths = np.linalg.norm(plan.sides, axis=1)
    try:
        for k, (atoms, density, shift) in enumerate(jobs):
            text = f"candidate {k + 1} of {len(jobs)}"
            say(k, text)
            atoms = start(atoms)
            _relax(atoms, calc, plan.normal, 0.1, rough_steps, lambda k=k, t=text: say(k, t))
            value = gamma(atoms)
            atoms.calc = None
            if np.isfinite(value):
                rough.append(Found(atoms, value, density,
                                   tuple(float(x) for x in np.array(shift) * lengths)))  # fmt: skip
            result.tried += 1
        rough.sort(key=lambda f: f.energy)
        chosen: list[Found] = []
        seen: set[float] = set()
        for f in rough:  # the best of each density first, then the best of all
            if round(f.density, 4) not in seen:
                seen.add(round(f.density, 4))
                chosen.append(f)
        for f in rough:
            if len(chosen) >= max(keep, len(seen)):
                break
            twin = any(abs(f.energy - g.energy) < SAME and abs(f.density - g.density) < 1e-6
                       for g in chosen)  # fmt: skip
            if not twin:
                chosen.append(f)
        unshifted = next((f for f in rough if f.shift == (0.0, 0.0)), None)
        if unshifted is not None and unshifted not in chosen:
            chosen.append(unshifted)
        total = len(jobs) + len(chosen)
        for k, f in enumerate(chosen):
            text = f"relaxing the best: {k + 1} of {len(chosen)}"
            say(len(jobs) + k, text)
            atoms = f.atoms.copy()
            ok = _relax(atoms, calc, plan.normal, fmax, steps,
                        lambda k=k, t=text: say(len(jobs) + k, t))  # fmt: skip
            value = gamma(atoms)
            atoms.calc = None
            if f is unshifted:
                result.first = value
            finished.append(Found(atoms, value, f.density, f.shift, ok))
    except Cancelled:
        result.stopped = True
    pool = sorted(finished or rough, key=lambda f: f.energy)
    if not pool:
        raise BoundaryError("stopped before anything was computed")
    for f in pool:
        same = next((g for g in result.found if abs(f.energy - g.energy) < SAME
                     and abs(f.density - g.density) < 1e-6), None)  # fmt: skip
        if same is None:
            result.found.append(f)
        else:
            same.seen += 1
    if finished and not all(f.relaxed for f in finished):
        result.notes.append(f"Some ran out of steps before {fmax:g} eV/Å; see the table.")
    result.notes.append(caveat(calculator))
    return result
