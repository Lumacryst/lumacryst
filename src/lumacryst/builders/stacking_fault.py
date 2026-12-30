"""Generalised stacking faults (R33): the gamma surface of a slip plane.

The crystal is cut into a cell whose a and b lie in the slip plane and whose c is
normal to it, a whole number of stacking periods high. A fault is made by the
tilted-cell method: the cell vector c is shifted by the displacement, so the crystal
above the top of the cell meets the periodic image of the bottom displaced by that
much. Every cell holds exactly one fault, there is no vacuum and no surface, and the
atoms themselves are not moved. The fault energy per area is

    gamma(u, v) = (E(u, v) - E(0, 0)) / A,

with u and v the displacement as fractions of a and b. The usual reading is along
one line: on an fcc {111} plane along <112>, the first maximum is the unstable
stacking-fault energy and the minimum after it the intrinsic stacking-fault energy.
Relaxing the atoms only normal to the plane (and the cell height) is the common
practice; the written inputs leave that to the run.

This is the standard construction (Vitek, Philos. Mag. 18, 773 (1968)); written from
it, not from another program.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lumacryst.builders.cleave import EV_A2_TO_J_M2
from lumacryst.core.cancel import tracked


class FaultError(ValueError):
    """The stacking-fault cell cannot be made as asked."""


def fault_cell(crystal, plane=(1, 1, 1), layers: int = 12):
    """A cell of ``crystal`` with a and b in ``plane`` and c normal to it, at least
    ``layers`` atomic layers high, rounded up to whole stacking periods.

    The in-plane vectors are ASE's for the cut. The height is found from the
    lattice: the lattice planes are a spacing d apart and each is offset sideways
    from the one below by a fraction of the plane's own lattice; after n planes the
    offsets add up to a whole translation (n = 3 for fcc {111}, 2 for bcc {110}), and
    only a cell n d high (or a multiple) repeats as a perfect crystal with c upright.
    The cell is then filled with the crystal's atoms directly."""
    from ase import Atoms

    hkl = tuple(int(v) for v in plane)
    if hkl == (0, 0, 0):
        raise FaultError("the plane needs a non-zero (h k l)")
    if layers < 2:
        raise FaultError("the cell needs at least two layers")
    normal = np.asarray(hkl, float) @ np.linalg.inv(crystal.cell.array).T  # no 2π
    normal /= np.linalg.norm(normal)
    crystal = _primitive(crystal)  # all the translations, for a conventional cell too
    lattice = crystal.cell.array
    a, b = _plane_basis(lattice, normal)
    span = np.arange(-8, 9)
    grid = np.stack(np.meshgrid(span, span, span, indexing="ij"), -1).reshape(-1, 3)
    vectors = grid @ lattice
    heights = vectors @ normal
    up = heights > 1e-6
    if not up.any():
        raise FaultError("no lattice vector leaves the plane")
    spacing = float(heights[up].min())
    step = vectors[up][np.argmin(heights[up])]
    sideways, *_ = np.linalg.lstsq(np.array([a, b]).T, step - spacing * normal, rcond=None)
    whole = [n for n in range(1, 25) if np.allclose(n * sideways, np.round(n * sideways), 0, 1e-5)]
    period = whole[0] if whole else None
    if period is None:
        raise FaultError("the stacking of that plane does not repeat within 24 planes")
    sub = len(np.unique(np.round((crystal.positions @ normal) % spacing, 3)))
    repeats = int(np.ceil(layers / (period * sub)))
    cell = np.array([a, b, normal * spacing * period * repeats])
    # every lattice point plus basis atom inside the new cell
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ cell
    lo = np.floor(np.linalg.solve(lattice.T, corners.T).T.min(axis=0)) - 1
    hi = np.ceil(np.linalg.solve(lattice.T, corners.T).T.max(axis=0)) + 1
    ranges = [np.arange(int(lo[k]), int(hi[k]) + 1) for k in range(3)]
    points = np.stack(np.meshgrid(*ranges, indexing="ij"), -1).reshape(-1, 3) @ lattice
    positions = (points[:, None, :] + crystal.positions[None, :, :]).reshape(-1, 3)
    symbols = np.tile(np.array(crystal.get_chemical_symbols()), len(points))
    frac = np.linalg.solve(cell.T, positions.T).T
    inside = np.all((frac > -1e-6) & (frac < 1 - 1e-6), axis=1)
    out = Atoms(symbols=list(symbols[inside]), positions=positions[inside], cell=cell, pbc=True)
    expected = round(abs(np.linalg.det(cell)) / abs(np.linalg.det(lattice))) * len(crystal)
    if len(out) != expected:
        raise FaultError(f"the cell holds {len(out)} atoms where {expected} were expected")
    order = np.argsort(out.positions @ normal, kind="stable")
    out = out[order]
    # turn it so a lies along x and the plane is the xy plane
    x = a / np.linalg.norm(a)
    rotation = np.array([x, np.cross(normal, x), normal])
    out.set_cell(out.cell.array @ rotation.T, scale_atoms=False)
    out.set_positions(out.positions @ rotation.T)
    return out


def _primitive(crystal):
    """The primitive cell of ``crystal`` in the same orientation (spglib, not idealised)."""
    import warnings

    import spglib
    from ase import Atoms

    from lumacryst.core.unit_cell import for_symmetry

    whole, crystal = crystal, for_symmetry(crystal)
    if crystal is None:  # thousands of atoms with no repeat among them: its own cell
        return whole
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        found = spglib.standardize_cell(
            (crystal.cell.array, crystal.get_scaled_positions(), crystal.numbers),
            to_primitive=True, no_idealize=True, symprec=1e-3,
        )  # fmt: skip
    if found is None:
        return crystal
    lattice, scaled, numbers = found
    return Atoms(numbers=numbers, scaled_positions=scaled, cell=lattice, pbc=True)


def _plane_basis(lattice, normal) -> tuple[np.ndarray, np.ndarray]:
    """The two shortest lattice vectors in the plane normal to ``normal``, reduced,
    with an angle of at least 60° (b to the left of a seen from above)."""
    span = np.arange(-6, 7)
    grid = np.stack(np.meshgrid(span, span, span, indexing="ij"), -1).reshape(-1, 3)
    vectors = grid @ lattice
    lengths = np.linalg.norm(vectors, axis=1)
    flat = (np.abs(vectors @ normal) < 1e-6 * np.maximum(lengths, 1)) & (lengths > 1e-6)
    candidates = vectors[flat][np.argsort(lengths[flat])]
    if len(candidates) < 2:
        raise FaultError("could not find two lattice vectors in that plane")
    a = candidates[0]
    for c in candidates[1:]:
        if np.linalg.norm(np.cross(a, c)) > 1e-6 * np.linalg.norm(a) * np.linalg.norm(c):
            b = c
            break
    else:
        raise FaultError("could not find two lattice vectors in that plane")
    for _ in range(20):  # Lagrange-Gauss reduction
        if np.linalg.norm(b) < np.linalg.norm(a):
            a, b = b, a
        k = round(float(a @ b) / float(a @ a))
        if k == 0:
            break
        b = b - k * a
    if np.cross(a, b) @ normal < 0:
        b = -b
    return a, b


def _unit_normal(cell) -> np.ndarray:
    n = np.cross(cell[0], cell[1])
    return n / np.linalg.norm(n)


def faulted(atoms, u: float, v: float):
    """``atoms`` with c shifted by u a + v b: one fault per cell, atoms unmoved."""
    out = atoms.copy()
    cell = out.cell.array.copy()
    cell[2] = cell[2] + float(u) * cell[0] + float(v) * cell[1]
    out.set_cell(cell, scale_atoms=False)
    return out


def grid(counts=(10, 10)) -> list[tuple[float, float]]:
    """Fractional displacements over the whole in-plane cell, starting at (0, 0)."""
    nu, nv = (int(c) for c in counts)
    if nu < 1 or nv < 1 or nu * nv > 900:
        raise FaultError("give at least one point each way, at most 900 in all")
    return [(i / nu, j / nv) for i in range(nu) for j in range(nv)]


def line(direction, cell, points: int = 21) -> list[tuple[float, float]]:
    """Fractional (u, v) along a Cartesian direction in the plane, from 0 to the first
    lattice translation along it (or one cell vector if none is found nearby)."""
    cell = np.asarray(cell, float)
    d = np.asarray(direction, float).reshape(3)
    ab = cell[:2]
    # the in-plane part of the direction, in the basis a, b
    coeffs, *_ = np.linalg.lstsq(ab.T, d, rcond=None)
    if np.linalg.norm(coeffs) < 1e-9:
        raise FaultError("the direction does not lie in the slip plane")
    best = None
    for i in range(-6, 7):
        for j in range(-6, 7):
            if (i, j) == (0, 0):
                continue
            t = np.array([i, j], float)
            cosine = t @ coeffs / (np.linalg.norm(t) * np.linalg.norm(coeffs))
            vec = t @ ab
            if cosine > 1 - 1e-6 and (best is None or np.linalg.norm(vec) < best[1]):
                best = (t, float(np.linalg.norm(vec)))
    if best is not None:
        end = best[0]
    else:  # no lattice vector along it nearby: one cell length along the direction
        end = coeffs / np.linalg.norm(coeffs @ ab) * np.linalg.norm(ab[0])
    k = max(2, int(points))
    return [(float(end[0] * s), float(end[1] * s)) for s in np.linspace(0, 1, k)]


def name(u: float, v: float) -> str:
    return f"u{u:.4f}_v{v:.4f}"


@dataclass
class FaultInputs:
    folder: Path
    names: list[str]
    area: float
    notes: list[str] = field(default_factory=list)


def write_inputs(atoms, displacements, folder, fmt: str = "vasp") -> FaultInputs:
    """One structure per displacement in ``folder``: a sub-folder with a POSCAR for
    VASP, or a file per displacement otherwise; ``displacements.csv`` lists them."""
    from ase.io import write

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names, rows = [], ["name,u,v"]
    for u, v in tracked(displacements, lambda uv: name(*uv)):
        label = name(u, v)
        structure = faulted(atoms, u, v)
        if fmt == "vasp":
            (folder / label).mkdir(exist_ok=True)
            write(folder / label / "POSCAR", structure, format="vasp", direct=True, sort=True)
        elif fmt == "extxyz":
            write(folder / f"{label}.extxyz", structure, format="extxyz")
        elif fmt == "lammps-data":
            write(folder / f"{label}.lmp", structure, format="lammps-data",
                  specorder=sorted(set(structure.get_chemical_symbols())))  # fmt: skip
        else:
            raise FaultError("the format is vasp, extxyz or lammps-data")
        names.append(label)
        rows.append(f"{label},{u:.6f},{v:.6f}")
    (folder / "displacements.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    notes = ["relax the atoms only normal to the plane, and the cell only in height, "
             "or every point relaxes back to the perfect crystal"]  # fmt: skip
    return FaultInputs(folder, names, area, notes)


@dataclass
class GammaSurface:
    u: np.ndarray
    v: np.ndarray
    gamma: np.ndarray  # J/m², per point
    area: float

    def along(self) -> np.ndarray:
        """Distance along a line scan (fractions of its end point)."""
        s = np.hypot(self.u - self.u[0], self.v - self.v[0])
        return s / s.max() if s.max() > 0 else s

    def _fault(self) -> tuple[float, float] | None:
        """(stable, unstable) of a line scan from one perfect crystal to the next.

        A stable fault is an interior minimum; its barrier is the highest point
        between it and the nearer end, approached from either side, since the same
        fault is met going forwards or backwards along a lattice translation. The
        minimum with the lowest barrier is the one slip goes through (on fcc {111}
        along <112>: the intrinsic stacking fault, and the unstable fault before it)."""
        g = self.gamma
        best = None
        for k in range(1, len(g) - 1):
            if g[k] <= g[k - 1] and g[k] < g[k + 1]:
                barrier = min(float(g[: k + 1].max()), float(g[k:].max()))
                if best is None or barrier < best[1]:
                    best = (float(g[k]), barrier)
        return best

    def unstable(self) -> float | None:
        """The barrier before the stable fault of a line scan (J/m²), or None."""
        found = self._fault()
        if found is not None:
            return found[1]
        return float(self.gamma.max()) if len(self.gamma) > 2 else None

    def intrinsic(self) -> float | None:
        """The stable fault energy of a line scan (J/m²), or None if there is none."""
        found = self._fault()
        return None if found is None else found[0]

    def summary(self) -> str:
        lines = [f"{len(self.gamma)} points, highest {self.gamma.max():.4g} J/m²"]
        us, isf = self.unstable(), self.intrinsic()
        if us is not None:
            lines.append(f"unstable fault energy {us:.4g} J/m² (the barrier before it)")
        if isf is not None:
            lines.append(f"stable fault energy {isf:.4g} J/m² (lowest-barrier minimum)")
        return "\n".join(lines)


def gamma_surface(displacements, energies, area: float, reference: float | None = None):
    """gamma (J/m²) from total energies (eV) at fractional displacements; the
    reference is the energy at (0, 0) unless given."""
    uv = np.asarray(displacements, float).reshape(-1, 2)
    e = np.asarray(energies, float)
    if len(e) != len(uv) or not len(e):
        raise FaultError("give one energy per displacement")
    if reference is None:
        zero = np.flatnonzero(np.all(np.abs(uv) < 1e-9, axis=1))
        if not len(zero):
            raise FaultError("no point at zero displacement: give the reference energy")
        reference = float(e[zero[0]])
    gamma = (e - reference) / float(area) * EV_A2_TO_J_M2
    return GammaSurface(uv[:, 0].copy(), uv[:, 1].copy(), gamma, float(area))


def read_inputs(folder) -> tuple[list[tuple[float, float]], list[str]]:
    """The displacements and names listed in a folder's ``displacements.csv``."""
    path = Path(folder) / "displacements.csv"
    if not path.is_file():
        raise FaultError(f"{folder}: no displacements.csv (written with the inputs)")
    uv, names = [], []
    for row in path.read_text().splitlines()[1:]:
        parts = row.split(",")
        if len(parts) == 3:
            names.append(parts[0])
            uv.append((float(parts[1]), float(parts[2])))
    return uv, names


def from_runs(folder) -> tuple[GammaSurface, list[str]]:
    """The gamma surface of runs in ``folder``, as written by :func:`write_inputs`."""
    from lumacryst.io.run_energy import RunEnergyError, final_energy

    uv, names = read_inputs(folder)
    keep, energies, notes = [], [], []
    area = None
    for (u, v), label in tracked(list(zip(uv, names, strict=True)), lambda item: item[1]):
        candidates = [Path(folder) / label, *sorted(Path(folder).glob(f"{label}.*"))]
        problem = f"{label}: not run yet"
        for path in candidates:
            if not (path.is_dir() or path.suffix in (".extxyz", ".traj", ".xyz")):
                continue
            try:
                run = final_energy(path)
            except RunEnergyError as error:
                problem = str(error)
                continue
            keep.append((u, v))
            energies.append(run.energy)
            if area is None and run.structure is not None:
                c = run.structure.cell
                area = float(np.linalg.norm(np.cross(c[0], c[1])))
            break
        else:
            notes.append(problem)
    if not energies:
        raise FaultError("no finished runs were found in that folder")
    if area is None:
        raise FaultError("the runs give energies but no cell to measure the area")
    return gamma_surface(keep, energies, area), notes
