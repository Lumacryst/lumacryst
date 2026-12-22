"""Core–shell models for shell-model potentials (B35).

In a shell model (Dick & Overhauser 1958) a polarisable ion is two particles: a core
carrying the mass and a light shell carrying part of the charge, tied together by a
spring. A structure for such a potential therefore holds two particles for each of
those ions, and the codes want to be told which shell belongs to which core.

Here a shell is an extra atom of the same element with two per-atom properties:

``shell``   0 for a core or an ordinary atom, 1 for a shell
``cs_id``   0 for an ordinary atom; a core and its shell share one positive number

Pairing by a shared number rather than by index survives sorting and deleting, and is
what LAMMPS's CS-Info section holds.

Written from the method and the LAMMPS and GULP documentation, not from Atomsk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

#: LAMMPS's manual suggests a shell of about a tenth of the ion's mass for adiabatic
#: (dynamical) shells
SHELL_MASS = 0.1
PAIR_CUTOFF = 0.8  # Å: a core and its shell are never further apart than this


class CoreShellError(ValueError):
    """The request cannot be met; the message says why."""


@dataclass
class CoreShellReport:
    cores: int = 0
    shells: int = 0
    elements: tuple[str, ...] = ()
    charge: float = 0.0
    largest: float = 0.0  # Å: largest core–shell distance
    dipole: tuple[float, float, float] = (0.0, 0.0, 0.0)  # e·Å, of the shells' offsets
    action: str = ""
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [self.action] if self.action else []
        lines.append(f"{self.shells} shell(s) on {self.cores} core(s)"
                     + (f": {', '.join(self.elements)}" if self.elements else ""))  # fmt: skip
        lines.append(f"total charge {self.charge:+.4g} e")
        if self.shells:
            lines.append(f"largest core–shell distance {self.largest:.3f} Å")
            d = np.asarray(self.dipole)
            lines.append(f"dipole of the displaced shells {np.linalg.norm(d):.4g} e·Å")
        lines += [f"note: {n}" for n in self.notes]
        return "\n".join(lines)


def shell_mask(atoms) -> np.ndarray:
    if "shell" in atoms.arrays:
        return np.asarray(atoms.arrays["shell"]).astype(bool)
    return np.zeros(len(atoms), bool)


def pair_ids(atoms) -> np.ndarray:
    if "cs_id" in atoms.arrays:
        return np.asarray(atoms.arrays["cs_id"]).astype(int)
    return np.zeros(len(atoms), int)


def pairs(atoms) -> list[tuple[int, int]]:
    """(core, shell) index pairs."""
    shell, ids = shell_mask(atoms), pair_ids(atoms)
    core_of = {int(ids[i]): i for i in np.flatnonzero(~shell & (ids > 0))}
    out = []
    for j in np.flatnonzero(shell):
        i = core_of.get(int(ids[j]))
        if ids[j] > 0 and i is not None:
            out.append((int(i), int(j)))
    return out


def _separation(atoms, i, j) -> np.ndarray:
    """Vector from atom i to atom j by the nearest image."""
    from ase.geometry import find_mic

    d = atoms.positions[j] - atoms.positions[i]
    if atoms.cell.rank == 3 and atoms.pbc.any():
        d = find_mic(np.atleast_2d(d), atoms.cell, atoms.pbc)[0].reshape(np.shape(d))
    return d


def _charges(atoms) -> np.ndarray:
    return atoms.get_initial_charges().astype(float)


def report(atoms, action: str = "") -> CoreShellReport:
    found = pairs(atoms)
    out = CoreShellReport(action=action, cores=len(found), shells=int(shell_mask(atoms).sum()))
    q = _charges(atoms)
    out.charge = float(q.sum())
    if found:
        cores, shells = np.array(found).T
        d = _separation(atoms, cores, shells)
        out.largest = float(np.linalg.norm(d, axis=1).max())
        out.dipole = tuple(float(x) for x in (q[shells][:, None] * d).sum(axis=0))
        symbols = atoms.get_chemical_symbols()
        out.elements = tuple(sorted({symbols[i] for i in cores}))
    loose = out.shells - len(found)
    if loose:
        out.notes.append(f"{loose} shell(s) have no core: use Bind to pair them")
    if abs(out.charge) > 1e-6:
        out.notes.append("the cell is not neutral")
    return out


def add_shells(atoms, elements, shell_charges=None, mass_fraction: float = SHELL_MASS):
    """Give every atom of ``elements`` a shell at its own position.

    ``shell_charges``: {element: charge of the shell}. The core keeps the rest of
    the ion's charge, so the ion's total is unchanged; an element not listed gets a
    shell of charge 0 (set it later with the charge tools). ``mass_fraction`` of
    the ion's mass goes to the shell (0 for massless, relaxed shells).

    Returns (atoms, report). Shells are appended after the existing atoms.
    """
    wanted = tuple(dict.fromkeys(str(e) for e in elements))
    if not wanted:
        raise CoreShellError("name at least one element to give shells to")
    if not 0.0 <= mass_fraction < 1.0:
        raise CoreShellError("the shell's share of the mass must be from 0 to below 1")
    symbols = np.array(atoms.get_chemical_symbols())
    missing = [e for e in wanted if e not in symbols]
    if missing:
        raise CoreShellError(f"there is no {', '.join(missing)} in this structure")
    shell, ids = shell_mask(atoms), pair_ids(atoms)
    chosen = np.flatnonzero(np.isin(symbols, wanted) & ~shell)
    already = chosen[ids[chosen] > 0]
    if len(already):
        raise CoreShellError(
            f"{len(already)} of those atoms already have a shell "
            f"({', '.join(sorted(set(symbols[already])))}): remove the shells first"
        )
    charges = {str(k): float(v) for k, v in (shell_charges or {}).items()}
    out = atoms.copy()
    q = _charges(out)
    masses = out.get_masses().astype(float)
    new = out[chosen]
    new_ids = int(ids.max()) + 1 + np.arange(len(chosen))
    shell_q = np.array([charges.get(s, 0.0) for s in symbols[chosen]])
    q[chosen] -= shell_q
    shell_m = masses[chosen] * mass_fraction
    masses[chosen] -= shell_m
    ids = ids.copy()
    ids[chosen] = new_ids
    out.set_initial_charges(q)
    out.set_masses(masses)
    out.set_array("shell", shell.astype(int))
    out.set_array("cs_id", ids)
    new.set_initial_charges(shell_q)
    new.set_masses(shell_m)
    new.set_array("shell", np.ones(len(new), int))
    new.set_array("cs_id", new_ids)
    if new.has("momenta"):
        new.set_momenta(np.zeros((len(new), 3)))
    new.set_constraint()
    out = out + new
    result = report(out, f"Shells added to {', '.join(wanted)}")
    unlisted = [e for e in wanted if e not in charges]
    if unlisted:
        result.notes.append(f"no shell charge was given for {', '.join(unlisted)}: "
                            "their shells carry 0")  # fmt: skip
    if mass_fraction == 0:
        result.notes.append("the shells are massless: the code must relax them at every step")
    return out, result


def remove_shells(atoms, elements=None):
    """Delete the shells (of ``elements``, or all) and give their charge and mass back
    to their cores. Returns (atoms, report)."""
    shell, ids = shell_mask(atoms), pair_ids(atoms)
    symbols = np.array(atoms.get_chemical_symbols())
    drop = shell.copy()
    if elements:
        drop &= np.isin(symbols, [str(e) for e in elements])
    if not drop.any():
        raise CoreShellError("there are no shells to remove")
    out = atoms.copy()
    q = _charges(out)
    masses = out.get_masses().astype(float)
    ids = ids.copy()
    core_of = {int(ids[i]): i for i in np.flatnonzero(~shell & (ids > 0))}
    for j in np.flatnonzero(drop):
        i = core_of.get(int(ids[j]))
        if i is not None:
            q[i] += q[j]
            masses[i] += masses[j]
            ids[i] = 0
    out.set_initial_charges(q)
    out.set_masses(masses)
    out.set_array("cs_id", ids)
    out = out[~drop]
    if not shell_mask(out).any():
        for name in ("shell", "cs_id"):
            del out.arrays[name]
    return out, report(out, f"{int(drop.sum())} shell(s) removed")


def guess_shells(atoms, cutoff: float = PAIR_CUTOFF):
    """Find shells in a structure that came without labels: of two atoms of one
    element closer than ``cutoff``, the later one in the file is the shell. Returns
    (atoms, report) with ``shell`` and ``cs_id`` set."""
    from lumacryst.core.neighbors import neighbor_list

    if cutoff <= 0:
        raise CoreShellError("the distance must be positive")
    i, j = neighbor_list("ij", atoms, cutoff)
    numbers = atoms.numbers
    keep = (i < j) & (numbers[i] == numbers[j])
    i, j = i[keep], j[keep]
    if not len(i):
        raise CoreShellError(
            f"no two atoms of one element are within {cutoff:g} Å of each other: this "
            "structure has no shells to find"
        )
    if len(set(i.tolist()) | set(j.tolist())) != 2 * len(i):
        raise CoreShellError(
            f"some atoms have more than one partner within {cutoff:g} Å: use a smaller distance"
        )
    shell = np.zeros(len(atoms), int)
    ids = np.zeros(len(atoms), int)
    shell[j] = 1
    ids[i] = ids[j] = 1 + np.arange(len(i))
    out = atoms.copy()
    out.set_array("shell", shell)
    out.set_array("cs_id", ids)
    return out, report(out, f"{len(i)} shell(s) found")


def bind_shells(atoms, cutoff: float = PAIR_CUTOFF):
    """Pair every shell with its core again and put it beside it.

    A shell that was wrapped into the cell apart from its core sits a lattice vector
    away: it is moved to the image nearest its core. A shell with no partner number
    is paired with the nearest free core of its element within ``cutoff``."""
    shell, ids = shell_mask(atoms), pair_ids(atoms).copy()
    if not shell.any():
        return guess_shells(atoms, cutoff)
    out = atoms.copy()
    numbers = out.numbers
    paired_cores = {int(ids[i]) for i in np.flatnonzero(~shell & (ids > 0))}
    loose = [j for j in np.flatnonzero(shell) if ids[j] == 0 or int(ids[j]) not in paired_cores]
    taken = {int(ids[j]) for j in np.flatnonzero(shell) if j not in loose}
    free = [i for i in np.flatnonzero(~shell) if ids[i] == 0 or int(ids[i]) not in taken]
    bound = 0
    next_id = int(ids.max()) + 1
    for j in loose:
        same = [i for i in free if numbers[i] == numbers[j]]
        if not same:
            continue
        d = np.linalg.norm(_separation(out, np.array(same), np.full(len(same), j)), axis=1)
        best = int(np.argmin(d))
        if d[best] > cutoff:
            continue
        i = same[best]
        free.remove(i)
        ids[i] = ids[j] = next_id
        next_id += 1
        bound += 1
    out.set_array("cs_id", ids)
    moved = 0
    positions = out.positions.copy()
    for i, j in pairs(out):
        d = _separation(out, i, j)
        target = positions[i] + d
        if np.linalg.norm(target - positions[j]) > 1e-8:
            positions[j] = target
            moved += 1
    out.positions = positions
    result = report(out, f"{bound} shell(s) paired, {moved} moved beside their cores")
    return out, result


# ---------------------------------------------------------------- writers
def lammps_data(atoms) -> str:
    """A LAMMPS data file for the CORESHELL package: atom_style full, a type for the
    cores and one for the shells of each element, a bond for every pair, and the
    CS-Info section. The cell is written as LAMMPS wants it (a along x)."""
    from ase.calculators.lammps.coordinatetransform import Prism

    found = pairs(atoms)
    if not found:
        raise CoreShellError("this structure has no core–shell pairs: add shells first")
    if atoms.cell.rank != 3:
        raise CoreShellError("LAMMPS needs a periodic cell")
    shell, ids = shell_mask(atoms), pair_ids(atoms)
    symbols = atoms.get_chemical_symbols()
    kinds: list[tuple[str, bool]] = []
    for s, flag in zip(symbols, shell, strict=True):
        if (s, bool(flag)) not in kinds:
            kinds.append((s, bool(flag)))
    kinds.sort(key=lambda k: (k[1], symbols.index(k[0])))
    type_of = {k: n + 1 for n, k in enumerate(kinds)}
    bond_elements = list(dict.fromkeys(symbols[i] for i, _ in found))
    prism = Prism(atoms.cell.array)
    xhi, yhi, zhi, xy, xz, yz = prism.get_lammps_prism()
    positions = prism.vector_to_lammps(atoms.positions, wrap=False)
    q = _charges(atoms)
    masses = atoms.get_masses()
    lines = ["LAMMPS data file for a core-shell model, written by LumaCryst", ""]
    lines += [f"{len(atoms)} atoms", f"{len(found)} bonds", f"{len(kinds)} atom types",
              f"{len(bond_elements)} bond types", ""]  # fmt: skip
    lines += [f"0.0 {xhi:.10f} xlo xhi", f"0.0 {yhi:.10f} ylo yhi", f"0.0 {zhi:.10f} zlo zhi"]
    if max(abs(xy), abs(xz), abs(yz)) > 1e-10:
        lines.append(f"{xy:.10f} {xz:.10f} {yz:.10f} xy xz yz")
    lines += ["", "Masses", ""]
    for kind, n in type_of.items():
        members = [m for m, s, f in zip(masses, symbols, shell, strict=True)
                   if (s, bool(f)) == kind]  # fmt: skip
        lines.append(f"{n} {float(np.mean(members)):.6f}  # {kind[0]} "
                     f"{'shell' if kind[1] else 'core'}")  # fmt: skip
    molecule = np.where(ids > 0, ids, int(ids.max()) + 1 + np.arange(len(atoms)))
    lines += ["", "Atoms  # full", ""]
    for n, (s, flag) in enumerate(zip(symbols, shell, strict=True)):
        x, y, z = positions[n]
        lines.append(f"{n + 1} {molecule[n]} {type_of[(s, bool(flag))]} {q[n]:.6f} "
                     f"{x:.8f} {y:.8f} {z:.8f}")  # fmt: skip
    lines += ["", "Bonds", ""]
    for n, (i, j) in enumerate(found):
        lines.append(f"{n + 1} {bond_elements.index(symbols[i]) + 1} {i + 1} {j + 1}")
    lines += ["", "CS-Info", ""]
    lines += [f"{n + 1} {molecule[n]}" for n in range(len(atoms))]
    return "\n".join(lines) + "\n"


def gulp_input(atoms, title: str = "written by LumaCryst") -> str:
    """The structure part of a GULP input: cell, then ``core`` and ``shel`` lines in
    fractional coordinates with their charges."""
    if atoms.cell.rank != 3:
        raise CoreShellError("GULP's fractional coordinates need a periodic cell")
    shell = shell_mask(atoms)
    q = _charges(atoms)
    a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
    lines = [
        "single",
        "title",
        title,
        "end",
        "cell",
        f"{a:.6f} {b:.6f} {c:.6f} {alpha:.5f} {beta:.5f} {gamma:.5f}",
        "fractional",
    ]
    scaled = atoms.get_scaled_positions(wrap=False)
    for s, flag, x, charge in zip(atoms.get_chemical_symbols(), shell, scaled, q, strict=True):
        lines.append(f"{s:<3s} {'shel' if flag else 'core'} {x[0]:.8f} {x[1]:.8f} {x[2]:.8f} "
                     f"{charge:.6f}")  # fmt: skip
    return "\n".join(lines) + "\n"
