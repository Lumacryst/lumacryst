"""Magnetic anisotropy energy from spin–orbit runs (L04).

The energy of a magnet depends on where its moments point. It is measured by running
the same cell with the spin axis along different directions (VASP: ``LSORBIT = .TRUE.``
and ``SAXIS``, non-self-consistently from one charge density) and comparing total
energies. The differences are micro- to milli-electronvolts, so the runs must share
every setting and be very well converged; this module does the bookkeeping, not that.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class AnisotropyError(ValueError):
    """The anisotropy cannot be worked out."""


@dataclass(frozen=True)
class Direction:
    axis: tuple[float, float, float]  # the spin axis, Cartesian, as given
    energy: float  # eV per cell
    source: str = ""

    @property
    def unit(self) -> np.ndarray:
        v = np.asarray(self.axis, float)
        return v / np.linalg.norm(v)

    @property
    def label(self) -> str:
        return "[" + " ".join(f"{x:g}" for x in self.axis) + "]"


@dataclass
class AnisotropyResult:
    directions: list[Direction]
    n_atoms: int
    n_magnetic: int
    area: float | None  # Å² of the film's surface cell, when it is a film
    k1: float | None = None  # uniaxial constant, eV per cell: E = E0 + K1 sin²θ
    hard_axis: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def easy(self) -> Direction:
        return min(self.directions, key=lambda d: d.energy)

    @property
    def hard(self) -> Direction:
        return max(self.directions, key=lambda d: d.energy)

    @property
    def mae(self) -> float:
        """Hardest minus easiest, eV per cell."""
        return self.hard.energy - self.easy.energy

    def relative(self) -> list[tuple[Direction, float]]:
        """Each direction with its energy above the easy one, in eV per cell."""
        low = self.easy.energy
        return [(d, d.energy - low) for d in sorted(self.directions, key=lambda d: d.energy)]

    def summary(self) -> str:
        lines = [f"Easy axis {self.easy.label}, hard axis {self.hard.label} "
                 f"(of the {len(self.directions)} directions run)"]  # fmt: skip
        mae = self.mae
        lines.append(f"Anisotropy energy {1e3 * mae:.4f} meV per cell"
                     + (f", {1e6 * mae / self.n_magnetic:.1f} µeV per magnetic atom"
                        if self.n_magnetic else ""))  # fmt: skip
        if self.area:
            lines.append(f"  {mae * 16.021766 / self.area * 1e3:.4f} mJ/m² of film "
                         f"(surface cell {self.area:.2f} Å²)")  # fmt: skip
        for d, above in self.relative():
            lines.append(f"  {d.label:<14} {1e3 * above:10.4f} meV")
        if self.k1 is not None:
            lines.append(f"Uniaxial fit E = E₀ + K₁ sin²θ about {self.easy.label}: "
                         f"K₁ = {1e3 * self.k1:.4f} meV per cell")  # fmt: skip
        return "\n".join(lines + self.notes)


def analyse(directions, n_atoms: int = 0, n_magnetic: int = 0, area: float | None = None):
    """Anisotropy from (axis, energy) pairs. With three or more directions a uniaxial
    constant is fitted about the easy axis."""
    items = [d if isinstance(d, Direction) else Direction(tuple(d[0]), float(d[1]))
             for d in directions]  # fmt: skip
    if len(items) < 2:
        raise AnisotropyError("an anisotropy needs runs along at least two spin directions")
    for d in items:
        if np.linalg.norm(d.axis) < 1e-9:
            raise AnisotropyError(f"{d.source or 'a run'} has no spin direction")
    units = np.array([d.unit for d in items])
    same = np.abs(units @ units.T) > 1 - 1e-6
    if same[np.triu_indices(len(items), 1)].any():
        raise AnisotropyError("two runs have the same spin direction (or opposite ones, "
                              "which have the same energy)")  # fmt: skip
    result = AnisotropyResult(items, int(n_atoms), int(n_magnetic), area)
    if len(items) >= 3:
        easy = result.easy.unit
        sin2 = 1.0 - (units @ easy) ** 2
        energy = np.array([d.energy for d in items])
        design = np.c_[np.ones(len(items)), sin2]
        (e0, k1), *_ = np.linalg.lstsq(design, energy, rcond=None)
        misfit = float(np.abs(design @ [e0, k1] - energy).max())
        result.k1 = float(k1)
        if misfit > 0.2 * max(result.mae, 1e-12):
            result.notes.append(
                f"The uniaxial form misses by up to {1e3 * misfit:.4f} meV: the anisotropy "
                "is not uniaxial about the easy axis (cubic crystals are not)."
            )
    if result.mae < 1e-6:
        result.notes.append("Differences under 1 µeV are below what such runs resolve.")
    return result


def saxis_of(incar_text: str) -> tuple[float, float, float] | None:
    """SAXIS from the text of an INCAR (VASP's default is 0 0 1 when LSORBIT is set)."""
    for line in incar_text.splitlines():
        line = line.split("#")[0].split("!")[0]
        m = re.match(r"\s*SAXIS\s*=\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", line)
        if m:
            return tuple(float(x) for x in m.groups())
    if re.search(r"^\s*LSORBIT\s*=\s*\.?T", incar_text, flags=re.M | re.I):
        return (0.0, 0.0, 1.0)
    return None


def read_folders(folders):
    """An :class:`AnisotropyResult` from VASP run folders, each with an INCAR (SAXIS)
    and an OUTCAR or vasprun.xml."""
    from lumacryst.io.eos import EosReadError, read_path

    items, n_atoms, structure = [], 0, None
    for folder in folders:
        folder = Path(folder)
        incar = next((folder / n for n in ("INCAR", "INCAR.gz") if (folder / n).is_file()), None)
        if incar is None:
            raise AnisotropyError(f"{folder.name}: no INCAR, so the spin axis is not known")
        if incar.suffix == ".gz":
            import gzip

            with gzip.open(incar, "rt", errors="replace") as f:
                text = f.read()
        else:
            text = incar.read_text(errors="replace")
        axis = saxis_of(text)
        if axis is None:
            raise AnisotropyError(f"{folder.name}: the INCAR sets neither SAXIS nor LSORBIT")
        try:
            point = read_path(folder)[0]
        except (EosReadError, IndexError) as e:
            raise AnisotropyError(f"{folder.name}: {e}") from e
        items.append(Direction(axis, float(point.energy), folder.name))
        n_atoms = int(point.n_atoms)
        if structure is None:
            from lumacryst.io.readers import read_structure

            for name in ("CONTCAR", "POSCAR"):
                if (folder / name).is_file():
                    try:
                        structure = read_structure(folder / name, bonds=False).structure
                    except Exception:  # the energies are what matter; counts are extra
                        structure = None
                    break
    n_magnetic, area = 0, None
    if structure is not None:
        from lumacryst.analysis.dimensionality import classify
        from lumacryst.analysis.magnetic_order import MAGNETIC

        n_magnetic = sum(1 for s in structure.symbols if s in MAGNETIC)
        kind, _dims = classify(structure)
        if kind == "slab":
            cell = np.asarray(structure.cell, float)
            area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    return analyse(items, n_atoms, n_magnetic, area)
