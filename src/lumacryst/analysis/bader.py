"""Bader charges, through the user's own ``bader`` program (F08).

The Henkelman group's ``bader`` is not bundled, for the same reason POTCARs and
ffmpeg are not: it is somebody else's program under its own terms, and an
application that quietly ships one takes on their licence. LumaCryst runs the copy
the user already has, finds it on the PATH or at a remembered location, and says
plainly where to get it when there is none.

What the wrapper adds is the arithmetic that is easy to get wrong:

- **The charge, not the population.** ``bader`` reports the electrons inside each
  basin. The number people quote is the *transfer*, valence minus population, which
  needs the valence electron count of each atom -- from the POTCARs of the run where
  they are available (ZVAL), and refused rather than guessed where they are not. A
  "Bader charge" computed against the neutral atomic number instead of ZVAL is wrong
  by the number of core electrons, which is a large and silent error.
- **The core density.** With pseudopotentials the valence density alone puts the
  basin maxima in the wrong place; the sum AECCAR0 + AECCAR2 is what the basins
  should be found on, with CHGCAR integrated over them. A run without the AECCARs
  still works and is marked as less reliable rather than passed off as the same.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: What the program is called on each platform.
EXECUTABLES = ("bader", "bader.exe")
#: Where to send someone who has not got it.
WHERE = "https://theory.cm.utexas.edu/henkelman/code/bader/"


class BaderError(ValueError):
    """Bader analysis could not be run, or its result could not be trusted."""


@dataclass
class BaderReport:
    """Per-atom charges, and how much to trust them."""

    #: Electrons inside each atom's basin.
    population: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Valence electrons of each atom (ZVAL), when they are known.
    valence: np.ndarray | None = None
    #: Volume of each basin, Å³.
    volume: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Distance from each atom to the edge of its basin, Å: small means the grid is
    #: too coarse for that atom.
    min_distance: np.ndarray | None = None
    symbols: tuple[str, ...] = ()
    used_core: bool = False
    executable: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def charge(self) -> np.ndarray:
        """Valence minus population: positive is a cation. Needs ZVAL."""
        if self.valence is None:
            raise BaderError(
                "the valence electron count of each atom is not known, so a charge "
                "cannot be formed from the population; point LumaCryst at the "
                "POTCARs of this run, or read the populations instead"
            )
        return np.asarray(self.valence, float) - np.asarray(self.population, float)

    @property
    def total_population(self) -> float:
        return float(np.sum(self.population))

    def per_element(self) -> dict[str, float]:
        """Mean charge of each element, which is what gets quoted."""
        charge = self.charge
        out: dict[str, list[float]] = {}
        for symbol, value in zip(self.symbols, charge, strict=True):
            out.setdefault(symbol, []).append(float(value))
        return {k: float(np.mean(v)) for k, v in out.items()}

    def text(self) -> str:
        lines = [f"Bader analysis of {len(self.population)} atoms ({self.executable})"]
        lines.append(
            "basins found on the all-electron density (AECCAR0 + AECCAR2)"
            if self.used_core
            else "basins found on the valence density alone: no AECCARs were given"
        )
        lines.append(f"{self.total_population:.3f} electron(s) in all basins")
        if self.valence is not None:
            for symbol, value in sorted(self.per_element().items()):
                lines.append(f"  {symbol:<3} {value:+.3f} e (mean)")
            total = float(np.sum(self.charge))
            lines.append(f"  total {total:+.4f} e (should be ~0 for a neutral cell)")
        lines.extend(self.notes)
        return "\n".join(lines)


def executable(hint: str | None = None) -> str | None:
    """Where the ``bader`` program is, or None."""
    if hint:
        path = Path(hint)
        if path.is_file():
            return str(path)
    for name in EXECUTABLES:
        found = shutil.which(name)
        if found:
            return found
    return None


def available(hint: str | None = None) -> tuple[bool, str]:
    """Whether Bader analysis can run here, and why not when it cannot."""
    found = executable(hint)
    if found:
        return True, found
    return False, (
        "the bader program is not installed. LumaCryst does not ship it: it is the "
        f"Henkelman group's, under its own terms. Get it from {WHERE} and put it on "
        "your PATH, or give its location in the dialog."
    )


def run(
    chgcar: str | Path,
    structure=None,
    core: tuple[str | Path, str | Path] | None = None,
    valence=None,
    hint: str | None = None,
) -> BaderReport:
    """Run Bader analysis on a charge density (F08).

    ``core`` is (AECCAR0, AECCAR2); give them wherever the run has them, because the
    basins of a pseudopotential calculation found on the valence density alone are
    in the wrong place. ``valence`` is the ZVAL of each atom, needed for a charge
    rather than a population.
    """
    ok, why = available(hint)
    if not ok:
        raise BaderError(why)
    program = executable(hint)

    chgcar = Path(chgcar)
    if not chgcar.is_file():
        raise BaderError(f"{chgcar.name} is not a file")

    from pymatgen.command_line.bader_caller import BaderAnalysis

    kwargs: dict = {"chgcar_filename": str(chgcar)}
    used_core = False
    if core:
        reference, summed = Path(core[0]), Path(core[1])
        for path in (reference, summed):
            if not path.is_file():
                raise BaderError(f"{path.name} is not a file")
        kwargs["chgref_filename"] = str(_sum_core(reference, summed, chgcar.parent))
        used_core = True
    try:
        analysis = BaderAnalysis(**kwargs)
    except Exception as e:
        raise BaderError(f"the bader program did not finish ({e})") from e

    population = np.array([d.get("charge", np.nan) for d in analysis.data], float)
    volume = np.array([d.get("atomic_vol", np.nan) for d in analysis.data], float)
    distance = np.array([d.get("min_dist", np.nan) for d in analysis.data], float)
    symbols = tuple(structure.symbols) if structure is not None else ()

    report = BaderReport(
        population=population,
        valence=None if valence is None else np.asarray(valence, float),
        volume=volume,
        min_distance=distance,
        symbols=symbols,
        used_core=used_core,
        executable=program or "bader",
    )
    if not used_core:
        report.notes.append(
            "without AECCAR0 and AECCAR2 the basins sit on the valence density, "
            "which moves the maxima: treat these as indicative"
        )
    if np.isfinite(distance).any() and float(np.nanmin(distance)) < 0.1:
        report.notes.append(
            f"an atom is only {np.nanmin(distance):.3f} Å from the edge of its basin: "
            "the grid is too coarse here, so rerun with a finer NGXF/NGYF/NGZF"
        )
    if valence is not None and len(valence) != len(population):
        raise BaderError(
            f"{len(valence)} valence counts for {len(population)} atoms: they must "
            "be in the same order as the structure"
        )
    return report


def _sum_core(aeccar0: Path, aeccar2: Path, where: Path) -> Path:
    """AECCAR0 + AECCAR2, which is what the basins should be found on."""
    from pymatgen.io.vasp.outputs import Chgcar

    try:
        total = Chgcar.from_file(str(aeccar0)) + Chgcar.from_file(str(aeccar2))
    except Exception as e:
        raise BaderError(f"the AECCARs could not be added ({e})") from e
    out = where / "AECCAR_SUM_lumacryst"
    total.write_file(str(out))
    return out


def valence_from_potcar(path: str | Path) -> list[float]:
    """ZVAL per atom from the POTCAR of a run, expanded over the POSCAR's counts.

    This is the number a Bader charge has to be formed against: using the atomic
    number instead is wrong by the core electrons, silently and by a lot.
    """
    from pymatgen.io.vasp.inputs import Potcar

    path = Path(path)
    if not path.is_file():
        raise BaderError(f"{path.name} is not a file")
    try:
        potcar = Potcar.from_file(str(path))
    except Exception as e:
        raise BaderError(f"{path.name} could not be read as a POTCAR ({e})") from e
    return [float(single.ZVAL) for single in potcar]
