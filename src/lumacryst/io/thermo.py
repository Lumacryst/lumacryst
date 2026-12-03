"""Vibrational frequencies for free-energy corrections (D16).

* VASP OUTCAR of a frequency run (IBRION = 5–8). Each mode is printed as
  ``  7 f  =  ... THz ... 2PiTHz  1595.0 cm-1  197.8 meV`` (``f/i=`` for imaginary modes),
  once in "Eigenvectors and eigenvalues of the dynamical matrix" and again in
  "Eigenvectors after division by SQRT(mass)": every mode is read once. The structure
  and energy are the first (undisplaced) configuration; the cell moment gives the spin.
* A text file: one frequency per line in cm⁻¹ (``#`` comments). Imaginary modes are
  written as negative numbers or with an ``i`` (``120i``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_MODE = re.compile(r"^\s*(\d+)\s+(f/i|f)\s*=\s*[-\d.Ee+]+\s+THz\s+[-\d.Ee+]+\s+2PiTHz\s+"
                   r"([-\d.Ee+]+)\s+cm-1", re.MULTILINE)  # fmt: skip


class ThermoReadError(Exception):
    pass


@dataclass(frozen=True)
class Frequencies:
    real: np.ndarray  # cm⁻¹, descending
    imaginary: np.ndarray  # cm⁻¹ (magnitudes), descending
    source: str
    atoms: object = None  # ASE Atoms of the undisplaced structure, if known
    energy: float | None = None  # eV
    moment: float | None = None  # μB, cell moment

    @property
    def spin(self) -> float:
        """Total spin S from the cell moment (unpaired electrons / 2), to the nearest half."""
        return 0.0 if self.moment is None else round(abs(self.moment)) / 2

    @property
    def n_modes(self) -> int:
        return len(self.real) + len(self.imaginary)


def parse_outcar_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    """(real, imaginary) frequencies in cm⁻¹, each mode once."""
    seen: dict[int, tuple[bool, float]] = {}
    for m in _MODE.finditer(text):
        k = int(m.group(1))
        if k not in seen:
            seen[k] = (m.group(2) == "f/i", float(m.group(3)))
    if not seen:
        return np.array([]), np.array([])
    real = sorted((v for im, v in seen.values() if not im), reverse=True)
    imag = sorted((v for im, v in seen.values() if im), reverse=True)
    return np.array(real, float), np.array(imag, float)


def _text(path: Path) -> str:
    if path.suffix == ".gz":
        import gzip

        with gzip.open(path, "rt", errors="replace") as f:
            return f.read()
    return path.read_text(errors="replace")


def read_frequencies(path: str | Path) -> Frequencies:
    path = Path(path)
    if path.is_dir():
        for name in ("OUTCAR", "OUTCAR.gz"):
            if (path / name).is_file():
                return read_frequencies(path / name)
        raise ThermoReadError(f"{path.name}: no OUTCAR in the folder")
    if not path.is_file():
        raise ThermoReadError(f"File not found: {path}")
    text = _text(path)
    if "2PiTHz" in text or path.name.upper().startswith("OUTCAR"):
        real, imag = parse_outcar_text(text)
        if len(real) + len(imag) == 0:
            raise ThermoReadError(f"{path.name}: no frequencies (run with IBRION = 5, 6, 7 or 8)")
        atoms = energy = moment = None
        try:
            import warnings

            from ase.io import read

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                atoms = read(path, index=0, format="vasp-out")
            energy = float(atoms.get_potential_energy())
        except Exception:
            pass
        try:
            from lumacryst.io.magnetism import _total

            total = _total(path)
            moment = float(np.linalg.norm(total)) if isinstance(total, list) else total
        except Exception:
            moment = None
        return Frequencies(real, imag, path.name, atoms, energy, moment)
    return _plain(text, path.name)


def _plain(text: str, source: str) -> Frequencies:
    real, imag = [], []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].lower()
        for unit in ("cm^-1", "cm-1", "cm⁻¹", ","):
            line = line.replace(unit, " ")
        for word in line.split():
            w = word
            try:
                if w.endswith("i"):
                    imag.append(abs(float(w[:-1])))
                else:
                    v = float(w)
                    (imag if v < 0 else real).append(abs(v))
            except ValueError as e:
                raise ThermoReadError(f"{source}, line {n}: {word!r} is not a frequency") from e
    if not real and not imag:
        raise ThermoReadError(f"{source}: no frequencies")
    return Frequencies(np.sort(real)[::-1], np.sort(imag)[::-1], source)


def parse_list(text: str) -> Frequencies:
    """Frequencies typed by hand ("3657, 1595, 3756" or one per line)."""
    return _plain(text, "typed")
