"""Piezoelectric tensors: read them, convert them, and say which one you have (K08).

VASP prints two piezoelectric tensors and they are not the same thing. The *ionic*
contribution comes from the internal relaxation of the atoms under strain, the
*electronic* (clamped-ion) one from the charge response at fixed positions, and the
measured coefficient is their sum. A paper that quotes e33 without saying which it
used is a paper you cannot check, so :class:`PiezoReport` carries all three and the
window names them.

Two conventions are also easy to confuse. **e** is the strain--charge coefficient,
C/m^2, the one VASP prints. **d** is the stress--charge coefficient, pC/N, the one
usually measured. They are related through the elastic compliance,

    d = e . S     with  S = C^-1  the compliance in the Voigt convention,

so converting needs the elastic tensor of the same structure -- which LumaCryst
already computes (K01). Without it we report e and say why d is missing, rather than
quietly printing one of them under the other's name.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: Standard Voigt order, which is what this module stores and what the elastic
#: tensor (K01) uses, so the two can be multiplied together.
VOIGT = ("xx", "yy", "zz", "yz", "xz", "xy")
#: VASP's order for the piezoelectric tensor, which is **not** the standard one: it
#: prints the shears as xy, yz, xz. Getting this wrong misassigns all three shear
#: columns and then silently multiplies them against an elastic tensor that uses the
#: other order, so every tensor is reordered the moment it is read.
VASP_VOIGT = ("xx", "yy", "zz", "xy", "yz", "xz")
#: Column of the standard order that each VASP column holds.
_VASP_TO_STANDARD = (0, 1, 2, 4, 5, 3)
#: Which pieces a VASP run can give.
PARTS = ("total", "ionic", "electronic")
#: C/m^2 below which a component is treated as zero when naming the symmetry.
NEGLIGIBLE = 1e-4


class PiezoError(ValueError):
    """The piezoelectric tensor could not be read or converted."""


@dataclass
class PiezoReport:
    """The tensors found, in both conventions where that is possible."""

    #: e in C/m^2, shape (3, 6), in the **standard** Voigt order (not VASP's), per
    #: part that the run provided.
    e: dict[str, np.ndarray] = field(default_factory=dict)
    #: d in pC/N, shape (3, 6); empty when no elastic tensor was given.
    d: dict[str, np.ndarray] = field(default_factory=dict)
    source: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def parts(self) -> tuple[str, ...]:
        return tuple(p for p in PARTS if p in self.e)

    def largest(self, part: str = "total") -> tuple[str, float]:
        """The biggest component of ``part`` and its name, e.g. ("e33", 1.52)."""
        matrix = self.e.get(part)
        if matrix is None:
            raise PiezoError(f"this run has no {part} piezoelectric tensor")
        flat = np.abs(matrix)
        i, j = np.unravel_index(int(np.argmax(flat)), flat.shape)
        return f"e{i + 1}{j + 1}", float(matrix[i, j])

    def text(self) -> str:
        lines = [f"piezoelectric tensors from {self.source or 'the run'}"]
        for part in self.parts:
            name, value = self.largest(part)
            lines.append(f"  {part:<11} largest {name} = {value:+.4f} C/m²")
            if part in self.d:
                matrix = self.d[part]
                flat = np.abs(matrix)
                i, j = np.unravel_index(int(np.argmax(flat)), flat.shape)
                lines.append(f"              d{i + 1}{j + 1} = {matrix[i, j]:+.3f} pC/N")
        lines.extend(self.notes)
        return "\n".join(lines)


def _as_matrix(values) -> np.ndarray:
    matrix = np.asarray(values, float)
    if matrix.shape != (3, 6):
        raise PiezoError(
            f"a piezoelectric tensor is 3x6 in the Voigt convention, this is "
            f"{'x'.join(str(n) for n in matrix.shape)}"
        )
    return matrix


def from_vasp_order(matrix) -> np.ndarray:
    """A 3x6 tensor in VASP's column order, returned in the standard Voigt order.

    Checked against pymatgen's own ``PiezoTensor.from_vasp_voigt`` in
    ``validation/piezoelectric.py``, because this is exactly the kind of convention
    that is wrong without ever raising anything.
    """
    matrix = _as_matrix(matrix)
    return matrix[:, list(_VASP_TO_STANDARD)]


def read_outcar(path: str | Path) -> PiezoReport:
    """The piezoelectric tensors of a VASP run (LEPSILON or LCALCEPS).

    pymatgen reads the total; the ionic piece is printed separately and is parsed
    here, because the difference between them is the thing people get wrong.
    """
    from pymatgen.io.vasp.outputs import Outcar

    path = Path(path)
    if not path.is_file():
        raise PiezoError(f"{path.name} is not a file")
    try:
        outcar = Outcar(str(path))
        outcar.read_piezo_tensor()
    except Exception as e:
        raise PiezoError(f"{path.name}: the piezoelectric tensor could not be read ({e})") from e

    report = PiezoReport(source=path.name)
    total = outcar.data.get("piezo_tensor")
    if total is not None and len(total):
        report.e["total"] = from_vasp_order(total)
    ionic = _read_ionic(path)
    if ionic is not None:
        report.e["ionic"] = from_vasp_order(ionic)
        if "total" in report.e:
            report.e["electronic"] = report.e["total"] - ionic
    if not report.e:
        raise PiezoError(
            f"{path.name} holds no piezoelectric tensor: the run needs LEPSILON = .TRUE. "
            "(or LCALCEPS) and IBRION = 6"
        )
    if "ionic" not in report.e:
        report.notes.append(
            "only the total tensor is in this file; the ionic and electronic parts "
            "are printed separately by a run with IBRION = 6"
        )
    return report


def _read_ionic(path: Path) -> np.ndarray | None:
    """The ionic contribution, which pymatgen's reader does not keep.

    VASP heads it "PIEZOELECTRIC TENSOR IONIC CONTR for field in x, y, z" followed by
    a blank line, a header of Voigt labels, and three rows.
    """
    text = path.read_text(errors="replace")
    marker = "PIEZOELECTRIC TENSOR IONIC CONTR"
    at = text.rfind(marker)
    if at < 0:
        return None
    rows: list[list[float]] = []
    for line in text[at:].splitlines()[1:]:
        parts = line.split()
        if not parts:
            if rows:
                break
            continue
        if parts[0] in ("x", "y", "z", "X", "Y", "Z") and len(parts) >= 7:
            try:
                rows.append([float(v) for v in parts[1:7]])
            except ValueError:
                return None
        elif rows:
            break
        if len(rows) == 3:
            break
    if len(rows) != 3:
        return None
    return np.asarray(rows, float)


def to_d(e: np.ndarray, elastic: np.ndarray) -> np.ndarray:
    """Convert e (C/m^2) to d (pC/N) with the elastic tensor C (GPa).

    d = e . C^-1. The compliance is in 1/GPa, so e/C is in C/m^2 per GPa, which is
    1e-9 C/N; d is quoted in pC/N, hence the factor of 1000.
    """
    e = _as_matrix(e)
    stiffness = np.asarray(elastic, float)
    if stiffness.shape != (6, 6):
        raise PiezoError("the elastic tensor must be 6x6 in the Voigt convention (GPa)")
    if abs(np.linalg.det(stiffness)) < 1e-12:
        raise PiezoError(
            "this elastic tensor cannot be inverted, so there is no compliance to "
            "convert with: check that every strain component was sampled"
        )
    compliance = np.linalg.inv(stiffness)  # 1/GPa
    return 1000.0 * (e @ compliance)


def with_elastic(report: PiezoReport, elastic: np.ndarray) -> PiezoReport:
    """Add d to a report that has e, using an elastic tensor in GPa."""
    for part, matrix in report.e.items():
        report.d[part] = to_d(matrix, elastic)
    return report


def longitudinal(e: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """The longitudinal coefficient along each unit direction, for the 3D surface.

    e_long(n) = n_i e_ijk n_j n_k: the charge per unit area along n when the crystal
    is strained along n, which is the quantity a tensor surface plots.
    """
    e = _as_matrix(e)
    full = _from_voigt(e)
    n = np.asarray(directions, float)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    return np.einsum("...i,ijk,...j,...k->...", n, full, n, n)


def _from_voigt(e: np.ndarray) -> np.ndarray:
    """(3, 6) in the **standard** Voigt order to the full (3, 3, 3) tensor.

    The shear columns are not halved. For the strain--charge tensor e the Voigt
    convention carries the factor of two in the strain, so e_i4 is e_i23 itself,
    unlike the compliance where it is twice the tensor component. Getting either this
    or the column order backwards gives a tensor that looks plausible and is wrong,
    so both are checked against pymatgen in the validation.
    """
    full = np.zeros((3, 3, 3))
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    for i in range(3):
        for v, (j, k) in enumerate(pairs):
            full[i, j, k] = e[i, v]
            full[i, k, j] = e[i, v]
    return full


def symmetry_note(e: np.ndarray) -> str:
    """A plain description of which components survive, as a sanity check."""
    e = _as_matrix(e)
    live = [f"e{i + 1}{j + 1}" for i in range(3) for j in range(6) if abs(e[i, j]) > NEGLIGIBLE]
    if not live:
        return (
            "every component is zero: this crystal is not piezoelectric, which a "
            "centrosymmetric one never is"
        )
    return f"{len(live)} non-zero component(s): {', '.join(live)}"
