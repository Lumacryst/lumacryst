"""Anisotropic displacement parameters from a CIF, and the ellipsoids they draw (E08).

A refined crystal structure carries more than positions: each site has a mean-square
displacement, isotropic (one number, ``U_iso``) or anisotropic (a symmetric 3x3,
``U_11`` … ``U_23``). Drawn as ellipsoids they are what a crystallographer reads a
structure by — a flattened ellipsoid says the atom is loose in a plane, an enormous
one usually says the site assignment is wrong.

ASE's CIF reader drops them, so they are parsed here, straight from the file's own
tags. The parsing is deliberately literal: these are the tags the CIF dictionary
defines and nothing is inferred.

Two conventions matter and both are handled rather than assumed:

- **U against B.** Some files give ``B_iso`` instead of ``U_iso``; B = 8 pi^2 U, so
  reading one as the other is wrong by about 79. Both tags are read and converted.
- **U_cif against U_cart.** The anisotropic tensor in a CIF is in the *crystal*
  basis, dimensionless, against the reciprocal lattice. Drawing it needs it in
  Cartesian space, which is the transformation :func:`to_cartesian` does. Skipping
  it looks almost right for a cubic cell and is badly wrong for anything oblique.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: B = 8 pi^2 U.
B_TO_U = 1.0 / (8.0 * np.pi**2)
#: The probability surface an ellipsoid is usually drawn at.
DEFAULT_PROBABILITY = 0.50
#: Ellipsoids past this are almost certainly a misread file, not a real structure.
HUGE_U = 1.0  # Å²


class AdpError(ValueError):
    """Displacement parameters could not be read or used."""


@dataclass
class Adps:
    """Mean-square displacements for the atoms of a structure."""

    #: (N, 3, 3) in Å², Cartesian. Isotropic sites are U * identity.
    tensors: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    #: True where the file gave a full anisotropic tensor rather than one number.
    anisotropic: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    labels: tuple[str, ...] = ()
    source: str = ""
    notes: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.tensors)

    @property
    def equivalent(self) -> np.ndarray:
        """U_eq per atom: one third of the trace, the number tables quote."""
        return np.trace(self.tensors, axis1=1, axis2=2) / 3.0

    def text(self) -> str:
        if not len(self):
            return "no displacement parameters in this file"
        u = self.equivalent
        return "\n".join(
            [
                f"{len(self)} site(s) from {self.source or 'the file'}: "
                f"{int(self.anisotropic.sum())} anisotropic, "
                f"{int((~self.anisotropic).sum())} isotropic",
                f"U_eq from {u.min():.4f} to {u.max():.4f} Å²",
                *self.notes,
            ]
        )


def _numbers(text: str) -> float:
    """A CIF number, which may carry its uncertainty as ``0.0123(4)``."""
    cleaned = re.sub(r"\(\d+\)", "", text.strip())
    return float(cleaned)


def _loop_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Every ``loop_`` in a CIF, as (tags, rows).

    Written here rather than pulled from a library because what is needed is two
    specific loops and the rest of the file is irrelevant; a full CIF parser for
    this would be a dependency carrying far more than the job.
    """
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].strip().lower() != "loop_":
            index += 1
            continue
        index += 1
        tags: list[str] = []
        while index < len(lines) and lines[index].strip().startswith("_"):
            tags.append(lines[index].strip().split()[0].lower())
            index += 1
        rows: list[list[str]] = []
        while index < len(lines):
            line = lines[index].strip()
            if not line or line.startswith(("_", "#")) or line.lower() in ("loop_",):
                break
            if line.startswith("data_"):
                break
            parts = _split_row(line)
            if len(parts) == len(tags):
                rows.append(parts)
            index += 1
        if tags:
            tables.append((tags, rows))
    return tables


def _split_row(line: str) -> list[str]:
    """CIF row fields, respecting quoted values."""
    return [p for p in re.findall(r"'[^']*'|\"[^\"]*\"|\S+", line)]


def read_cif(path: str | Path, structure=None) -> Adps:
    """Displacement parameters from a CIF (E08).

    When ``structure`` is given the tensors come back in its atom order, so they can
    be drawn directly; sites the file says nothing about get a zero tensor and are
    reported.
    """
    path = Path(path)
    if not path.is_file():
        raise AdpError(f"{path.name} is not a file")
    text = path.read_text(errors="replace")
    tables = _loop_tables(text)

    iso: dict[str, float] = {}
    aniso: dict[str, np.ndarray] = {}
    for tags, rows in tables:
        if "_atom_site_label" in tags and any(
            t in tags for t in ("_atom_site_u_iso_or_equiv", "_atom_site_b_iso_or_equiv")
        ):
            label_at = tags.index("_atom_site_label")
            u_at = (
                tags.index("_atom_site_u_iso_or_equiv")
                if "_atom_site_u_iso_or_equiv" in tags
                else None
            )
            b_at = (
                tags.index("_atom_site_b_iso_or_equiv")
                if "_atom_site_b_iso_or_equiv" in tags
                else None
            )
            for row in rows:
                try:
                    if u_at is not None:
                        iso[row[label_at]] = _numbers(row[u_at])
                    elif b_at is not None:
                        # B = 8 pi^2 U: reading one as the other is wrong by ~79
                        iso[row[label_at]] = _numbers(row[b_at]) * B_TO_U
                except ValueError:
                    continue
        if "_atom_site_aniso_label" in tags and "_atom_site_aniso_u_11" in tags:
            label_at = tags.index("_atom_site_aniso_label")
            needed = [f"_atom_site_aniso_u_{k}" for k in ("11", "22", "33", "23", "13", "12")]
            if not all(t in tags for t in needed):
                continue
            where = [tags.index(t) for t in needed]
            for row in rows:
                try:
                    u11, u22, u33, u23, u13, u12 = (_numbers(row[i]) for i in where)
                except (ValueError, IndexError):
                    continue
                aniso[row[label_at]] = np.array(
                    [[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]], float
                )

    if not iso and not aniso:
        raise AdpError(
            f"{path.name} has no displacement parameters: a refined CIF gives "
            "_atom_site_U_iso_or_equiv or the _atom_site_aniso_U_* loop"
        )

    labels = list(aniso) + [k for k in iso if k not in aniso]
    report = Adps(source=path.name)
    tensors, flags, kept = [], [], []
    cell = None if structure is None else np.asarray(structure.cell, float)
    for label in labels:
        if label in aniso:
            tensor = aniso[label]
            if cell is not None:
                tensor = to_cartesian(tensor, cell)
            flags.append(True)
        else:
            tensor = np.eye(3) * iso[label]
            flags.append(False)
        tensors.append(tensor)
        kept.append(label)

    report.tensors = np.asarray(tensors, float) if tensors else np.zeros((0, 3, 3))
    report.anisotropic = np.asarray(flags, bool)
    report.labels = tuple(kept)
    if cell is None and aniso:
        report.notes.append(
            "the anisotropic tensors are still in the crystal basis: pass the "
            "structure to get them in Cartesian axes, which is what the ellipsoids need"
        )
    big = report.equivalent > HUGE_U if len(report) else np.zeros(0, bool)
    if big.any():
        report.notes.append(
            f"{int(big.sum())} site(s) have U_eq over {HUGE_U} Å², which is far too "
            "large for a real atom: check the file, or the site assignment"
        )
    return report


def to_cartesian(u_cif: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """U from the CIF's crystal basis into Cartesian Å².

    U_cart = A U_cif A^T with A = cell^T diag(|b_i|), the reciprocal lattice vector
    lengths: the CIF tensor is dimensionless against the reciprocal axes, and the
    ellipsoid has to be in real space. For a cubic cell this is nearly the identity,
    which is exactly why leaving it out goes unnoticed until someone opens a
    monoclinic structure.
    """
    cell = np.asarray(cell, float)
    reciprocal = np.linalg.inv(cell).T
    lengths = np.linalg.norm(reciprocal, axis=1)
    a = cell.T * lengths[None, :]
    return a @ np.asarray(u_cif, float) @ a.T


def ellipsoid_axes(tensor: np.ndarray, probability: float = DEFAULT_PROBABILITY):
    """``(radii, rotation)`` of the probability ellipsoid of one tensor.

    The radii are the half-lengths in Å along the eigenvectors, scaled so the
    surface encloses ``probability`` of the displacement distribution. A tensor
    that is not positive definite -- which a badly refined site can be -- has no
    ellipsoid, and that is reported rather than drawn as something imaginary.
    """
    from scipy.stats import chi2

    tensor = np.asarray(tensor, float)
    values, vectors = np.linalg.eigh((tensor + tensor.T) / 2.0)
    if (values <= 0).any():
        raise AdpError(
            "this displacement tensor is not positive definite, so it has no "
            "ellipsoid: the site is probably badly refined"
        )
    if not 0.0 < probability < 1.0:
        raise AdpError("the probability must be between 0 and 1")
    scale = float(np.sqrt(chi2.ppf(probability, df=3)))
    return scale * np.sqrt(values), vectors
