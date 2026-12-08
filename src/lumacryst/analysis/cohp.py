"""Bonding analysis from LOBSTER: COHP, COOP and COBI (J08).

LOBSTER projects a plane-wave calculation onto atomic orbitals and writes, for each
pair of atoms asked for, the crystal orbital Hamilton population against energy
(COHPCAR.lobster; Dronskowski & Blöchl, *J. Phys. Chem.* **97**, 8617 (1993);
Maintz et al., *J. Comput. Chem.* **37**, 1030 (2016)). Negative COHP is bonding, so
it is plotted as −COHP, and its integral up to the Fermi level (ICOHP) is the usual
measure of a bond's strength. COOPCAR and COBICAR have the same layout with the
opposite sign convention (positive is bonding).

The files are read with pymatgen; this module turns them into plain arrays and does
the sums.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KINDS = {"cohp": "COHP", "coop": "COOP", "cobi": "COBI"}


class CohpError(ValueError):
    """The file cannot be read or used."""


@dataclass
class Bond:
    label: str  # LOBSTER's number, as text
    atoms: tuple[str, str]  # e.g. ("Fe1", "O2")
    length: float  # Å
    values: np.ndarray  # (nspin, n) COHP (or COOP, COBI) per energy
    integrated: np.ndarray  # (nspin, n) its running integral

    @property
    def name(self) -> str:
        return f"{self.atoms[0]}–{self.atoms[1]}"


@dataclass
class Cohp:
    kind: str  # "cohp", "coop" or "cobi"
    energies: np.ndarray  # eV relative to the Fermi level
    efermi: float  # eV, as LOBSTER reports it
    bonds: list[Bond]
    average: np.ndarray  # (nspin, n) the file's average over its bonds
    notes: list[str] = field(default_factory=list)

    @property
    def nspin(self) -> int:
        return self.average.shape[0]

    @property
    def sign(self) -> int:
        """+1 when positive values are bonding (COOP, COBI), −1 for COHP."""
        return -1 if self.kind == "cohp" else 1

    def at_fermi(self, bond: Bond) -> float:
        """The integral up to the Fermi level, summed over spins (ICOHP in eV)."""
        return float(
            sum(np.interp(0.0, self.energies, bond.integrated[s]) for s in range(self.nspin))
        )

    def antibonding_below_fermi(self, bond: Bond) -> float:
        """How much of what is filled is antibonding: the integral of the antibonding
        part below E_F over the integral of the bonding part, 0 to 1 and beyond."""
        below = self.energies <= 0
        e = self.energies[below]
        v = self.sign * bond.values[:, below].sum(axis=0)
        bonding = np.trapezoid(np.clip(v, 0, None), e)
        anti = -np.trapezoid(np.clip(v, None, 0), e)
        return float(anti / bonding) if bonding > 1e-12 else float("inf")

    def total(self, bonds=None) -> np.ndarray:
        """Sum over the given bonds (default all), (nspin, n)."""
        chosen = self.bonds if bonds is None else bonds
        return np.sum([b.values for b in chosen], axis=0)

    def table(self) -> list[tuple[Bond, float, float]]:
        """(bond, integral at E_F, antibonding share), strongest first."""
        rows = [(b, self.at_fermi(b), self.antibonding_below_fermi(b)) for b in self.bonds]
        return sorted(rows, key=lambda r: -self.sign * r[1])

    def summary(self) -> str:
        name = KINDS[self.kind]
        lines = [
            f"{name} of {len(self.bonds)} bond(s), "
            f"{'spin-polarised' if self.nspin == 2 else 'not spin-polarised'}, "
            f"E_F = {self.efermi:.3f} eV"
        ]
        unit = " eV" if self.kind == "cohp" else ""
        for bond, value, anti in self.table()[:12]:
            lines.append(
                f"  {bond.label:>3}  {bond.name:<10} {bond.length:6.3f} Å   "
                f"I{name}(E_F) = {value:+.4f}{unit}"
                + (
                    f"   {100 * anti:.0f} % antibonding filled"
                    if anti > 0.02 and np.isfinite(anti)
                    else ""
                )
            )
        if len(self.bonds) > 12:
            lines.append(f"  … and {len(self.bonds) - 12} more")
        if self.kind == "cohp":
            lines.append(
                "More negative ICOHP is a stronger bond. Compare like with like: "
                "ICOHP is not a bond energy."
            )
        return "\n".join(lines + self.notes)


def is_lobster_file(path) -> bool:
    """Whether the name is one of LOBSTER's bond-analysis files (COHPCAR.lobster,
    COOPCAR.lobster, COBICAR.lobster, with any prefix, suffix or compression)."""
    name = Path(path).name.upper()
    return any(key in name for key in ("COHPCAR", "COOPCAR", "COBICAR"))


def kind_of(path) -> str:
    name = Path(path).name.upper()
    for key in ("COOP", "COBI", "COHP"):
        if key in name:
            return key.lower()
    return "cohp"


def read(path, kind: str | None = None) -> Cohp:
    """Read a COHPCAR.lobster, COOPCAR.lobster or COBICAR.lobster."""
    from pymatgen.electronic_structure.core import Spin
    from pymatgen.io.lobster import Cohpcar

    path = Path(path)
    if not path.is_file():
        raise CohpError(f"File not found: {path}")
    kind = kind or kind_of(path)
    if kind not in KINDS:
        raise CohpError(f"{kind!r} is not a kind of file this reads (cohp, coop, cobi)")
    try:
        parsed = Cohpcar(filename=str(path), are_coops=kind == "coop", are_cobis=kind == "cobi")
    except Exception as e:
        raise CohpError(
            f"{path.name} could not be read as a LOBSTER {KINDS[kind]} file: {e}"
        ) from e
    spins = [Spin.up, Spin.down] if parsed.is_spin_polarized else [Spin.up]
    energies = np.asarray(parsed.energies, float)
    bonds = []
    header = _header_names(path)
    for label, data in parsed.cohp_data.items():
        if label == "average":
            continue
        sites = data.get("sites", (0, 0))
        names = _site_names(label, header, sites)
        bonds.append(
            Bond(
                str(label),
                names,
                float(data.get("length", 0.0)),
                np.array([data["COHP"][s] for s in spins], float),
                np.array([data["ICOHP"][s] for s in spins], float),
            )
        )
    if not bonds:
        raise CohpError(f"{path.name} lists no bonds")
    average = np.array([parsed.cohp_data["average"]["COHP"][s] for s in spins], float)
    notes = []
    if getattr(parsed, "orb_res_cohp", None):
        notes.append("The file also has orbital-resolved entries; the totals per bond are shown.")
    return Cohp(kind, energies, float(parsed.efermi), bonds, average, notes)


def _header_names(path: Path) -> dict[str, tuple[str, str]]:
    """Bond number → the two atom names of its header line (No.4:Fe1->Fe9(2.45))."""
    import re

    out: dict[str, tuple[str, str]] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for k, line in enumerate(f):
            if k > 5000:
                break
            m = re.match(r"\s*No\.(\d+):([A-Za-z]+\d+)(?:_\d+)?->([A-Za-z]+\d+)", line)
            if m:
                out.setdefault(m.group(1), (m.group(2), m.group(3)))
            elif out and not line.lstrip().startswith("No."):
                break
    return out


def _site_names(label, names, sites) -> tuple[str, str]:
    if str(label) in names:
        return names[str(label)]
    try:
        return f"site{int(sites[0]) + 1}", f"site{int(sites[1]) + 1}"
    except Exception:
        return str(label), ""
