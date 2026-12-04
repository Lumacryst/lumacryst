"""Partial occupancy and disorder in CIF files (A02).

A CIF may put two elements on one site (Fe 0.6 / Ni 0.4) or leave a site partly
empty (Cu 0.75). ASE keeps one atom per site and its occupancy bookkeeping is
unreliable, so the mixture is read with pymatgen's CIF parser and matched back to
the atoms by position. The structure itself stays one atom per site, carrying the
majority species, and the mixture travels beside it in the data's metadata — so
nothing downstream has to know about disorder, while the viewport, the property
table and the exports can say what is really there.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: How far an ASE atom may sit from a pymatgen site and still be the same one.
MATCH_TOLERANCE = 0.05  # fractional


@dataclass(frozen=True)
class Site:
    """What one site holds: elements with their fractions."""

    species: tuple[tuple[str, float], ...]

    @property
    def total(self) -> float:
        return float(sum(f for _, f in self.species))

    @property
    def is_mixed(self) -> bool:
        return len(self.species) > 1

    @property
    def is_partial(self) -> bool:
        return self.total < 0.999

    @property
    def majority(self) -> str:
        return max(self.species, key=lambda sf: sf[1])[0]

    @property
    def label(self) -> str:
        parts = [f"{sym} {frac:.3g}" for sym, frac in self.species]
        if self.is_partial:
            parts.append(f"vacancy {1 - self.total:.3g}")
        return ", ".join(parts)

    def to_dict(self) -> dict[str, float]:
        return {sym: float(frac) for sym, frac in self.species}

    @classmethod
    def from_dict(cls, d) -> Site:
        pairs = tuple(sorted(((str(k), float(v)) for k, v in dict(d).items()),
                             key=lambda sf: -sf[1]))  # fmt: skip
        return cls(pairs)


def sites_from(metadata) -> dict[int, Site]:
    """The occupancy table carried in a data collection's metadata."""
    raw = (metadata or {}).get("occupancy") or {}
    out = {}
    for key, value in raw.items():
        try:
            out[int(key)] = Site.from_dict(value)
        except (TypeError, ValueError):
            continue
    return out


def to_metadata(sites: dict[int, Site]) -> dict[str, dict[str, float]]:
    return {str(i): site.to_dict() for i, site in sorted(sites.items())}


def read_cif_sites(path: str | Path):
    """(atoms, sites) from a CIF, or (None, {}) when it is an ordinary ordered file.

    The atoms are returned only when they had to be rebuilt from pymatgen's reading,
    which happens when ASE and pymatgen disagree about how many sites there are.
    """
    try:
        from pymatgen.core import Structure as PmgStructure
    except ImportError:  # pragma: no cover - pymatgen is a hard dependency
        return None, {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            structure = PmgStructure.from_file(str(path), primitive=False, sort=False,
                                               merge_tol=0.0)  # fmt: skip
    except Exception as e:  # a CIF pymatgen cannot read is not an error here
        log.debug("pymatgen could not read %s for occupancies: %s", path, e)
        return None, {}
    sites = {}
    for i, site in enumerate(structure):
        species = tuple(sorted(((str(sp.symbol), float(amount))
                                for sp, amount in site.species.items()),
                               key=lambda sf: -sf[1]))  # fmt: skip
        entry = Site(species)
        if entry.is_mixed or entry.is_partial:
            sites[i] = entry
    if not sites:
        return None, {}
    return structure, sites


def attach(atoms, path: str | Path):
    """Occupancies for ``atoms`` as read from ``path``; may also return better atoms.

    Returns (atoms, {atom index: Site}). The atoms are replaced only when ASE's
    reading cannot be matched to the sites.
    """
    from ase import Atoms

    structure, sites = read_cif_sites(path)
    if structure is None or not sites:
        return atoms, {}
    frac = np.array([site.frac_coords for site in structure])
    if len(atoms) == len(structure):
        mine = atoms.get_scaled_positions(wrap=True)
        order = _match(mine, np.mod(frac, 1.0))
        if order is not None:
            return atoms, {int(i): sites[int(j)] for i, j in enumerate(order) if int(j) in sites}
    # ASE and pymatgen read the file differently: trust pymatgen, one atom per site
    symbols = [Site(tuple(sorted(((str(sp.symbol), float(a)) for sp, a in s.species.items()),
                                 key=lambda sf: -sf[1]))).majority for s in structure]  # fmt: skip
    rebuilt = Atoms(symbols=symbols, scaled_positions=np.mod(frac, 1.0),
                    cell=structure.lattice.matrix, pbc=True)  # fmt: skip
    log.info("%s: read with pymatgen (%d sites) because of partial occupancy",
             Path(path).name, len(rebuilt))  # fmt: skip
    return rebuilt, dict(sites)


def _match(mine: np.ndarray, theirs: np.ndarray) -> np.ndarray | None:
    """For each of my atoms, the site it sits on (None when any is too far away)."""
    diff = mine[:, None, :] - theirs[None, :, :]
    diff -= np.round(diff)
    distance = np.linalg.norm(diff, axis=2)
    order = np.argmin(distance, axis=1)
    if distance[np.arange(len(mine)), order].max() > MATCH_TOLERANCE:
        return None
    return order if len(set(order.tolist())) == len(order) else None


def summary(sites: dict[int, Site]) -> str:
    """One line for the status bar and the warning in the open dialog."""
    if not sites:
        return ""
    mixed = sum(1 for s in sites.values() if s.is_mixed)
    partial = sum(1 for s in sites.values() if s.is_partial and not s.is_mixed)
    bits = []
    if mixed:
        bits.append(f"{mixed} mixed site{'s' if mixed != 1 else ''}")
    if partial:
        bits.append(f"{partial} partly empty site{'s' if partial != 1 else ''}")
    return " and ".join(bits)


def formula(structure, sites: dict[int, Site]) -> str:
    """The composition the occupancies describe, e.g. "Fe0.6Ni0.4Cu0.75"."""
    totals: dict[str, float] = {}
    for i, symbol in enumerate(structure.symbols):
        if i in sites:
            for sym, frac in sites[i].species:
                totals[sym] = totals.get(sym, 0.0) + frac
        else:
            totals[symbol] = totals.get(symbol, 0.0) + 1.0
    return "".join(f"{sym}{total:g}" for sym, total in sorted(totals.items()))
