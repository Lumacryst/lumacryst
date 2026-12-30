"""Which sites the adsorbates of a (relaxed) structure occupy, and the coverage (D08).

1. Substrate and adsorbates are separated as for site finding: on slabs, non-metal
   atoms above the metal surface; on particles, all non-metal atoms.
2. Adsorbate atoms are grouped into molecules by bonds between them (covalent radii,
   across periodic boundaries).
3. The binding atom of each molecule is its atom closest to a substrate atom, hydrogen
   left out unless the adsorbate is only hydrogen (CH3 binds via C, OH via O).
4. The sites of the bare substrate (the adsorbates removed) are found with the same
   engine as the Adsorption Sites tool; the occupied site is the one whose axis (the
   site's position and outward normal) passes closest to the binding atom. The binding
   atom's height above the site and its sideways offset are reported, so a molecule
   that moved between sites during a relaxation is easy to spot (large offset).
5. Coverage in monolayers (ML) = molecules per surface atom (on-top sites).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from ase.data import chemical_symbols

from lumacryst.builders.adsorption import (
    SITE_LABELS,
    Site,
    find_sites,
    substrate_mask,
)
from lumacryst.core.data import Structure


@dataclass(frozen=True)
class Adsorbate:
    atoms: tuple[int, ...]  # indices in the structure
    formula: str
    binding_atom: int
    site: Site
    height: float  # Å above the site along its normal
    offset: float  # Å sideways from the site's axis

    @property
    def site_label(self) -> str:
        return self.site.label


@dataclass(frozen=True)
class CoverageResult:
    adsorbates: tuple[Adsorbate, ...]
    n_surface_atoms: int
    substrate: tuple[int, ...]

    def coverage(self) -> dict[str, float]:
        """Monolayers of each adsorbate formula (and "total")."""
        if self.n_surface_atoms == 0:
            return {}
        counts = Counter(a.formula for a in self.adsorbates)
        out = {k: v / self.n_surface_atoms for k, v in sorted(counts.items())}
        out["total"] = len(self.adsorbates) / self.n_surface_atoms
        return out

    @property
    def text(self) -> str:
        header = "#   Adsorbate  Binds via  Site                    Height (Å)  Offset (Å)"
        lines = [f"{len(self.adsorbates)} adsorbate(s) on {self.n_surface_atoms} surface atoms",
                 "Coverage: " + ", ".join(f"{k} {v:.3f} ML" for k, v in self.coverage().items()),
                 "", header]  # fmt: skip
        for k, a in enumerate(self.adsorbates, 1):
            lines.append(f"{k:<3} {a.formula:<10} {a.binding_atom + 1:<10} {a.site_label:<23} "
                         f"{a.height:<11.3f} {a.offset:.3f}")  # fmt: skip
        return "\n".join(lines)


def _molecules(structure: Structure, members: np.ndarray) -> list[list[int]]:
    """Connected groups of the atoms ``members`` (bonded by covalent radii × 1.1)."""
    from ase.neighborlist import natural_cutoffs
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from lumacryst.core.neighbors import neighbor_list

    atoms = structure.to_ase()[members.tolist()]
    if len(atoms) == 0:
        return []
    if not atoms.cell.rank:
        atoms.pbc = False
    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=1.1))
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(atoms), len(atoms)))
    n, labels = connected_components(graph, directed=False)
    return [members[labels == k].tolist() for k in range(n)]


def _mic(structure: Structure, v: np.ndarray) -> np.ndarray:
    if not structure.has_cell or not any(structure.pbc):
        return v
    from ase.geometry import find_mic

    d, _ = find_mic(np.atleast_2d(v), structure.cell, structure.pbc)
    return d.reshape(np.shape(v))


def identify(structure: Structure) -> CoverageResult:
    """Adsorbates, their binding atoms and sites, and the coverage."""
    sub_mask = substrate_mask(structure)
    substrate = np.flatnonzero(sub_mask)
    ads = np.flatnonzero(~sub_mask)
    if len(substrate) < 3:
        raise ValueError("there is no substrate (metal atoms) to adsorb on")
    bare = Structure.from_ase(structure.to_ase()[substrate.tolist()])
    sites = find_sites(bare)
    if not sites:
        raise ValueError("no adsorption sites on the substrate")
    n_surface = sum(1 for s in sites if s.kind == "ontop")
    pos = structure.positions
    site_pos = np.array([s.position for s in sites])
    site_normals = np.array([s.normal for s in sites])
    out = []
    for group in _molecules(structure, ads):
        group = np.array(group)
        # binding atom: the adsorbate atom closest to any substrate atom; hydrogen only
        # for adsorbates of hydrogen alone (CH3 binds via C even when an H is closer)
        heavy = [i for i in group if structure.numbers[i] != 1]
        best, binding = np.inf, int(group[0])
        for i in heavy or group:
            d = np.linalg.norm(_mic(structure, pos[substrate] - pos[i]), axis=1).min()
            if d < best:
                best, binding = d, int(i)
        rel = _mic(structure, pos[binding] - site_pos)
        height = np.einsum("ij,ij->i", rel, site_normals)
        lateral = np.linalg.norm(rel - height[:, None] * site_normals, axis=1)
        lateral[height < 0.2] = np.inf  # below or inside the surface: not this site
        k = int(np.argmin(lateral))
        # site atom indices refer to the bare substrate: map them back
        site = sites[k]
        site = Site(site.kind, site.position, site.normal,
                    tuple(int(substrate[a]) for a in site.atoms), site.morphology)  # fmt: skip
        symbols = [chemical_symbols[structure.numbers[i]] for i in group]
        formula = _formula(symbols)
        out.append(Adsorbate(tuple(int(i) for i in group), formula, binding, site,
                             float(height[k]), float(lateral[k])))  # fmt: skip
    out.sort(key=lambda a: a.binding_atom)
    return CoverageResult(tuple(out), n_surface, tuple(int(i) for i in substrate))


def _formula(symbols: list[str]) -> str:
    """Hill-like formula keeping C, H first and O after, as chemists write adsorbates
    (CO, OH, CH3, H2O)."""
    counts = Counter(symbols)
    order = sorted(counts, key=lambda s: ({"C": 0, "H": 1}.get(s, 2), s))
    if "C" not in counts:
        order = sorted(counts, key=lambda s: (s == "H", s))  # OH, H2O → O first
        if set(counts) == {"O", "H"} and counts["H"] == 2:
            return "H2O"
    return "".join(f"{s}{counts[s] if counts[s] > 1 else ''}" for s in order)


__all__ = ["SITE_LABELS", "Adsorbate", "CoverageResult", "identify"]
