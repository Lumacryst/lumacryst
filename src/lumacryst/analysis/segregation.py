"""Segregation energies, embrittlement and coverage from a segregation scan (R61).

From the runs of :mod:`lumacryst.builders.segregation`, for each site i of a boundary (GB)
and of the surface it opens into (FS):

* E_seg(i) = [E(i) − E(clean)] − [E(bulk site) − E(clean bulk)], in eV per solute.
  Negative: the solute goes there from the inside of the grain;
* the **embrittling potency** of Rice and Wang (Mater. Sci. Eng. A 107, 23 (1989)),
  E_GB − E_FS. Positive: the solute gains more on the surface, so it lowers the work of
  separation and embrittles; negative: it strengthens. Given for the solute staying on its
  atom as the boundary opens, and between the lowest site of each;
* the **work of separation** W = [E(open) − E(boundary)] / A, clean and with the solute. They
  differ by exactly the potency over the area, at one solute per cell of the boundary;
* **McLean's isotherm** (*Grain Boundaries in Metals*, 1957) for each site,
  θ/(1−θ) = x/(1−x) · exp(−E_seg/k_BT), with x the solute's atomic share inside the grain.
  Summed over the sites with their multiplicities it is the share of the boundary's sites
  the solute holds (White and Coghlan's spectrum of sites, Metall. Trans. A 8, 1403 (1977)).
  No solute–solute interaction and no vibrational entropy are in it: a dilute-limit first
  answer, best where θ is small or saturated;
* for a **pair**, E_seg of the two together and their interaction, what is left when each
  one's own E_seg is taken off. Negative: they attract, and co-segregate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KB = 8.617333262e-5  # eV/K
EV_A2_TO_J_M2 = 16.021766208
KJ_MOL = 96.48533212


class SegregationReadError(ValueError):
    """The runs do not give a segregation energy."""


@dataclass
class SiteEnergy:
    solute: str
    site: str
    distance: float  # Å from the boundary (for a pair, the mean of its two sites)
    multiplicity: int
    boundary: float  # E_seg at the grain boundary, eV
    surface: float | None = None  # E_seg on the free surface, eV
    interaction: float | None = None  # of a pair at the boundary, eV

    @property
    def potency(self) -> float | None:
        """E_GB − E_FS of the solute on this atom, eV: positive embrittles."""
        return None if self.surface is None else self.boundary - self.surface


@dataclass
class Segregation:
    sites: list[SiteEnergy]
    area: float
    work_clean: float | None  # J/m²
    kind: str = "substitutional"
    notes: list[str] = field(default_factory=list)

    @property
    def solutes(self) -> list[str]:
        return list(dict.fromkeys(s.solute for s in self.sites))

    def of(self, solute: str) -> list[SiteEnergy]:
        return [s for s in self.sites if s.solute == solute]

    def lowest(self, solute: str) -> SiteEnergy:
        return min(self.of(solute), key=lambda s: s.boundary)

    def lowest_surface(self, solute: str) -> SiteEnergy | None:
        there = [s for s in self.of(solute) if s.surface is not None]
        return min(there, key=lambda s: s.surface) if there else None

    def potency(self, solute: str) -> float | None:
        """Between the lowest boundary site and the lowest surface site, eV."""
        surface = self.lowest_surface(solute)
        return None if surface is None else self.lowest(solute).boundary - surface.surface

    def work(self, site: SiteEnergy) -> float | None:
        """Work of separation with the solute on this site, J/m²."""
        if self.work_clean is None or site.potency is None:
            return None
        return self.work_clean - site.potency / self.area * EV_A2_TO_J_M2

    def coverage(self, solute: str, share: float, temperatures) -> np.ndarray:
        """McLean's share of the boundary's sites at each temperature."""
        own = self.of(solute)
        return mclean([s.boundary for s in own], share, temperatures,
                      [s.multiplicity for s in own])  # fmt: skip

    def table(self) -> str:
        """The numbers as CSV."""
        rows = ["solute,site,distance_A,multiplicity,E_seg_GB_eV,E_seg_FS_eV,potency_eV,"
                "W_sep_J_m2,interaction_eV"]  # fmt: skip

        def cell(v, digits=4):
            return "" if v is None else f"{v:.{digits}f}"

        for s in self.sites:
            rows.append(f"{s.solute},{s.site},{s.distance:.3f},{s.multiplicity},"
                        f"{cell(s.boundary)},{cell(s.surface)},{cell(s.potency)},"
                        f"{cell(self.work(s))},{cell(s.interaction)}")  # fmt: skip
        return "\n".join(rows) + "\n"

    def summary(self) -> str:
        lines = []
        if self.work_clean is not None:
            lines.append(f"Work of separation of the clean boundary: {self.work_clean:.3f} J/m²")
        for solute in self.solutes:
            best = self.lowest(solute)
            text = (f"{solute}: lowest at the boundary on site {best.site}, E_seg = "
                    f"{best.boundary:+.3f} eV ({best.boundary * KJ_MOL:+.1f} kJ/mol)")  # fmt: skip
            text += "" if best.boundary < 0 else ", so it does not segregate"
            lines.append(text)
            surface = self.lowest_surface(solute)
            if surface is not None:
                p = self.potency(solute)
                verdict = "embrittles" if p > 0 else "strengthens"
                lines.append(f"  on the surface {surface.surface:+.3f} eV (site {surface.site}); "
                             f"potency {p:+.3f} eV: it {verdict} the boundary")  # fmt: skip
            pull = [s.interaction for s in self.of(solute) if s.interaction is not None]
            if pull:
                word = "attract" if min(pull) < 0 else "repel"
                lines.append(f"  strongest interaction {min(pull):+.3f} eV: they {word} there")
        return "\n".join([*lines, *self.notes])


def mclean(energies, share: float, temperatures, weights=None) -> np.ndarray:
    """McLean's isotherm over a set of sites: the mean occupation at each temperature.
    ``energies`` in eV, ``share`` the atomic fraction inside the grain."""
    if not 0 < share < 1:
        raise SegregationReadError("the bulk concentration lies between 0 and 1")
    t = np.asarray(temperatures, float)
    if np.any(t <= 0):
        raise SegregationReadError("temperatures must be above 0 K")
    e = np.asarray(energies, float)
    w = np.ones_like(e) if weights is None else np.asarray(weights, float)
    odds = np.log(share / (1.0 - share)) - e[None, :] / (KB * t.reshape(-1, 1))
    occupied = 1.0 / (1.0 + np.exp(-np.clip(odds, -700, 700)))
    return (occupied @ w) / w.sum()


def from_energies(manifest: dict, energies: dict[str, float]) -> Segregation:
    """The scan's results from the total energies (eV) of its runs, by run name. A run
    that is missing leaves its site out and is said."""
    notes: list[str] = []

    def clean(site: str) -> float | None:
        return energies.get(f"clean_{site}")

    gb = clean("gb")
    if gb is None:
        raise SegregationReadError("clean_gb has no energy: every number needs it")
    runs = manifest["runs"]
    own_bulk = any(r["name"] == "clean_bulk" for r in runs)
    zero = clean("bulk") if own_bulk else gb
    if zero is None:
        raise SegregationReadError("clean_bulk has no energy: every number needs it")
    area = float(manifest["area_A2"])
    open_cell = clean("surface")
    cost: dict[str, float] = {}  # E(bulk site) − E(clean bulk) of each solute
    for solute in manifest["solutes"]:
        asked = [r["name"] for r in runs if r["role"] == "bulk" and r["solute"] == solute]
        found = {name: energies[name] for name in asked if name in energies}
        if found:
            name = min(found, key=found.get)
            cost[solute] = found[name] - zero
            if len(asked) > 1:
                notes.append(f"{solute} in the bulk: the lowest of its sites, {name}")
        else:
            notes.append(f"{solute}: no finished bulk run, so it has no segregation energy")
    places = {s["label"]: s for s in manifest["sites"]}
    pairs = {p["label"]: p for p in manifest["pairs"]}
    out: list[SiteEnergy] = []
    single: dict[tuple[str, str], float] = {}
    missing = []
    for run in runs:
        if run["role"] != "gb":
            continue
        parts = run["solute"].split("+")
        if any(p not in cost for p in parts):
            continue
        if run["name"] not in energies:
            missing.append(run["name"])
            continue
        own = sum(cost[p] for p in parts)
        boundary = energies[run["name"]] - gb - own
        surface = None
        name = manifest["surface"].get(run["solute"], {}).get(run["site"])
        if name is not None and open_cell is not None:
            if name in energies:
                surface = energies[name] - open_cell - own
            else:
                missing.append(name)
        interaction = None
        if len(parts) == 2:
            place = pairs[run["site"]]
            each = [single.get((p, s)) for p, s in zip(parts, place["sites"], strict=True)]
            if None not in each:
                interaction = boundary - sum(each)
            away = float(np.mean([places[s]["distance_A"] for s in place["sites"]]))
        else:
            place = places[run["site"]]
            away = float(place["distance_A"])
            single[(run["solute"], run["site"])] = boundary
        out.append(
            SiteEnergy(run["solute"], run["site"], away,
                       int(place["multiplicity"]), boundary, surface, interaction)
        )  # fmt: skip
    if missing:
        notes.append("Not finished: " + ", ".join(sorted(set(missing))))
    if not out:
        raise SegregationReadError("no boundary run has finished yet\n" + "\n".join(notes))
    work = None if open_cell is None else (open_cell - gb) / area * EV_A2_TO_J_M2
    return Segregation(out, area, work, manifest.get("kind", "substitutional"), notes)


def read(folder) -> Segregation:
    """The results of the runs in a folder written by :func:`segregation.write`."""
    from lumacryst.builders.segregation import MANIFEST
    from lumacryst.io.run_energy import read_folders

    folder = Path(folder)
    path = folder / MANIFEST
    if not path.is_file():
        raise SegregationReadError(f"{folder.name}: no {MANIFEST}, which Write Inputs puts there")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    runs, _notes = read_folders(folder, [r["name"] for r in manifest["runs"]])
    result = from_energies(manifest, {name: run.energy for name, run in runs.items()})
    result.notes += changed(manifest, {name: run.structure for name, run in runs.items()})
    return result


def changed(manifest: dict, ends: dict[str, object], limit: float = 0.6) -> list[str]:
    """Which boundary runs ended with atoms far from the solute somewhere else than in the
    clean one: the boundary itself changed, and its gain is in E_seg."""
    clean = ends.get("clean_gb")
    if clean is None:
        return []
    places = {s["label"]: s for s in manifest["sites"]}
    moved = []
    for run in manifest["runs"]:
        end = ends.get(run["name"])
        if run["role"] != "gb" or end is None or run["site"] not in places:
            continue
        # by place, not by number: a POSCAR is sorted by element
        cell = np.asarray(clean.cell.array)
        d = _apart(end.positions[None, :, :] - clean.positions[:, None, :], cell)
        nearest = d[np.arange(len(clean)), np.linalg.norm(d, axis=2).argmin(axis=1)]
        nearest = nearest - np.median(nearest, axis=0)  # the whole cell may have drifted
        solute = np.array(places[run["site"]]["position_A"], float)
        far = np.linalg.norm(_apart(clean.positions - solute, cell), axis=1) > 5.0
        if far.any() and np.linalg.norm(nearest[far], axis=1).max() > limit:
            moved.append(run["name"])
    if not moved:
        return []
    return [f"The boundary itself changed in {', '.join(moved)}: atoms more than 5 Å from the "
            "solute ended elsewhere than in clean_gb, so part of that energy is the "
            "boundary's own. Take the solute out of the lowest of them, relax, and scan "
            "again from there"]  # fmt: skip


def _apart(vectors: np.ndarray, cell: np.ndarray) -> np.ndarray:
    frac = np.asarray(vectors, float) @ np.linalg.inv(np.asarray(cell, float))
    return (frac - np.round(frac)) @ np.asarray(cell, float)


def compute(scan, calculator="emt", fmax: float = 0.03, steps: int = 200, relax: bool = True,
            ends: dict | None = None) -> dict[str, float]:  # fmt: skip
    """Energies of every run with a built-in calculator, atoms relaxed at a fixed cell;
    ``ends`` (a dict) is given the relaxed structures, for :func:`changed`."""
    from ase.optimize import FIRE

    from lumacryst.analysis.calculators import make, plain_info
    from lumacryst.core.cancel import tracked
    from lumacryst.core.data import Structure

    out: dict[str, float] = {}
    for run in tracked(scan.runs, lambda run: run.name):
        atoms = run.atoms.copy()
        plain_info(atoms)
        atoms.calc = make(calculator, Structure.from_ase(atoms))
        if relax:
            for _ in tracked(range(max(1, steps // 10))):
                if FIRE(atoms, logfile=None).run(fmax=fmax, steps=10):
                    break
        out[run.name] = float(atoms.get_potential_energy())
        if ends is not None:
            atoms.calc = None
            ends[run.name] = atoms
    return out
