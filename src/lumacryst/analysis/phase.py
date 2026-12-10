"""Phase diagrams and Pourbaix diagrams (K07), on pymatgen.

**Phase diagram.** From a list of compounds with their energies, the convex hull of
formation energy against composition: which compounds are stable, how far above the
hull the others are, and what they would decompose into. The energies are whatever
the user computed; they must all come from the same method and settings, and every
element needs its own entry, because formation energies are measured from them.

**Pourbaix diagram.** Which solid or dissolved species is stable against potential
and pH. That needs free energies of ions in water, which are experimental, so the
entries come from the Materials Project (with the user's key, when they ask) or are
given directly as formation free energies.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class PhaseError(ValueError):
    """The diagram cannot be built."""


@dataclass
class PhaseEntry:
    formula: str
    energy: float  # eV for the formula as written
    name: str = ""


@dataclass
class PhaseRow:
    formula: str
    reduced: str
    formation: float  # eV per atom
    above_hull: float  # eV per atom
    stable: bool
    decomposition: str
    fractions: dict[str, float]


@dataclass
class PhaseResult:
    elements: tuple[str, ...]
    rows: list[PhaseRow]
    facets: list[list[dict[str, float]]]  # tie lines / triangles: compositions of the corners
    notes: list[str] = field(default_factory=list)

    @property
    def stable(self) -> list[PhaseRow]:
        return [r for r in self.rows if r.stable]

    def summary(self) -> str:
        lines = [
            f"{'–'.join(self.elements)}: {len(self.stable)} stable of {len(self.rows)} entries"
        ]
        for r in sorted(self.rows, key=lambda r: (not r.stable, r.above_hull, r.formula)):
            if r.stable:
                lines.append(f"  {r.reduced:<14} stable        E_f = {r.formation:+.4f} eV/atom")
            else:
                lines.append(
                    f"  {r.reduced:<14} +{1000 * r.above_hull:6.1f} meV/atom above the "
                    f"hull → {r.decomposition}"
                )
        return "\n".join(lines + self.notes)


def parse_entries(text: str) -> list[PhaseEntry]:
    """Entries from lines of ``formula  energy [/atom]``: the energy in eV for the
    formula as written, or per atom when followed by ``/atom``. ``#`` starts a comment."""
    from pymatgen.core import Composition

    out = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].replace(",", " ").strip()
        if not line:
            continue
        words = line.split()
        per_atom = words[-1].lower() in ("/atom", "per-atom", "peratom")
        if per_atom:
            words = words[:-1]
        if len(words) < 2:
            raise PhaseError(f"line {number}: expected a formula and an energy, got {raw!r}")
        try:
            composition = Composition(words[0])
            energy = float(words[1])
        except Exception as e:
            raise PhaseError(
                f"line {number}: {words[0]!r} {words[1]!r} is not a formula and an energy"
            ) from e
        if composition.num_atoms <= 0:
            raise PhaseError(f"line {number}: {words[0]!r} has no atoms")
        if per_atom:
            energy *= composition.num_atoms
        out.append(PhaseEntry(words[0], energy, " ".join(words[2:])))
    return out


def phase_diagram(entries: list[PhaseEntry]) -> PhaseResult:
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    if len(entries) < 2:
        raise PhaseError("a phase diagram needs at least two entries")
    made = [PDEntry(Composition(e.formula), e.energy, name=e.name or e.formula) for e in entries]
    elements = sorted({el.symbol for m in made for el in m.composition.elements})
    from ase.data import chemical_symbols

    unknown = [el for el in elements if el not in chemical_symbols[1:]]
    if unknown:
        raise PhaseError(f"{', '.join(unknown)} is not a chemical element")
    lone = {m.composition.elements[0].symbol for m in made if len(m.composition.elements) == 1}
    missing = [el for el in elements if el not in lone]
    if missing:
        raise PhaseError(
            f"there is no entry for the element{'s' if len(missing) > 1 else ''} "
            f"{', '.join(missing)} alone: formation energies are measured from "
            "the elements, so each needs its own energy"
        )
    try:
        diagram = PhaseDiagram(made)
    except Exception as e:
        raise PhaseError(f"the phase diagram could not be built: {e}") from e
    stable = set(diagram.stable_entries)
    rows = []
    for entry, original in zip(made, entries, strict=True):
        comp = entry.composition
        if entry in stable:
            above, text = 0.0, ""
        else:
            decomposition, above = diagram.get_decomp_and_e_above_hull(entry)
            text = " + ".join(
                f"{amount:.2f} {d.composition.reduced_formula}"
                for d, amount in sorted(decomposition.items(), key=lambda kv: -kv[1])
            )
        rows.append(
            PhaseRow(
                original.formula,
                comp.reduced_formula,
                float(diagram.get_form_energy_per_atom(entry)),
                float(above),
                entry in stable,
                text,
                {el: float(comp.get_atomic_fraction(el)) for el in elements},
            )
        )
    facets = []
    for facet in diagram.facets:
        corners = [diagram.qhull_entries[i].composition for i in facet]
        facets.append([{el: float(c.get_atomic_fraction(el)) for el in elements} for c in corners])
    notes = []
    if len(elements) > 3:
        notes.append(
            "More than three elements: the table is complete, but only binary and "
            "ternary diagrams are drawn."
        )
    same = {}
    for r in rows:
        same.setdefault(r.reduced, []).append(r)
    twins = [k for k, v in same.items() if len(v) > 1]
    if twins:
        notes.append(
            f"Several entries share a composition ({', '.join(twins)}): the lowest "
            "is on the hull, the others are polymorphs above it."
        )
    return PhaseResult(tuple(elements), rows, facets, notes)


# ---------------------------------------------------------------------------
# Pourbaix
# ---------------------------------------------------------------------------
@dataclass
class PourbaixDomain:
    name: str
    solid: bool
    vertices: np.ndarray  # (N, 2): pH, potential in V vs SHE
    centre: tuple[float, float]


@dataclass
class PourbaixResult:
    elements: tuple[str, ...]
    domains: list[PourbaixDomain]
    ph: tuple[float, float]
    potential: tuple[float, float]
    concentration: float
    notes: list[str] = field(default_factory=list)
    diagram: object = None

    def stable_at(self, ph: float, potential: float) -> str:
        entry = self.diagram.get_stable_entry(ph, potential)
        return _species_name(entry)

    def summary(self) -> str:
        lines = [
            f"{'–'.join(self.elements)} in water, ions at {self.concentration:g} mol/L: "
            f"{len(self.domains)} region(s)"
        ]
        for d in sorted(self.domains, key=lambda d: (d.centre[1], d.centre[0])):
            kind = "solid" if d.solid else "dissolved"
            lines.append(
                f"  {d.name:<24} {kind:<9} around pH {d.centre[0]:.1f}, {d.centre[1]:+.2f} V"
            )
        return "\n".join(lines + self.notes)


def _species_name(entry) -> str:
    name = getattr(entry, "name", None) or str(entry)
    return name.replace("(s)", "").replace("(aq)", "").strip()


def pourbaix(
    entries, concentration: float = 1e-6, ph=(-2.0, 16.0), potential=(-3.0, 3.0), elements=None
) -> PourbaixResult:
    """A Pourbaix diagram from pymatgen ``PourbaixEntry`` objects (from
    :func:`pourbaix_entries` or the Materials Project)."""
    from pymatgen.analysis.pourbaix_diagram import PourbaixDiagram

    if not entries:
        raise PhaseError("there are no entries to build a Pourbaix diagram from")
    found = sorted({el.symbol for e in entries for el in e.composition.elements} - {"H", "O"})
    chosen = list(elements) if elements else found
    try:
        diagram = PourbaixDiagram(
            entries, conc_dict=dict.fromkeys(chosen, concentration), filter_solids=True
        )
        _simplices, domains = diagram.get_pourbaix_domains(
            diagram.all_entries if hasattr(diagram, "all_entries") else entries,
            limits=[list(ph), list(potential)],
        )
    except Exception as e:
        raise PhaseError(f"the Pourbaix diagram could not be built: {e}") from e
    out = []
    for entry, vertices in domains.items():
        v = np.asarray(vertices, float)
        if len(v) < 3:
            continue
        centre = v.mean(axis=0)
        v = v[np.argsort(np.arctan2(v[:, 1] - centre[1], v[:, 0] - centre[0]))]
        solid = "Solid" in str(getattr(entry, "phase_type", "")) or all(
            "Solid" in str(p) for p in np.atleast_1d(getattr(entry, "phase_type", "Solid"))
        )
        out.append(
            PourbaixDomain(
                _species_name(entry), bool(solid), v, (float(centre[0]), float(centre[1]))
            )
        )
    notes = [
        "Potentials are against the standard hydrogen electrode. The water stability "
        "window lies between 0 − 0.0591·pH and 1.229 − 0.0591·pH V."
    ]
    return PourbaixResult(
        tuple(chosen), out, tuple(ph), tuple(potential), concentration, notes, diagram
    )


def pourbaix_entries(species) -> list:
    """Entries from ``(formula, formation free energy in eV, "solid" | "ion")`` rows.

    The energies are standard free energies of formation from the elements in their
    standard states (what thermochemical tables list as ΔG°f), per formula as
    written; ions are written with their charge, ``Zn[2+]`` or ``HZnO2[-]``.
    """
    from pymatgen.analysis.pourbaix_diagram import IonEntry, PDEntry, PourbaixEntry
    from pymatgen.core import Composition
    from pymatgen.core.ion import Ion

    out = []
    for formula, energy, kind in species:
        try:
            if kind == "ion":
                out.append(PourbaixEntry(IonEntry(Ion.from_formula(formula), float(energy))))
            elif kind == "solid":
                out.append(PourbaixEntry(PDEntry(Composition(formula), float(energy))))
            else:
                raise PhaseError(f"{formula}: say whether it is a solid or an ion")
        except PhaseError:
            raise
        except Exception as e:
            raise PhaseError(f"{formula!r} could not be read as a {kind}: {e}") from e
    return out


def pourbaix_from_materials_project(elements, api_key: str | None = None):
    """Entries for the elements from the Materials Project. A network call: only ever
    made when the user asks for it, with their own key."""
    from lumacryst.io.databases import materials_project_key

    key = api_key or materials_project_key()
    if not key:
        raise PhaseError(
            "The Materials Project needs your API key (free, from "
            "materialsproject.org/api). Set it in Home → Databases."
        )
    try:
        from mp_api.client import MPRester
    except ImportError as e:
        from lumacryst.core import addons

        raise PhaseError(
            "Fetching from the Materials Project needs its client. " + addons.hint("mp-api")
        ) from e
    try:
        with MPRester(key) as rester:
            return rester.get_pourbaix_entries(list(elements))
    except Exception as e:
        raise PhaseError(f"The Materials Project did not answer: {e}") from e
