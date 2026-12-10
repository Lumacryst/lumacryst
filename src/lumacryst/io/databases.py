"""Structures from outside: Materials Project, OPTIMADE, and local ASE databases.

P01, P02, P03. The three are together because they answer the same question — "get
me a structure I have not got" — and differ only in where they look.

**Nothing here touches the network until it is called**, and it is only ever called
from a search the user pressed. That is the same rule the update checker follows
(O12), and it is why these live behind a function rather than, say, prefetching
anything at start-up. The local ASE database (P03) touches no network at all.

**The key is the user's.** Materials Project needs an API key, which belongs to the
person who agreed to its terms; LumaCryst stores it in the settings file if asked
and never ships one. OPTIMADE needs no key, which is why it is offered beside it:
between them they cover the Materials Project, COD, OQMD, AFLOW and the rest with
one search box.

**What comes back is somebody else's data**, with their licence and their
provenance. Every result carries the database it came from and its identifier, so a
structure that ends up in a paper can be cited properly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

#: Databases reachable through OPTIMADE without a key. These are the aliases
#: pymatgen's OptimadeRester knows; the list is a convenience, not a limit.
OPTIMADE_PROVIDERS = ("mp", "cod", "oqmd", "aflow", "mcloud", "nmd", "odbx", "jarvis")
#: Results a search returns unless asked otherwise.
DEFAULT_LIMIT = 25


class DatabaseError(ValueError):
    """A search could not be run, or its answer could not be used."""


@dataclass
class Entry:
    """One structure found, and where it came from."""

    identifier: str = ""
    formula: str = ""
    source: str = ""
    structure: object = None
    energy_above_hull: float | None = None
    band_gap: float | None = None
    spacegroup: str = ""
    url: str = ""

    def label(self) -> str:
        bits = [self.formula or "?", f"({self.identifier})" if self.identifier else ""]
        if self.spacegroup:
            bits.append(self.spacegroup)
        if self.energy_above_hull is not None:
            bits.append(f"{self.energy_above_hull:.3f} eV/atom above hull")
        return " ".join(b for b in bits if b)


@dataclass
class SearchReport:
    """What a search found, and from where."""

    entries: list[Entry] = field(default_factory=list)
    source: str = ""
    query: str = ""
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = [f"{len(self.entries)} result(s) from {self.source} for {self.query!r}"]
        if self.entries:
            lines.append(
                "these are other people's data: each carries its database and "
                "identifier so it can be cited"
            )
        lines.extend(self.notes)
        return "\n".join(lines)


# ------------------------------------------------------------- P01 Materials Project
def materials_project_key() -> str:
    """The user's own API key, from the settings file or the environment."""
    import os

    from lumacryst.core import settings as store

    return str(store.get("mp_api_key", "") or os.environ.get("MP_API_KEY", "") or "")


def save_materials_project_key(key: str) -> None:
    """Remember the key, which is the user's and never ours to ship."""
    from lumacryst.core import settings as store

    store.set("mp_api_key", str(key).strip())


def search_materials_project(query: str, key: str = "", limit: int = DEFAULT_LIMIT) -> SearchReport:
    """Search the Materials Project (P01). Network, on this call only.

    ``query`` is a formula (``Fe2O3``), a chemical system (``Fe-O``) or an mp-id.
    """
    key = key or materials_project_key()
    if not key:
        raise DatabaseError(
            "the Materials Project needs your own API key, from "
            "https://next-gen.materialsproject.org/api . LumaCryst does not ship "
            "one: the key is yours and so are its terms."
        )
    try:
        from mp_api.client import MPRester
    except ImportError as e:
        from lumacryst.core import addons

        raise DatabaseError(
            "Searching the Materials Project needs its client. " + addons.hint("mp-api")
        ) from e

    query = query.strip()
    if not query:
        raise DatabaseError("give a formula, a chemical system or an mp-id to look for")
    fields = [
        "material_id",
        "formula_pretty",
        "structure",
        "energy_above_hull",
        "band_gap",
        "symmetry",
    ]
    try:
        with MPRester(key) as rester:
            if query.lower().startswith("mp-"):
                found = rester.materials.summary.search(material_ids=[query], fields=fields)
            elif "-" in query:
                found = rester.materials.summary.search(chemsys=query, fields=fields)
            else:
                found = rester.materials.summary.search(formula=query, fields=fields)
    except Exception as e:
        raise DatabaseError(f"the Materials Project could not be searched: {e}") from e

    report = SearchReport(source="Materials Project", query=query)
    for item in list(found)[:limit]:
        symmetry = getattr(item, "symmetry", None)
        report.entries.append(
            Entry(
                identifier=str(getattr(item, "material_id", "")),
                formula=str(getattr(item, "formula_pretty", "")),
                source="Materials Project",
                structure=getattr(item, "structure", None),
                energy_above_hull=_number(getattr(item, "energy_above_hull", None)),
                band_gap=_number(getattr(item, "band_gap", None)),
                spacegroup=str(getattr(symmetry, "symbol", "") or ""),
                url=f"https://next-gen.materialsproject.org/materials/"
                f"{getattr(item, 'material_id', '')}",
            )
        )
    if not report.entries:
        report.notes.append("nothing matched; try a chemical system such as Fe-O")
    return report


def _number(value):
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------- P02 OPTIMADE
def search_optimade(
    query: str, providers=("mp", "cod", "oqmd"), limit: int = DEFAULT_LIMIT
) -> SearchReport:
    """Search several databases at once through OPTIMADE (P02). Network, on this call.

    ``query`` is a formula or a chemical system; it is turned into an OPTIMADE
    filter. No key: that is the point of OPTIMADE, and why it sits beside the
    Materials Project search rather than instead of it.
    """
    try:
        from pymatgen.ext.optimade import OptimadeRester
    except ImportError as e:
        raise DatabaseError("searching OPTIMADE needs pymatgen's ext module") from e

    query = query.strip()
    if not query:
        raise DatabaseError("give a formula or a chemical system to look for")
    wanted = list(providers) or list(OPTIMADE_PROVIDERS)
    report = SearchReport(source=f"OPTIMADE ({', '.join(wanted)})", query=query)
    try:
        with OptimadeRester(wanted) as rester:
            if "-" in query:
                found = rester.get_structures(chemsys=query)
            else:
                found = rester.get_structures(elements=None, chemical_formula=query)
    except Exception as e:
        raise DatabaseError(f"OPTIMADE could not be searched: {e}") from e

    for provider, items in (found or {}).items():
        for identifier, structure in list(items.items())[:limit]:
            report.entries.append(
                Entry(
                    identifier=str(identifier),
                    formula=getattr(structure, "composition", structure).__str__()[:40],
                    source=provider,
                    structure=structure,
                )
            )
    if not report.entries:
        report.notes.append(
            "nothing matched. OPTIMADE providers differ in what they index, and one "
            "being down looks the same as one having nothing: try another."
        )
    return report


# -------------------------------------------------------------- P03 a local ASE database
def browse_ase_db(path: str | Path, query: str = "", limit: int = 200) -> SearchReport:
    """Rows of a local ASE database (P03). No network at all.

    ``query`` is ASE's own selection syntax (``Cu``, ``natoms<10``, ``energy<-5``),
    passed through rather than reinvented.
    """
    from ase.db import connect

    path = Path(path)
    if not path.exists():
        raise DatabaseError(f"{path} does not exist")
    try:
        database = connect(str(path))
    except Exception as e:
        raise DatabaseError(f"{path.name} could not be opened as an ASE database: {e}") from e

    report = SearchReport(source=f"{path.name}", query=query or "everything")
    try:
        rows = database.select(query) if query else database.select()
        for row in rows:
            if len(report.entries) >= limit:
                report.notes.append(f"stopped at {limit} rows; narrow the query to see more")
                break
            report.entries.append(
                Entry(
                    identifier=str(row.id),
                    formula=str(row.formula),
                    source=path.name,
                    structure=row.toatoms(),
                    energy_above_hull=None,
                    band_gap=None,
                )
            )
    except Exception as e:
        raise DatabaseError(f"the query {query!r} could not be run: {e}") from e
    if not report.entries:
        report.notes.append("no rows matched; ASE's selection syntax is like 'Cu,natoms<10'")
    return report


def to_structure(entry: Entry):
    """The entry's structure as ours, whatever the database handed back."""
    from lumacryst.core.data import Structure

    found = entry.structure
    if found is None:
        raise DatabaseError(f"{entry.identifier} came back without a structure")
    if hasattr(found, "get_positions"):  # ase.Atoms
        return Structure.from_ase(found)
    if hasattr(found, "lattice") and hasattr(found, "species"):  # pymatgen
        return Structure.from_pymatgen(found)
    raise DatabaseError(f"{entry.identifier} came back as a {type(found).__name__}")
