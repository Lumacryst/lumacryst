"""Quantum ESPRESSO pseudopotentials from the user's own folder (R50), as POTCARs are
for VASP: never shipped, only found, read and copied into a run.

A folder of ``.UPF`` / ``.upf`` files is read header by header: element, valence,
kind (norm-conserving, ultrasoft, PAW), functional and the cutoffs its author
suggests. Two libraries say more and are used when present:

* **SSSP** (Prandini et al., npj Comput. Mater. 4, 72 (2018)): its JSON file
  (``SSSP_*_efficiency.json`` or ``_precision.json``) names the file for each
  element and the cutoffs that were verified for it.
* **PseudoDojo** (van Setten et al., Comput. Phys. Commun. 226, 39 (2018)): a
  ``.djrepo`` file beside a pseudopotential gives its low, normal and high cutoff
  hints in Hartree; the normal one is used.

Otherwise the UPF header's own suggestion is used (``wfc_cutoff`` and
``rho_cutoff`` in UPF v2; "Suggested cutoff" lines in UPF v1 and in ld1.x output).
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SETTINGS_KEY = "qe.pseudo_dir"
SUFFIXES = (".upf", ".UPF", ".Upf")


class PseudoError(Exception):
    """A folder or a file that is not what a pseudopotential library should be."""


@dataclass(frozen=True)
class Pseudo:
    element: str
    path: Path
    kind: str = "?"  # "NC", "US", "PAW"
    zval: float | None = None
    wfc_cutoff: float | None = None  # Ry, suggested
    rho_cutoff: float | None = None  # Ry, suggested
    functional: str = ""
    source: str = "UPF header"  # where the cutoffs come from

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def dual(self) -> float:
        """ecutrho / ecutwfc a pseudopotential of this kind needs at least."""
        return 4.0 if self.kind == "NC" else 8.0

    @property
    def gga(self) -> str:
        """PBE, PBEsol, LDA or the raw functional string."""
        f = " ".join(self.functional.upper().split())
        if not f:
            return ""
        if "PSX" in f or "PBESOL" in f:
            return "PBEsol"
        if "PBX" in f or "PBE" in f:
            return "PBE"
        if f.startswith("SLA PZ") or f in ("PZ", "LDA"):
            return "LDA"
        return f

    def describe(self) -> str:
        parts = [self.kind]
        if self.zval is not None:
            parts.append(f"Z_val {self.zval:g}")
        if self.wfc_cutoff:
            parts.append(f"{self.wfc_cutoff:g}/{self.rho_cutoff or 0:g} Ry ({self.source})")
        if self.gga:
            parts.append(self.gga)
        return f"{self.name}: " + ", ".join(parts)


# ------------------------------------------------------------------------ reading UPF
def _symbol(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:2].lower() if len(text) > 1 and text[1].isalpha() else \
        text[:1].upper()  # fmt: skip


def _attributes(tag: str) -> dict[str, str]:
    return {k.lower(): v.strip() for k, v in re.findall(r'(\w+)\s*=\s*"([^"]*)"', tag)}


def _number(text) -> float | None:
    try:
        value = float(str(text).replace("D", "E").replace("d", "e"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def read_upf(path: str | Path) -> Pseudo:
    """Element, valence, kind, functional and suggested cutoffs from a UPF file's
    header (v1 or v2), reading only its start."""
    path = Path(path)
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            head = fh.read(200_000)
    except OSError as error:
        raise PseudoError(f"{path.name}: {error}") from error
    info = re.search(r"Suggested minimum cutoff for wavefunctions:\s*([\d.]+)", head)
    info_rho = re.search(r"Suggested minimum cutoff for charge density:\s*([\d.]+)", head)
    v2 = re.search(r"<PP_HEADER\b([^>]*?)/?>", head, re.S)
    if v2 and "element" in v2.group(1).lower():
        a = _attributes(v2.group(1))
        kind = a.get("pseudo_type", "?").upper()
        if a.get("is_paw", "").lower().startswith(("t", ".t")):
            kind = "PAW"
        elif a.get("is_ultrasoft", "").lower().startswith(("t", ".t")) and kind != "PAW":
            kind = "US"
        kind = {"SL": "NC", "USPP": "US"}.get(kind, kind)
        wfc = _number(a.get("wfc_cutoff")) or (_number(info.group(1)) if info else None)
        rho = _number(a.get("rho_cutoff")) or (_number(info_rho.group(1)) if info_rho else None)
        return Pseudo(_symbol(a.get("element", "")), path, kind, _number(a.get("z_valence")),
                      wfc, rho, a.get("functional", ""))  # fmt: skip
    v1 = re.search(r"<PP_HEADER>(.*?)</PP_HEADER>", head, re.S)
    if not v1:
        raise PseudoError(f"{path.name} has no PP_HEADER: not a UPF pseudopotential")
    lines = [ln.split() for ln in v1.group(1).strip().splitlines()]
    labelled = {" ".join(ln[1:]).lower(): ln for ln in lines if ln}

    def find(word):
        return next((ln for text, ln in labelled.items() if word in text), None)

    element = find("element")
    kind_line = next((ln for ln in lines if ln and ln[0].upper() in ("NC", "SL", "US", "PAW")),
                     None)  # fmt: skip
    zval = find("z valence")
    xc = next((ln for ln in lines if ln and "exchange-correlation" in " ".join(ln).lower()), [])
    cut = find("suggested cutoff")
    kind = kind_line[0].upper() if kind_line else "?"
    kind = {"SL": "NC"}.get(kind, kind)
    wfc = _number(cut[0]) if cut else (_number(info.group(1)) if info else None)
    rho = _number(cut[1]) if cut and len(cut) > 1 else (
        _number(info_rho.group(1)) if info_rho else None)  # fmt: skip
    functional = " ".join(xc[:4]) if xc else ""
    return Pseudo(_symbol(element[0]) if element else "", path, kind,
                  _number(zval[0]) if zval else None, wfc, rho, functional)  # fmt: skip


def _dojo_hints(path: Path) -> tuple[float, float] | None:
    """Normal cutoff hint of a PseudoDojo file (.djrepo beside it), in Ry."""
    repo = path.with_suffix(".djrepo")
    if not repo.is_file():
        return None
    try:
        hints = json.loads(repo.read_text(encoding="utf-8")).get("hints", {})
        ecut = float(hints["normal"]["ecut"]) * 2.0  # Ha -> Ry
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return ecut, 4.0 * ecut  # norm-conserving


# --------------------------------------------------------------------------- the library
class PseudoLibrary:
    """Pseudopotentials in a folder (and its subfolders, one level down)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise PseudoError(f"{self.root} is not a folder")
        files = [p for p in self.root.iterdir() if p.suffix in SUFFIXES]
        for sub in self.root.iterdir():
            if sub.is_dir():
                files += [p for p in sub.iterdir() if p.suffix in SUFFIXES]
        self.pseudos: dict[str, list[Pseudo]] = {}
        self.problems: list[str] = []
        for path in sorted(files):
            try:
                p = read_upf(path)
            except PseudoError as error:
                self.problems.append(str(error))
                continue
            hints = _dojo_hints(path)
            if hints:
                p = Pseudo(p.element, p.path, p.kind, p.zval, *hints, p.functional,
                           "PseudoDojo hint")  # fmt: skip
            if p.element:
                self.pseudos.setdefault(p.element, []).append(p)
        self.tables: dict[str, Pseudo] = {}
        self.table_name = ""
        self._read_sssp()
        if not self.pseudos:
            raise PseudoError(f"no UPF pseudopotentials in {self.root}")

    def _read_sssp(self) -> None:
        tables = sorted(self.root.glob("*.json")) + sorted(self.root.glob("*/*.json"))
        # efficiency before precision: the usual choice for production
        tables.sort(key=lambda p: (0 if "efficiency" in p.name.lower() else 1, p.name))
        for table in tables:
            try:
                data = json.loads(table.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            found = {}
            for element, entry in data.items():
                if not isinstance(entry, dict) or "filename" not in entry:
                    continue
                hit = next((p for p in self.pseudos.get(_symbol(element), [])
                            if p.name == entry["filename"]), None)  # fmt: skip
                if hit is None:
                    continue
                found[hit.element] = Pseudo(hit.element, hit.path, hit.kind, hit.zval,
                                            _number(entry.get("cutoff_wfc")) or hit.wfc_cutoff,
                                            _number(entry.get("cutoff_rho")) or hit.rho_cutoff,
                                            hit.functional, f"SSSP ({table.stem})")  # fmt: skip
            if found:
                self.tables, self.table_name = found, table.stem
                return

    def elements(self) -> list[str]:
        return sorted(self.pseudos)

    def choices(self, element: str) -> list[Pseudo]:
        """Every file for the element; the SSSP one (if any) first."""
        files = list(self.pseudos.get(element, []))
        chosen = self.tables.get(element)
        if chosen is not None:
            files = [chosen] + [p for p in files if p.path != chosen.path]
        return files

    def pick(self, element: str, name: str | None = None, functional: str = "PBE") -> Pseudo:
        """The file named ``name``; else SSSP's; else one made for ``functional``,
        PAW before ultrasoft before norm-conserving, lowest suggested cutoff first."""
        files = self.choices(element)
        if not files:
            raise PseudoError(f"no pseudopotential for {element} in {self.root}")
        if name:
            for p in files:
                if p.name == name:
                    return p
            raise PseudoError(f"{name} is not in {self.root}")
        if element in self.tables:
            return self.tables[element]
        rank = {"PAW": 0, "US": 1, "NC": 2}
        return min(files, key=lambda p: (p.gga not in ("", functional), rank.get(p.kind, 3),
                                         p.wfc_cutoff or 1e9, p.name))  # fmt: skip


def configured_library() -> PseudoLibrary | None:
    """The library from the settings, or None (not set, moved, or empty)."""
    from lumacryst.core import settings

    root = settings.get(SETTINGS_KEY)
    if not root:
        return None
    try:
        return PseudoLibrary(root)
    except PseudoError as e:
        log.warning("pseudopotential library unavailable: %s", e)
        return None


def cutoffs(pseudos: list[Pseudo]) -> tuple[float, float, list[str]]:
    """ecutwfc and ecutrho (Ry) for a set of pseudopotentials: the largest suggested
    wavefunction cutoff rounded up to 5 Ry, and the largest of the suggested density
    cutoffs and the dual each kind needs (4 norm-conserving, 8 ultrasoft and PAW)."""
    notes = []
    wfc = [p.wfc_cutoff for p in pseudos if p.wfc_cutoff]
    if len(wfc) < len(pseudos):
        missing = [p.name for p in pseudos if not p.wfc_cutoff]
        notes.append(f"No suggested cutoff in {', '.join(missing)}: check ecutwfc and "
                     "ecutrho against the library's documentation.")  # fmt: skip
    ecutwfc = 5 * math.ceil(max(wfc, default=50.0) / 5)
    dual = max((p.dual for p in pseudos), default=8.0)
    rho = [p.rho_cutoff for p in pseudos if p.rho_cutoff]
    ecutrho = 5 * math.ceil(max([dual * ecutwfc, *rho]) / 5)
    return float(ecutwfc), float(ecutrho), notes
