"""Every format ASE can handle, as this app offers them (A01).

ASE knows about eighty-odd formats and can write sixty-five of them. Keeping a
hand-written list of a dozen beside that only guarantees the two drift apart, so the
table here is built from ``ase.io.formats.ioformats`` at run time: whatever the
installed ASE supports, LumaCryst offers.

Three things are ours rather than ASE's:

* **the names by which a file is recognised** — VASP calls its files POSCAR and
  CONTCAR with no extension at all, and several codes reuse ``.in`` or ``.out``, so
  a handful of overrides decide those cases;
* **what is worth showing** — formats that hold a trajectory, a volume or a band
  structure are read elsewhere in the app, and formats that cannot hold a structure
  at all are left out of the dialogs;
* **the filters** the Open and Save dialogs show, grouped so the common formats are
  at the top and everything else follows alphabetically.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

log = logging.getLogger(__name__)

#: Formats offered first, in this order: the ones a crystallographer reaches for.
COMMON = ("cif", "vasp", "extxyz", "xyz", "proteindatabank", "lammps-data", "traj",
          "espresso-in", "castep-cell", "gaussian-in", "aims", "cube", "xsf", "gen")  # fmt: skip

#: Suffix → format, where the suffix is ours to decide or ASE does not list it.
OVERRIDES = {
    ".vasp": "vasp",
    ".poscar": "vasp",
    ".contcar": "vasp",
    ".xyz": "extxyz",  # ASE's plain xyz loses the cell; extxyz keeps it
    ".extxyz": "extxyz",
    ".lmp": "lammps-data",
    ".data": "lammps-data",
    ".pwi": "espresso-in",
    ".pwo": "espresso-out",
    ".cell": "castep-cell",
    ".castep": "castep",
    ".gjf": "gaussian-in",
    ".com": "gaussian-in",
    ".log": "gaussian-out",
    ".dmol": "dmol-arc",
    ".res": "res",
}
#: Files recognised by name rather than by extension.
BY_NAME = {
    "POSCAR": "vasp",
    "CONTCAR": "vasp",
    "XDATCAR": "vasp-xdatcar",
    "OUTCAR": "vasp-out",
    "CHGCAR": "vasp",
    "geometry.in": "aims",
    "control.in": "aims-control",
}
#: Formats this app reads through something of its own, or that hold no structure.
HANDLED_ELSEWHERE = ("vasp-xdatcar", "lammps-dump-text", "lammps-dump-binary", "cube",
                     "xsf", "vasp-out", "db", "postgresql", "mysql", "mariadb")  # fmt: skip
#: Formats that cannot write a structure without a cell.
NEEDS_CELL = ("vasp", "xsf", "castep-cell", "struct", "wout")


@dataclass(frozen=True)
class Format:
    """One format, as the dialogs and the converter see it."""

    name: str
    label: str
    extensions: tuple[str, ...]
    read: bool
    write: bool
    #: True when a file of this format holds more than one structure.
    many: bool = False

    @property
    def patterns(self) -> tuple[str, ...]:
        return tuple(f"*{e}" for e in self.extensions) or (f"*.{self.name}",)

    def filter(self) -> str:
        return f"{self.label} ({' '.join(self.patterns)})"


@lru_cache(maxsize=1)
def table() -> dict[str, Format]:
    """Every format the installed ASE can hold a structure in."""
    from ase.io.formats import ioformats

    found: dict[str, Format] = {}
    for name, fmt in ioformats.items():
        if not (fmt.can_read or fmt.can_write):
            continue
        extensions = tuple(sorted(f".{e}" for e in _extensions(name, fmt)))
        found[name] = Format(
            name=name,
            label=_label(str(getattr(fmt, "description", name) or name)),
            extensions=extensions,
            read=bool(fmt.can_read),
            write=bool(fmt.can_write),
            many=bool(getattr(fmt, "acceptsfd", False) and "+" in str(getattr(fmt, "code", ""))),
        )
    return found


#: An extension longer than this, or one with a hyphen in it, is ASE naming a format
#: rather than describing a file: ``abinit-gsr`` is not something anyone types.
MAX_EXTENSION = 6


def _plausible(extension: str) -> bool:
    return bool(extension) and "-" not in extension and len(extension) <= MAX_EXTENSION


def _label(description: str) -> str:
    """ASE's description, fit for a file dialog.

    Qt reads the parenthesised group at the end of a filter as the patterns, so a
    description with brackets of its own ("Gaussian com (input) file") has to lose
    them or the dialog shows the wrong thing.
    """
    text = description.replace("(", "").replace(")", "")
    return " ".join(text.split()) or "structure"


def _extensions(name: str, fmt) -> set[str]:
    """The extensions ASE associates with a format, plus the ones we decide."""
    from ase.io.formats import extension2format

    found = {e for e, f in extension2format.items() if f == name and _plausible(e)}
    if not found and getattr(fmt, "extensions", None):
        found |= {e for e in (str(x).lstrip(".") for x in fmt.extensions) if _plausible(e)}
    found |= {e.lstrip(".") for e, f in OVERRIDES.items() if f == name}  # ours always count
    return found


def readable() -> dict[str, Format]:
    return {n: f for n, f in table().items() if f.read and n not in HANDLED_ELSEWHERE}


def writable() -> dict[str, Format]:
    return {n: f for n, f in table().items() if f.write and n not in HANDLED_ELSEWHERE}


def format_for(path) -> str | None:
    """The format of a file, by its name or its extension, or None to let ASE guess."""
    from pathlib import Path

    path = Path(path)
    for stem, name in BY_NAME.items():
        if path.name.upper().startswith(stem.upper()):
            return name
    suffix = path.suffix.lower()
    if suffix in OVERRIDES:
        return OVERRIDES[suffix]
    for name, fmt in table().items():
        if suffix in fmt.extensions:
            return name
    return None


def _ordered(formats: dict[str, Format], with_extensions: bool = False) -> list[Format]:
    """The common ones first, in their own order, then the rest by name.

    A format ASE names but gives no extension to (``abinit-gsr`` and forty others)
    is still offered to the converter, which picks by name, but not to a file
    dialog, which picks by pattern.
    """
    chosen = {n: f for n, f in formats.items() if f.extensions or not with_extensions}
    first = [chosen[n] for n in COMMON if n in chosen]
    rest = sorted((f for n, f in chosen.items() if n not in COMMON), key=lambda f: f.label.lower())
    return first + rest


def open_filter(extra: str = "") -> str:
    """The Open dialog's filters: everything, then the common formats, then the rest."""
    formats = _ordered(readable(), with_extensions=True)
    # the catch-all line names the formats people actually type, not all eighty
    common = [f for f in formats if f.name in COMMON]
    patterns = sorted({p for f in common for p in f.patterns} | set(extra.split()))
    parts = [f"All structures ({' '.join(patterns)} POSCAR* CONTCAR* XDATCAR* OUTCAR*)"]
    parts += [f.filter() for f in formats]
    parts.append("All files (*)")
    return ";;".join(parts)


def save_filter() -> str:
    """The Save dialog's filters, common formats first."""
    chosen = _ordered(writable(), with_extensions=True)
    return ";;".join([f.filter() for f in chosen] + ["All files (*)"])


def extension_for(name: str) -> str:
    """The extension to suggest when saving in a format."""
    fmt = table().get(name)
    if fmt is None:
        return f".{name}"
    for suffix, mapped in OVERRIDES.items():
        if mapped == name:
            return suffix
    return fmt.extensions[0] if fmt.extensions else f".{name}"


def in_order(formats: dict[str, Format]) -> list[Format]:
    """The given formats, common ones first: for the converter's menu."""
    return _ordered(formats)


def describe() -> str:
    """One line for the diagnostics panel and the docs."""
    return (f"{len(readable())} formats can be opened and {len(writable())} saved "
            f"(from ASE {_ase_version()})")  # fmt: skip


def _ase_version() -> str:
    import ase

    return str(ase.__version__)
