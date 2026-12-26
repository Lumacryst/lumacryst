"""The user's VASP POTCAR library (I03).

POTCAR files are licensed to each VASP group and are never shipped with LumaCryst.
The user points us at the folder that holds them once (stored in the settings); we
find the variants of each element, read their headers (ENMAX, ZVAL) and concatenate
the chosen ones. Without a library we write ``POTCAR.spec`` (the symbols, in order)
so the POTCAR can be assembled where the files are.

Recognised layouts (``root`` may be a set itself or a folder of sets):

* VASP distribution: ``potpaw_PBE.54/Fe_pv/POTCAR`` (also ``POTCAR.gz``)
* pymatgen (PMG_VASP_PSP_DIR): ``POT_GGA_PAW_PBE_54/POTCAR.Fe_pv.gz``
"""

from __future__ import annotations

import gzip
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

#: POTCAR choice sets from pymatgen (their names are pymatgen's, not VASP's).
PRESETS = {
    "materials_project": ("Materials Project PBE (pymatgen MPRelaxSet)", "MPRelaxSet"),
    "pbe_54": ("PBE.54 set (pymatgen PBE54Base)", "PBE54Base"),
    "pbe_64": ("PBE.64 set (pymatgen PBE64Base)", "PBE64Base"),
}
SETTINGS_KEY = "vasp.potcar_dir"

_SET_DIR = re.compile(r"^(potpaw|pot_|paw|potcar)", re.I)


class PotcarError(Exception):
    pass


@dataclass(frozen=True)
class PotcarInfo:
    symbol: str  # "Fe_pv"
    path: Path | None
    titel: str = ""
    enmax: float | None = None
    zval: float | None = None


@lru_cache(maxsize=8)
def preset_choices(preset: str) -> dict[str, str]:
    """Element -> POTCAR symbol for a preset."""
    if preset not in PRESETS:
        raise PotcarError(f"unknown POTCAR preset {preset!r}")
    from pymatgen.io.vasp.sets import _load_yaml_config

    return dict(_load_yaml_config(PRESETS[preset][1])["POTCAR"])


def default_symbol(element: str, preset: str = "materials_project") -> str:
    return preset_choices(preset).get(element, element)


# --------------------------------------------------------------------------- library
class PotcarLibrary:
    """A POTCAR folder on disk. ``sets`` maps a set name ("potpaw_PBE.54") to its path."""

    def __init__(self, root: str | Path):
        # a set's listing and each POTCAR's header are read once: listing a set is a
        # few hundred file checks, and on a network share each is a round trip
        self._listing: dict[Path, dict[str, Path]] = {}
        self._infos: dict[tuple[str, str], PotcarInfo] = {}
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise PotcarError(f"POTCAR folder not found: {self.root}")
        self.sets = self._find_sets()
        if not self.sets:
            raise PotcarError(
                f"No POTCAR files found in {self.root}. Choose the folder that contains "
                "the element folders (e.g. potpaw_PBE.54, with Fe_pv/POTCAR inside) or the "
                "folder that contains such sets."
            )

    def _find_sets(self) -> dict[str, Path]:
        if _symbols_in(self.root):
            return {self.root.name: self.root}
        sets = {}
        for child in sorted(self.root.iterdir()):
            if child.is_dir() and _symbols_in(child):
                sets[child.name] = child
        return sets

    def default_set(self) -> str:
        """Prefer the newest PBE set."""
        names = list(self.sets)
        pbe = [n for n in names if "pbe" in n.lower()]
        return sorted(pbe or names, key=_set_rank)[-1]

    def _symbols(self, folder: Path) -> dict[str, Path]:
        listing = self._listing.get(folder)
        if listing is None:
            listing = self._listing[folder] = _symbols_in(folder)
        return listing

    def variants(self, element: str, set_name: str | None = None) -> list[str]:
        folder = self.sets[set_name or self.default_set()]
        pattern = re.compile(rf"^{re.escape(element)}(_.+)?$")
        return sorted((s for s in self._symbols(folder) if pattern.match(s)),
                      key=_variant_rank)  # fmt: skip

    def path(self, symbol: str, set_name: str | None = None) -> Path:
        folder = self.sets[set_name or self.default_set()]
        found = self._symbols(folder).get(symbol)
        if found is None:
            raise PotcarError(f"{symbol} is not in {folder.name}")
        return found

    def info(self, symbol: str, set_name: str | None = None) -> PotcarInfo:
        key = (symbol, set_name or self.default_set())
        known = self._infos.get(key)
        if known is None:
            p = self.path(symbol, set_name)
            known = self._infos[key] = PotcarInfo(symbol, p, **read_header(p))
        return known


def _set_rank(name: str):
    digits = re.findall(r"\d+", name)
    return (int(digits[-1]) if digits else 0, name)


def _variant_rank(symbol: str):
    return (symbol.count("_"), symbol)


def _symbols_in(folder: Path) -> dict[str, Path]:
    """POTCAR symbol -> file, for both layouts."""
    out: dict[str, Path] = {}
    try:
        entries = list(folder.iterdir())
    except OSError:
        return out
    for e in entries:
        if e.is_dir():
            for name in ("POTCAR", "POTCAR.gz"):
                if (e / name).is_file():
                    out[e.name] = e / name
                    break
        elif e.name.startswith("POTCAR.") and e.is_file():
            symbol = e.name[len("POTCAR.") :]
            symbol = symbol[:-3] if symbol.endswith(".gz") else symbol
            if symbol and symbol not in ("spec",):
                out[symbol] = e
    return out


def _open(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", errors="replace")
    if path.suffix == ".Z":
        raise PotcarError(f"{path.name} is compressed with 'compress'; uncompress it first")
    return open(path, errors="replace")


def read_header(path: Path) -> dict:
    """TITEL, ENMAX (eV) and ZVAL from a POTCAR's header."""
    out: dict = {"titel": "", "enmax": None, "zval": None}
    with _open(path) as fh:
        for _ in range(80):
            line = fh.readline()
            if not line:
                break
            if "TITEL" in line and not out["titel"]:
                out["titel"] = line.split("=", 1)[1].strip()
            m = re.search(r"ENMAX\s*=\s*([-\d.]+)", line)
            if m and out["enmax"] is None:
                out["enmax"] = float(m.group(1))
            m = re.search(r"ZVAL\s*=\s*([-\d.]+)", line)
            if m and out["zval"] is None:
                out["zval"] = float(m.group(1))
            if out["enmax"] is not None and out["zval"] is not None and out["titel"]:
                break
    return out


# --------------------------------------------------------------------------- assembly
def configured_library() -> PotcarLibrary | None:
    """The library from the settings, or None (not set, moved, or empty)."""
    from lumacryst.core import settings

    root = settings.get(SETTINGS_KEY)
    if not root:
        return None
    try:
        return PotcarLibrary(root)
    except PotcarError as e:
        log.warning("POTCAR library unavailable: %s", e)
        return None


def element_order(symbols: list[str]) -> list[str]:
    """Elements in order of first appearance: the order of POSCAR blocks and POTCARs."""
    return list(dict.fromkeys(symbols))


def potcar_text(choices: list[str], library: PotcarLibrary,
                set_name: str | None) -> tuple[str, list[PotcarInfo]]:  # fmt: skip
    """The concatenated POTCAR for ``choices`` (symbols, in POSCAR order), and the
    POTCARs it is made of."""
    infos = [library.info(sym, set_name) for sym in choices]
    parts = []
    for info in infos:
        with _open(info.path) as fh:
            text = fh.read()
        parts.append(text if text.endswith("\n") else text + "\n")
    return "".join(parts), infos


def write_potcar(choices: list[str], library: PotcarLibrary, set_name: str | None,
                 path: str | Path, cache: dict | None = None) -> list[PotcarInfo]:  # fmt: skip
    """Concatenate the POTCARs for ``choices`` (symbols, in POSCAR order). ``cache``, a
    dict kept between calls, reads each combination from the library once: a training
    set writes the same POTCAR into dozens of folders, and on network storage every
    read of the library is a round trip."""
    key = (tuple(choices), set_name)
    if cache is not None and key in cache:
        text, infos = cache[key]
    else:
        text, infos = potcar_text(choices, library, set_name)
        if cache is not None:
            cache[key] = (text, infos)
    with open(path, "w", newline="\n") as out:
        out.write(text)
    return infos


def write_spec(choices: list[str], path: str | Path) -> None:
    Path(path).write_text("\n".join(choices) + "\n", encoding="ascii")
