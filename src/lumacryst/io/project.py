"""Project files (A07): a ``.lumacryst`` zip holding the pipeline, the view, and the data
files the pipeline reads.

Layout::

    project.json     format version, app version, pipeline, view, file list
    files/0/CHGCAR   embedded data files, one folder per original folder, so files
    files/0/OUTCAR   that are found next to each other (KPOINTS next to vasprun.xml,
    files/1/CHGCAR   OUTCAR next to LOCPOT, ...) are still next to each other

Files are embedded by default, so a project opens on another computer. They can be
linked instead (only their paths are stored), for very large files. Embedded files are
unpacked into the cache folder when a project is opened; linked files are looked for at
their absolute path, then relative to the project file.

Structures that do not come from a file or a builder (scripts, the console) are stored
as an extended-XYZ file; other data of such a source (grids, bands) is not saved.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lumacryst.pipeline.document import FileSource, MemorySource, PipelineState

EXTENSION = ".lumacryst"
FORMAT_VERSION = 1
MEMORY_NAME = "structure.extxyz"


class ProjectError(Exception):
    pass


@dataclass
class Project:
    state: PipelineState
    view: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None
    notes: list[str] = field(default_factory=list)  # things the user should know


# --------------------------------------------------------------------------- files
def companions(path: str | Path) -> list[Path]:
    """Files LumaCryst reads next to a data file (labels, moments, Fermi level)."""
    from lumacryst.io.magnetism import incar_candidates, is_outcar, outcar_next_to
    from lumacryst.io.volumetric import fermi_candidates, guess_volumetric_format

    path = Path(path)
    out: list[Path] = []
    outcar = path if is_outcar(path) else outcar_next_to(path)
    if outcar is not None:
        out.append(outcar)
        out.extend(p for p in incar_candidates(outcar) if p.is_file())
    if path.name.startswith("vasprun"):
        out.append(path.with_name("KPOINTS"))
    if guess_volumetric_format(path) is not None:
        out.extend(fermi_candidates(path))
    seen: dict[Path, None] = {}
    for p in out:
        if p.is_file() and p.resolve() != path.resolve():
            seen.setdefault(p, None)
    return list(seen)


def referenced_files(state: PipelineState) -> list[str]:
    """Every data file the pipeline reads directly (not the companions)."""
    files = []
    if isinstance(state.source, FileSource):
        files.append(state.source.path)
    for step in state.steps:
        files.extend(step.file_paths())
    return list(dict.fromkeys(files))


def _relocate(state: PipelineState, mapping: dict[str, str]) -> PipelineState:
    source = state.source
    if isinstance(source, FileSource):
        source = FileSource(mapping.get(source.path, source.path), source.format)
    return PipelineState(source, tuple(s.relocate(mapping) for s in state.steps))


# --------------------------------------------------------------------------- save
def save(path: str | Path, state: PipelineState, view: dict | None = None,
         embed: bool = True) -> Path:  # fmt: skip
    """Write a project file. Raises ProjectError if a file the pipeline needs is missing
    or the structure cannot be stored."""
    from lumacryst import __version__

    path = Path(path)
    if path.suffix != EXTENSION:
        path = path.with_name(path.name + EXTENSION)
    entries: dict[str, Path] = {}  # name in the zip -> file on disk
    files: list[dict[str, Any]] = []
    mapping: dict[str, str] = {}
    folders: dict[Path, int] = {}

    def add(f: Path, primary: bool) -> str:
        folder = f.resolve().parent
        k = folders.setdefault(folder, len(folders))
        name = f"files/{k}/{f.name}"
        if name not in entries:
            entries[name] = f
            files.append({"name": name, "original": str(f.resolve()), "primary": primary,
                          "size": f.stat().st_size})  # fmt: skip
        return name

    memory = None
    if isinstance(state.source, MemorySource):
        memory = state.source.data.structure
        if memory is None:
            raise ProjectError("there is no structure to save")
    for ref in referenced_files(state):
        f = Path(ref)
        if not f.is_file():
            raise ProjectError(f"{f.name} is not where the project expects it ({f}); "
                               "it may have been moved or deleted")  # fmt: skip
        if embed:
            mapping[ref] = add(f, True)
            for c in companions(f):
                add(c, False)
        else:
            mapping[ref] = ref
    saved_state = _relocate(state, mapping)
    pipeline = (saved_state.to_dict() if memory is None else
                {"lumacryst_pipeline": 1, "source": {"type": "memory", "file": MEMORY_NAME,
                                                     "key": state.source.key},
                 "steps": [s.to_dict() for s in saved_state.steps]})  # fmt: skip
    links = [] if embed else [{"path": ref, "relative": _relative(ref, path.parent)}
                              for ref in referenced_files(state)]  # fmt: skip
    doc = {
        "lumacryst_project": FORMAT_VERSION,
        "app_version": __version__,
        "saved": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedded": embed,
        "pipeline": pipeline,
        "files": files,
        "links": links,
        "view": view or {},
    }
    tmp = path.with_name(path.name + ".part")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            z.writestr("project.json", json.dumps(doc, indent=1, default=_json_default))
            for name, f in entries.items():
                # already-compressed files are stored as they are
                kind = (
                    zipfile.ZIP_STORED
                    if f.suffix in (".gz", ".xz", ".bz2", ".zip")
                    else zipfile.ZIP_DEFLATED
                )
                z.write(f, name, compress_type=kind)
            if memory is not None:
                import io

                from ase.io import write

                buf = io.StringIO()
                write(buf, memory.to_ase(), format="extxyz")
                z.writestr(MEMORY_NAME, buf.getvalue())
        os.replace(tmp, path)  # never leave a half-written project in place
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise ProjectError(f"could not write {path.name}: {e}") from e
    return path


def _relative(ref: str, folder: Path) -> str | None:
    try:
        return os.path.relpath(ref, folder)
    except ValueError:  # another drive on Windows
        return None


def _json_default(o):
    import numpy as np

    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, tuple | set):
        return list(o)
    raise TypeError(f"cannot store {type(o).__name__} in a project")


def embedded_size(state: PipelineState) -> int:
    """Bytes of the data files (and companions) that embedding would copy."""
    total = 0
    for ref in referenced_files(state):
        f = Path(ref)
        if f.is_file():
            total += f.stat().st_size + sum(c.stat().st_size for c in companions(f))
    return total


# --------------------------------------------------------------------------- open
def is_project(path: str | Path) -> bool:
    path = Path(path)
    if path.suffix.lower() == EXTENSION:
        return True
    try:
        # its first bytes, before ZipFile goes looking at the far end of the file: on a
        # network drive that is a wait for every structure opened
        with open(path, "rb") as f:
            if f.read(2) != b"PK":
                return False
        with zipfile.ZipFile(path) as z:
            return "project.json" in z.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def load(path: str | Path, unpack_to: str | Path | None = None) -> Project:
    """Read a project; embedded files are unpacked (once per content) under
    ``unpack_to`` (default: the cache folder)."""
    from lumacryst.core.paths import cache_dir

    path = Path(path)
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        raise ProjectError(f"{path.name} is not a LumaCryst project ({e})") from e
    with z:
        try:
            doc = json.loads(z.read("project.json"))
        except (KeyError, ValueError) as e:
            raise ProjectError(f"{path.name} is not a LumaCryst project") from e
        version = doc.get("lumacryst_project")
        if not isinstance(version, int) or version > FORMAT_VERSION:
            raise ProjectError(f"{path.name} was saved by a newer LumaCryst (format "
                               f"{version}); please update")  # fmt: skip
        names = [f["name"] for f in doc.get("files", [])]
        notes: list[str] = []
        mapping: dict[str, str] = {}
        if names or MEMORY_NAME in z.namelist():
            digest = hashlib.sha256()
            for info in sorted(z.infolist(), key=lambda i: i.filename):
                digest.update(f"{info.filename}:{info.CRC}:{info.file_size};".encode())
            root = Path(unpack_to or cache_dir() / "projects") / digest.hexdigest()[:16]
            for name in names + ([MEMORY_NAME] if MEMORY_NAME in z.namelist() else []):
                target = root / name
                if _unsafe(name):
                    raise ProjectError(f"{path.name}: unsafe file name {name!r}")
                if not target.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as src, open(target, "wb") as dst:
                        while chunk := src.read(1 << 20):
                            dst.write(chunk)
                mapping[name] = str(target)
    for link in doc.get("links", []):
        p = Path(link["path"])
        if not p.is_file() and link.get("relative"):
            q = (path.parent / link["relative"]).resolve()
            if q.is_file():
                mapping[link["path"]] = str(q)
                notes.append(f"{p.name} was found next to the project, not at its saved "
                             "location")  # fmt: skip
                continue
        if not p.is_file():
            raise ProjectError(f"{p.name}, which this project links to, is missing (looked "
                               f"in {p.parent} and next to the project)")  # fmt: skip
    pipeline = doc["pipeline"]
    src = pipeline.get("source", {})
    try:
        if src.get("type") == "memory":
            state = _memory_state(mapping[MEMORY_NAME], src.get("key", "structure"), pipeline)
            notes.append("this structure was not made from a file or builder: only the "
                         "atoms were saved")  # fmt: skip
        else:
            state = _relocate(PipelineState.from_dict(pipeline), mapping)
    except (KeyError, ValueError, TypeError) as e:
        raise ProjectError(f"{path.name}: the pipeline cannot be read ({e})") from e
    return Project(state, doc.get("view", {}), path, notes)


def _unsafe(name: str) -> bool:
    p = Path(name)
    return p.is_absolute() or ".." in p.parts or ":" in name


def _memory_state(file: str, key: str, pipeline: dict) -> PipelineState:
    from ase.io import read

    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.pipeline.steps import Step

    s = Structure.from_ase(read(file, format="extxyz"))
    data = DataCollection(structure=s, bonds=detect_bonds(s))
    return PipelineState(MemorySource(key, data),
                         tuple(Step.from_dict(d) for d in pipeline.get("steps", [])))  # fmt: skip
