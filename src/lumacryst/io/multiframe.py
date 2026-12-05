"""Gathering snapshots into one file and splitting a run apart (A10).

Two jobs that come up constantly around a cluster and that are tedious by hand:

* **gather** — a folder of ``CONTCAR``s, or the POSCARs of a NEB, or every frame of a
  relaxation saved separately, written out as one multi-frame file you can scrub
  through;
* **split** — the opposite: one frame per file, named in order, for the many codes
  and scripts that want a single structure.

Both work through the app's own readers, so anything LumaCryst can open can be
gathered or split, and a frame keeps whatever it carried — forces, energies, a
constraint — because extended XYZ and ASE's own trajectory format store those.

Neither stops at the first bad file. A folder of a thousand snapshots usually has one
that was written while the job was killed, and the useful behaviour is to gather the
999 and say which one was skipped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

#: Formats that can hold more than one structure, and the suffix to use for each.
MULTI_FRAME = {".extxyz": "extxyz", ".xyz": "extxyz", ".traj": "traj"}
#: What a gathered file is called if the caller does not say.
DEFAULT_OUTPUT = "gathered.extxyz"


class MultiFrameError(Exception):
    """Raised when a gather or a split cannot be done at all."""


@dataclass(frozen=True)
class Gathered:
    """What came of gathering: how many frames, and what was skipped."""

    path: Path
    frames: int
    skipped: tuple[tuple[Path, str], ...] = ()

    def summary(self) -> str:
        text = f"{self.frames} frame{'s' if self.frames != 1 else ''} → {self.path.name}"
        if self.skipped:
            text += f"; {len(self.skipped)} file{'s' if len(self.skipped) != 1 else ''} skipped"
        return text


@dataclass(frozen=True)
class Split:
    """What came of splitting: the files written."""

    paths: tuple[Path, ...]
    source: Path

    def summary(self) -> str:
        n = len(self.paths)
        return f"{n} file{'s' if n != 1 else ''} from {self.source.name}"


def _frames_of(path: Path) -> list:
    """Every frame in a file as ``ase.Atoms``, through our own readers.

    A trajectory gives its frames; anything else is one frame. Reading through
    ``read_structure`` rather than ASE directly means a VASP output, a volumetric
    file or a plugin's format can be gathered too.
    """
    from lumacryst.io.readers import read_structure
    from lumacryst.io.trajectory import TrajectoryReader, trajectory_format

    if trajectory_format(path) is not None:
        reader = TrajectoryReader(path)
        try:
            return [reader[k] for k in range(len(reader))]
        finally:
            reader.close()
    data = read_structure(path, bonds=False)
    if data.structure is None:
        raise MultiFrameError(f"{path.name} holds no structure")
    return [data.structure.to_ase()]


def gather(paths, output=None, format: str | None = None,
           progress=None) -> Gathered:  # fmt: skip
    """Write every frame of every file in ``paths`` into one multi-frame file.

    The order is the order given — sort the paths before calling if the order
    matters, since ``CONTCAR.10`` sorts before ``CONTCAR.2`` as text.
    """
    from ase.io import write

    paths = [Path(p) for p in paths]
    if not paths:
        raise MultiFrameError("no files to gather")
    out = Path(output) if output else paths[0].parent / DEFAULT_OUTPUT
    if out in set(paths):
        raise MultiFrameError(f"{out.name} is one of the files being gathered")
    fmt = format or MULTI_FRAME.get(out.suffix.lower())
    if fmt is None:
        raise MultiFrameError(
            f"{out.suffix or out.name} cannot hold several frames "
            f"(use {', '.join(sorted(MULTI_FRAME))})"
        )

    frames: list = []
    skipped: list[tuple[Path, str]] = []
    for k, path in enumerate(paths):
        if progress is not None:
            progress(k, len(paths), path)
        try:
            frames.extend(_frames_of(path))
        except Exception as error:  # one unreadable snapshot must not lose the rest
            skipped.append((path, f"{type(error).__name__}: {error}"))
            log.warning("skipping %s: %s", path, error)
    if not frames:
        raise MultiFrameError("none of those files could be read")
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, frames, format=fmt)
    return Gathered(out, len(frames), tuple(skipped))


def split(path, directory=None, every: int = 1, suffix: str = ".vasp",
          name: str | None = None, progress=None) -> Split:  # fmt: skip
    """Write one file per frame of ``path``.

    ``every`` takes every n-th frame, which is how a long run is thinned for a figure
    or a set of single-point calculations. Files are numbered with as many digits as
    the count needs, so they sort correctly in a file manager and in a shell glob.
    """
    from lumacryst.io.writers import write_structure

    path = Path(path)
    every = max(1, int(every))
    folder = Path(directory) if directory else path.parent / f"{path.stem}_frames"
    frames = _frames_of(path)
    chosen = list(range(0, len(frames), every))
    if not chosen:
        raise MultiFrameError(f"{path.name} holds no frames")
    width = max(3, len(str(max(chosen) + 1)))
    stem = name or path.stem
    folder.mkdir(parents=True, exist_ok=True)

    from lumacryst.core.data import DataCollection, Structure

    written: list[Path] = []
    for position, index in enumerate(chosen):
        if progress is not None:
            progress(position, len(chosen), path)
        target = folder / f"{stem}_{index + 1:0{width}d}{suffix}"
        data = DataCollection(structure=Structure.from_ase(frames[index]))
        write_structure(data, target)
        written.append(target)
    return Split(tuple(written), path)
